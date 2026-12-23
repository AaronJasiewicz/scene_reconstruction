"""Regenerate E6's E5 raw-backed observation triangles from the calibrated wrist images."""
from pathlib import Path
from time import monotonic
from tempfile import TemporaryDirectory
from wrist_reconstruction.settings import settings
from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.observation.prior_depth import load_prior_depth
import numpy as np
from wrist_reconstruction.observation.raw_support import classify_samples, completion_cells
from wrist_reconstruction.observation.samples import load_segmented_views, observe as deproject_masks, reconstruct_objects, save_masks
from wrist_reconstruction.capture import camera_roles
from wrist_reconstruction.observation.visibility import measured_margins, prepare_checks
from wrist_reconstruction.observation.occlusion import OcclusionTrialConstraint
from wrist_reconstruction.surfaces import Surface, save_surfaces


def select_depth(corrected, instances):
    """Resolve semantic depth recommendations, the global experiment policy and instance overrides."""
    cfg = settings().observation
    known = set(instances)
    overrides = cfg.depth_overrides
    if set(overrides) - known:
        raise ValueError(f"Unknown depth override instances: {sorted(set(overrides) - known)}")
    selected = set(corrected)
    if cfg.depth_policy == "raw":
        selected.clear()
    elif cfg.depth_policy == "masked_priorda":
        selected = known.copy()
    for name, policy in overrides.items():
        if policy == "raw":
            selected.discard(name)
        else:
            selected.add(name)
    return selected


def _configured_margins(roles):
    """Apply the profile only to cameras present in this capture."""
    config = settings().observation.visibility_margins
    if config.left_wrist.margin_px is None:
        return None
    return {side: {"margin_px": config[side].margin_px, "depth_margin_mm": config[side].depth_margin_mm}
            for side in roles if config[side].margin_px is not None}


def _segment_instances(capture, scene, prompts, predictor, segment, issues=None):
    """Encode each RGB frame once. Keep all observed masks, including single-view occluders."""
    views = load_segmented_views(capture, scene["transforms"], {}, predictor)
    for side, view in views.items():
        try:
            predictor.set_image(view["image"])
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            if issues is None:
                raise
            issues.append(dict(stage="image_encoding", camera=side, reason=str(exc)))
            continue
        for name, wrists in prompts.items():
            if side not in wrists:
                continue
            try:
                mask = segment(predictor, wrists[side], view["depth"].shape)
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                if issues is None and not str(exc).startswith("Empty mask for box "):
                    raise
                if issues is not None:
                    issues.append(dict(stage="segmentation", camera=side, owner=name, reason=str(exc)))
                continue
            view["masks"][name] = mask
    if any("occlusion_mask" in p for wrists in prompts.values() for p in wrists.values()):
        # The historical reader validates optional externally labeled foreground masks.
        active = {n: {s: p for s, p in wrists.items() if n in views[s]["masks"]}
                  for n, wrists in prompts.items()}
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "masks.npz"
            save_masks(path, views)
            return load_segmented_views(capture, scene["transforms"], active, saved_masks=path)
    return views


def _partial_surfaces(prompts, clouds, corrected, views, checks):
    """Classify fresh PCL surfaces, retaining an explicit empty result for unsupported instances."""
    cfg = settings().observation
    measured, counts, priors = {}, {}, {}
    for name in prompts:
        localized = {s:v for s,v in views.items() if name in v["masks"]}
        missing = [s for s in views if s not in localized] if len(localized) < 2 else []
        cloud = clouds.get(name)
        if missing or cloud is None or not len(cloud.points):
            reason = (f"Missing segmentation in {', '.join(missing)}" if missing else
                      "No depth samples in the segmented observations")
            measured[name] = Surface.empty()
            counts[name] = {"mesh_vertices": 0, "mesh_triangles": 0, "unresolved": reason}
            continue
        visibility = {side: OcclusionTrialConstraint.prepare(
            view, name, 0, cfg.diagnostic_occlusion_gap_mm / 1000, "depth",
            foreground_agreement=cfg.occluder_support_agreement_mm / 1000) for side, view in localized.items()}
        _, weak, measured[name], support = classify_samples(
            cloud, name, name in corrected, views, checks, visibility,
            cfg.completion_raw_agreement_mm / 1000, cfg.measured_max_edge_mm / 1000,
            local_agreement=cfg.local_raw_agreement_mm / 1000)
        if settings().fit.completion_prior_weight and name in corrected:
            priors[name] = completion_cells(weak, measured[name].points, cfg.cell_size_mm / 1000)
        counts[name] = {side: support[side]["raw_backed"] for side in visibility}
        counts[name]["mesh_vertices"] = len(measured[name].points)
        counts[name]["mesh_triangles"] = len(measured[name].faces)
        if not len(measured[name].points):
            counts[name]["unresolved"] = "No raw-supported depth samples"
    return measured, counts, priors


def write_raw_support(output, scene, prompts, clouds, corrected, views, margins):
    """Select raw-backed triangles from shared organized clouds under the active wrist policy."""
    checks = prepare_checks(views, margins)
    measured, counts, priors = _partial_surfaces(prompts, clouds, corrected, views, checks)
    output.mkdir(parents=True, exist_ok=True)
    if settings().fit.completion_prior_weight:
        np.savez_compressed(output / "completion_priors.npz", entities=np.asarray(list(priors), dtype=str),
                            **{str(i): points for i, points in enumerate(priors.values())})
    save_surfaces(output / "observed.npz", measured, scene["frame"], "observed")
    return counts


def observe(case, prompts, corrected, checkpoint, prior_weights, device, output, *, visibility_margins=None, share_clouds=False):
    """Build masks.npz and observed.npz from fresh segmentation, depth, PCL and E5 checks.

    corrected lists instance IDs whose sensor returns are withheld from the depth prior.
    Visibility uses capture controls or explicit per-wrist calibrated margin_px/depth_margin_mm.
    The destination must have no existing observations. Returned counts cover raw-backed triangles.
    """
    import torch
    from wrist_reconstruction.observation.mobilesam import load_predictor, segment

    case, output = Path(case), Path(output)
    scene, capture = case_sources(case)
    if not prompts or any(not set(wrists) <= set(camera_roles(scene["transforms"])) for wrists in prompts.values()):
        raise ValueError("Supply named instances with prompts keyed by calibrated wrist")
    corrected = set(corrected)
    if not corrected <= prompts.keys():
        raise ValueError("Every depth-completion target needs a corresponding two-wrist prompt")
    cfg = settings().observation
    source = "explicit" if visibility_margins is not None else "capture_controls"
    if visibility_margins is None:
        visibility_margins = _configured_margins(camera_roles(scene["transforms"]))
        if visibility_margins is not None:
            source = "settings"
    controls = case / "visibility_controls.npz"
    if visibility_margins is None and not controls.is_file():
        raise ValueError("E5 needs visibility_controls.npz or calibrated margin_px/depth_margin_mm for every active camera")
    if (output / "masks.npz").exists() or (output / "observed.npz").exists():
        raise FileExistsError(f"Use an empty observation destination: {output}")
    start = monotonic()
    predictor = load_predictor(checkpoint, device)
    issues = []
    views = _segment_instances(capture, scene, prompts, predictor, segment, issues)
    del predictor
    sam_finished = monotonic()
    if visibility_margins is None:
        margins = measured_margins(views, controls, scene["task_id"], scene["context_id"])
    else:
        if set(visibility_margins) != set(views):
            raise ValueError("Provide calibrated visibility margins for every active camera")
        margins = visibility_margins
    if corrected:
        # PriorDA's published scale/shift solve adds small random jitter. Fix that input
        # locally so another call or task cannot change the reconstruction.
        target = torch.device(device)
        cuda_devices = [target.index if target.index is not None else torch.cuda.current_device()] if target.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(cfg.priorda_seed)
            for index in cuda_devices:
                torch.cuda.default_generators[index].manual_seed(cfg.priorda_seed)
            try:
                corrector = load_prior_depth(prior_weights, device)
                samples, details = deproject_masks(views, prompts, corrector, corrected, exclude_target_priors=True)
                del corrector
            except (OSError, RuntimeError, ValueError, ArithmeticError) as exc:
                # Keep the original metric data when the optional prior fails.
                issues.append(dict(stage="depth_completion", fallback="raw", reason=str(exc)))
                corrected.clear()
                samples, details = deproject_masks(views, prompts)
    else:
        samples, details = deproject_masks(views, prompts)
    depth_finished = monotonic()
    # E5 applies the opposite-view free-space check after triangulation.
    triangulable = {n: wrists for n, wrists in samples.items()
                    if len(wrists) >= 2 and any(len(o.xy) for o in wrists.values())}
    clouds = {}
    for name, sources in triangulable.items():
        try:
            clouds.update(reconstruct_objects({name: sources}, views, details,
                          agreement=cfg.cross_wrist_agreement_mm / 1000, max_edge=cfg.pcl_max_edge_mm / 1000))
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            issues.append(dict(stage="triangulation", owner=name, reason=str(exc)))
            clouds[name] = Surface.empty()
    pcl_finished = monotonic()
    output.mkdir(parents=True, exist_ok=True)
    save_masks(output / "masks.npz", views)
    if share_clouds:
        save_surfaces(output / "candidate_input.npz", clouds, scene["frame"], "shared_pcl")
        counts = {}
    else:
        counts = write_raw_support(output, scene, prompts, clouds, corrected, views, margins)
    return {
        "issues": issues,
        "corrected_entities": sorted(corrected),
        "priorda_rng_seed": cfg.priorda_seed if corrected else None,
        "visibility_margins_source": source,
        "visibility_margins": {s: {k: margins[s][k] for k in ("margin_px", "depth_margin_mm")}
                               for s in views},
        "raw_support": counts,
        "seconds": {"segmentation": round(sam_finished-start, 3),
                    "visibility_and_depth": round(depth_finished-sam_finished, 3),
                    "pcl": round(pcl_finished-depth_finished, 3),
                    "measured_surfaces": round(monotonic()-pcl_finished, 3)},
    }
