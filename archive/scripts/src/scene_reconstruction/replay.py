"""Compare reconstruction adapters on a single frozen RGB-D capture.

Segment the prompted objects once, give each adapter the same metric observations
and save its surfaces, their camera projections and the cross-wrist diagnostics.
"""
import json
import shutil
from contextlib import nullcontext

import cv2
import numpy as np

from .rgbd import transform_points, check_other_wrist, cross_view_mm, deproject, load_view
from .reconstruction import mesher
from .surfaces import Observation, save_surfaces
from .views import write_overlay
from .cases import case_sources
from .silhouette import CONFLICT, SIDES, measured_margins, prepare_checks


def load_segmented_views(capture, transforms, prompts, predictor=None, saved_masks=None):
    """Load a frozen stereo pair with the original instance masks or recompute them from its prompts."""
    if saved_masks is None:
        from .segmentation.mobilesam import segment_view
    views = {}
    with (np.load(saved_masks, allow_pickle=False) if saved_masks else nullcontext()) as masks:
        for side in SIDES:
            view = views[side] = load_view(capture / side, transforms[side])
            selected = {name: p[side] for name, p in prompts.items() if side in p}
            view["occlusions"] = {}
            for name, prompt in selected.items():
                if "occlusion_mask" in prompt:
                    path = capture / side / prompt["occlusion_mask"]
                    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if mask is None or mask.shape != view["depth"].shape:
                        raise ValueError(f"Occlusion mask must match the frozen camera image: {path}")
                    view["occlusions"][name] = mask != 0
            if masks is None:
                view["masks"] = segment_view(predictor, view["image"], selected)
            else:
                if tuple(masks[f"{side}/capture_key"].tolist()) != view["capture_key"]:
                    raise ValueError(f"Mask archive does not match the frozen {side} frame")
                view["masks"] = {name: masks[f"{side}/{name}"] for name in selected}
                for name, mask in view["masks"].items():
                    if mask.dtype != bool or mask.shape != view["depth"].shape or not mask.any():
                        raise ValueError(f"Invalid saved mask for {side}/{name}")
    return views


def save_masks(path, views):
    """Store the exact boolean instance masks with their wrist capture identities for numerical replay."""
    arrays = {f"{side}/{name}": mask for side, view in views.items() for name, mask in view["masks"].items()}
    arrays.update({f"{side}/capture_key": view["capture_key"] for side, view in views.items()})
    np.savez_compressed(path, **arrays)


def observe(views, prompts, correct=None, corrected_entities=(), exclude_target_priors=False, visibility=None):
    """Deproject each final depth image and optionally test its samples against the opposite raw wrist."""
    samples = {name: {} for name in prompts}
    details = {name: {} for name in prompts}
    for i, side in enumerate(SIDES):
        view = views[side]
        targets = set(view["masks"]).intersection(corrected_entities)
        if targets:
            prior = view["depth"].copy()
            if exclude_target_priors:
                for name in targets:
                    prior[view["masks"][name]] = 0
            refined = correct(view["image"], prior)
        for name, mask in view["masks"].items():
            raw = view["depth"]
            record = details[name][side] = {"mask_px": int(mask.sum()),
                                            "valid_depth_px": int(np.count_nonzero(mask & (raw > 0)))}
            xy, xyz = deproject(mask, refined if name in targets else raw, view["K"])
            if name in targets:
                record["estimated_depth_px"] = len(xy)
            points = transform_points(xyz, view["T"])
            if visibility:
                evidence = visibility[SIDES[1 - i]].classify(points, name)
                record["visibility"] = evidence.counts()
                keep = evidence.code != CONFLICT
                xy, xyz, points = xy[keep], xyz[keep], points[keep]
            samples[name][side] = Observation(i, mask.shape, xy, xyz, points, np.zeros(len(xy), bool))
    return samples, details


def reconstruct_objects(samples, views, details, backends, spacing, agreement, max_edge):
    """Cross-check observations and run the selected meshers on shared samples.

    Spacing, depth agreement and maximum edge length are in metres. Return surfaces
    by backend and entity, and record the evidence counts in the supplied details.
    """
    methods = {name: mesher(name) for name in backends}
    results = {name: {} for name in methods}
    for name, sources in samples.items():
        print(f"Reconstructing {name}", flush=True)
        info = details[name]
        if len(sources) == 2:
            info["cross_view_nearest_p50_p90_mm"] = cross_view_mm([s.platform_xyz for s in sources.values()])
            for side, other in (("left_wrist", "right_wrist"), ("right_wrist", "left_wrist")):
                obs = sources[side]
                obs.agrees, counts = check_other_wrist(obs.platform_xyz, views[other], views[other]["masks"][name], agreement)
                info[side]["in_other_view"] = counts
        for backend, build in methods.items():
            mesh = build(list(sources.values()), spacing=spacing, max_edge=max_edge)
            results[backend][name] = mesh
            info[backend] = {"triangles": len(mesh.faces)}
            if mesh.checked is not None:
                info[backend]["cross_checked"] = int(mesh.checked.sum())
    return results


def replay(task, prompts_file, output, checkpoint, device, spacing, agreement, max_edge, backends,
           depth_correction="raw", dfnet_checkpoint=None, correct_entities=None, prior_weights=None,
           exclude_target_priors=False, silhouette_margin_px=None, visibility_controls=None):
    """Replay one task using saved prompts, a model checkpoint and metric tolerances.

    Write one archive per requested backend and a shared overlay and diagnostics to output.
    """
    from .segmentation.mobilesam import load_predictor
    if not np.all(np.isfinite([spacing, agreement, max_edge])) or min(spacing, agreement, max_edge) <= 0:
        raise ValueError("Spacing, agreement and triangle edge limits must be positive and finite")
    if silhouette_margin_px is not None and (not np.isfinite(silhouette_margin_px) or silhouette_margin_px < 0):
        raise ValueError("Silhouette margin must be finite and nonnegative")
    prompts = json.loads(prompts_file.read_text())
    if not prompts or any(not p or not set(p) <= {"left_wrist", "right_wrist"} for p in prompts.values()):
        raise ValueError("Each entity needs at least one wrist prompt")
    targets = set(prompts if correct_entities is None else correct_entities)
    if targets - prompts.keys() or (correct_entities and depth_correction == "raw"):
        raise ValueError("Select existing prompt entities and an active depth correction method")
    if exclude_target_priors and depth_correction != "priorda":
        raise ValueError("Excluding target priors requires priorda")
    from .depth_correction import load_corrector
    correct = load_corrector(depth_correction, dfnet_checkpoint, device, prior_weights)
    scene, capture = case_sources(task)
    frame = scene["frame"]
    if frame != "platform_base_link":
        raise ValueError(f"Unexpected destination frame {frame}")
    predictor = load_predictor(checkpoint, device)
    views = load_segmented_views(capture, scene["transforms"], prompts, predictor)
    margins = None
    if visibility_controls is not None:
        if silhouette_margin_px is not None:
            raise ValueError("Choose measured controls or explicit margins")
        margins = measured_margins(views, visibility_controls, scene["task_id"], scene["context_id"])
    elif silhouette_margin_px is not None:
        margins = {side: {"margin_px": silhouette_margin_px, "depth_margin_mm": agreement * 1000} for side in views}
    visibility = prepare_checks(views, margins) if margins else None
    samples, details = observe(views, prompts, correct, targets if correct else (), exclude_target_priors, visibility)
    results = reconstruct_objects(samples, views, details, backends, spacing, agreement, max_edge)
    output.mkdir(exist_ok=True, parents=True)
    save_masks(output / "masks.npz", views)
    if prompts_file.resolve() != (output / "prompts.json").resolve():
        shutil.copyfile(prompts_file, output / "prompts.json")
    correction = {"method": depth_correction, "entities": sorted(targets)} if correct else None
    if depth_correction == "priorda":
        correction.update(model="1.1-vitb", alignment="double_global",
                          prior="outside_targets" if exclude_target_priors else "all_valid")
    for backend, meshes in results.items():
        save_surfaces(output / f"{backend}.npz", meshes, frame, backend, correction, visibility=margins)
    overlaps = write_overlay(output / "wrist_comparison.png", views, prompts, results, depth_correction)
    for side, methods in overlaps.items():
        for backend, entities in methods.items():
            for name, value in entities.items():
                details[name][side].setdefault("mask_iou", {})[backend] = value
    summary = {"task": scene.get("task_id", task.name), "context": scene["context_id"], "frame": frame,
               "sample_spacing_mm": spacing * 1000, "depth_agreement_mm": agreement * 1000,
               "max_triangle_edge_mm": max_edge * 1000, "entities": details}
    if margins:
        summary["margins_into_wrist"] = margins
    if correction:
        summary["depth_correction"] = correction
    report = output / "reconstruction.json"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(report)
