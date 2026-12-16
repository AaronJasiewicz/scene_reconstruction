"""Fit shortlisted E6 shape families and compare their seeds, optimized meshes and stereo-axis alternatives."""
import json
from pathlib import Path
import numpy as np
from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.exterior.depth_evidence import corroborated_cells, max_surface_error_mm
from wrist_reconstruction.exterior.boundary import Boundary, audit_passes, measured_split
from wrist_reconstruction.exterior.shapes import fit_shape, mesh_from_stations, select, straight_seed
from wrist_reconstruction.semantics.families import validate_ranks
from wrist_reconstruction.observation.samples import load_segmented_views
from wrist_reconstruction.exterior.centerline import medial_path, spline_basis, stereo_seed
from wrist_reconstruction.exterior.straight_axis import axis_agreement, make_profile, scan_walls, stereo_axis
from wrist_reconstruction.surfaces import Surface, load_surfaces, save_surfaces
from wrist_reconstruction.render.overlays import write_overlay
from wrist_reconstruction.exterior.selection import choose
from wrist_reconstruction.settings import settings


def candidates(name, options, bounds, train, heldout, *, keep_alternatives=False, corroborated=None, prior=None, collect_seed=None):
    """Generate and admit the E6 family candidates. Return both sources for the selected family."""
    validate_ranks({name: options}, [name])
    log = {"families": {}, "training_cells": len(train), "heldout_cells": len(heldout)}
    cfg = settings().fit
    sparse = len(heldout) < cfg.min_heldout_cells or len(train) < cfg.min_train_cells
    if sparse and collect_seed is None:
        log["unresolved"] = "Insufficient reliable depth cells for E6"
        return None, log
    views = [b.view for b in bounds]
    seeds, feasible, scores = {}, {}, {}
    stereo_observations = None
    for family in options:
        tube = family.endswith("swept_tube")
        try:
            if tube not in seeds:
                if tube:
                    paths = [medial_path(b.original) for b in bounds]
                    seeds[tube], matches = stereo_seed(views, paths, train, cfg.silhouette_band_px)
                    if keep_alternatives:
                        stereo_observations = (paths, matches)
                elif sparse:
                    paths = [medial_path(b.original) for b in bounds]
                    axis, _ = stereo_seed(views, paths, train, cfg.silhouette_band_px)
                    seeds[tube] = axis[[0, -1]].copy()
                else:
                    seeds[tube] = straight_seed(views, bounds, train)
            seed = seeds[tube].copy()
            if family in ("cylinder", "uniform_swept_tube"):
                seed[:, 3] = np.median(seed[:, 3])
            stations = spline_basis(np.linspace(0, 1, cfg.mesh_stations), len(seed)) @ seed if tube else seed
            seed_mesh = mesh_from_stations(stations, tube)
            if collect_seed is not None:
                collect_seed(name, family, seed, seed_mesh, (paths, matches) if tube else None, bounds,
                             train[corroborated] if corroborated is not None else train[:0])
            if sparse:
                log["families"][family] = {"fit":"stereo_seed_only", "reason":"sparse measured depth"}
                continue
            fitted, score = fit_shape(family, seed, bounds, train, heldout, corroborated=corroborated, prior=prior)
            scores[family] = score
            if fitted is None:
                audit = score["attempts"][-1]["audit"]
                log["families"][family] = {
                    "unresolved": "E6 admission failed", "attempts": len(score["attempts"]),
                    "violating_pixels_L_R": [audit[side]["violating_pixels"] for side in audit],
                    "surface_min_px_L_R": [audit[side]["surface_min_px"] for side in audit],
                    "off_camera_vertices_L_R": [audit[side]["off_camera_vertices"] for side in audit],
                }
                continue
            log["families"][family] = {"visible_iou": score["visible_iou"],
                                       "heldout_p50_p90_mm": score["heldout_p50_p90_mm"]}
            if "heldout_score_mm" in score:
                log["families"][family].update(heldout_percentile=score["heldout_percentile"],
                                                heldout_score_mm=score["heldout_score_mm"])
            feasible[family] = {"family": family, "bounds": bounds, "heldout": heldout,
                                "seed": {"controls": seed, "mesh": seed_mesh},
                                "fit": {"controls": np.asarray(score["controls_xyzr_m"]), "mesh": fitted}}
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            log["families"][family] = {"unresolved": str(exc)}
    best = select(scores)
    if best is None:
        log["unresolved"] = "None of the shortlisted families passed the E6 fit and mesh audit"
        return None, log
    log["family"] = best
    if keep_alternatives:
        feasible[best]["stereo_observations"] = stereo_observations
        feasible[best]["alternatives"] = [v for k, v in feasible.items() if k != best]
    return feasible[best], log


def validate_axis(candidate, source):
    """Reproduce the E8.1 reference-versus-stereo cross-prediction vote for a straight object."""
    chosen = candidate[source]
    controls, mesh = chosen["controls"], chosen["mesh"]
    if candidate["family"].endswith("swept_tube"):
        return mesh, controls, {"used": "curved_centerline"}
    axis = controls[-1, :3] - controls[0, :3]
    length = np.linalg.norm(axis)
    axis = axis / length
    center = controls[[0, -1], :3].mean(0)
    try:
        walls = [scan_walls(b, controls[[0,-1], :3]) for b in candidate["bounds"]]
    except ValueError as exc:
        return mesh, controls, {"used": "reference", "unresolved": str(exc)}
    decision = {"used": "reference"}
    try:
        c, a, _ = stereo_axis(walls, controls)
        errors = axis_agreement(walls, [(center, axis), (c, a)], length)
        decision["cross_prediction_mm"] = np.round(errors, 3).tolist()
        if np.mean(errors[1]) + settings().axis.minimum_gain_mm < np.mean(errors[0]):
            center, axis = c, a
            decision["used"] = "stereo"
    except ValueError as exc:
        decision["unresolved"] = str(exc)
    radii = np.linspace(controls[0, 3], controls[-1, 3], settings().axis.profile_sections)
    profile = make_profile(center, axis, length, radii)
    return mesh_from_stations(profile, False), profile, decision


def fit(case, prompts, ranks, masks, observed, output, *, review=None, backend="e81_image_reconstruction", render=True, collect=None, collect_seed=None, object_only=False):
    """Fit newly observed instances. Only original observations and semantic instructions enter this call."""
    output = Path(output)
    artifacts = ("selected.npz", "wrists.png", "report.json")
    if any((output / filename).exists() for filename in artifacts):
        raise FileExistsError(f"Destination already contains a reconstruction: {output}")
    scene, capture = case_sources(Path(case))
    raw, frame, _ = load_surfaces(Path(observed))
    if set(ranks) != set(prompts) or set(raw) != set(prompts) or frame != scene["frame"]:
        raise ValueError("Observations, prompts, shape hypotheses and capture must share instance IDs and frame")
    # Retain a one-wrist detection as a possible occluder for the other objects.
    # Missing detections carry no synthetic pixels and cannot initialize a stereo fit.
    with np.load(masks, allow_pickle=False) as archive:
        detected = {name: {s: prompt for s, prompt in per_wrist.items() if f"{s}/{name}" in archive}
                    for name, per_wrist in prompts.items()}
    views = load_segmented_views(capture, scene["transforms"], detected, saved_masks=Path(masks))
    names = list(prompts)
    log = {"task": scene["task_id"], "context": scene["context_id"], "frame": frame,
           "objects": {}}
    alternatives = {}
    cfg = settings()
    priors = {}
    prior_path = Path(observed).with_name("completion_priors.npz")
    if cfg.fit.completion_prior_weight:
        if not prior_path.is_file():
            raise ValueError("Regenerate observations with completion_prior_weight enabled to fit soft depth priors")
        with np.load(prior_path, allow_pickle=False) as archive:
            priors = {name: archive[str(i)] for i, name in enumerate(archive["entities"].tolist())}
    for name in names:
        if not ranks[name]:
            log["objects"][name] = {"unresolved": "No suitable shape family in the E6 library"}
            continue
        pair = [side for side, view in views.items() if name in view["masks"]][:2]
        if len(pair) < 2:
            log["objects"][name] = {"unresolved": "Stereo initialization requires two localized masks"}
            continue
        if not len(raw[name].points) and collect_seed is None:
            log["objects"][name] = {"unresolved": "No supported depth samples"}
            continue
        # A mismatch of recorded source pixels or optical depth must propagate as an input error.
        if len(raw[name].points):
            train, heldout = measured_split(raw[name], views, name)
        else:
            train, heldout = np.empty((0, 3)), np.empty((0, 3))
        fit_views = views
        if object_only:
            fit_views = {s: dict(v, masks={name: v["masks"][name]}, occlusions={}) for s, v in views.items() if name in v["masks"]}
        bounds = [Boundary(fit_views[s], name, cfg.fit.silhouette_band_px, cfg.fit.occluder_gap_mm,
                           cfg.fit.allow_depth_occlusion,
                           foreground_agreement=cfg.observation.occluder_support_agreement_mm / 1000)
                  for s in pair]
        corroborated = corroborated_cells(train, views, name)
        prior = priors.get(name)
        item, details = candidates(name, ranks[name], bounds, train, heldout, keep_alternatives=review is not None,
                                   corroborated=corroborated, prior=prior, collect_seed=collect_seed)
        objective_ids = np.linspace(0, len(train)-1, min(len(train), cfg.fit.max_training_samples), dtype=int)
        details["initialization_views"] = pair
        details["depth_evidence"] = {
            "corroborated_training_cells": int(corroborated.sum()), "training_cells": len(train),
            "corroborated_objective_cells": int(corroborated[objective_ids].sum()), "objective_cells": len(objective_ids),
            "completion_prior_cells": 0 if prior is None else len(prior),
        }
        log["objects"][name] = details
        if item is not None:
            alternatives[name] = item
            if collect is not None:
                collect(name, item, train[corroborated])
            if cfg.fit.corroborated_surface_bound_mm is not None:
                item["depth_guards"] = train[corroborated]
            if review is not None:
                item.update(train=train, corroborated=corroborated, prior=prior)
    # The paired E6 landmark initializer retains its two-camera parameterization.
    # Training/holdout depth and the outer worker grade use all active cameras.
    choices, evidence = choose(alternatives, views)
    meshes = {}
    for name, item in alternatives.items():
        source = choices[name]
        details = log["objects"][name]
        details["source"] = source
        details["selection"] = evidence[name]
        try:
            mesh, controls, vote = validate_axis(item, source)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            details["unresolved"] = str(exc)
            continue
        details["axis"] = vote
        if vote["used"] == "stereo":
            # A new line changes the output mesh. Re-audit it against both views.
            audit = [b.validate(mesh, exterior=True) for b in item["bounds"]]
            details["final_axis_audit"] = {
                "visible_iou": [r["visible_iou"] for r in audit],
                "violating_pixels": [r["violating_pixels"] for r in audit],
                "max_exterior_px": [r["max_exterior_px"] for r in audit],
                "off_camera_vertices": [r["off_camera_vertices"] for r in audit],
                "mesh_within_e6_boundary": all(audit_passes(row) for row in audit)}
        if review is not None:
            mesh, controls, extra = review(name, item, mesh, controls)
            details.update(extra)
        bound = cfg.fit.corroborated_surface_bound_mm
        if mesh is not None and bound is not None:
            # Seed selection, stereo-axis voting and review can each replace the solver output.
            train = item["depth_guards"]
            if len(train):
                maximum = max_surface_error_mm(mesh, train)
                details["depth_evidence"]["maximum_guard_error_mm"] = maximum
                if maximum > bound:
                    details["unresolved"] = "Final geometry exceeds the calibrated raw depth bound"
                    if "coverage" in details:
                        details["coverage"]["qualified"] = False
                    mesh = None
        if mesh is not None:
            other_fits = {other["family"]: other["fit"]["controls"].tolist()
                          for other in [item, *item.get("alternatives", [])] if other["family"] != details["family"]}
            if other_fits:
                log.setdefault("alternative_fits", {})[name] = other_fits
            meshes[name] = mesh
            details["xyz_radius_m"] = controls.tolist()
    output.mkdir(parents=True, exist_ok=True)
    save_surfaces(output/"selected.npz", meshes, frame, backend)
    if render:
        aligned = {name: meshes.get(name, Surface.empty()) for name in names}
        log["wrist_iou"] = write_overlay(output/"wrists.png", views, names, {"E8.1" if review is None else backend: aligned}, outline_masks=True)
    (output/"report.json").write_text(json.dumps(log, indent=2, allow_nan=False)+"\n")
    return log
