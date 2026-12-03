"""Compare reconstruction adapters on a single frozen RGB-D capture.

Segment the prompted objects once, give each adapter the same metric observations
and save its surfaces, their camera projections and the cross-wrist diagnostics.
"""
import json
import shutil

import numpy as np

from .rgbd import transform_points, check_other_wrist, cross_view_mm, deproject, load_view
from .reconstruction import mesher
from .surfaces import Observation, save_surfaces
from .views import write_overlay
from .cases import case_sources


def observe(capture, transforms, prompts, predictor):
    """Measure the prompted objects in each calibrated capture.

    Inputs are the saved camera directory, wrist transforms, pixel prompts and loaded predictor.
    Return camera views, per-entity wrist observations and initial pixel counts.
    """
    from .segmentation.mobilesam import segment_view
    samples = {name: {} for name in prompts}
    details = {name: {} for name in prompts}
    views = {}
    for wrist_index, side in enumerate(("left_wrist", "right_wrist")):
        print(f"Segmenting {side}", flush=True)
        view = views[side] = load_view(capture / side, transforms[side])
        selected = {name: p[side] for name, p in prompts.items() if side in p}
        view["masks"] = segment_view(predictor, view["image"], selected)
        for name, mask in view["masks"].items():
            xy, xyz = deproject(mask, view["depth"], view["K"])
            points = transform_points(xyz, view["T"])
            samples[name][side] = Observation(wrist_index, mask.shape, xy, xyz, points, np.zeros(len(xy), bool))
            details[name][side] = {"mask_px": int(mask.sum()), "valid_depth_px": len(xyz)}
    return views, samples, details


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


def replay(task, prompts_file, output, checkpoint, device, spacing, agreement, max_edge, backends):
    """Replay one task using saved prompts, a model checkpoint and metric tolerances.

    Write one archive per requested backend and a shared overlay and diagnostics to output.
    """
    from .segmentation.mobilesam import load_predictor
    if not np.all(np.isfinite([spacing, agreement, max_edge])) or min(spacing, agreement, max_edge) <= 0:
        raise ValueError("Spacing, agreement and triangle edge limits must be positive and finite")
    prompts = json.loads(prompts_file.read_text())
    if not prompts or any(not p or not set(p) <= {"left_wrist", "right_wrist"} for p in prompts.values()):
        raise ValueError("Each entity needs at least one wrist prompt")
    scene, capture = case_sources(task)
    frame = scene["frame"]
    if frame != "platform_base_link":
        raise ValueError(f"Unexpected destination frame {frame}")
    predictor = load_predictor(checkpoint, device)
    views, samples, details = observe(capture, scene["transforms"], prompts, predictor)
    results = reconstruct_objects(samples, views, details, backends, spacing, agreement, max_edge)
    output.mkdir(exist_ok=True, parents=True)
    if prompts_file.resolve() != (output / "prompts.json").resolve():
        shutil.copyfile(prompts_file, output / "prompts.json")
    for backend, meshes in results.items():
        save_surfaces(output / f"{backend}.npz", meshes, frame, backend)
    overlaps = write_overlay(output / "wrist_comparison.png", views, prompts, results)
    for side, methods in overlaps.items():
        for backend, entities in methods.items():
            for name, value in entities.items():
                details[name][side].setdefault("mask_iou", {})[backend] = value
    summary = {"task": scene.get("task_id", task.name), "context": scene["context_id"], "frame": frame,
               "sample_spacing_mm": spacing * 1000, "depth_agreement_mm": agreement * 1000,
               "max_triangle_edge_mm": max_edge * 1000, "entities": details}
    report = output / "reconstruction.json"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(report)
