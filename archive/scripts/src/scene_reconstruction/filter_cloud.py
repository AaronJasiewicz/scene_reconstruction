"""Filter an existing two-wrist PCL archive while retaining its source pixels, triangles and depth estimates."""
import json
import os
from time import perf_counter

import cv2
import numpy as np

from .cases import case_sources
from .replay import load_segmented_views, save_masks
from .rgbd import project
from .silhouette import CONFLICT, LABELS, SIDES, measured_margins, prepare_checks, projected_pixels
from .surfaces import Surface, load_surfaces, save_surfaces
from .views import projected_labels, write_overlay


def retain_vertices(mesh, keep):
    """Keep original vertex coordinates and remove exactly the triangles incident on a rejected vertex."""
    if not len(mesh.points):
        return mesh
    faces_kept = keep[mesh.faces].all(axis=1)
    index = np.cumsum(keep, dtype=np.int32) - 1
    return Surface(mesh.points[keep], index[mesh.faces[faces_kept]], mesh.pixel_xy[keep],
                   mesh.wrist[keep], mesh.checked[faces_kept] if mesh.checked is not None else None)


def compare_silhouettes(views, name, original, filtered):
    """Count removed projection pixels inside and outside each observed mask, isolating this entity."""
    by_wrist, direction = {}, []
    for side, view in views.items():
        mask = view["masks"].get(name)
        if mask is None:
            continue
        before = projected_labels(view, [original]) != 0
        after = projected_labels(view, [filtered]) != 0
        before_hit, after_hit = (int((p & mask).sum()) for p in (before, after))
        before_union, after_union = (int((p | mask).sum()) for p in (before, after))
        delta = after_hit * before_union - before_hit * after_union
        direction.append((delta > 0) - (delta < 0))
        by_wrist[side] = {"lost_inside_mask_px": before_hit - after_hit,
                          "removed_outside_mask_px": before_union - after_union}
    if len(direction) < 2:
        outcome = "insufficient_views"
    elif min(direction) < 0 < max(direction):
        outcome = "mixed"
    elif any(direction):
        outcome = "improved" if max(direction) > 0 else "declined"
    else:
        outcome = "unchanged"
    return {"two_view_iou": outcome, **by_wrist}


def load_filter_inputs(task, source, output, checkpoint, masks_file):
    """Load a matched capture, mask set and PCL. Check every vertex against its source pixel."""
    if output.resolve() in (source.resolve(), task.resolve()) or (output / "reconstruction.json").is_file():
        raise ValueError("Choose a separate output directory for the filtered comparison")
    scene, capture = case_sources(task)
    prior = json.loads((source / "reconstruction.json").read_text())
    meshes, frame, backend = load_surfaces(source / "pcl.npz")
    identity = scene["task_id"], scene["context_id"], scene["frame"]
    if identity != (prior["task"], prior["context"], prior["frame"]) or frame != scene["frame"] or backend != "pcl":
        raise ValueError("Source PCL, report and capture must share the same task and frame")
    prompts = json.loads((source / "prompts.json").read_text())
    if set(meshes) != set(prompts) or set(meshes) != set(prior["entities"]):
        raise ValueError("Mesh entities differ from the segmentation prompts or reconstruction report")
    predictor = None
    if masks_file is None:
        masks_file = next((p for p in (source / "masks.npz", output / "masks.npz") if p.is_file()), None)
    if masks_file is None:
        if checkpoint is None:
            raise ValueError("This older replay has no masks.npz. Supply its original MobileSAM --checkpoint once.")
        from .segmentation.mobilesam import load_predictor
        predictor = load_predictor(checkpoint, "cpu")
    views = load_segmented_views(capture, scene["transforms"], prompts, predictor, masks_file)
    for side, view in views.items():
        for name, mask in view["masks"].items():
            if int(mask.sum()) != prior["entities"][name][side]["mask_px"]:
                raise ValueError(f"Instance mask differs from the recorded pixel count for {side}/{name}")
    for name, mesh in meshes.items():
        if len(mesh.points) and (mesh.pixel_xy is None or mesh.wrist is None or not np.isin(mesh.wrist, [0, 1]).all()):
            raise ValueError(f"{name} needs its original wrist and pixel indices")
        for i, side in enumerate(SIDES):
            indices = np.flatnonzero(mesh.wrist == i) if len(mesh.points) else np.array([], dtype=np.intp)
            points = mesh.points[indices]
            if len(points):
                uv, z = project(views[side], points)
                xy = mesh.pixel_xy[indices]
                if (not np.isfinite(uv).all() or np.any(z <= 0)
                        or not np.array_equal(np.floor(uv + .5).astype(int), xy)):
                    raise ValueError(f"Source pixels do not reproject to the frozen {side} capture for {name}")
                mask = views[side]["masks"][name]
                if not np.all((xy >= 0) & (xy < [mask.shape[1], mask.shape[0]])) or not mask[xy[:, 1], xy[:, 0]].all():
                    raise ValueError(f"Source pixels fall outside the reproduced {side} mask for {name}")
    if masks_file is None:
        output.mkdir(parents=True, exist_ok=True)
        masks_file = output / "masks.npz"
        save_masks(masks_file, views)
    return prior, meshes, views, masks_file


def filter_cloud(task, source, output, controls, checkpoint=None, masks_file=None):
    """Apply bidirectional free-space tests with empirical camera margins. Source geometry stays read-only."""
    if (output / "refit.json").exists():
        raise ValueError("Choose a separate directory from the strict refit")
    prior, meshes, views, masks_file = load_filter_inputs(task, source, output, checkpoint, masks_file)
    margins = measured_margins(views, controls, prior["task"], prior["context"])
    t0 = perf_counter()
    checks = prepare_checks(views, margins)
    filtered, evidence, entities = {}, {}, {}
    marks = {side: {} for side in SIDES}
    for name, mesh in meshes.items():
        keep = np.ones(len(mesh.points), bool)
        info = entities[name] = {}
        for i, side in enumerate(SIDES):
            other = SIDES[1 - i]
            indices = np.flatnonzero(mesh.wrist == i) if len(keep) else np.array([], dtype=np.intp)
            points = mesh.points[indices]
            result = checks[other].classify(points, name)
            rejected = result.code == CONFLICT
            keep[indices] = ~rejected
            for field, values in result._asdict().items():
                # Original PCL vertex order, including the removed points.
                key = f"{name}/{field}"
                if key not in evidence:
                    evidence[key] = np.empty(len(mesh.points), dtype=values.dtype)
                evidence[key][indices] = values
            info[side] = result.counts()
            marker = np.zeros_like(views[other]["depth"], dtype=np.uint8)
            _, x, y, _ = projected_pixels(views[other], points[rejected])
            marker[y, x] = 1
            marks[other][name] = cv2.dilate(marker, np.ones((3, 3), np.uint8)).astype(bool)
        filtered[name] = retain_vertices(mesh, keep)
        info["vertices_before_after"] = [len(keep), int(keep.sum())]
        info["triangles_before_after"] = [len(mesh.faces), len(filtered[name].faces)]
    check_seconds = round(perf_counter() - t0, 3)
    for name, info in entities.items():
        if len(filtered[name].points) < len(meshes[name].points):
            info["silhouette_comparison"] = compare_silhouettes(views, name, meshes[name], filtered[name])
    output.mkdir(parents=True, exist_ok=True)
    save_surfaces(output / "pcl.npz", filtered, prior["frame"], "pcl", prior.get("depth_correction"), visibility=margins)
    np.savez_compressed(output / "visibility.npz", **evidence)
    overlaps = write_overlay(output / "wrist_comparison.png", views, meshes,
                             {"Original cloud": meshes, "After visibility test": filtered}, rejected_pixels=marks)
    report = {"task": prior["task"], "context": prior["context"], "source": os.path.relpath(source, output),
              "controls": os.path.relpath(controls, output), "masks": os.path.relpath(masks_file, output),
              "margins_into_wrist": margins,
              "visibility_codes": LABELS, "entities": entities, "mask_iou": overlaps,
              "filter_seconds": check_seconds}
    (output / "visibility.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
