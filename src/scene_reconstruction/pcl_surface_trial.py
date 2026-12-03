"""Compare direct PCL triangles, cross-wrist rejection and Taubin smoothing on a saved replay."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyvista as pv

from .filter_cloud import compare_silhouettes, load_filter_inputs, retain_vertices
from .mask_projections import project_mask
from .opposite_refit import FREE, sightlines
from .silhouette import SIDES, CONFLICT, measured_margins, prepare_checks
from .surfaces import Surface, load_surfaces, save_surfaces
from .views import write_overlay


def smooth_faces(mesh, iterations, pass_band):
    """Smooth only face-connected vertices; pin open boundaries and preserve every triangle index."""
    if not len(mesh.faces):
        return Surface.empty(), np.empty(0)
    used, indices = np.unique(mesh.faces, return_inverse=True)
    faces = indices.reshape(-1, 3).astype(np.int32)
    cells = np.column_stack((np.full(len(faces), 3), faces))
    points = mesh.points[used].astype(np.float64)
    poly = pv.PolyData(points, cells)
    output = poly.smooth_taubin(n_iter=iterations, pass_band=pass_band, boundary_smoothing=False,
                                non_manifold_smoothing=False, normalize_coordinates=True)
    if not np.array_equal(output.faces, poly.faces) or not np.isfinite(output.points).all():
        raise ValueError("Invalid topology or coordinates after smoothing")
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    fixed = np.unique(edges[counts != 2])
    moved = np.array(output.points)
    moved[fixed] = points[fixed]
    return Surface(moved, faces), 1000 * np.linalg.norm(moved - points, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("case", "source", "masks", "controls", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--pass-band", type=float, default=0.1)
    args = parser.parse_args()
    if args.iterations < 1 or not 0 < args.pass_band < 2:
        parser.error("Specify positive iterations and a pass band between 0 and 2")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty trial output directory")
    prior, original, views, _ = load_filter_inputs(args.case, args.source, args.output, None, args.masks)
    implicit, frame, _ = load_surfaces(args.source / "pyvista.npz")
    if list(implicit) != list(original) or frame != prior["frame"]:
        raise ValueError("Implicit fit must use the same entities and frame")
    started = perf_counter()
    margins = measured_margins(views, args.controls, prior["task"], prior["context"])
    checks = prepare_checks(views, margins)
    local_rays = {}
    for i, side in enumerate(SIDES):
        projections = {name: project_mask(views[side], mesh.points, name) for name, mesh in original.items()}
        local_rays[side] = sightlines(views[side], original, projections, i, prior["depth_agreement_mm"] / 1000)
    filtered, local, smoothed, details = {}, {}, {}, {}
    for name, mesh in original.items():
        keep = np.ones(len(mesh.points), bool)
        local_keep = np.ones(len(mesh.points), bool)
        for i, side in enumerate(SIDES):
            ids = np.flatnonzero(mesh.wrist == i) if mesh.wrist is not None else np.empty(0, int)
            result = checks[SIDES[1-i]].classify(mesh.points[ids], name)
            keep[ids] = result.code != CONFLICT
            dest = SIDES[1-i]
            projection = project_mask(views[dest], mesh.points[ids], name)
            codes = local_rays[dest][name].classify(projection, len(ids))
            local_keep[ids] = codes != FREE
        filtered[name] = retain_vertices(mesh, keep)
        local[name] = retain_vertices(mesh, local_keep)
        smoothed[name], movement = smooth_faces(filtered[name], args.iterations, args.pass_band)
        details[name] = dict(original_faces=len(mesh.faces), retained_faces=len(filtered[name].faces),
                             single_pixel_retained_faces=len(local[name].faces),
                             smoothing_displacement_p95_max_mm=np.round(np.percentile(movement,[95,100]),3).tolist()
                             if len(movement) else [])
    seconds = perf_counter() - started
    for name in original:
        details[name]["single_pixel_projection_change"] = compare_silhouettes(views, name, original[name], local[name])
    args.output.mkdir(parents=True, exist_ok=True)
    for label, meshes in (("filtered_pcl",filtered), ("taubin",smoothed), ("single_pixel_pcl",local)):
        save_surfaces(args.output / (label + ".npz"), meshes, frame, label, prior.get("depth_correction"),
                      visibility=margins if label != "single_pixel_pcl" else None,
                      mask_rule="opposite_pixel_free_space" if label == "single_pixel_pcl" else None)
    variants = {"Implicit fit":implicit, "Original PCL triangles":original, "Cross-wrist filtered PCL":filtered,
                "Filtered PCL + Taubin":smoothed, "PCL with single-pixel free-space rejection":local}
    iou = write_overlay(args.output/"wrist_comparison.png",views,original,variants,outline_masks=True)
    report = dict(task=prior["task"], context=prior["context"], iterations=args.iterations, pass_band=args.pass_band,
                  margins=margins, filter_and_smooth_seconds=round(seconds,3), objects=details, mask_iou=iou)
    (args.output/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
