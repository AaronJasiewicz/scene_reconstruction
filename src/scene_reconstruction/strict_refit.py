"""Intersect a two-wrist metric cloud with its original instance masks and rebuild its implicit surface."""
import json
import os

import cv2
import numpy as np

from .filter_cloud import load_filter_inputs, retain_vertices
from .rgbd import project
from .silhouette import SIDES, projected_pixels
from .surfaces import Surface, save_surfaces
from .views import projected_labels, write_overlay


def inside_both_masks(points, views, name):
    """Return the original vertices whose nearest pixel belongs to the named instance in both wrists."""
    keep = np.ones(len(points), bool)
    for side in SIDES:
        view = views[side]
        if name not in view["masks"]:
            raise ValueError(f"Strict intersection needs a {side} mask for {name}")
        ids, x, y, _ = projected_pixels(view, points)
        inside = np.zeros(len(points), bool)
        inside[ids] = view["masks"][name][y, x]
        keep &= inside
    return keep


def inside_faces(mesh, views, name, *, sightlines=None):
    """Check projected triangle footprints; optional sightlines allow depth-ordered hidden regions."""
    keep = np.ones(len(mesh.faces), bool)
    for side in SIDES:
        if not keep.any():
            break
        mask = views[side]["masks"].get(name)
        rays = sightlines[side] if sightlines is not None else None
        if mask is None:
            if rays is not None:
                continue
            raise ValueError(f"Strict intersection needs a {side} mask for {name}")
        h, w = mask.shape
        uv, z = project(views[side], mesh.points)
        front = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 0)
        in_frame = front & (uv >= -.5).all(axis=1) & (uv < [w - .5, h - .5]).all(axis=1)
        pixels = np.zeros((len(uv), 2), np.int32)
        if rays is None:
            pixels[in_frame] = np.rint(uv[in_frame]).astype(np.int32)
            nearest = np.floor(uv[in_frame] + .5).astype(np.intp)
            inside = in_frame.copy()
            inside[in_frame] = mask[nearest[:, 1], nearest[:, 0]]
            keep &= (inside & mask[pixels[:, 1], pixels[:, 0]])[mesh.faces].all(axis=1)
            ids = np.flatnonzero(keep)
        else:
            # Off-screen geometry is unobservable. A face straddling the optical plane has
            # no finite image triangle; keep its sampled vertices but omit that inferred face.
            visible = front[mesh.faces]
            keep &= visible.all(axis=1) | ~visible.any(axis=1)
            ids = np.flatnonzero(keep & visible.all(axis=1))
            # VTK faces close to the optical plane can project beyond OpenCV's integer domain.
            limit = np.iinfo(np.int32).max
            finite_poly = (np.abs(uv[mesh.faces[ids]]) < limit).all(axis=(1, 2))
            keep[ids[~finite_poly]] = False
            ids = ids[finite_poly]
            used = np.unique(mesh.faces[ids])
            pixels[used] = np.rint(uv[used]).astype(np.int32)
        if not len(ids):
            continue
        polygons = pixels[mesh.faces[ids]]
        lower = np.maximum(polygons.min(axis=1), [0, 0])
        upper = np.minimum(polygons.max(axis=1), [w - 1, h - 1])
        overlap = (lower <= upper).all(axis=1)
        ids, polygons = ids[overlap], polygons[overlap]
        xmin, ymin = lower[overlap].T
        xmax, ymax = upper[overlap].T
        exterior = cv2.integral((~mask).astype(np.uint8))
        outside_box = (exterior[ymax + 1, xmax + 1] - exterior[ymin, xmax + 1]
                       - exterior[ymax + 1, xmin] + exterior[ymin, xmin])
        for i in np.flatnonzero(outside_box):
            patch = mask[ymin[i]:ymax[i] + 1, xmin[i]:xmax[i] + 1]
            covered = np.zeros(patch.shape, np.uint8)
            origin = np.array([xmin[i], ymin[i]], dtype=np.int32)
            cv2.fillConvexPoly(covered, polygons[i] - origin, 1)
            y, x = np.nonzero(covered & ~patch)
            if not len(x):
                continue
            if rays is None:
                keep[ids[i]] = False
            else:
                # The closest vertex gives a lower bound on depth everywhere on this face.
                nearest_z = z[mesh.faces[ids[i]]].min()
                keep[ids[i]] = rays.allows_pixels(x + xmin[i], y + ymin[i], nearest_z).all()
    return keep


def refit_masks(task, source, output, checkpoint=None, masks_file=None):
    """Save the exact retained PCL and a PyVista refit, with per-object pixel coverage in both wrists."""
    from .reconstruction.pyvista_fit import fit_points
    if (output / "visibility.json").exists():
        raise ValueError("Choose a separate directory from the free-space comparison")
    if (output / "refit.json").exists() and json.loads((output / "refit.json").read_text()).get("mask_rule"):
        raise ValueError("Choose a separate directory from the opposite-mask refit")
    prior, meshes, views, masks_file = load_filter_inputs(task, source, output, checkpoint, masks_file)
    spacing = prior["sample_spacing_mm"] / 1000
    clouds, surfaces, counts = {}, {}, {}
    for name, mesh in meshes.items():
        keep = inside_both_masks(mesh.points, views, name)
        cloud = retain_vertices(mesh, keep)
        clouds[name] = cloud
        inside = inside_faces(cloud, views, name)
        cloud.faces = cloud.faces[inside]
        if cloud.checked is not None:
            cloud.checked = cloud.checked[inside]

        fit = fit_points(cloud.points, spacing)
        # An implicit fit can grow beyond its samples. Clip the actual 3D faces before export.
        faces = fit.faces[inside_faces(fit, views, name)]
        used, index = np.unique(faces, return_inverse=True)
        final = Surface(fit.points[used], index.reshape(-1, 3).astype(np.int32))
        surfaces[name] = final
        info = {"pcl_input": len(mesh.points), "pcl_kept": int(keep.sum()),
                "fit_triangles": len(fit.faces), "final_triangles": len(faces)}
        counts[name] = info
        for side in SIDES:
            view = views[side]
            mask = view["masks"][name]
            projected = projected_labels(view, [final]) != 0
            spill = int((projected & ~mask).sum())
            if spill:
                raise RuntimeError(f"{name}: fitted faces cover {spill} exterior pixels in {side}")
            before = projected_labels(view, [mesh]) != 0
            info[side] = {"mask_px": int(mask.sum()), "original_outside_px": int((before & ~mask).sum()),
                          "original_covered_px": int((before & mask).sum()),
                          "covered_px": int((projected & mask).sum()), "outside_px": spill}

    output.mkdir(parents=True, exist_ok=True)
    for backend, result in (("pcl", clouds), ("pyvista", surfaces)):
        save_surfaces(output / f"{backend}.npz", result, prior["frame"], backend, prior.get("depth_correction"),
                      strict_masks=True)
    write_overlay(output / "wrist_comparison.png", views, meshes,
                  {"Original PCL": meshes, "PCL inside both masks": clouds, "PyVista refit": surfaces}, outline_masks=True)
    report = {"task": prior["task"], "context": prior["context"], "source": os.path.relpath(source, output),
              "masks": os.path.relpath(masks_file, output), "sample_spacing_mm": prior["sample_spacing_mm"],
              "entities": counts}
    (output / "refit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
