"""Estimate planar rim widths from ordered outer/inner RGB landmarks in calibrated wrists."""
import numpy as np
from wrist_reconstruction.rgbd import project


def boundary_segments(mesh, aperture):
    """Return oriented boundary segments and inward unit co-normals in platform metres."""
    faces = mesh.faces[aperture.triangles]
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    starts, ends = mesh.points[edges[first[counts == 1]]].transpose(1, 0, 2)
    delta = (ends - starts).astype(float)
    normals = np.cross(aperture.normal, delta)
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0
    return starts[valid], delta[valid], normals[valid] / lengths[valid, None]


def plane_points(view, uv, aperture):
    """Intersect native RGB rays with the fitted mouth plane. Return positive metric intersections."""
    pose = view["T"]
    rays = np.linalg.solve(view["K"], np.c_[uv, np.ones(len(uv))].T).T @ pose[:3, :3].T
    denom = rays @ aperture.normal
    if np.any(np.abs(denom) <= np.finfo(float).eps):
        return None
    depth = ((aperture.center - pose[:3, 3]) @ aperture.normal) / denom
    return pose[:3, 3] + rays * depth[:, None] if np.all(depth > 0) else None


def measure_rim(mesh, aperture, annotations, views, tolerance_px):
    """Project ordered pixel pairs onto local inward normals; give each contributing wrist one vote."""
    starts, delta, inward = boundary_segments(mesh, aperture)
    lengths2 = (delta ** 2).sum(axis=1)
    estimates, rejected, off_outline = {}, 0, 0
    for side, pairs in annotations.items() if isinstance(annotations, dict) else ():
        if not isinstance(pairs, (tuple, list)) or side not in views:
            rejected += 1
            continue
        view = views[side]
        projected, _ = project(view, starts)
        end_uv, _ = project(view, starts + delta)
        spans = end_uv - projected
        span2 = np.sum(spans**2, axis=1)
        valid = np.isfinite(span2) & (span2 > 0)
        for pair in pairs:
            try:
                uv = np.asarray(pair, float)
            except (TypeError, ValueError):
                uv = np.empty(0)
            if (not len(starts) or uv.shape != (2, 2) or not np.isfinite(uv).all()
                    or np.any(uv < 0) or np.any(uv > np.array(view["depth"].shape[::-1]) - 1)):
                rejected += 1
                continue
            if np.any(valid):
                f = np.clip(np.sum((uv[0] - projected[valid]) * spans[valid], axis=1) / span2[valid], 0, 1)
                nearest = projected[valid] + f[:, None] * spans[valid]
                if np.min(np.linalg.norm(nearest - uv[0], axis=1)) > tolerance_px:
                    off_outline += 1
                    continue
            xyz = plane_points(view, uv, aperture)
            if xyz is None:
                rejected += 1
                continue
            fractions = np.clip(np.sum((xyz[0] - starts) * delta, axis=1) / lengths2, 0, 1)
            closest = starts + fractions[:, None] * delta
            index = np.argmin(np.sum((closest - xyz[0]) ** 2, axis=1))
            width = float((xyz[1] - xyz[0]) @ inward[index]) * 1000
            if width <= 0:
                rejected += 1
                continue
            estimates.setdefault(side, []).append(width)
    by_wrist = {s: float(np.median(v)) for s, v in estimates.items()}
    return by_wrist, rejected, off_outline


def pixel_scale_mm(views, center):
    """Metric size of a native transverse pixel at object depth in the finest observing wrist."""
    scales = []
    for view in views.values():
        uv, z = project(view, np.asarray(center).reshape(1, 3))
        if z[0] > 0 and np.all(uv[0] >= 0) and np.all(uv[0] < view["depth"].shape[::-1]):
            scales.append(1000 * z[0] / np.sqrt(view["K"][0, 0] * view["K"][1, 1]))
    return min(scales) if scales else 0.


def shell_thickness(mesh, apertures, specs, views, policy):
    """Combine measured mouth estimates, otherwise infer one resolvable modelling layer."""
    estimates, evidence = [], []
    for aperture, spec in zip(apertures, specs):
        by_wrist, rejected, off_outline = measure_rim(mesh, aperture, spec.get("rim_edges", {}), views,
                                                     policy["anchor_tolerance_px"])
        if off_outline and not by_wrist:
            raise ValueError(f"{aperture.region}: annotated outer rim does not support a whole-face opening")
        entry = {"region": aperture.region, "rim_mm_by_wrist": {k: round(v, 3) for k, v in by_wrist.items()}}
        if off_outline:
            entry["off_outline_pairs"] = off_outline
        if rejected:
            entry["discarded_pairs"] = rejected
        if by_wrist:
            estimates.append(float(np.median(list(by_wrist.values()))))
        evidence.append(entry)
    if estimates:
        width = float(np.median(estimates))
        basis = "rgb_edge_pairs"
    elif "wall_prior_mm" in policy:
        width, basis = policy["wall_prior_mm"], "explicit_profile_assumption"
    else:
        center = np.mean([a.center for a in apertures], axis=0) if apertures else mesh.points.mean(axis=0)
        width = max(pixel_scale_mm(views, center), policy["minimum_wall_cells"] * policy["voxel_mm"])
        basis = "image_and_grid_resolution_assumption"
    return width, {"uniform_thickness_mm": round(width, 4), "basis": basis, "wall_and_floor": "uniform_assumption",
                   "openings": evidence}
