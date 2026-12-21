"""Measure missing mask support for a single world mesh and identify local constraints for a refit."""
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, label
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.capture import CAMERAS


def visible_footprint(boundary, mesh):
    """Rasterize the common mesh at native resolution, excluding depth-ordered occluded pixels."""
    depth = projected_front_depth(boundary.view, mesh)
    visible = np.isfinite(depth)
    if boundary.audit.occluder is not None:
        hidden = (boundary.audit.occluder > 0) & (depth > boundary.audit.foreground_depth + boundary.depth_mm / 1000)
        visible &= ~hidden
    return visible, depth


def measure_mask(mask, footprint, tolerance):
    """Compare every observed pixel with the mesh. Return metrics, missed pixels and a witness per patch."""
    if not mask.any():
        raise ValueError("Coverage needs a nonempty observed mask")
    if footprint.any():
        distances = distance_transform_edt(~footprint)
    else:
        distances = np.full(mask.shape, np.inf)
    missing = mask & (distances > tolerance)
    regions, count = label(missing, structure=np.ones((3, 3), dtype=bool))
    witnesses = []
    for index, box in enumerate(find_objects(regions), start=1):
        inside = regions[box] == index
        local = np.where(inside, distances[box], -np.inf)
        y, x = np.unravel_index(local.argmax(), local.shape)
        witnesses.append((int(x + box[1].start), int(y + box[0].start)))
    gap = distances[mask].max()
    return {"observed_px": int(mask.sum()), "missed_px": int(missing.sum()), "patches": int(count),
            "max_gap_px": float(gap) if np.isfinite(gap) else None}, missing, witnesses


def terminal_surfaces(mesh, controls):
    """Assign mesh faces to their nearest sweep generator, retaining faces belonging to either end."""
    from wrist_reconstruction.exterior.centerline import stations
    from wrist_reconstruction.surfaces import Surface
    balls = stations(controls, True)
    centers = mesh.points[mesh.faces].mean(axis=1)
    # Stream across stations so memory scales with the number of faces.
    best = np.full(len(centers), np.inf)
    owners = np.full(len(centers), -1)
    for index, ball in enumerate(balls):
        delta = np.linalg.norm(centers-ball[:3], axis=1) - ball[3]
        closer = delta < best
        owners[closer] = index
        best[closer] = delta[closer]
    return [Surface(mesh.points, mesh.faces[owners == i]) for i in (0, len(balls)-1)]


def evaluate(bounds, mesh, controls, tips, tolerance):
    """Audit the same mesh in all images and each known sweep end against the same physical station."""
    from wrist_reconstruction.exterior.boundary import audit_passes
    rows, panels, targets = {}, [], []
    caps = terminal_surfaces(mesh, controls) if tips is not None else ()
    for i, boundary in enumerate(bounds):
        side = boundary.view.get("role", CAMERAS[i])
        mask = boundary.original
        footprint, front = visible_footprint(boundary, mesh)
        row, missing, witnesses = measure_mask(mask, footprint, tolerance)
        outer = boundary.validate(mesh)
        row.update(visible_iou=outer["visible_iou"], inside_e6_boundary=audit_passes(outer))
        end_segments = []
        if tips is not None and i < len(tips) and len(tips[i]):
            gaps = []
            for cap, (x, y) in zip(caps, tips[i]):
                pixels = footprint & (projected_front_depth(boundary.view, cap) == front)
                if pixels.any():
                    cap_y, cap_x = np.nonzero(pixels)
                    nearest = np.argmin((cap_y - y)**2 + (cap_x - x)**2)
                    observed = (int(x), int(y))
                    supported = (int(cap_x[nearest]), int(cap_y[nearest]))
                    gaps.append(float(np.hypot(supported[0] - x, supported[1] - y)))
                    end_segments.append((observed, supported))
                else:
                    gaps.append(None)
                    end_segments.append(((int(x), int(y)), None))
            row["paired_end_gaps_px"] = gaps
        rows[side] = row
        targets.append(witnesses)
        panels.append((boundary.view["image"], mask, footprint, missing, end_segments))
    return rows, panels, targets


def score(rows, tolerance):
    """Rank admissible proposals by worst local excess, then total missed visible pixels."""
    gaps = [v for row in rows.values() for v in [row["max_gap_px"], *row.get("paired_end_gaps_px", [])]]
    excess = max(np.inf if v is None else max(0., v-tolerance) for v in gaps)
    return (not all(row["inside_e6_boundary"] for row in rows.values()), excess,
            sum(row["missed_px"] for row in rows.values()))


def coverage_constraints(bounds, witnesses, tips, tolerance):
    """Return approximate ray-to-ball support inequalities in pixels for SLSQP. Final audits use pixels."""
    observations = []
    for i, boundary in enumerate(bounds):
        view = boundary.view
        uv = np.asarray([*tips[i], *sorted(witnesses[i])], dtype=float)
        if not len(uv):
            continue
        rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(view["K"]).T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        observations.append((view, rays, boundary.focal, len(tips[i])))

    def margin(stations):
        result = []
        for view, rays, focal, n_ends in observations:
            center = (stations[:, :3] - view["T"][:3, 3]) @ view["T"][:3, :3]
            # Distance from each metric ball centre to each observation ray.
            along = rays @ center.T
            perpendicular = np.sqrt(np.maximum(0., np.sum(center**2, axis=1) - along**2))
            support = (stations[:, 3] - perpendicular)*focal / np.maximum(center[:, 2], 1e-9)
            support = np.where((along > 0) & (center[:, 2] > 0), support, -max(view["depth"].shape))
            # The two terminal rays require the corresponding cap. Other rays may use any station.
            if n_ends:
                result.extend([support[0, 0], support[1, -1]])
            result.extend(support[n_ends:].max(axis=1))
        return np.asarray(result) + tolerance
    return margin
