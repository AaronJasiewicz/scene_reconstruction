"""Initialize a metric sweep from ordered medial-axis correspondences in two calibrated masks."""
import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .e81.settings import settings
from .rgbd import project


def medial_path(mask, count=None):
    """Resample the longest geodesic branch on the main mask component, retaining local pixel radii."""
    from skimage.morphology import medial_axis

    cfg = settings().curved
    if count is None:
        count = cfg.path_samples
    labels, components = label(mask, structure=np.ones((3, 3)))
    if not components:
        raise ValueError("Empty silhouette")
    primary = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    skeleton, widths = medial_axis(labels == primary, rng=cfg.skeleton_rng_seed, return_distance=True)
    y, x = np.nonzero(skeleton)
    if len(x) < cfg.minimum_skeleton_pixels:
        raise ValueError("Silhouette has no usable medial branch")
    xy = np.column_stack((x, y))
    edges = cKDTree(xy).query_pairs(np.sqrt(2) + 1e-5, output_type="ndarray")
    i, j = edges.T
    graph = coo_matrix((np.linalg.norm(xy[i] - xy[j], axis=1), (i, j)), shape=(len(x), len(x))).tocsr()
    graph = graph + graph.T
    tips = np.flatnonzero(np.diff(graph.indptr) == 1)
    if len(tips) < 2:
        raise ValueError("No two medial branch endpoints")
    distances, predecessors = dijkstra(graph, indices=tips, return_predecessors=True)
    pairs = distances[:, tips]
    start, end = np.unravel_index(np.argmax(np.where(np.isfinite(pairs), pairs, -1)), pairs.shape)
    path = [tips[end]]
    while path[-1] != tips[start]:
        path.append(predecessors[start, path[-1]])
    xy = xy[path[::-1]]
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    loc = np.linspace(0, arc[-1], count)
    return np.column_stack([np.interp(loc, arc, channel) for channel in
                            (xy[:, 0], xy[:, 1], widths[xy[:, 1], xy[:, 0]])])


def spline_basis(positions, controls):
    """Clamped B-spline basis for center and radius controls on normalized arc length."""
    degree = min(settings().curved.spline_degree, controls - 1)
    interior = np.linspace(0, 1, controls - degree + 1)[1:-1]
    knots = np.r_[np.zeros(degree + 1), interior, np.ones(degree + 1)]
    return BSpline(knots, np.eye(controls), degree)(positions)


def monotone_pairs(cost, gap):
    """Minimum-cost ordered alignment with explicit left/right skips, including unmatched ends."""
    n, m = cost.shape
    score = np.empty((n + 1, m + 1))
    score[:, 0] = np.arange(n + 1) * gap
    score[0] = np.arange(m + 1) * gap
    moves = np.zeros_like(score, dtype=int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [score[i-1, j-1] + cost[i-1, j-1], score[i-1, j] + gap, score[i, j-1] + gap]
            k = np.argmin(options)
            score[i, j], moves[i, j] = options[k], k
    i, j = n, m
    pairs = []
    while i and j:
        move = moves[i, j]
        if move == 0:
            pairs.append((i-1, j-1))
        i -= int(move != 2)
        j -= int(move != 1)
    return score[n, m], np.asarray(pairs[::-1], dtype=int).reshape(-1, 2)


def extend_ends(values, paths, pairs, boundaries):
    """Extend unmatched path ends using same-wrist raw depth and an independent projection check."""
    from .silhouette_constraint import reliable_depth
    extensions = []
    for end in (0, -1):
        choices = []
        anchor = values[end]
        for wrist, (path, boundary) in enumerate(zip(paths, boundaries)):
            direction = int(np.sign(pairs[-1,wrist] - pairs[0,wrist])) * (-1 if end == 0 else 1)
            index = pairs[end,wrist]
            indices = np.arange(index+direction, len(path) if direction>0 else -1, direction)
            if not len(indices):
                continue
            view = boundary.view
            valid = reliable_depth(boundary.original,view["depth"],.006)
            points = []
            last = anchor[:3]
            for j in indices:
                uv, width = path[j,:2], path[j,2]
                x,y = np.rint(uv).astype(int)
                window = max(2,int(width*.35))
                ys = slice(max(0,y-window), y+window+1)
                xs = slice(max(0,x-window), x+window+1)
                front = view["depth"][ys,xs][valid[ys,xs]]
                if len(front)<3:
                    break
                tangent = path[min(j+1,len(path)-1),:2] - path[max(j-1,0),:2]
                normal = tangent[::-1] * [-1,1] / max(np.linalg.norm(tangent),1e-9)
                angular = width*np.linalg.norm(normal / view["K"].diagonal()[:2])
                if not 0 < angular < 1:
                    break
                z = np.median(front)/(1-angular)
                optical = np.linalg.solve(view["K"], np.r_[uv,1.])*z
                center = view["T"][:3,:3] @ optical + view["T"][:3,3]
                if (boundaries[1-wrist].margin(center[None])[0] < 0 or
                        np.linalg.norm(center-last)>max(.006, 2*max(angular*z,anchor[3]))):
                    break
                points.append(np.r_[center,angular*z])
                last = center
            if points:
                choices.append((np.linalg.norm(last-anchor[:3]), wrist, np.array(points)))
        extensions.append(max(choices,key=lambda c:c[0]) if choices else (0.,None,np.empty((0,4))))
    return np.vstack([extensions[0][2][::-1],values,extensions[1][2]]), [
        {"wrist":w, "added":len(p), "extension_mm":round(1000*float(length),2)}
        for length,w,p in extensions]


def stereo_seed(views, paths, raw, band, controls=None, *, endpoint_bounds=None):
    """Match along both paths before triangulation is accepted. Return metric controls and diagnostics."""
    cfg = settings().curved
    if controls is None:
        controls = cfg.spline_controls
    left, right = paths
    indices = np.indices((len(left), len(right))).reshape(2, -1).T
    pixels = [path[indices[:, k], :2] for k, path in enumerate(paths)]
    cameras = [v["K"] @ np.linalg.inv(v["T"])[:3] for v in views]
    hom = cv2.triangulatePoints(*cameras, pixels[0].T, pixels[1].T)
    valid = np.abs(hom[3]) > 1e-10
    xyz = np.zeros((len(indices), 3))
    xyz[valid] = (hom[:3, valid] / hom[3, valid]).T
    errors, radii, depth_cost = [], [], []
    rays = []
    for k, (view, path) in enumerate(zip(views, paths)):
        uv, z = project(view, xyz)
        errors.append(np.linalg.norm(uv - pixels[k], axis=1))
        valid &= np.isfinite(uv).all(axis=1) & (z > 0)
        tangent = np.gradient(path[:, :2], axis=0)
        normal = tangent[:, ::-1] * [-1, 1]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        angle_scale = np.linalg.norm(normal / view["K"].diagonal()[:2], axis=1)
        idx = indices[:, k]
        radius = path[idx, 2] * angle_scale[idx] * z
        raw_uv, raw_z = project(view, raw)
        front = np.isfinite(raw_uv).all(axis=1)
        if front.any():
            tree = cKDTree(raw_uv[front])
            search_radius = np.maximum(path[:, 2] * cfg.local_depth_search_radius_fraction,
                                       cfg.local_depth_search_floor_px)
            neighborhoods = tree.query_ball_point(path[:, :2], search_radius)
            local = np.array([np.median(raw_z[front][ids]) if len(ids) >= cfg.minimum_local_depth_samples
                              else np.nan for ids in neighborhoods])
            # Front depth plus apparent radius is a weak optical-center cue for round sections.
            dz = np.abs(z - radius - local[idx])
            normalized_gap = dz / np.maximum(cfg.depth_cost_radius_floor_mm / 1000, radius)
            depth_cost.append(np.where(np.isfinite(dz), np.minimum(cfg.depth_cost_cap, normalized_gap), 0.))
            # Combine triangulated center depth with corroborating observed front depth.
            # For local angular half-width a, r = a*z_center and z_front ≈ z_center-r.
            angle_width = (path[:, 2] * angle_scale)[idx]
            raw_radius = angle_width * local[idx] / np.maximum(1 - angle_width, 1e-6)
            agrees = (angle_width < 1) & np.isfinite(raw_radius) & (dz <= cfg.radius_blend_agreement_mm / 1000)
            weight = cfg.raw_radius_fraction
            radius = np.where(agrees, (1 - weight) * radius + weight * raw_radius, radius)
        radii.append(radius)
        ray = xyz - view["T"][:3, 3]
        rays.append(ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-12))
    parallax = np.degrees(np.arccos(np.clip(np.abs(np.sum(rays[0] * rays[1], axis=1)), 0, 1)))
    err = np.max(errors, axis=0)
    max_reprojection = max(cfg.reprojection_floor_px, band * cfg.reprojection_band_multiplier)
    valid &= (parallax >= cfg.minimum_parallax_deg) & (err <= max_reprojection)
    radii = np.array(radii)
    width_floor = cfg.width_ratio_floor_mm / 1000
    width_cost = np.abs(np.log(np.maximum(radii[0], width_floor) / np.maximum(radii[1], width_floor)))
    costs = err + cfg.width_mismatch_weight * width_cost + cfg.depth_mismatch_weight * np.sum(depth_cost, axis=0)
    costs = np.where(valid, costs, np.inf).reshape(len(left), len(right))
    skip_cost = max(cfg.skip_cost_floor, band)
    forward, pairs = monotone_pairs(costs, skip_cost)
    reverse, other = monotone_pairs(costs[:, ::-1], skip_cost)
    if reverse < forward:
        pairs = other.copy()
        pairs[:, 1] = len(right) - 1 - pairs[:, 1]
    coverage = np.ptp(pairs, axis=0) / (np.array([len(left), len(right)]) - 1) if len(pairs) else [0., 0.]
    if len(pairs) < controls or min(coverage) < cfg.minimum_path_coverage:
        raise ValueError(f"Insufficient ordered stereo support ({len(pairs)} matches, spans {coverage})")
    keep = np.ravel_multi_index(pairs.T, costs.shape)
    values = np.column_stack((xyz[keep], radii[:, keep].mean(0)))
    additions = []
    if endpoint_bounds is not None:
        values, additions = extend_ends(values, paths, pairs, endpoint_bounds)
    t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(values[:, :3], axis=0), axis=1))]
    if t[-1] <= 1e-6:
        raise ValueError("Degenerate stereo centerline")
    basis = spline_basis(t / t[-1], controls)
    # The fit smooths measurement noise before optimization; the endpoints are free to move.
    seed = np.linalg.lstsq(basis, values, rcond=None)[0]
    seed[:, 3] = np.maximum(seed[:, 3], cfg.seed_radius_floor_mm / 1000)
    stats = dict(pairs=pairs.tolist(), span=np.round(coverage, 3).tolist(),
                 reprojection_p50_p90_px=np.round(np.percentile(err[keep], [50, 90]), 2).tolist(),
                 median_parallax_deg=round(float(np.median(parallax[keep])), 2))
    if endpoint_bounds is not None:
        stats["end_extensions"] = additions
    return seed, stats
