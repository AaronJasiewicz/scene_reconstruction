"""Form a shared end hypothesis from calibrated terminal rays and silhouette widths."""
from itertools import combinations
import numpy as np
from scipy.ndimage import map_coordinates
from wrist_reconstruction.assembly.fitting import triangulate
from wrist_reconstruction.capture import CAMERAS
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import project


def condition_ends(seed, paths, tips, bounds, tolerance, uniform):
    """Test a shared radius and triangulate each terminal from all available endpoint rays."""
    cfg = settings()
    localized = [(b.view.get("role", CAMERAS[i]), b, path, tip)
                 for i,(b,path,tip) in enumerate(zip(bounds, paths, tips))
                 if path is not None and len(tip)]
    views = {s:b.view for s,b,_,_ in localized}
    proposal = seed.copy()
    decisions = [False, False]
    for j, index in enumerate((0, -1)):
        try:
            center = triangulate(views, {s:t[j] for s,_,_,t in localized})
        except (ValueError, np.linalg.LinAlgError):
            continue
        rays = np.array([center - v["T"][:3,3] for v in views.values()])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        parallax = max(np.degrees(np.arccos(np.clip(abs(a @ b), 0, 1))) for a,b in combinations(rays,2))
        if parallax < cfg.curved.minimum_parallax_deg:
            continue
        interval = radius_interval(center, j, paths, tips, bounds, tolerance)
        if interval is None:
            continue
        low, high, estimate = interval
        if uniform and not low <= seed[index,3] <= high:
            continue
        proposal[index,:3] = center
        if not uniform:
            proposal[index,3] = np.clip(estimate, low, high)
        decisions[j] = True
    return proposal, decisions


def radius_interval(center, end, paths, tips, bounds, tolerance):
    """Intersect observed radius intervals at a triangulated centre, in metres."""
    lo, hi, widths = settings().fit.min_radius_mm / 1000, np.inf, []
    for path, target, boundary in zip(paths, tips, bounds):
        uv, z = project(boundary.view, center[None])
        if z[0] <= 0 or not np.isfinite(uv).all():
            return None
        h, w = boundary.original.shape
        xy = uv[0]
        if (xy < 0).any() or (xy > [w-1, h-1]).any():
            return None
        metric = z[0] / boundary.focal
        clearance = map_coordinates(boundary.original_sdf, xy[::-1, None], order=1)[0]
        hi = min(hi, (clearance+settings().fit.silhouette_band_px)*metric)
        if path is None or not len(target):
            continue
        pixel = target[end]
        lo = max(lo, (np.linalg.norm(xy-pixel)-tolerance)*metric)
        nearest = np.argmin(np.sum((path[:, :2]-pixel)**2, axis=1))
        widths.append(path[nearest, 2]*metric)
    return (lo, hi, np.mean(widths)) if lo <= hi else None
