"""Form a shared end hypothesis from calibrated terminal rays and silhouette widths."""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import project


def condition_ends(seed, paths, tips, bounds, tolerance, uniform):
    """Update an endpoint only when one positive metric radius is plausible for both masks."""
    cfg = settings()
    cameras = [b.view["K"] @ np.linalg.inv(b.view["T"])[:3] for b in bounds]
    hom = cv2.triangulatePoints(*cameras, *(np.asarray(uv, dtype=float).T for uv in tips))
    proposal = seed.copy()
    decisions = []
    for j, index in enumerate((0, -1)):
        accepted = False
        if abs(hom[3, j]) > np.finfo(float).eps:
            center = hom[:3, j]/hom[3, j]
            rays = np.array([center - b.view["T"][:3, 3] for b in bounds])
            ray_lengths = np.linalg.norm(rays, axis=1)
            if np.all(ray_lengths > 0):
                rays /= ray_lengths[:, None]
                parallax = np.degrees(np.arccos(np.clip(abs(rays[0] @ rays[1]), 0, 1)))
                if parallax >= cfg.curved.minimum_parallax_deg:
                    interval = radius_interval(center, j, paths, tips, bounds, tolerance)
                    if interval is not None:
                        low, high, estimate = interval
                        if not uniform or low <= seed[index, 3] <= high:
                            proposal[index, :3] = center
                            if not uniform:
                                proposal[index, 3] = np.clip(estimate, low, high)
                            accepted = True
        decisions.append(accepted)
    return proposal, decisions


def radius_interval(center, end, paths, tips, bounds, tolerance):
    """Intersect the two apparent radius intervals at a triangulated centre, in metres."""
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
        pixel = target[end]
        clearance = map_coordinates(boundary.original_sdf, xy[::-1, None], order=1)[0]
        lo = max(lo, (np.linalg.norm(xy-pixel)-tolerance)*metric)
        hi = min(hi, (clearance+settings().fit.silhouette_band_px)*metric)
        nearest = np.argmin(np.sum((path[:, :2]-pixel)**2, axis=1))
        widths.append(path[nearest, 2]*metric)
    return (lo, hi, np.mean(widths)) if lo <= hi else None
