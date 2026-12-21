"""Recover the straight axis from calibrated wrist cross-sections and test its predictions."""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import least_squares
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import project


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-10:
        raise ValueError("Degenerate direction")
    return v / length


def make_profile(center, axis, length, radii):
    levels = np.linspace(-length/2, length/2, len(radii))
    return np.column_stack((center + levels[:, None]*unit(axis), radii))


@dataclass
class WallSamples:
    view: dict
    pixels: np.ndarray       # Scan lines x two outer edges x xy
    usable: np.ndarray       # Scan lines x two edges
    along: np.ndarray        # Fraction of the reference longitudinal extent
    bounds_xy: np.ndarray    # Outer contour for axial extent observations
    extent_ok: np.ndarray    # Mask boundary clear of adjacent instances and image borders


def scan_walls(boundary, ends, count=None):
    """Sample both outermost edges across the projected axis; flag caps, occluders and truncated edges."""
    cfg = settings().axis
    if count is None:
        count = cfg.wall_cuts
    view = boundary.view
    projected, z = project(view, ends)
    if np.any(z <= 0):
        raise ValueError("The straight reference lies behind the camera")
    direction = unit(projected[1] - projected[0])
    lateral = np.array([-direction[1], direction[0]])
    mask = boundary.original
    num, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if num < 2:
        raise ValueError("Empty straight-object mask")
    mask = components == 1+np.argmax(stats[1:, cv2.CC_STAT_AREA])
    # A touching foreground label can truncate a silhouette even where its raw depth is missing.
    adjacent = np.zeros_like(mask)
    for name, other in view["masks"].items():
        if other is boundary.original and name in view.get("occlusions", {}):
            adjacent |= view["occlusions"][name]
        if other is not boundary.original:
            adjacent |= other & ~mask
    if boundary.occ is not None:
        adjacent |= boundary.occ > 0
    clear = distance_transform_edt(~adjacent) > cfg.occluder_clearance_px if adjacent.any() else np.ones_like(mask)
    border = cfg.image_border_px
    if border:
        clear[:border, :] = False
        clear[-border:, :] = False
        clear[:, :border] = False
        clear[:, -border:] = False
    field = gaussian_filter(mask.astype(float), cfg.normal_smoothing_sigma_px)
    dy, dx = np.gradient(field)
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    contour = max(contours,key=cv2.contourArea).reshape(-1,2)
    reach = np.ptp(contour @ lateral) + max(abs((contour-projected.mean(0)) @ lateral))
    offsets = np.arange(-np.ceil(reach), np.ceil(reach) + cfg.scan_step_px, cfg.scan_step_px)
    along = np.linspace(0., 1., count)
    pixels = np.full((count,2,2), np.nan)
    usable = np.zeros((count,2), bool)
    for i,f in enumerate(along):
        line = projected[0] + f*(projected[1]-projected[0]) + offsets[:,None]*lateral
        xi, yi = np.rint(line).astype(int).T
        inside = (xi>=0)&(xi<mask.shape[1])&(yi>=0)&(yi<mask.shape[0])
        indices = np.flatnonzero(inside)
        hits = indices[mask[yi[indices],xi[indices]]]
        if len(hits) < cfg.minimum_scan_hits:
            continue
        for side,j in enumerate((hits[0],hits[-1])):
            pixels[i,side] = line[j]
            x,y = xi[j],yi[j]
            normal = np.array([dx[y,x],dy[y,x]])
            alignment = normal @ lateral * (1 if side==0 else -1)
            usable[i,side] = clear[y,x] and alignment > cfg.minimum_normal_alignment * np.linalg.norm(normal)
    return WallSamples(view,pixels,usable,along,contour,clear[contour[:,1],contour[:,0]])


def stereo_axis(samples, reference):
    """Intersect the calibrated planes through robustly fitted 2D side-wall midpoint lines."""
    cfg = settings().axis
    line_loss = getattr(cv2, "DIST_" + cfg.line_loss.upper())
    planes, offsets, counts, spans = [], [], [], []
    for obs in samples:
        keep = obs.usable.all(1) & (obs.along >= cfg.cut_start_fraction) & (obs.along <= cfg.cut_end_fraction)
        if keep.sum() < cfg.minimum_paired_cuts or np.ptp(obs.along[keep]) < cfg.minimum_paired_span:
            continue  # Other cameras can still determine a line.
        mids = obs.pixels[keep].mean(1)
        vx,vy,cx,cy = cv2.fitLine(mids.astype(np.float32), line_loss, cfg.line_loss_scale,
                                  cfg.line_radius_tolerance_px, cfg.line_angle_tolerance_rad).ravel()
        line = np.array([-vy,vx,vy*cx-vx*cy])
        view = obs.view
        normal = unit(view["T"][:3,:3] @ (view["K"].T @ line))
        planes.append(normal)
        offsets.append(normal @ view["T"][:3,3])
        counts.append(int(keep.sum()))
        spans.append(np.round(obs.along[keep][[0,-1]],3).tolist())
    if len(planes) < 2:
        raise ValueError("Too little longitudinal coverage from paired visible walls")
    # Require at least one well-separated pair, then fit one common line to all planes.
    separation = max(np.linalg.norm(np.cross(a,b)) for a,b in combinations(planes,2))
    angle = np.degrees(np.arcsin(np.clip(separation,0,1)))
    if angle < cfg.minimum_plane_angle_deg:
        raise ValueError(f"Stereo axis planes intersect at less than {cfg.minimum_plane_angle_deg:g} degrees")
    if len(planes) == 2:
        axis = unit(np.cross(*planes))
    else:
        basis = np.linalg.svd(planes)[2]
        axis = basis[-1].copy()
    if axis @ (reference[-1,:3]-reference[0,:3]) < 0:
        axis = -axis
    anchor = reference[[0,-1],:3].mean(0)
    if len(planes) == 2:
        center = np.linalg.solve(np.vstack([planes,axis]),[*offsets,axis@anchor])
    else:
        # Keep the longitudinal position fixed while minimizing transverse offsets.
        transverse = basis[:2].T
        delta = np.asarray(offsets) - np.asarray(planes) @ anchor
        center = anchor + transverse @ np.linalg.lstsq(planes @ transverse, delta, rcond=None)[0]
    return center,axis,dict(paired_rows=counts,paired_spans=spans,plane_angle_deg=round(float(angle),2))


def rays(obs, trusted, flank=None):
    valid = obs.usable if trusted else np.isfinite(obs.pixels).all(2)
    if flank is not None:
        valid = valid.copy()
        valid[:,1-flank] = False
    pixels = obs.pixels[valid]
    optical = np.column_stack((pixels,np.ones(len(pixels)))) @ np.linalg.inv(obs.view["K"]).T
    world = optical @ obs.view["T"][:3,:3].T
    return world / np.linalg.norm(world,axis=1,keepdims=True)


def tangent_samples(orig, directions, center, axis):
    """Closest points of calibrated side rays to a metric line, as axial coordinate and radius in metres."""
    w = orig-center
    cos = directions @ axis
    denom = 1-cos**2
    valid = denom > settings().axis.minimum_ray_sin_squared
    along = (w@axis - cos*(directions@w)) / np.where(valid,denom,np.nan)
    travel = cos*along - directions@w
    distance = np.linalg.norm(w + travel[:,None]*directions - along[:,None]*axis,axis=1)
    return along, np.where(travel>0,distance,np.nan)


def axis_agreement(samples, candidates, length):
    """Cross-predict tangent radii on the same rays for each candidate, withholding each camera in turn."""
    cfg = settings().axis
    observations = [[] for _ in candidates]
    for obs in samples:
        directions = rays(obs,True)
        pairs = [tangent_samples(obs.view["T"][:3,3],directions,c,a) for c,a in candidates]
        # All candidates must explain the same side rays within their longitudinal ranges.
        keep = np.logical_and.reduce([np.isfinite(r)&(abs(z) < cfg.ray_axial_half_fraction * length) for z,r in pairs])
        if keep.sum() < cfg.minimum_common_rays:
            continue
        for group,(z,r) in zip(observations,pairs):
            group.append((z[keep],r[keep]))
    if any(len(group)<2 for group in observations):
        raise ValueError("Insufficient common side rays to compare axes")
    scores = []
    for wrists in observations:
        errors = []
        for i,(z,r) in enumerate(wrists):
            if np.ptp(z) < cfg.minimum_taper_span * length:
                raise ValueError("Insufficient axial span to estimate a local taper")
            line = least_squares(lambda p: p[0] + p[1]*z - r, [np.median(r), 0.], loss=cfg.taper_loss,
                                 f_scale=cfg.taper_loss_scale_mm / 1000).x
            errors.extend(float(np.median(abs(line[0]+line[1]*other_z-other_r))*1000)
                          for j,(other_z,other_r) in enumerate(wrists) if j != i)
        scores.append(errors)
    return scores
