"""Stereo side-wall observations for axially symmetric objects with planar ends.

All fitted sections share a metric axis. Two calibrated silhouettes give tangent
rays; depth provides a separate estimate of radius along observed side walls.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import least_squares

from .e81.settings import settings
from .rgbd import project
from .silhouette_primitives import probe_sections, shape_distance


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
            raise ValueError("Too little longitudinal coverage from paired visible walls")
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
    cross = np.cross(*planes)
    angle = np.degrees(np.arcsin(np.clip(np.linalg.norm(cross),0,1)))
    if angle < cfg.minimum_plane_angle_deg:
        raise ValueError(f"Stereo axis planes intersect at less than {cfg.minimum_plane_angle_deg:g} degrees")
    axis = unit(cross)
    if axis @ (reference[-1,:3]-reference[0,:3]) < 0:
        axis = -axis
    anchor = reference[[0,-1],:3].mean(0)
    center = np.linalg.solve(np.vstack([planes,axis]),[*offsets,axis@anchor])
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
            raise ValueError("Insufficient common side rays to compare axes")
        for group,(z,r) in zip(observations,pairs):
            group.append((z[keep],r[keep]))
    scores = []
    for wrists in observations:
        errors = []
        for i,(z,r) in enumerate(wrists):
            if np.ptp(z) < cfg.minimum_taper_span * length:
                raise ValueError("Insufficient axial span to estimate a local taper")
            line = least_squares(lambda p: p[0] + p[1]*z - r, [np.median(r), 0.], loss=cfg.taper_loss,
                                 f_scale=cfg.taper_loss_scale_mm / 1000).x
            other_z,other_r = wrists[1-i]
            errors.append(float(np.median(abs(line[0]+line[1]*other_z-other_r))*1000))
        scores.append(errors)
    return scores


def side_depth(points, center, axis, length, levels, wall_radii):
    """Identify raw samples consistent with observed exterior side walls at their metric height."""
    delta = points-center
    axial = delta@axis
    radial = np.linalg.norm(delta-axial[:,None]*axis,axis=1)
    side = abs(axial)<length/2-(levels[1]-levels[0])/2
    observed = np.isfinite(wall_radii)
    if not observed.any():
        return np.zeros(len(points),bool)
    # The existing 6 mm depth-agreement scale is an engineering tolerance in this experiment.
    predicted = np.interp(axial,levels[observed],wall_radii[observed])
    return side & (axial >= levels[observed].min()) & (axial <= levels[observed].max()) & (abs(radial-predicted)<=.006)


def fill_sections(evidence, fallback, interpolate):
    """Fill internal gaps linearly and hold the nearest supported end; the unscreened control uses its seed."""
    result = fallback.copy()
    supported = np.isfinite(evidence).any(axis=1)
    if not supported.any():
        return result
    ids = np.arange(len(result))
    result[supported] = np.nanmedian(evidence[supported],axis=1)
    if interpolate:
        result = np.interp(ids,ids[supported],result[supported])
    return result


def estimate_radii(samples, center, axis, length, train, fallback, trusted):
    """Fuse local estimates with equal votes per wrist and one depth vote. Report inferred sections."""
    levels = np.linspace(-length/2,length/2,len(fallback))
    half = (levels[1]-levels[0])/2
    sources = []
    for obs in samples:
        sources.append(tangent_samples(obs.view["T"][:3,3],rays(obs,trusted),center,axis))
    delta = train-center
    axial = delta@axis
    radial = np.linalg.norm(delta-axial[:,None]*axis,axis=1)
    # End-face depth gives points throughout a disk, unsuitable as observations of the outside radius.
    side = abs(axial)<length/2-half
    sources.append((axial[side],radial[side]))
    medians = np.full((len(levels),len(sources)),np.nan)
    for i,z in enumerate(levels):
        for j,(heights,widths) in enumerate(sources):
            local = widths[(abs(heights-z)<=half)&np.isfinite(widths)]
            if len(local)>=3:
                medians[i,j] = np.median(local)
    accepted = np.isfinite(medians)
    depth_keep = side.copy()
    if trusted:
        # Convert the two existing 4 px registration bands to a combined lateral width tolerance.
        xyz = center + levels[:,None]*axis
        tolerance = sum(4.*project(s.view,xyz)[1]/np.mean(s.view["K"].diagonal()[:2]) for s in samples)
        for i,(left,right,depth) in enumerate(medians):
            if np.isfinite(left) and np.isfinite(right) and abs(left-right)>tolerance[i]:
                corroborated = abs(medians[i,:2]-depth)<=.006
                accepted[i,:2] = corroborated if corroborated.sum()==1 else False
        for j,obs in enumerate(samples):
            flank_heights = [tangent_samples(obs.view["T"][:3,3],rays(obs,True,k),center,axis)[0]
                             for k in (0,1)]
            for i,z in enumerate(levels):
                if accepted[i,j] and not accepted[i,1-j]:
                    bilateral = all(np.any(abs(h-z)<=half) for h in flank_heights)
                    if not bilateral and not (abs(medians[i,2]-medians[i,j]) <= .006):
                        accepted[i,j] = False
        wall = np.where(accepted[:,:2],medians[:,:2],np.nan)
        supported = np.isfinite(wall).any(axis=1)
        wall_profile = np.full(len(levels),np.nan)
        wall_profile[supported] = np.nanmedian(wall[supported],axis=1)
        depth_keep = side_depth(train,center,axis,length,levels,wall_profile)
        bins = np.abs(axial[:,None]-levels).argmin(1)
        depth_keep &= supported[bins]
        for i,z in enumerate(levels):
            local = radial[depth_keep & (abs(axial-z)<=half)]
            accepted[i,2] = len(local)>=3
            if accepted[i,2]:
                medians[i,2] = np.median(local)
        depth_keep &= accepted[bins,2]
    radii = fill_sections(np.where(accepted,medians,np.nan),fallback,trusted)
    return radii, medians, accepted, train[depth_keep]


def joint_fit(samples, seed, train, accepted):
    """Refine pose, length and radii using tangent rays, depth and observable longitudinal image extrema."""
    center = seed[:,:3].mean(0)
    axis = unit(seed[-1,:3]-seed[0,:3])
    length = np.linalg.norm(seed[-1,:3]-seed[0,:3])
    u = unit(np.cross(axis,np.eye(3)[np.argmin(abs(axis))]))
    v = np.cross(axis,u)
    levels = (seed[:,:3]-center)@axis
    lines = []
    for j,s in enumerate(samples):
        directions = rays(s,True)
        z,_ = tangent_samples(s.view["T"][:3,3],directions,center,axis)
        bins = np.abs(z[:,None]-levels).argmin(1)
        lines.append(directions[np.isfinite(z) & accepted[bins,j]])
    extents = []
    for obs in samples:
        uv,_ = project(obs.view,seed[[0,-1],:3])
        direct = unit(uv[1]-uv[0])
        coordinates = obs.bounds_xy @ direct
        extrema = np.array([coordinates.min(),coordinates.max()])
        # Ignore endpoints with no clear exterior contour in their two-pixel silhouette band.
        valid = [np.any(obs.extent_ok & (abs(coordinates-e)<2)) for e in extrema]
        extents.append((direct,extrema,np.array(valid)))
    def decode(x):
        return make_profile(center + x[:3]/1000,unit(axis + u*x[3] + v*x[4]), x[5]/1000, x[6:]/1000)
    def residual(x):
        profile = decode(x)
        c = profile[:,:3].mean(0)
        a = unit(profile[-1,:3]-profile[0,:3])
        levels = (profile[:,:3]-c)@a
        radii = profile[:,3]
        # Equal group weights despite different camera coverage and depth sample counts.
        terms = []
        if len(train):
            terms.append(1000*shape_distance(train,profile,"frustum") / np.sqrt(len(train)))
        rings = probe_sections(profile,"frustum").reshape(-1,3)
        for obs,directions,(direct,target,ok) in zip(samples,lines,extents):
            along, radius = tangent_samples(obs.view["T"][:3,3], directions,c,a)
            if len(directions):
                error = np.hypot(radius-np.interp(along,levels,radii),np.maximum(abs(along)-levels[-1],0))
                terms.append(1000*np.nan_to_num(error,nan=1.)/np.sqrt(len(error)))
            uv,z = project(obs.view,rings)
            if np.isfinite(uv).all():
                projected = uv @ direct
                err = np.array([projected.min(),projected.max()])-target
                terms.append(err[ok]*1000*np.median(z)/np.mean(obs.view["K"].diagonal()[:2]))
            else:
                terms.append(np.full(ok.sum(),1000.))
        # ||a x a0||² = 1 - (a·a0)². A linear taper has zero second difference.
        terms.extend([length*1000*np.cross(a,axis), 1000*np.diff(radii,n=2)])
        return np.concatenate(terms)
    x = np.r_[np.zeros(5),1000*length,1000*seed[:,3]]
    lower = np.r_[np.full(3,-length*1000),[-1.,-1.],length*500,np.full(len(seed),.5)]
    upper = np.r_[np.full(3,length*1000),[1.,1.],length*1500,np.full(len(seed),2*max(x[6:]))]
    solve = least_squares(residual,x,bounds=(lower,upper),x_scale="jac",max_nfev=150)
    return decode(solve.x),dict(converged=bool(solve.success),evaluations=solve.nfev)
