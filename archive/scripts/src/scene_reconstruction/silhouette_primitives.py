"""Construct a two-view visual hull, fit a frustum or curved tube, and wrap the bounded fit."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pyvista as pv
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares, linprog

from .silhouette_constraint import OcclusionTrialConstraint, SilhouetteConstraint
from .mask_projections import projected_front_depth
from .cases import case_sources
from .e81.settings import settings
from .replay import load_segmented_views
from .rgbd import project
from .silhouette import registration_margins
from .surfaces import Surface, load_surfaces, save_surfaces
from .views import projected_labels, write_overlay


DEFAULT_HULL_SURFACE_WEIGHT = 0.35

def cone_bounds(views, name):
    """Bound the positive-depth intersection of both pixel-box cones in platform metres."""
    planes = []
    for view in views.values():
        y, x = np.nonzero(view["masks"][name])
        p = view["K"] @ np.linalg.inv(view["T"])[:3]
        for axis, coords in enumerate((x, y)):
            planes.extend([(coords.min() - .5) * p[2] - p[axis],
                           p[axis] - (coords.max() + .5) * p[2]])
        planes.append(-p[2])
    a = np.array(planes)
    bounds = []
    for direction in (1, -1):
        values = []
        for axis in np.eye(3):
            fit = linprog(direction * axis, A_ub=a[:, :3], b_ub=-a[:, 3], bounds=(None, None))
            if not fit.success:
                raise ValueError(f"{name} needs bounded, overlapping silhouette cones")
            values.append(direction * fit.fun)
        bounds.append(np.array(values))
    return bounds


def hull_grid(views, name, step):
    """Return a metric grid and a positive-inside field for the intersection of calibrated mask cones."""
    low, high = cone_bounds(views, name)
    axes = [np.arange(np.floor(lo/step)-2, np.ceil(hi/step)+3) * step for lo, hi in zip(low, high)]
    shape = tuple(map(len, axes))
    if np.prod(shape) > 8_000_000:
        raise ValueError("Increase --voxel-mm for this stereo volume")
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    field = np.full(len(xyz), np.inf)
    for view in views.values():
        mask = view["masks"][name]
        image_distance = distance_transform_edt(mask) - distance_transform_edt(~mask)
        uv, z = project(view, xyz)
        good = np.isfinite(uv).all(axis=1)
        values = np.full(len(z), -1.)
        values[good] = map_coordinates(image_distance, uv[good, ::-1].T, order=1, cval=-1)
        field = np.minimum(field, values * np.maximum(z, step) / np.mean(view["K"].diagonal()[:2]))
    if field.max() <= 0:
        raise ValueError(f"No occupied grid samples for {name}")
    return xyz, shape, field


def isosurface(field, xyz, shape, step):
    """Extract the zero level of a positive-inside scalar grid in platform metres."""
    grid = pv.ImageData(dimensions=shape, spacing=(step,)*3, origin=xyz[0])
    grid.point_data["field"] = field.reshape(shape).ravel(order="F")
    poly = grid.contour([0.], scalars="field", method="flying_edges").triangulate().clean()
    if not poly.n_cells:
        raise ValueError("Empty isosurface")
    return Surface(np.array(poly.points), np.asarray(poly.faces).reshape(-1,4)[:,1:].astype(np.int32))


def shape_distance(xyz, knots, family):
    """Approximate signed distance to a finite frustum or union of linearly tapered capsules."""
    if family == "frustum" and len(knots) > 2:
        # One continuous exterior with only two end caps across all straight sections.
        offsets = knots[:, :3] - knots[0, :3]
        axis = offsets[-1] / max(np.linalg.norm(offsets[-1]), 1e-12)
        levels = offsets @ axis
        if np.any(np.diff(levels) <= 0) or not np.allclose(offsets, levels[:, None]*axis, atol=1e-8):
            raise ValueError("Straight profile sections must be ordered on one axis")
        delta = xyz - knots[0, :3]
        height = delta @ axis
        radial = np.linalg.norm(delta - height[:, None]*axis, axis=1) - np.interp(height, levels, knots[:, 3])
        axial = np.maximum(-height, height-levels[-1])
        return np.hypot(np.maximum(radial, 0), np.maximum(axial, 0)) + np.minimum(np.maximum(radial, axial), 0)
    distance = np.full(len(xyz), np.inf)
    for a, b in zip(knots, knots[1:]):
        axis = b[:3] - a[:3]
        length = max(np.linalg.norm(axis), 1e-8)
        axis = axis / length
        delta = xyz - a[:3]
        height = delta @ axis
        along = np.clip(height, 0, length)
        radius = a[3] + (b[3] - a[3]) * along / length
        if family == "frustum":
            radial = np.linalg.norm(delta - height[:, None]*axis, axis=1) - radius
            axial = np.maximum(-height, height - length)
            return np.hypot(np.maximum(radial,0), np.maximum(axial,0)) + np.minimum(np.maximum(radial,axial),0)
        distance = np.minimum(distance, np.linalg.norm(delta - along[:, None]*axis, axis=1) - radius)
    return distance


def initial_knots(volume, family, step):
    """Estimate millimetre centerline stations and radii from occupied cross-sections."""
    direction = np.array([0.,0.,1.]) if family == "frustum" else np.linalg.svd(
        volume-volume.mean(axis=0), full_matrices=False)[2][0]
    heights = volume @ direction
    positions = np.quantile(heights, [.02,.98] if family=="frustum" else [.02,.14,.32,.52,.72,.88,.98])
    window = max(2*step, .04*np.ptp(heights))
    knots = []
    for pos in positions:
        band = volume[np.abs(heights-pos)<=window]
        center = band.mean(axis=0)
        center += (pos-center@direction)*direction
        diff = band-center
        radii = np.linalg.norm(diff-(diff@direction)[:,None]*direction,axis=1)
        knots.append([*center,max(step,np.percentile(radii,85))])
    return np.array(knots)


def sample(points, limit, rng):
    return points if len(points)<=limit else points[rng.choice(len(points), limit, replace=False)]


def probe_sections(knots, family):
    """Return surface samples grouped by station for projecting each convex segment."""
    count = settings().fit.surface_probes_per_station
    if family == "tube":
        i = np.arange(count)
        z = 1 - (2*i + 1)/len(i)
        angle = np.pi*(3-np.sqrt(5))*i
        ring = np.sqrt(1-z*z)
        directions = np.stack((ring*np.cos(angle), ring*np.sin(angle), z),axis=1)
        return knots[:,None,:3] + knots[:,None,3:]*directions
    axis = knots[1,:3] - knots[0,:3]
    axis /= max(np.linalg.norm(axis),1e-9)
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis,helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis,u)
    angle = np.linspace(0,2*np.pi,count,endpoint=False)
    circle = np.cos(angle)[:,None]*u + np.sin(angle)[:,None]*v
    return knots[:,None,:3] + knots[:,None,3:]*circle


def uncovered_contour(contour, projected, missing_distance=np.inf):
    """Approximate the distance of target contour pixels outside the union of projected segments."""
    distance = np.full(len(contour),np.inf)
    for a,b in zip(projected,projected[1:]):
        points = np.concatenate((a,b))
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < 3:
            continue
        indices = cv2.convexHull(points.astype(np.float32), returnPoints=False).ravel()
        polygon = points[indices]
        edges = np.roll(polygon,-1,axis=0)-polygon
        normals = np.column_stack((edges[:,1],-edges[:,0]))/np.maximum(np.linalg.norm(edges,axis=1)[:,None],1e-12)
        distance = np.minimum(distance,(contour@normals.T - (polygon*normals).sum(axis=1)).max(axis=1))
    return np.maximum(0,np.where(np.isfinite(distance), distance, missing_distance))


def soft_boundary_distance(error, band):
    """Huberized distance in pixels with a quadratic shoulder inside the registration band."""
    if band == 0:
        return error
    shoulder = np.minimum(error, band)
    return (0.5 / band) * shoulder**2 + np.maximum(0, error - band)


def expanded_views(views, margins):
    """Use the Euclidean outer band of each mask for 3D admission and clipping."""
    return {side: {**view, "masks": {name: distance_transform_edt(~mask) <= margins[side]
                                    for name, mask in view["masks"].items()}}
            for side, view in views.items()}


def fit_primitive(volume, boundary, cloud, family, step, views, name, *,
                  hull_surface_weight=DEFAULT_HULL_SURFACE_WEIGHT, margins=None, constraints=None):
    """Use a robust loss on hull and depth residuals plus both projected mask overruns."""
    origin = volume.mean(axis=0)
    def mm(p):
        return (p-origin)*1000
    if len(cloud) < 3:
        raise ValueError(f"{name} needs depth support within the visual hull")
    initial = initial_knots(mm(cloud if family=="tube" else volume), family, step*1000)
    rng = np.random.default_rng(0)
    # Preserve the seeded depth and contour samples across hull-weight trials.
    shell = mm(sample(boundary, 600, rng))
    depth = mm(sample(cloud, 1000, rng))
    images = []
    for side, view in views.items():
        mask = view["masks"][name]
        loops,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        contour = sample(np.concatenate(loops).reshape(-1,2),128,rng)
        exterior = distance_transform_edt(~mask) if constraints is None else None
        images.append((view, exterior, contour, margins[side] if margins else 0))
    def residual(flat):
        knots = flat.reshape(-1,4)
        probes = probe_sections(knots,family)/1000 + origin
        terms = []
        if hull_surface_weight > 0:
            terms.append(hull_surface_weight*shape_distance(shell,knots,family))
        terms.append(shape_distance(depth,knots,family))
        for side, (view, exterior, contour, band) in zip(views, images):
            uv,z = project(view,probes.reshape(-1,3))
            if constraints is None:
                exterior_px = map_coordinates(exterior,uv[:,::-1].T,order=1,cval=max(exterior.shape))
                exterior_px = soft_boundary_distance(exterior_px, band)
            else:
                exterior_px = constraints[side].residual(uv, z)
            pixel_mm = 1000/np.mean(view["K"].diagonal()[:2])
            terms.append(2*exterior_px*z*pixel_mm)
            missing_px = uncovered_contour(contour,uv.reshape(*probes.shape[:2],2),np.hypot(*view["depth"].shape))
            terms.append(5*soft_boundary_distance(missing_px,band)*np.median(z)*pixel_mm)
        if family=="tube":
            terms.extend([2*(knots-initial).ravel(),2*np.diff(knots,n=2,axis=0).ravel()])
        return np.concatenate(terms)
    # Local center bounds keep adjacent stations of the curved tube ordered along the observed path.
    if family == "tube":
        separation = np.linalg.norm(np.diff(initial[:,:3],axis=0),axis=1)
        reach = .35*np.minimum(np.r_[separation[0],separation],np.r_[separation,separation[-1]])
        low = initial.copy()
        high = initial.copy()
        low[:,:3] -= reach[:,None]
        high[:,:3] += reach[:,None]
    else:
        low = np.tile(np.r_[mm(volume).min(axis=0)-step*1000,0],(len(initial),1))
        high = np.tile(np.r_[mm(volume).max(axis=0)+step*1000,0],(len(initial),1))
    low[:,3] = step*250
    high[:,3] = np.ptp(mm(volume),axis=0).max()
    solution = least_squares(residual, initial.ravel(), bounds=(low.ravel(),high.ravel()),
                             loss="soft_l1", f_scale=step*1000, max_nfev=150)
    knots = solution.x.reshape(-1,4)/1000
    knots[:,:3] += origin
    return knots, solution


def exceeds_masks(mesh, views, name):
    """Check every rasterized triangle in each capture at native resolution."""
    return any(np.any((projected_labels(v,[mesh])!=0) & ~v["masks"][name]) for v in views.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("case","masks","depth_mesh","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--frustum",action="append",default=[])
    parser.add_argument("--tube",action="append",default=[])
    parser.add_argument("--voxel-mm",type=float,default=2)
    parser.add_argument("--hull-surface-weight",type=float,default=DEFAULT_HULL_SURFACE_WEIGHT,
                        help="Multiplier on the hull-surface residual during fitting (default: %(default)s)")
    parser.add_argument("--alpha-mm",type=float,default=4)
    parser.add_argument("--offset-mm",type=float,default=.5)
    bands = parser.add_mutually_exclusive_group()
    bands.add_argument("--exterior-band-px", type=float,
                       help="Exact exterior hinge on the original signed masks. Keep nominal depth admission and contour coverage.")
    parser.add_argument("--occlusion-mode", choices=("none","mask","depth","smooth"),
                        help="Compare original coverage with no exemption, mask union, reliable depth, or smooth depth.")
    parser.add_argument("--occlusion-depth-mm", type=float,
                        help="Exempt projections behind a measured, segmented foreground by this axial margin.")
    parser.add_argument("--freeze-strict-fit", action="store_true",
                        help="Run the original strict fit, then apply only the fixed-band clipping step.")
    bands.add_argument("--registration-controls",type=Path,
                        help="Use per-wrist checkerboard uncertainty in the fit and hull boundaries")
    parser.add_argument("--registration-band", choices=("scatter","absolute"),
                        help="Fit tolerance from centered corner scatter (default) or absolute error")
    finish = parser.add_mutually_exclusive_group()
    finish.add_argument("--bounded-only", action="store_true",
                        help="Stop at the hull-constrained fit (default with registration controls)")
    finish.add_argument("--fit-only", action="store_true",
                        help="E1: use the fitted primitive as the final mesh")
    finish.add_argument("--direct-wrap", action="store_true",
                        help="Wrap the fitted primitive once, without intersecting it with the visual hull")
    args = parser.parse_args()
    if args.registration_band and not args.registration_controls:
        parser.error("--registration-band requires --registration-controls")
    fixed_band = args.exterior_band_px is not None
    if (args.occlusion_mode or args.occlusion_depth_mm is not None or args.freeze_strict_fit) and not fixed_band:
        parser.error("Occlusion and frozen-fit comparisons require --exterior-band-px")
    if args.occlusion_mode and (args.occlusion_depth_mm is None or args.occlusion_depth_mm <= 0):
        parser.error("--occlusion-mode needs a positive --occlusion-depth-mm for the common visibility audit")
    if fixed_band:
        values = [args.exterior_band_px] + ([] if args.occlusion_depth_mm is None else [args.occlusion_depth_mm])
        if not np.isfinite(values).all() or min(values) < 0:
            parser.error("Pixel and axial tolerances must be finite and nonnegative")
        if args.direct_wrap or (args.fit_only and args.freeze_strict_fit):
            parser.error("Use the fixed-band trial with a fitted or clipped mesh")
    band_rule = args.registration_band or "scatter"
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Select an empty output directory")
    if not np.isfinite([args.voxel_mm,args.alpha_mm,args.offset_mm]).all() or min(args.voxel_mm,args.alpha_mm,args.offset_mm)<=0:
        parser.error("Metric scales must be finite and positive")
    if not np.isfinite(args.hull_surface_weight) or args.hull_surface_weight < 0:
        parser.error("--hull-surface-weight must be finite and nonnegative")
    scene,capture = case_sources(args.case)
    prompts = json.loads((args.case/"prompts.json").read_text())
    views = load_segmented_views(capture,scene["transforms"],prompts,saved_masks=args.masks)
    margins = None
    if args.registration_controls:
        with np.load(args.registration_controls,allow_pickle=False) as controls:
            registration = registration_margins(views,controls,scene["task_id"],scene["context_id"],
                                                centered=band_rule=="scatter")
        margins = {side: item["margin_px"] for side,item in registration.items()}
    bounds_views = expanded_views(views,margins) if margins else views
    bounded_only = args.bounded_only or ((fixed_band or margins is not None) and not (args.fit_only or args.direct_wrap))
    wrap_enabled = not (args.fit_only or bounded_only)
    depth, frame, _ = load_surfaces(args.depth_mesh)
    if sorted(args.frustum+args.tube)!=sorted(prompts) or set(depth)!=set(prompts) or frame!=scene["frame"]:
        parser.error("Provide one shape per entity and depth in the capture frame")
    labels = {"hull": "Nominal visual hull" if margins else "Two-view visual hull", "fit": "Fitted primitive"}
    if not (args.fit_only or args.direct_wrap):
        labels["bounded_fit"] = "Fit clipped to registration band" if margins else "Fit intersected with hull"
    if wrap_enabled:
        from .reconstruction.alpha_wrap import wrap
        labels["wrap"] = "CGAL wrap of fitted primitive" if args.direct_wrap else "CGAL wrap of bounded fit"
    stages = {key: {} for key in labels}
    report = dict(task=scene["task_id"],frame=frame,voxel_mm=args.voxel_mm,depth_source=str(args.depth_mesh),objects={})
    report["hull_surface_weight"] = args.hull_surface_weight
    report["final_stage"] = "bounded_fit" if bounded_only else ("fit" if args.fit_only else "wrap")
    if margins:
        report.update(registration_controls=str(args.registration_controls),
                      registration_band=band_rule, registration=registration)
    if wrap_enabled:
        report.update(alpha_mm=args.alpha_mm, offset_mm=args.offset_mm,
                      wrap_input="fit" if args.direct_wrap else "bounded_fit")
    if fixed_band:
        report.update(exterior_band_px=args.exterior_band_px, occlusion_depth_mm=args.occlusion_depth_mm,
                      frozen_strict_fit=args.freeze_strict_fit, depth_admission="nominal", contour_coverage_band_px=0)
        if bounded_only:
            labels["bounded_fit"] = "Depth-ordered mask clip" if args.occlusion_depth_mm is not None else "Fixed mask band clip"
    if args.occlusion_mode:
        report.update(occlusion_mode=args.occlusion_mode, visibility_audit="nearest reliable raw foreground, hard depth order")
        if bounded_only:
            labels["bounded_fit"] = f"Clipped fit ({args.occlusion_mode})"
    step = args.voxel_mm/1000
    for name in prompts:
        start = perf_counter()
        xyz,shape,field = hull_grid(views,name,step)
        # Find the smallest tested inset that rasterizes within both masks at this voxel resolution.
        for hull_inset in step*np.arange(0,3.25,.25):
            hull = isosurface(field-hull_inset,xyz,shape,step)
            if not exceeds_masks(hull,views,name):
                break
        else:
            raise ValueError(f"Could not discretize {name} hull within both masks")
        stages["hull"][name] = hull
        inside = field>0
        mesh = depth[name]
        if mesh.wrist is None or mesh.pixel_xy is None:
            raise ValueError("A wrist-tagged depth mesh is required")
        for i,v in enumerate(views.values()):
            idx = mesh.wrist==i
            uv,_ = project(v,mesh.points[idx])
            if not np.array_equal(np.floor(uv+.5).astype(int),mesh.pixel_xy[idx]):
                raise ValueError("Depth mesh and capture poses disagree")
        observed = mesh.points[np.unique(mesh.faces)]
        # Keep the nominal hull for initialization and its surface residual. The
        # expanded cone bounds admit depth and limit the final occupied volume.
        clip_xyz,clip_shape,clip_field = hull_grid(bounds_views,name,step) if margins else (xyz,shape,field)
        coords = ((observed-clip_xyz[0])/step).T
        admissible = map_coordinates(clip_field.reshape(clip_shape),coords,order=1,cval=-np.inf)>=0
        family = "frustum" if name in args.frustum else "tube"
        constraints = None
        if fixed_band:
            depth_margin = None if args.occlusion_depth_mm is None else args.occlusion_depth_mm / 1000
            if not args.occlusion_mode:
                constraints = {side: SilhouetteConstraint.from_view(v, name, args.exterior_band_px, depth_margin)
                               for side, v in views.items()}
        audit = constraints
        if args.occlusion_mode:
            constraints = {side: OcclusionTrialConstraint.prepare(v, name, args.exterior_band_px, depth_margin, args.occlusion_mode)
                           for side,v in views.items()}
            audit = constraints if args.occlusion_mode == "depth" else {
                side: OcclusionTrialConstraint.prepare(v, name, args.exterior_band_px, depth_margin, "depth")
                for side,v in views.items()}
        knots, solver = fit_primitive(xyz[inside],hull.points,observed[admissible],family,step,views,name,
                                      hull_surface_weight=args.hull_surface_weight,margins=margins,
                                      constraints=None if args.freeze_strict_fit else constraints)
        # Give the unconstrained fit its own padded grid so it is never truncated at the cone-box boundary.
        lo = np.min(knots[:,:3]-knots[:,3:4],axis=0)-2*step
        hi = np.max(knots[:,:3]+knots[:,3:4],axis=0)+2*step
        axes = [np.arange(a,b+step,step) for a,b in zip(lo,hi)]
        fit_xyz = np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
        solid = -shape_distance(fit_xyz,knots,family)
        stages["fit"][name] = isosurface(solid,fit_xyz,tuple(map(len,axes)),step)
        clip_inset = None
        if args.direct_wrap:
            stages["wrap"][name] = wrap(stages["fit"][name], args.alpha_mm/1000, args.offset_mm/1000)
        elif fixed_band and not args.fit_only:
            # Evaluate on the uncut fit's own lattice to preserve the rest of the surface.
            # One intersection, without global shrinkage to chase raster boundary pixels.
            allowed = np.minimum.reduce([constraints[side].allowed_field(v, fit_xyz) for side,v in views.items()])
            stages["bounded_fit"][name] = isosurface(np.minimum(solid, allowed),fit_xyz,tuple(map(len,axes)),step)
            clip_inset = 0.
        elif not args.fit_only:
            primitive = -shape_distance(clip_xyz,knots,family)
            initial_inset = 0. if bounded_only else hull_inset
            for clip_inset in initial_inset + step*np.arange(0,5.25,.25):
                bounded = isosurface(np.minimum(primitive,clip_field-clip_inset),clip_xyz,clip_shape,step)
                if exceeds_masks(bounded,bounds_views,name):
                    continue
                if bounded_only:
                    break
                wrapped = wrap(bounded,args.alpha_mm/1000,args.offset_mm/1000)
                if not exceeds_masks(wrapped,bounds_views,name):
                    stages["wrap"][name] = wrapped
                    break
            else:
                raise ValueError(f"No constrained fit of {name} stayed inside both silhouette bounds")
            stages["bounded_fit"][name] = bounded
        timing = perf_counter()-start
        obj = report["objects"][name] = dict(family=family,knots_xyz_radius_m=np.round(knots,6).tolist(),
            inside_depth_points=int(admissible.sum()),total_depth_points=len(observed),nfev=solver.nfev,
            solver_status=solver.status,hull_inset_mm=round(1000*hull_inset,2),
            wrap_inset_mm=None if clip_inset is None or bounded_only else round(1000*clip_inset,2),seconds=round(timing,3),stages={})
        if bounded_only:
            obj["clip_inset_mm"] = round(1000*clip_inset,2)
        for key,meshes in stages.items():
            m=meshes[name]
            poly=pv.PolyData(m.points,np.column_stack((np.full(len(m.faces),3),m.faces)))
            stats=obj["stages"][key]=dict(volume_ml=round(poly.volume*1e6,1),open_edges=poly.n_open_edges)
            for side,view in views.items():
                a=view["masks"][name]
                b=projected_labels(view,[m])!=0
                stats[side]=dict(iou=round((a&b).sum()/(a|b).sum(),3),outside_px=int((b&~a).sum()))
                if fixed_band:
                    missed = b & (constraints[side].target < -args.exterior_band_px)
                    hidden = np.zeros_like(b)
                    if audit[side].occluder is not None:
                        y, x = np.nonzero(b & (audit[side].occluder > 0))
                        if len(y):
                            z = projected_front_depth(view,m)[y,x]
                            _, evidence = audit[side].fields(np.column_stack((x,y)), z)
                            hidden[y,x] = evidence > 0
                    unexplained = missed & ~hidden
                    overrun = -constraints[side].target[unexplained] - args.exterior_band_px
                    visible = b & ~hidden
                    stats[side].update(outside_band_px=int(missed.sum()), depth_hidden_px=int((missed & hidden).sum()),
                                       unexplained_outside_band_px=int(unexplained.sum()),
                                       max_unexplained_overrun_px=round(float(np.max(overrun, initial=0)),2),
                                       visible_iou=round((a & visible).sum()/(a | visible).sum(),3))
                if margins:
                    stats[side]["outside_band_px"] = int((b & ~bounds_views[side]["masks"][name]).sum())
        print(name, family, round(timing,2), 's', flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    for key,meshes in stages.items():
        if not fixed_band or key != "hull":
            save_surfaces(args.output/(key+".npz"),meshes,frame,key)
    limits = {s: view["masks"] for s,view in bounds_views.items()} if margins else None
    if fixed_band:
        limits = {s: v["masks"] for s,v in expanded_views(views,dict.fromkeys(views,args.exterior_band_px)).items()}
    write_overlay(args.output/"wrist_comparison.png",views,prompts,{labels[k]: v for k,v in stages.items()},
                  outline_masks=True,allowed_masks=limits)
    (args.output/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
