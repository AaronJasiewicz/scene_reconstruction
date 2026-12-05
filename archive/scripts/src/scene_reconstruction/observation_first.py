"""E5: separate sensor support from predicted depth before fitting and auditing object volumes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .cases import case_sources
from .e81.settings import settings
from .mask_projections import projected_front_depth
from .replay import load_segmented_views
from .rgbd import deproject_pixels, project, transform_points
from .silhouette import CONFLICT, SIDES, measured_margins, prepare_checks, projected_pixels
from .silhouette_constraint import OcclusionTrialConstraint, reliable_depth
from .silhouette_primitives import hull_grid, initial_knots, isosurface, shape_distance
from .surfaces import Surface, load_surfaces, save_surfaces
from .views import write_overlay


def restrict_surface(mesh, points, keep, max_edge):
    """Retain original PCL triangles for which all three vertices have sensor support."""
    faces = mesh.faces[keep[mesh.faces].all(axis=1)]
    tri = points[faces]
    edges = np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2)
    indices, local = np.unique(faces[(edges <= max_edge).all(axis=1)], return_inverse=True)
    return Surface(points[indices], local.reshape(-1,3).astype(np.int32),
                   mesh.pixel_xy[indices], mesh.wrist[indices])


def classify_samples(mesh, name, corrected, views, checks, visibility, agreement, max_edge, *, local_agreement=None):
    """Return measured surface points, weak predictions and a raw-only partial triangle mesh."""
    if mesh.wrist is None or mesh.pixel_xy is None or set(np.unique(mesh.wrist)) - {0,1}:
        raise ValueError(f"{name} requires original wrist and pixel provenance")
    neighborhood_agreement = agreement if local_agreement is None else local_agreement
    provenance_tolerance = settings().observation.raw_provenance_tolerance_mm / 1000
    raw_xyz = mesh.points.astype(float).copy()
    backed = np.zeros(len(raw_xyz), bool)
    predicted = np.zeros_like(backed)
    counts = {}
    for index,side in enumerate(SIDES):
        view = views[side]
        other = SIDES[1-index]
        ids = np.flatnonzero(mesh.wrist == index)
        pix = mesh.pixel_xy[ids]
        xy, z = project(view,mesh.points[ids])
        if not np.array_equal(np.floor(xy+.5).astype(int),pix):
            raise ValueError(f"{side}/{name}: capture differs from cloud")
        x,y = pix.T
        if not view["masks"][name][y,x].all():
            raise ValueError(f"{side}/{name}: source mask differs from cloud")
        raw = view["depth"][y,x]
        stable = reliable_depth(view["masks"][name], view["depth"], neighborhood_agreement)[y,x]
        difference = np.abs(z - raw)
        if not corrected and np.any(difference > provenance_tolerance):
            raise ValueError(f"{side}/{name}: purported raw samples differ from the depth image")
        matches = stable & (difference <= agreement) if corrected else stable
        conflict = checks[other].classify(mesh.points[ids],name).code == CONFLICT
        raw_ids = ids[matches]
        raw_xyz[raw_ids] = transform_points(deproject_pixels(pix[matches], raw[matches], view["K"]),view["T"])
        raw_conflict = checks[other].classify(raw_xyz[raw_ids],name).code == CONFLICT
        backed[raw_ids[~raw_conflict]] = True
        # A completion receives weak weight only with positive mask support in both wrists.
        # A point behind an occluder can survive as a measured point but cannot qualify a prediction.
        other_ids, u, v, _ = projected_pixels(views[other], mesh.points[ids])
        in_both = np.zeros(len(ids),bool)
        in_both[other_ids] = views[other]["masks"][name][v,u]
        weak = corrected & ~matches & in_both & ~conflict
        predicted[ids[weak]] = True
        free = conflict.copy()
        free[matches] = raw_conflict
        other_uv, other_z = project(views[other],raw_xyz[ids])
        _, depth_order = visibility[other].fields(other_uv,other_z)
        hidden = np.zeros(len(ids),bool) if depth_order is None else depth_order>0
        withheld = ~backed[ids] & ~weak & ~free
        counts[side] = dict(input=len(ids), raw_backed=int(backed[ids].sum()),
                            weak_prediction=int(weak.sum()), free_space_conflict=int(free.sum()),
                            withheld_occluded=int((withheld & hidden).sum()), withheld_unknown=int((withheld & ~hidden).sum()))
    return raw_xyz[backed],mesh.points[predicted],restrict_surface(mesh,raw_xyz,backed,max_edge),counts


def voxel_centers(points, step):
    """Average occupied metric cells so sampling density cannot give one patch extra weight."""
    if not len(points):
        return points
    cells, inverse = np.unique(np.floor(points/step).astype(np.int64),axis=0,return_inverse=True)
    sums = np.zeros((len(cells),3))
    np.add.at(sums,inverse,points)
    return sums / np.bincount(inverse)[:,None]


def fit_evidence(measured, predicted, family, step, agreement, prior_weight, *, seed_with_predictions=False):
    """Fit the existing shape family to partial observations with bounded prediction influence."""
    measured = voxel_centers(measured,step)
    if len(measured) < 4 or np.linalg.matrix_rank(measured-measured.mean(0)) < 2:
        raise ValueError("Insufficient independent raw depth for an observation-first fit")
    weak = voxel_centers(predicted,step)
    origin = measured.mean(0)
    raw = (measured-origin)*1000
    guessed = (weak-origin)*1000
    seed = np.vstack((raw,guessed)) if seed_with_predictions else raw
    initial = initial_knots(seed,family,step*1000)
    if not np.isfinite(initial).all():
        raise ValueError("Depth support is missing at one or more initialization stations")
    # Residual coefficient for predictions; their total squared weight is at most
    # prior_weight times the measured group, and an individual prediction never weighs more.
    multiplier = np.sqrt(prior_weight*min(1.,len(raw)/max(1,len(guessed))))
    def residual(flat):
        knots = flat.reshape(initial.shape)
        terms = [shape_distance(raw,knots,family), 2*(knots-initial).ravel()]
        if multiplier and len(guessed):
            terms.append(multiplier*shape_distance(guessed,knots,family))
        if family=="tube":
            terms.append(2*np.diff(knots,n=2,axis=0).ravel())
        return np.concatenate(terms)
    # Preserve ordered tube stations by using the same local-center trust region as earlier trials.
    low = np.full_like(initial,-np.inf)
    high = np.full_like(initial,np.inf)
    if family=="tube":
        spacing = np.linalg.norm(np.diff(initial[:,:3],axis=0),axis=1)
        reach = .35*np.minimum(np.r_[spacing[0],spacing],np.r_[spacing,spacing[-1]])
        low[:,:3] = initial[:,:3]-reach[:,None]
        high[:,:3] = initial[:,:3]+reach[:,None]
    low[:,3] = step*250
    solution = least_squares(residual, initial.ravel(), bounds=(low.ravel(),high.ravel()),
                             loss="soft_l1", f_scale=step*1000, max_nfev=150)
    knots = solution.x.reshape(initial.shape)/1000
    knots[:,:3] += origin
    error = np.abs(shape_distance(measured,knots,family))
    return knots, dict(measured_cells=len(raw), predicted_cells=len(guessed), solver_status=solution.status,
                       raw_surface_p50_p90_mm=np.round(np.percentile(error,[50,90])*1000,2).tolist(),
                       raw_within_tolerance_fraction=round(float(np.mean(error<=agreement)),4))


def extract_fit(knots, family, step):
    low = np.min(knots[:,:3]-knots[:,3:],axis=0)-2*step
    high = np.max(knots[:,:3]+knots[:,3:],axis=0)+2*step
    axes = [np.arange(a,b+step,step) for a,b in zip(low,high)]
    shape = tuple(map(len,axes))
    if np.prod(shape)>8_000_000:
        raise ValueError("Inferred shape exceeds the metric grid budget")
    xyz = np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
    return isosurface(-shape_distance(xyz,knots,family),xyz,shape,step)


def validate_surface(mesh, name, measured, views, checks, visibility, agreement):
    """Area-weighted triangle-centroid support and independently contradicted or hidden projections."""
    tri = mesh.points[mesh.faces].astype(float)
    area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    center = tri.mean(axis=1)
    nearest = cKDTree(measured).query(center)[0]
    free = np.logical_or.reduce([c.classify(center,name).code==CONFLICT for c in checks.values()])
    report = dict(raw_near_area_pct=round(100*np.average(nearest<=agreement,weights=area),2),
                  free_conflict_area_pct=round(100*np.average(free,weights=area),2))
    for side,v in views.items():
        target = v["masks"][name]
        front = projected_front_depth(v,mesh)
        fp = np.isfinite(front)
        y,x = np.nonzero(fp)
        audit = visibility[side]
        _,behind = audit.fields(np.column_stack((x,y)),front[y,x])
        hidden = np.zeros_like(fp)
        if behind is not None:
            hidden[y,x] = behind>0
        visible = fp & ~hidden
        report[side] = dict(visible_iou=round((target&visible).sum()/(target|visible).sum(),4),
                            occluded_exterior_px=int((fp & ~target & hidden).sum()),
                            unexplained_exterior_px=int((visible & ~target).sum()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("case","masks","depth_mesh","controls","output"):
        parser.add_argument(key,type=Path)
    for key in ("tube","frustum","strict-clip"):
        parser.add_argument("--"+key,action="append",default=[])
    parser.add_argument("--voxel-mm",type=float,default=2)
    parser.add_argument("--depth-mm",type=float,default=6)
    parser.add_argument("--max-edge-mm",type=float,default=6,help="Maximum measured triangle edge after raw depth substitution")
    parser.add_argument("--prediction-weight",type=float,default=.25)
    args=parser.parse_args()
    if (not np.isfinite([args.voxel_mm,args.depth_mm,args.max_edge_mm,args.prediction_weight]).all()
            or min(args.voxel_mm,args.depth_mm,args.max_edge_mm)<=0 or not 0<=args.prediction_weight<=1):
        parser.error("Provide positive metric scales and a prediction weight between 0 and 1")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Select an empty output directory")
    scene, capture = case_sources(args.case)
    prompts = json.loads((args.case/"prompts.json").read_text())
    views = load_segmented_views(capture,scene["transforms"],prompts,saved_masks=args.masks)
    clouds,frame,_ = load_surfaces(args.depth_mesh)
    if (set(clouds)!=set(prompts) or sorted(args.tube+args.frustum)!=sorted(clouds)
            or set(args.strict_clip)-set(clouds) or scene["frame"]!=frame):
        parser.error("Provide one family and a matching observation for each entity")
    with np.load(args.depth_mesh,allow_pickle=False) as archive:
        if "depth_correction" in archive and "corrected_entities" not in archive:
            parser.error("Depth-corrected observations must identify the corrected entities")
        corrected = set(archive["corrected_entities"].tolist()) if "corrected_entities" in archive else set()
    controls = measured_margins(views,args.controls,scene["task_id"],scene["context_id"])
    checks = prepare_checks(views,controls)
    step,agreement = args.voxel_mm/1000,args.depth_mm/1000
    visibility = {n:{s:OcclusionTrialConstraint.prepare(v,n,0,agreement,"depth") for s,v in views.items()}
                  for n in clouds}
    evidence = {n:classify_samples(m,n,n in corrected,views,checks,visibility[n],agreement,args.max_edge_mm/1000) for n,m in clouds.items()}
    partial = {n:row[2] for n,row in evidence.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    save_surfaces(args.output/"observed.npz",partial,frame,"observed")
    fitted, selected = {}, {}
    report = dict(task=scene["task_id"], frame=frame, free_space_controls=controls, depth_mm=args.depth_mm,
                  voxel_mm=args.voxel_mm, max_edge_mm=args.max_edge_mm, prediction_weight=args.prediction_weight, objects={})
    for name,(raw,weak,_,counts) in evidence.items():
        family="tube" if name in args.tube else "frustum"
        # Geometry enters only after every object's partial observations have been classified.
        candidates = {}
        failures = {}
        clip = hull_grid(views,name,step) if name in args.strict_clip else None
        for label in ("raw_seed","partial_cloud_seed") if len(weak) and args.prediction_weight else ("raw_seed",):
            try:
                knots,details=fit_evidence(raw,weak,family,step,agreement,args.prediction_weight,
                                           seed_with_predictions=label=="partial_cloud_seed")
            except ValueError as exc:
                failures[label] = str(exc)
                continue
            hypothesis=extract_fit(knots,family,step)
            final=hypothesis
            if clip is not None:
                xyz,shape,field=clip
                solid=-shape_distance(xyz,knots,family)
                final=isosurface(np.minimum(solid,field),xyz,shape,step)
            validation=validate_surface(final,name,raw,views,checks,visibility[name],agreement)
            candidates[label]=(hypothesis,final,dict(fit=details, validation=validation,
                                                     knots_xyz_radius_m=knots.tolist()))
        if not candidates:
            fitted[name]=selected[name]=Surface.empty()
            report["objects"][name]=dict(family=family,observations=counts,selected=None,failures=failures)
            continue
        picked=next(iter(candidates))
        if len(candidates)==2:
            first=candidates["raw_seed"][2]
            alt=candidates["partial_cloud_seed"][2]
            # Two fixed hypotheses. Relaxing a hidden ray never creates a new candidate.
            # Preserve raw surface error and free space before comparing visible silhouettes.
            if (alt["fit"]["solver_status"]>0 and alt["fit"]["raw_surface_p50_p90_mm"][1]
                    <= max(args.depth_mm,first["fit"]["raw_surface_p50_p90_mm"][1])
                    and alt["validation"]["free_conflict_area_pct"]<=first["validation"]["free_conflict_area_pct"]
                    and min(alt["validation"][s]["visible_iou"] for s in SIDES)
                    > min(first["validation"][s]["visible_iou"] for s in SIDES)):
                picked="partial_cloud_seed"
        fitted[name],selected[name],_=candidates[picked]
        report["objects"][name]=dict(family=family, observations=counts, strict_clip=clip is not None,
                                     selected=picked, candidates={k:v[2] for k,v in candidates.items()})
        if failures:
            report["objects"][name]["failures"]=failures
    for label,meshes in (("hypothesis",fitted),("selected",selected)):
        save_surfaces(args.output/(label+".npz"),meshes,frame,label)
    write_overlay(args.output/"evidence_wrists.png",views,prompts,{"Raw-backed partial triangles":partial,
                  "Observation-first hypothesis":fitted,"After selected silhouette clip":selected},outline_masks=True)
    (args.output/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
