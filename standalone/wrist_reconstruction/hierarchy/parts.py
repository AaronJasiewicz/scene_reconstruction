"""Generate and grade competing local visible surfaces on the same captured pixel rays."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage

from wrist_reconstruction.assembly.composition import hypotheses
from wrist_reconstruction.assembly.evidence import prepare_evidence
from wrist_reconstruction.assembly.volume import Grid, search_bounds
from wrist_reconstruction.observation.visibility import SIDES, projected_pixels
from wrist_reconstruction.rgbd import deproject, transform_points
from wrist_reconstruction.surfaces import Surface
from . import NUMERICAL_ERRORS, WorkerPool, failure_note, reward
from .sightlines import conflicts
from .geometry import Lattice, camera_front_cells, footprint


@dataclass
class Candidate:
    method: str
    visible: np.ndarray
    envelope: np.ndarray
    terms: dict
    score: float
    round_no: int = 1


def local_eyes(part, views, margins, masks):
    local={}
    for s,mask in masks.items():
        others=np.zeros_like(mask)
        for n,bits in views[s]["masks"].items():
            if n!=part.owner:
                others |= bits
        others |= views[s].get("occlusions",{}).get(part.owner,False)
        local[s]=dict(views[s],masks={"part":mask,"context":others})
    return prepare_evidence(local,"part",margins)


def interval(part, eyes, cloud):
    points=[]
    for eye in eyes.values():
        _,pts=deproject(eye.stable_target,eye.view["depth"],eye.view["K"])
        if len(pts):
            points.append(transform_points(pts,eye.view["T"]))
    if cloud is not None and len(cloud.points):
        keep=np.zeros(len(cloud.points),bool)
        for eye in eyes.values():
            i,x,y,_=projected_pixels(eye.view,cloud.points)
            keep[i] |= eye.mask[y,x]
        if keep.any():
            points.append(cloud.points[keep])
    samples=Surface(np.concatenate(points),np.empty((0,3),int)) if points else None
    if len(eyes)==1:
        if samples is None or not np.isfinite(samples.points).all():
            raise ValueError("The monocular crop has no local metric sample")
        # Do not let isolated returns from a distant background set the pitch for the scene.
        eye=next(iter(eyes.values()))
        z=(samples.points-eye.view["T"][:3,3])@eye.view["T"][:3,2]
        q1,q3=np.quantile(z,[.25,.75])
        depth_band=max(float(np.median(eye.z_band[eye.mask])),q3-q1)
        p=samples.points[(z>=q1-depth_band)&(z<=q3+depth_band)]
        return p.min(0)-depth_band,p.max(0)+depth_band
    return search_bounds(eyes,None if len(eyes)>=2 else samples)


def boundary_loss(pred, target, valid, band):
    measured=(target ^ ndimage.binary_erosion(target)) & valid
    proposed=(pred ^ ndimage.binary_erosion(pred)) & valid
    if not measured.any() or not proposed.any():
        return float(measured.any()!=proposed.any())
    # Only the bounding rectangle of these contours is needed for EDT.
    ys,xs=np.where(measured|proposed)
    sl=np.s_[ys.min():ys.max()+1,xs.min():xs.max()+1]
    a,b=measured[sl],proposed[sl]
    width=max(1.,band)
    return float((np.minimum(1,ndimage.distance_transform_edt(~a)[b]/width).mean() +
                  np.minimum(1,ndimage.distance_transform_edt(~b)[a]/width).mean())/2)


def part_trial(method, grid, eyes, part, lattice, weights, registered):
    base=grid.strict_evidence
    if method=="silhouette":
        selected=base
    elif method=="registered_depth":
        selected=base | (grid.evidence & grid.single_raw)
    elif method=="raw_band":
        selected=grid.evidence & grid.single_raw
    elif method=="raw_components":
        labels,n=ndimage.label(base.reshape(grid.shape))
        labels=labels.ravel()
        support=np.unique(labels[grid.single_raw & base]);support=support[support>0]
        selected=np.isin(labels,support)
    else:
        seeds=grid.evidence & grid.single_raw
        if not seeds.any():
            seeds=base
        fits=hypotheses(grid,seeds,["ellipsoid" if method=="ellipsoid" else "cylinder"])
        selected=(fits[0].occupied(grid)&grid.evidence) if fits else np.zeros(len(base),bool)
    xyz=grid.xyz[selected]
    if not len(xyz):
        return None
    seen=camera_front_cells(eyes,xyz,grid.pitch)
    front=xyz[seen]
    if not len(front):
        return None
    terms=[]
    for side,eye in eyes.items():
        z=footprint(eye.view,front,lattice.pitch)
        grade,pred=eye.grade(z)
        valid=part.valid[side]
        target=part.masks[side]
        inside=pred & valid
        ref=target & valid
        original=registered[side]
        crop_area=max(1,int(ref.sum()))
        outside_parent=np.count_nonzero(inside & ~original)/max(1,inside.sum())
        terms.append(dict(mask=(1-np.count_nonzero(inside & ref)/max(1,np.count_nonzero(inside | ref))+outside_parent)/2,
                          boundary=boundary_loss(pred,target,valid,eye.band),depth=grade["depth_loss"],
                          free=(grade["free_space_px"]+grade["foreign_surface_px"])/crop_area))
    costs={k:float(np.mean([row[k] for row in terms])) for k in terms[0]}
    analytic=method in ("ellipsoid","axial")
    # Effective degrees of freedom of a parametric primitive or the number
    # of disconnected observed patches, normalized by native image support.
    count=9 if analytic else max(1,ndimage.label(selected.reshape(grid.shape))[1])
    pixels=sum(int(m.sum()) for m in part.masks.values())
    costs["complexity"]=count*np.log1p(pixels)/max(1,pixels)
    return Candidate(method,lattice.keys(front, require_all=True),lattice.keys(xyz, require_all=True),
                     costs,reward(costs,weights))


def search_parts(parts, parents, views, margins, clouds, cfg, jobs, *, lattice=None, sightlines=None, whole=None):
    evidence={}
    bounds={}
    records={}
    for p in parts:
        try:
            eyes=local_eyes(p,views,margins,p.masks)
            if not eyes:
                raise ValueError("No camera localized the proposed part")
            bounds[p.key]=interval(p,eyes,clouds.get(p.owner))
            evidence[p.key]=eyes
        except NUMERICAL_ERRORS as exc:
            records[p.key]={"unlocalized":failure_note(exc)}
    independent = [item.bounds for item in (whole or {}).values() if not item.protected]
    protected = [item.bounds for item in (whole or {}).values() if item.protected]
    if not bounds and not independent:
        independent, protected = protected, []
    if not bounds and not independent:
        return lattice, {p.key: [] for p in parts}, records
    if lattice is None:
        reserve=list(protected)
        # Reserve coordinates once so a repair can reuse all prior cell IDs and meshes.
        if cfg.max_rounds > 1:
            for p in parts:
                alt = p.alternate
                if not any(not np.array_equal(mask,p.masks[s]) for s,mask in alt.items()):
                    continue
                try:
                    envelope = {s:(mask|p.masks[s]) for s,mask in alt.items()}
                    other = local_eyes(p,views,margins,envelope)
                    if other:
                        reserve.append(interval(p,other,clouds.get(p.owner)))
                except NUMERICAL_ERRORS:
                    continue
        lattice=Lattice(list(bounds.values())+independent,views,cfg.grid_axis_budget,reserve=reserve)
    pools={}
    with WorkerPool(max_workers=jobs) as pool:
        for p in parts:
            if p.key not in bounds:
                pools[p.key]=[]
                continue
            eyes=evidence[p.key]
            try:
                lo,hi=bounds[p.key]
                from math import prod
                shape=np.ceil((hi-lo)/lattice.pitch).astype(int)+4
                if prod(int(k) for k in shape)>(cfg.grid_axis_budget+4)**3:
                    raise ValueError("Local proposal exceeds the frozen part-grid budget")
                grid=Grid.build(eyes,None,cfg.grid_axis_budget,bounds[p.key],lattice_pitch=lattice.pitch)
            except NUMERICAL_ERRORS as exc:
                pools[p.key]=[]
                records[p.key]={"unlocalized":str(exc)}
                continue
            if sightlines and len(eyes)<len(views):
                blocked=conflicts(sightlines,eyes,p.owner,grid.xyz,lattice.pitch)
                grid.evidence &= ~blocked
                grid.strict_evidence &= ~blocked
            registered={s:ndimage.distance_transform_edt(~parents.get((s,p.group),e.mask))<=e.band for s,e in eyes.items()}
            def run(method):
                try:
                    return part_trial(method,grid,eyes,p,lattice,cfg.part_reward,registered)
                except NUMERICAL_ERRORS as exc:
                    return failure_note(exc)
            values=list(pool.map(run,cfg.part_workers))
            from .decisions import cell_digest
            trials={method:({"reward":v.score,"terms":v.terms,"visible_cells":len(v.visible),
                            "geometry_sha256":cell_digest(v.visible,v.envelope)} if isinstance(v,Candidate) else
                            {"result":v or "no_visible_metric_support"}) for method,v in zip(cfg.part_workers,values)}
            ranked=sorted((v for v in values if isinstance(v,Candidate)),key=lambda v:-v.score)
            kept=[]
            for v in ranked:
                if all(not (np.array_equal(v.visible,k.visible) and np.array_equal(v.envelope,k.envelope)) for k in kept):
                    kept.append(v)
            pools[p.key]=kept[:cfg.retain_parts]
            records[p.key]=dict(workers=trials,retained=[v.method for v in pools[p.key]])
    return lattice,pools,records
