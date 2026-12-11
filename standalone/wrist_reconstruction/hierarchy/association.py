"""Compete for physical ownership, then choose a globally disjoint set of part assignments."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import NUMERICAL_ERRORS, WorkerPool, failure_note, reward
from .handoff import assignment
from .geometry import footprint, union


@dataclass
class ObjectFit:
    owner: str
    method: str
    choices: dict
    cells: np.ndarray
    fronts: dict
    terms: dict
    score: float


class NoPartition(ValueError):
    """The available object candidates cannot account for all patches exactly once."""


def exclusive_partition(names, options, keys, budget):
    """Beam over complete, disjoint ownership; keep the best whole-policy fallback."""
    total=set(keys)
    def valid(items):
        owned=[k for v in items for k in v.choices]
        return len(owned)==len(set(owned)) and set(owned)==total
    policies=[m for m in options[names[0]] if all(m in options[n] for n in names)]
    alternatives=[[options[n][policy] for n in names] for policy in policies]
    fallback=[seq for seq in alternatives if valid(seq)]
    best=max(fallback,key=lambda seq:sum(v.score for v in seq)) if fallback else None
    beam=[(0.,frozenset(),())]
    for name in names:
        candidates={}
        for score,owned,rows in beam:
            for fit in options[name].values():
                assigned=frozenset(fit.choices)
                if assigned & owned:
                    continue
                used=owned|assigned
                proposal=(score+fit.score,used,(*rows,fit))
                if used not in candidates or proposal[0]>candidates[used][0]:
                    candidates[used]=proposal
        beam=sorted(candidates.values(),key=lambda x:-x[0])[:budget]
    for score,used,seq in beam:
        if used==total and (best is None or score>sum(v.score for v in best)):
            best=seq
    if best is None:
        raise NoPartition("No exclusive partition among the surviving object workers")
    return {f.owner:f for f in best}


def appearance(part, views):
    colors=[v["image"][part.masks[s]] for s,v in views.items() if s in part.masks]
    return np.median(np.vstack(colors),axis=0)/255 if colors else np.zeros(3)


def axial_agreement(part, anchor, margins):
    """Orientation matters in proportion to the observed section's anisotropy."""
    errors=[]
    for side in sorted(part.masks.keys() & anchor.masks.keys() & margins.keys()):
        py,px=np.where(part.masks[side])
        ay,ax=np.where(anchor.masks[side])
        points=np.column_stack((px,py)).astype(float)
        if len(points)<2 or not len(ax):
            continue
        mid=points.mean(0)
        values,axes=np.linalg.eigh(np.cov(points.T))
        shape=max(0.,(values[1]-values[0])/max(np.finfo(float).eps,values.sum()))
        toward=np.array([ax.mean(),ay.mean()])-mid
        distance=abs(toward @ axes[:,0])
        scale=margins[side].band+np.sqrt(max(0.,values[0]))+np.sqrt(len(ax)/np.pi)
        errors.append(shape*distance/(distance+max(1.,scale)))
    return float(np.mean(errors)) if errors else 0.


def evidence(group, owners, instances, views, eyes, pools, lattice):
    anchors={}
    for n in owners:
        candidates=[p for p in group if p.owner==n]
        # The largest distinctive patch usually localizes identity best. A part
        # that owns a material opening binds that topology to its physical owner.
        openings={p["id"] for p in (instances[n].get("assembly") or {}).get("parts",[]) if p["opening_indices"]}
        identity={p["id"] for p in instances[n].get("region_parts",[]) if p.get("anchor")==n}
        anchors[n]=max(candidates,key=lambda p:(p.local_id in identity,p.local_id in openings,
                          sum(int(m.sum()) for m in p.seeds.values())))
    colours={p.key:appearance(p,views) for p in group}
    points={p.key:lattice.xyz(pools[p.key][0].visible) if pools[p.key] else np.empty((0,3)) for p in group}
    trees={p.key:cKDTree(points[p.key]) for p in group if len(points[p.key])}
    costs={}
    for p in group:
        costs[p.key]={}
        for n in owners:
            ref=anchors[n]
            membership=[]
            for s,m in p.masks.items():
                if s in eyes[n]:
                    e=eyes[n][s]
                    membership.append(1-float((m & (e.distance<=e.band)).sum())/max(1,m.sum()))
            mask=float(np.mean(membership)) if membership else 1.
            rgb=float(np.linalg.norm(colours[p.key]-colours[ref.key])/np.sqrt(3))
            gap=1.
            if p.key in trees and ref.key in trees:
                separation=float(trees[ref.key].query(points[p.key])[0].min())
                scale=max(lattice.pitch,np.linalg.norm(np.ptp(np.vstack((points[p.key],points[ref.key])),axis=0)))
                gap=separation/scale
            prior=float(p.owner!=n and not instances[p.owner].get("region_parts"))
            alignment=axial_agreement(p,ref,eyes[n])
            gap=(gap+alignment)/2
            costs[p.key][n]=dict(mask=mask,appearance=rgb,metric=gap,prior=prior)
    return anchors,costs


def ownership(group, owners, anchors, costs, instances, method):
    fixed={p.key:n for n,p in anchors.items()}
    for p in group:
        labels=instances[p.owner].get("region_parts",[])
        if any(row["id"]==p.local_id and row.get("anchor")==p.owner for row in labels):
            fixed[p.key]=p.owner
    # Only the unanchored patches of a pooled foreground proposal are transferable.
    protected={n for n in owners if not instances[n].get("region_parts") or
               instances[n]["topology"]["type"]!="solid" or instances[n].get("connectivity")=="articulated"}
    parts={n:[] for n in owners}
    for p in group:
        if p.key in fixed or p.owner in protected or method=="identity":
            name=fixed.get(p.key,p.owner)
        else:
            eligible=[n for n in owners if n not in protected]
            def energy(n):
                e=costs[p.key][n]
                if method in ("mask","metric","appearance"):
                    return e[method],e["prior"]
                if method=="boundary":
                    return e["mask"]+e["metric"],e["prior"]
                return sum(e.values()),e["prior"]
            name=min(eligible,key=energy)
        parts[name].append(p)
    return parts


def retained_geometry(name, choices, eyes, lattice):
    cells = union([c.visible for c in choices.values() if c])
    xyz = lattice.xyz(cells) if len(cells) else np.empty((0,3))
    fronts = {s:(footprint(e.view, xyz, lattice.pitch) if len(xyz) else np.full(e.mask.shape,np.inf))
              for s,e in eyes[name].items()}
    return cells, fronts


def interface_gap(a, b, lattice):
    """Minimum observed surface separation, normalized by this pair's metric extent."""
    if a is None or b is None or not len(a.visible) or not len(b.visible):
        return 1.
    left, right = lattice.xyz(a.visible), lattice.xyz(b.visible)
    distance = cKDTree(left).query(right)[0].min()
    extent = np.linalg.norm(np.maximum(left.max(0),right.max(0))-np.minimum(left.min(0),right.min(0)))
    return float(distance / max(lattice.pitch, extent))


def object_trial(n, parts, method, pools, costs, eyes, lattice, instances, weights):
    choice={}
    metric={"mask":"mask","appearance":"complexity","metric":"depth","boundary":"boundary"}
    for p in parts:
        ranked=pools[p.key]
        if not ranked:
            choice[p.key]=None
        elif method in metric:
            choice[p.key]=min(ranked,key=lambda c:(c.terms[metric[method]],-c.score))
        else:
            choice[p.key]=ranked[0]
    local = {p.local_id:p.key for p in parts}
    fixed = [(local[e["parent"]],local[e["child"]])
             for e in (instances[n].get("assembly") or {}).get("joints",[])
             if e["type"]=="fixed" and e["parent"] in local and e["child"] in local]
    if method=="joint":
        # One bounded root-to-leaf pass. Identity and movable joints stay frozen.
        children = {c for _,c in fixed}
        queue = sorted({p for p,_ in fixed}-children)
        for parent in queue:
            for child in sorted(c for p,c in fixed if p==parent):
                if pools[child]:
                    choice[child] = min(pools[child], key=lambda c: -c.score +
                                        weights["seam"]*interface_gap(choice[parent],c,lattice))
                queue.append(child)
    cells,fronts=retained_geometry(n,choice,eyes,lattice)
    grams=[e.grade(fronts[s])[0] for s,e in eyes[n].items()]
    mask=float(np.mean([1-g["iou"] for g in grams])) if grams else 1.
    if instances[n].get("region_parts") and parts:
        # A provisional owner's whole-image SAM may contain the neighboring stem.
        # Grade its anchor and the assigned native part outlines as independent witnesses.
        errors=[]
        for side,eye in eyes[n].items():
            labels=[p.masks[side] for p in parts if side in p.masks]
            if labels:
                extent=np.logical_or.reduce(labels)
                proj=np.isfinite(fronts[side])
                errors.append(1-np.count_nonzero(extent & proj)/max(1,np.count_nonzero(extent | proj)))
        if errors:
            mask=(mask+np.mean(errors))/2
    association=float(np.mean([np.mean(list(costs[p.key][n].values())) for p in parts])) if parts else 1.
    original=union([pools[k][0].visible for k in choice if pools[k]])
    lost=len(np.setdiff1d(original,cells))/max(1,len(original))
    # Seam is conditional on a declared continuous instance and the visible
    # part correspondences. A gap across a mask is not yet a physical bridge.
    seam=0.
    if fixed:
        seam=float(np.mean([interface_gap(choice[a],choice[b],lattice) for a,b in fixed]))
    elif len(parts)>1 and instances[n].get("connectivity")=="continuous":
        scales=[costs[p.key][n]["metric"] for p in parts]
        seam=float(np.mean(scales))
    pixels=sum(g["mask_px"] for g in grams)
    terms=dict(mask=mask,association=association,seam=seam,preservation=lost,
               complexity=len(parts)*np.log1p(pixels)/max(1,pixels))
    return ObjectFit(n,method,choice,cells,fronts,terms,reward(terms,weights))


def associate(parts, pools, instances, eyes, views, lattice, cfg, jobs):
    by_group={}
    for p in parts:
        by_group.setdefault(p.group,[]).append(p)
    selected,report={},{}
    with WorkerPool(max_workers=jobs) as pool:
        for group in by_group.values():
            names=sorted({p.owner for p in group})
            options={n:{} for n in names}
            records={n:{} for n in names}
            futures={}
            anchors={n:next(p for p in group if p.owner==n) for n in names}
            try:
                anchors,costs=evidence(group,names,instances,views,eyes,pools,lattice)
            except NUMERICAL_ERRORS as exc:
                records={n:{m:{"reason":failure_note(exc)} for m in cfg.object_workers} for n in names}
            else:
                for method in cfg.object_workers:
                    try:
                        proposed=ownership(group,names,anchors,costs,instances,method)
                    except NUMERICAL_ERRORS as exc:
                        for n in names:
                            records[n][method]={"reason":failure_note(exc)}
                        continue
                    for n,subset in proposed.items():
                        futures[n,method]=pool.submit(object_trial,n,subset,method,pools,costs,eyes,lattice,instances,cfg.object_reward)
                for (n,method),future in futures.items():
                    try:
                        fit=future.result()
                    except NUMERICAL_ERRORS as exc:
                        records[n][method]={"reason":failure_note(exc)}
                        continue
                    options[n][method]=fit
                    records[n][method]=dict(parts=assignment(fit),reward=fit.score,terms=fit.terms)
            try:
                winners=exclusive_partition(names,options,[p.key for p in group],cfg.partition_states)
            except NoPartition:
                # The input assigned every patch a provisional owner. Keep its best retained
                # candidate exactly once, even when a group has no scoreable partition.
                winners={}
                for n in names:
                    choices={p.key:(pools[p.key][0] if pools[p.key] else None) for p in group if p.owner==n}
                    cells,fronts=retained_geometry(n,choices,eyes,lattice)
                    winners[n]=ObjectFit(n,"retained_parts",choices,cells,fronts,{},None)
            selected.update(winners)
            for n in names:
                report[n]=dict(anchor=anchors[n].key,selected=winners[n].method,
                               workers={m:records[n][m] for m in cfg.object_workers})
    return selected,report


def retry_parts(parts, selected, eyes, *, changed_wrists=None):
    """Select alternate crops that could resolve missing coverage, excess or measured conflict."""
    retry=[]
    for p in parts:
        sides=[]
        fit=next(f for f in selected.values() if p.key in f.choices)
        for side,alt in p.alternate.items():
            if np.array_equal(alt,p.masks[side]):
                continue
            if fit.choices[p.key] is None:
                sides.append(side)
                continue
            if side not in fit.fronts:
                continue
            e=eyes[fit.owner][side]
            missing=e.mask & ~np.isfinite(fit.fronts[side])
            if not np.isfinite(fit.fronts[side]).any():
                distant=missing
            else:
                distant=missing & (ndimage.distance_transform_edt(~np.isfinite(fit.fronts[side]))>e.band)
            front=fit.fronts[side]
            removed=p.masks[side] & ~alt & np.isfinite(front)
            excess=removed & (e.distance>e.band)
            y,x=np.where(removed)
            _,_,foreign,free=e.rays(front[y,x],y,x)
            if np.any((alt & ~p.masks[side]) & distant) or excess.any() or foreign.any() or free.any():
                sides.append(side)
        if sides:
            retry.append(p)
            if changed_wrists is not None:
                changed_wrists[p.key]=sides
    return retry
