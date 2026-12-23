"""Scene-wide depth order, disjoint material and optional hidden continuations."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from wrist_reconstruction.assembly.continuation import bounded_path
from wrist_reconstruction.assembly.material import shell_groups
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.observation.visibility import projected_pixels
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.assembly.evidence import material_fronts
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface
from . import NUMERICAL_ERRORS, WorkerPool, failure_note, reward
from .geometry import footprint, hidden_allowed, inside_material, union


def disjoint(fits, eyes, lattice):
    """Give each overlapping visible lattice cell one owner using native silhouette interiors."""
    names=sorted(fits)
    if not names:
        return {},0
    cells=[fits[n].cells for n in names]
    all_cells,counts=np.unique(np.concatenate(cells),return_counts=True)
    contested=all_cells[counts>1]
    result={n:v.copy() for n,v in zip(names,cells)}
    if not len(contested):
        return result,0
    xyz=lattice.xyz(contested)
    scores=np.full((len(names),len(contested)),-np.inf)
    for i,n in enumerate(names):
        used=np.isin(contested,cells[i])
        score=np.zeros(len(contested))
        for eye in eyes[n].values():
            ids,x,y,z=projected_pixels(eye.view,xyz)
            score[ids]+=eye.interior[y,x]/max(1.,eye.band)
            score[ids]+=eye.stable_target[y,x] & (np.abs(eye.view["depth"][y,x]-z)<=eye.z_band[y,x])
        scores[i,used]=score[used]
    selected=np.argmax(scores,axis=0)
    for i,n in enumerate(names):
        result[n]=np.setdiff1d(cells[i],contested[selected!=i])
    return result,int(len(contested))


def anchor_material(fit):
    assembly=fit.diagnostics.get("assembly")
    if not assembly:
        return [as_poly(fit.surface)]
    ranges=[p["material_faces"] for p in assembly["parts"]]
    ranges.extend(e["attachment"]["material_faces"] for e in assembly["joints"] if "attachment" in e)
    result=[]
    for a,b in ranges:
        faces=fit.surface.faces[a:b]
        ids=np.unique(faces)
        result.append(as_poly(Surface(fit.surface.points[ids],np.searchsorted(ids,faces))))
    return result


def arbitrate_hidden(proposed, visible, eyes, lattice):
    """Allocate competing inferred cells locally. Equally supported disputed cells stay empty."""
    if not proposed:
        return {},0
    cells,counts=np.unique(np.concatenate(list(proposed.values())),return_counts=True)
    contested=cells[counts>1]
    result={n:v.copy() for n,v in proposed.items()}
    if not len(contested):
        return result,0
    xyz=lattice.xyz(contested)
    scores=np.full((len(result),len(contested)),np.inf)
    for i,(n,keys) in enumerate(proposed.items()):
        use=np.flatnonzero(np.isin(contested,keys))
        if not len(use) or not len(visible[n]):
            continue
        distance=cKDTree(lattice.xyz(visible[n])).query(xyz[use])[0]/lattice.pitch
        # Both masks and distance from that owner's existing material decide
        # ownership. The hard free-space tests have already passed.
        for eye in eyes[n].values():
            ids,x,y,_=projected_pixels(eye.view,xyz[use])
            distance[ids] += eye.distance[y,x]/max(1.,eye.band)
        scores[i,use]=distance
    best=scores.min(axis=0)
    tied=(scores==best).sum(axis=0)>1
    for i,n in enumerate(result):
        result[n]=np.setdiff1d(result[n],contested[(scores[i]!=best)|tied])
    return result,int(len(contested))


def sites(fit, part_by_id, spec, lattice):
    by_local={part_by_id[k].local_id:c for k,c in fit.choices.items() if c is not None}
    edges=(spec.get("assembly") or {}).get("joints",[])
    pairs=[(by_local[e["parent"]],by_local[e["child"]]) for e in edges if e["type"]=="fixed"
           and e["parent"] in by_local and e["child"] in by_local]
    pieces=[c for c in fit.choices.values() if c is not None]
    if not edges and spec.get("connectivity")=="continuous" and len(pieces)>1:
        # Minimum spanning tree proposes possible joins for a declared fixed body;
        # every span still competes with leaving the hidden interval empty.
        from scipy.sparse.csgraph import minimum_spanning_tree
        items=pieces
        centres=np.array([lattice.xyz(c.visible).mean(0) for c in items])
        dist=np.linalg.norm(centres[:,None]-centres[None,:],axis=-1)
        rows,cols=minimum_spanning_tree(dist).nonzero()
        pairs=[(items[i],items[j]) for i,j in zip(rows,cols)]
    result=[]
    for a,b in pairs:
        pa,pb=lattice.xyz(a.visible),lattice.xyz(b.visible)
        distances,idx=cKDTree(pa).query(pb)
        j=distances.argmin()
        # A local half-width from the narrowest dimension of each observed section.
        radii=[]
        for points in (pa,pb):
            if len(points)>2:
                sig=np.linalg.eigvalsh(np.cov(points.T))
                radii.append(np.sqrt(max(0.,sig[0])))
        result.append((pa[idx[j]],pb[j],max(lattice.pitch/2,min(radii,default=lattice.pitch/2))))
    return result


def path_cells(lattice,path,radius):
    offsets=np.arange(-int(np.ceil(radius/lattice.pitch)),int(np.ceil(radius/lattice.pitch))+1)
    offsets=np.stack(np.meshgrid(offsets,offsets,offsets,indexing="ij"),axis=-1).reshape(-1,3)
    offsets=offsets[np.linalg.norm(offsets,axis=1)*lattice.pitch<=radius]
    pieces=[]
    for a,b in zip(path,path[1:]):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/lattice.pitch)))
        line=np.linspace(a,b,n+1)
        pieces.append(lattice.keys((line[:,None]+offsets*lattice.pitch).reshape(-1,3)))
    return union(pieces)


def available(candidate, visible, eye, fronts, lattice, others, anchor_polys, checks=None, owner=None):
    potential=np.setdiff1d(candidate,visible)
    if not len(potential):
        return potential
    xyz=lattice.xyz(potential)
    allowed=hidden_allowed(eye,xyz,fronts,lattice.pitch)
    if checks:
        from .sightlines import conflicts
        allowed &= ~conflicts(checks,eye,owner,xyz,lattice.pitch)
    allowed &= ~np.isin(potential,others)
    allowed &= ~inside_material(xyz,anchor_polys)
    return potential[allowed]


def hidden_options(n, fit, visible, original_fronts, eyes, parts, instances, lattice, others, polys, checks=None):
    envelope=union([c.envelope for c in fit.choices.values() if c])
    allowed=available(envelope,visible,eyes,original_fronts,lattice,others,polys,checks,n)
    xyz=lattice.xyz(allowed)
    raw=np.zeros(len(xyz),bool)
    for eye in eyes.values():
        idx,x,y,z=projected_pixels(eye.view,xyz)
        raw[idx] |= eye.stable_target[y,x] & (np.abs(eye.view["depth"][y,x]-z)<=eye.z_band[y,x]+lattice.pitch/2)
    joints=sites(fit,parts,instances[n],lattice)
    proposals={"thin":[],"section":[],"routed":[]}
    for a,b,radius in joints:
        if np.linalg.norm(a-b)<=lattice.pitch:
            continue
        direct=np.array([a,b])
        if not eyes:
            continue
        routed=bounded_path(a,b,radius,eyes,settings().composition)
        for key,path,width in (("thin",direct,lattice.pitch/2),("section",direct,radius),("routed",routed,radius)):
            if path is None:
                continue
            bridge=path_cells(lattice,path,width)
            new=np.setdiff1d(bridge,visible)
            # A direct proposal retains its hidden span for grading against all
            # original views. A voxel already assigned to another owner cannot transfer.
            proposals[key].append(np.setdiff1d(new,others))
    if instances[n].get("connectivity") == "continuous":
        from .joins import registered_corridor, supported_joins
        if join_errors(visible,joints,lattice)[1] > 0:
            corridor=registered_corridor(visible,eyes,lattice,others,polys,checks,n)
            proposals["routed"].append(supported_joins(visible,np.union1d(allowed,corridor),lattice))
    return dict(raw=allowed[raw],hull=allowed,**{k:union(v) for k,v in proposals.items()}),joints


def join_errors(occupied, joints, lattice):
    if not len(occupied):
        return float(bool(joints)),0.
    coords=lattice.indices(occupied)
    lo=coords.min(0); size=coords.max(0)-lo+1
    grid=np.zeros(tuple(size),bool)
    grid[tuple((coords-lo).T)]=True
    labels,groups=ndimage.label(grid)
    errors=[]
    for a,b,_ in joints:
        ids=lattice.keys(np.array([a,b]))
        if len(ids)<2:
            continue
        local=lattice.indices(ids)-lo
        if ((local<0)|(local>=size)).any():
            errors.append(True)
        else:
            va,vb=labels[tuple(local.T)]
            errors.append(not va or va!=vb)
    # Fraction outside the most substantial continuous material body.
    sizes=np.bincount(labels[grid])
    fragmented=1.-sizes.max()/max(1,len(occupied))
    return float(np.mean(errors)) if errors else 0.,float(fragmented)


def image_terms(images, eyes, reference_fronts, *, owner=None):
    """Normalized mask, depth-order, free-space and preservation terms of a complete scene."""
    metrics={k:[] for k in ("mask","occlusion","free","preservation")}
    for s in next(iter(images.values()), {}):
        scene_front=np.minimum.reduce([v[s] for v in images.values()])
        for n,im in images.items():
            if (owner is not None and owner!=n) or s not in eyes[n]:
                continue
            eye=eyes[n][s]
            original=im[s]
            with np.errstate(invalid="ignore"):
                in_front=np.isfinite(original) & (original<=scene_front+eye.z_band)
                lost=eye.mask & np.isfinite(original) & ~in_front
            depth_map=np.where(in_front,original,np.inf)
            row,pred=eye.grade(depth_map)
            metrics["mask"].append(1-row["iou"])
            metrics["occlusion"].append(float(lost.sum())/max(1,eye.mask.sum()))
            metrics["free"].append((row["foreign_surface_px"]+row["free_space_px"])/row["mask_px"] + row["depth_loss"])
            prior=reference_fronts.get(n,{}).get(s)
            if prior is None:
                continue
            witness=np.isfinite(prior) & eye.mask
            metrics["preservation"].append(float((witness & ~pred).sum())/max(1,witness.sum()))
    return {k:float(np.mean(v)) if v else 0. for k,v in metrics.items()}


def volume_terms(occupied, inferred, core, fragmentation):
    """Only unsupported growth pays a volume cost. A supported but hollowed-out
    solid loses structural support. An unobserved cavity is never a fill target.
    """
    if core is None or not len(core):
        return len(inferred)/max(1,len(occupied)), fragmentation
    missing = np.setdiff1d(core, occupied, assume_unique=True).size/len(core)
    extra = np.setdiff1d(inferred, core, assume_unique=True).size/max(1,len(occupied))
    return float(extra), float((missing+fragmentation)/2)


def choose(rows):
    # Ties preserve the first configured candidate, including the visible baseline.
    graded = [k for k,v in rows.items() if "reward" in v]
    return max(graded, key=lambda k:(rows[k]["connected"],rows[k]["reward"])) if graded else "retained_visible"


def scene_search(fits, parts, instances, views, eyes, lattice, prepared, cfg, jobs, *, sightlines=None, candidate_bank=None, whole=None, exteriors=None):
    # The existing topology worker admits apertures and movable joints. Its
    # actual material is the occupancy obstacle, including any open cavity.
    from .contract import needs_template
    anchors={n:f for n,f in prepared.items() if f is not None and needs_template(instances[n])}
    fixed={n:{s:projected_front_depth(v,f.surface) for s,v in views.items()} for n,f in anchors.items()}
    polygons=[poly for fit in anchors.values() for poly in anchor_material(fit)]
    solids = {n:f for n,f in fits.items() if not needs_template(instances[n])}
    visible,contested=disjoint(solids,eyes,lattice) if solids else ({},0)
    # A missing cavity or articulated template supplies zero material to the scene grader.
    for n in fits.keys()-solids.keys()-anchors.keys():
        fixed[n]={s:np.full(v["depth"].shape,np.inf) for s,v in views.items()}
    # Anchor surfaces are frozen across all policies. Report how much *visible*
    # input they preserve; admissible wall construction is a separate constraint.
    by_id={p.key:p for p in parts}
    opts,joints={},{}
    local_failures={}
    for n,cells in visible.items():
        others=union([v for m,v in visible.items() if m!=n])
        fronts={s:footprint(e.view,lattice.xyz(cells),lattice.pitch) for s,e in eyes[n].items()}
        try:
            opts[n],joints[n]=hidden_options(n,fits[n],cells,fronts,eyes[n],by_id,instances,lattice,others,polygons,sightlines)
        except NUMERICAL_ERRORS as exc:
            local_failures[n]=failure_note(exc)
            opts[n]={k:np.empty(0,np.int64) for k in ("raw","hull","thin","section","routed")}
            joints[n]=[]
    policies={"visible":(),"raw_interior":("raw",),"silhouette_interior":("hull",),
              "thin_join":("thin",),"section_join":("section",),"routed_join":("routed",),
              "raw_and_join":("raw","thin"),"hull_and_join":("hull","routed")}
    # All workers see the same frozen peers. No previous winner can bias a later owner.
    from .whole import dominant_body, partition, retain, solid_completion
    from .decisions import cell_digest
    reference = {n:fit.fronts for n,fit in fits.items()}
    frozen = {**fixed, **{n:{s:footprint(v,lattice.xyz(cells),lattice.pitch) for s,v in views.items()}
                          for n,cells in visible.items()}}
    bank = candidate_bank if candidate_bank is not None else {}
    evidence = retain(whole or {},eyes,bank)
    owners, winners, observations = {}, {}, {}
    order = list(cfg.scene_workers)
    summary = {k:dict(evaluated=0,admissible=False) for k in order}
    distinct = 0
    body_policies = ("whole_join","whole_occlusion_join","whole_body")
    for n, cells in visible.items():
        parent = (whole or {}).get(n)
        peers = union([k for other,k in visible.items() if other != n])
        core = None
        if parent is not None and parent.core is not None:
            core = np.setdiff1d(parent.core,peers)
            bank["core/"+n] = core
        alternatives, trials, seen = {}, {}, {}
        continuous = instances[n].get("connectivity") == "continuous"
        for method in order:
            try:
                if method in ("whole_mask","whole_band",*body_policies):
                    if parent is None or parent.error:
                        trials[method] = {"reason":parent.error if parent else "no_independent_multiview_interval"}
                        continue
                    if method in body_policies and (not continuous or parent.interior is None):
                        trials[method]={"reason":"no_continuous_solid_prior"}
                        continue
                    samples = {"whole_mask":parent.core,"whole_band":parent.band,
                               "whole_join":parent.core,"whole_occlusion_join":parent.interior,"whole_body":parent.core}[method]
                    samples = np.setdiff1d(samples, peers)
                    samples = samples[~inside_material(lattice.xyz(samples),polygons)]
                    if method == "whole_body":
                        samples = dominant_body(samples,lattice)
                    front, hidden = partition(samples, eyes[n], lattice)
                    if method in body_policies and len(front):
                        added = solid_completion(n,samples,eyes[n],lattice,peers,anchors,sightlines,exteriors=exteriors)
                        hidden = np.union1d(hidden,added)
                else:
                    front = cells
                    hidden = union([opts[n][k] for k in policies[method]])
                    hidden = np.setdiff1d(hidden, np.union1d(front,peers))
                if not len(front):
                    trials[method] = {"reason":"no_visible_support"}
                    continue
                digest = cell_digest(front,hidden)
                if digest in seen:
                    trials[method] = dict(same_geometry_as=seen[digest])
                    continue
                # Only the main thread accesses shared VTK anchor surfaces.
                occupied = np.union1d(front,hidden)
                penetration = float(inside_material(lattice.xyz(occupied),polygons).mean())
                seen[digest] = method
                alternatives[method] = (front,hidden,digest,penetration)
            except NUMERICAL_ERRORS as exc:
                trials[method] = {"reason":failure_note(exc)}

        def evaluate(method):
            front, hidden, digest, penetration = alternatives[method]
            try:
                filled = np.union1d(front,hidden)
                mesh = lattice.mesh(filled)
                groups = shell_groups(mesh)
                # Grade actual mesh projections. A projected cell splat exaggerates
                # coverage and can hide gaps in very sparse material.
                projections = material_fronts(views,mesh)
                terms = image_terms({**frozen,n:projections},eyes,reference,owner=n)
                attachment,fragment = join_errors(filled,joints[n],lattice) if continuous else (0.,0.)
                volume,structure = volume_terms(filled,hidden,core,fragment)
                terms.update(penetration=penetration,
                             attachment=attachment,structure=structure,hidden_volume=volume)
                return dict(reward=reward(terms,cfg.scene_reward),terms=terms,groups=groups,
                            connected=bool(continuous and groups==1),geometry_sha256=digest)
            except NUMERICAL_ERRORS as exc:
                return {"reason":failure_note(exc)}

        with WorkerPool(max_workers=jobs) as pool:
            results = list(pool.map(evaluate,alternatives))
        for method, result in zip(alternatives,results):
            trials[method]=result
            if "reward" in result:
                front,hidden,_,_=alternatives[method]
                bank[f"offer/{n}/{method}/front"]=front
                bank[f"offer/{n}/{method}/hidden"]=hidden
                distinct+=1
        for method,trial in trials.items():
            source = trial.get("same_geometry_as")
            if source and "reason" in trials[source]:
                trials[method] = {"reason":trials[source]["reason"]}
        rows={k:trials[k] for k in order}
        for k,row in rows.items():
            if "reward" in row:
                summary[k]["evaluated"]+=1
                summary[k]["admissible"]=True
        label = choose(rows)
        if label=="retained_visible":
            observations[n], winners[n] = cells, np.empty(0,np.int64)
        else:
            observations[n], winners[n], _, _ = alternatives[label]
        bank["incumbent/"+n]=cells
        owners[n] = dict(selected=label,candidates=rows, cameras=list(eyes[n]))
    # Mixed winners may compete for identical cells. Allocate observed surfaces
    # first, then inferred cells. The resulting scene is checked in all cameras.
    from types import SimpleNamespace
    observed, shared = disjoint({n:SimpleNamespace(cells=v) for n,v in observations.items()},eyes,lattice)
    occupied = union(observed.values())
    offers = {n:np.setdiff1d(v,occupied) for n,v in winners.items()}
    allocated,disputed = arbitrate_hidden(offers,observed,eyes,lattice)
    completed = {n:np.union1d(observed[n],allocated[n]) for n in observed}
    for n,filled in completed.items():
        owners[n]["received_sha256"] = cell_digest(observed[n],allocated[n])
    selected = ("per_object" if not owners or any(v["selected"]!="retained_visible" for v in owners.values())
                else "retained_visible")
    decision=dict(selected=selected,workers=summary,by_owner=owners,distinct_geometries=distinct,
                  shared_visible_cells_resolved=contested+shared,shared_hidden_cells_resolved=disputed,
                  topology_templates=list(anchors),whole_evidence=evidence)
    if local_failures:
        decision["completion_failures"]=local_failures
    return observed,completed,decision
