"""One forward completion pass per rigid residual owner, with exclusive material and graded sightlines."""
import numpy as np
from wrist_reconstruction.assembly.evidence import grade_surface, loss
from wrist_reconstruction.assembly.material import shell_groups
from wrist_reconstruction.observation.visibility import projected_pixels
from wrist_reconstruction.settings import settings
from . import NUMERICAL_ERRORS, failure_note
from .geometry import union
from .joins import supported_joins
from .wrap_geometry import blocked_cells


def search_domain(lattice, cells, eyes):
    """Finite owner-local domain sized by observed extent and registration uncertainty."""
    ijk = lattice.indices(cells)
    xyz = lattice.xyz(cells)
    widths = [np.max((xyz-e.view["T"][:3,3]) @ e.view["T"][:3,2])*e.band /
              min(e.view["K"][0,0],e.view["K"][1,1]) for e in eyes.values()]
    pad = max(1,int(np.ceil(max(widths, default=0.)/lattice.pitch)))
    lo = np.maximum(0,ijk.min(0)-pad)
    hi = np.minimum(np.asarray(lattice.shape)-1,ijk.max(0)+pad)
    shape = hi-lo+1
    if np.prod(shape,dtype=object)>settings().topology.max_grid_cells:
        raise ValueError("Owner corridor exceeds the configured grid budget")
    return np.ravel_multi_index((np.indices(shape).reshape(3,-1)+lo[:,None]),lattice.shape)


def evidence_cost(owner, points, eyes, sightlines, pitch):
    """Use finite metric and silhouette costs for every possible connector inside this domain."""
    costs = np.ones(len(points))
    cfg = settings().composition
    for side,check in sightlines.items():
        eye = eyes.get(side)
        idx,x,y,z = projected_pixels(check.view,points)
        if eye is None:
            free,foreign,_ = check.classify(owner,y,x,z,pitch/2)
        else:
            covered,hidden,foreign,free = eye.rays(z,y,x)
            possible = eye.other[y,x] & ~eye.foreground[y,x]
            beyond = np.maximum(0.,eye.distance[y,x]-eye.band)/max(1.,eye.band)
            costs[idx] += (~covered & ~hidden) + np.where(hidden|possible,0.,beyond)
        costs[idx] += cfg.conflict_weight*(foreign.astype(float)+free)
    return costs


def complete_owners(work, instances, completed, exteriors, prepared, layers):
    """Preserve the incumbent and both route geometries. Rank material groups before wrist fit."""
    lattice = work.lattice
    records = {}
    anchors = {n:s for n,s in exteriors.items() if n not in completed and prepared.get(n) is not None}
    for owner in sorted(completed):
        base = completed[owner]
        if not len(base) or instances[owner].get("connectivity")!="continuous":
            continue
        initial_mesh = lattice.mesh(base)
        initial_groups = shell_groups(initial_mesh)
        if initial_groups==1:
            continue
        eyes = work.eyes[owner]
        options = {"incumbent":np.empty(0,np.int64)}
        record = records[owner] = {"selected":"incumbent","candidates":{}}
        try:
            region = search_domain(lattice,base,eyes)
            reserved = union([cells for name,cells in completed.items() if name!=owner])
            blocked = blocked_cells(owner,set(),lattice,region,anchors,prepared,reserved,lattice.pitch)
            allowed = np.setdiff1d(region,np.union1d(base,blocked))
            cost = evidence_cost(owner,lattice.xyz(allowed),eyes,work.sightlines,lattice.pitch)
            for label,weights in (("shortest",None),("wrist_guided",cost)):
                options[label] = supported_joins(base,allowed,lattice,costs=weights)
        except NUMERICAL_ERRORS as exc:
            record["construction_error"] = failure_note(exc)
        cache = {}
        best = None
        for label,added in options.items():
            ref = f"completion/{owner}/{label}"
            layers[ref] = added
            signature = added.tobytes()
            if signature not in cache:
                mesh = lattice.mesh(np.union1d(base,added)) if len(added) else initial_mesh
                grades,_ = grade_surface(eyes,mesh)
                evidence = loss(grades,settings().composition) if grades else 0.
                volume = len(added)/(len(base)+len(added))
                cache[signature] = (shell_groups(mesh),evidence,volume)
            groups,evidence,volume = cache[signature]
            reward = -float(evidence+settings().hierarchy.scene_reward.hidden_volume*volume)
            row = dict(groups=groups,reward=reward,evidence_loss=evidence,added_fraction=volume,cells_ref=ref)
            record["candidates"][label] = row
            key = (groups,-reward)
            if best is None or key<best:
                best = key
                record["selected"] = label
        label = record["selected"]
        layers[f"completion/{owner}/base"] = base
        completed[owner] = np.union1d(base,options[label])
    return records


def verify_completion(records, bank, ownership, volume_weight, *, grid=None, instances=None):
    """Replay the decision and the exact geometry transferred into the scene."""
    from .decisions import need
    refs = set()
    for owner, record in records.items():
        need(owner in ownership and (instances is None or instances[owner]["connectivity"]=="continuous"),
             f"{owner}: completion changed physical ownership or connectivity")
        base_ref = f"completion/{owner}/base"
        need(base_ref in bank, f"{owner}: missing incumbent material")
        base = bank[base_ref]
        refs.add(base_ref)
        options = record["candidates"]
        order = ["incumbent","shortest","wrist_guided"]
        need(set(options)<=set(order) and "incumbent" in options, f"{owner}: invalid completion alternatives")
        best = None
        for label in order:
            if label not in options:
                continue
            row = options[label]
            ref = f"completion/{owner}/{label}"
            need(row["cells_ref"]==ref and ref in bank, f"{owner}: missing candidate geometry")
            refs.add(ref)
            added = bank[ref]
            need(added.dtype.kind in "iu" and added.ndim==1 and np.all(added[1:]>added[:-1])
                 and not np.intersect1d(base,added).size and (label!="incumbent" or not len(added)),
                 f"{owner}: invalid inferred geometry")
            fraction = len(added)/(len(base)+len(added))
            need(row["added_fraction"]==fraction and np.isfinite(row["evidence_loss"]) and
                 row["reward"]==-(row["evidence_loss"]+volume_weight*fraction),f"{owner}: reward changed")
            if grid is not None:
                groups = shell_groups(grid.mesh(np.union1d(base,added)))
                need(row["groups"]==groups,f"{owner}: reported continuity differs from the mesh")
            key = (row["groups"],-row["reward"])
            if best is None or key<best[0]:
                best = (key,label)
        need(best[1]==record["selected"],f"{owner}: winner violates continuity or reward order")
        winner = np.union1d(base,bank[options[best[1]]["cells_ref"]])
        wraps = [bank[k] for k in bank if k.startswith(f"wrap/{owner}/")]
        surface_ref=f"surface/{owner}/added"
        if surface_ref in bank and not np.setdiff1d(bank[surface_ref],bank[owner+"/inferred"]).size:
            wraps.append(bank[surface_ref])
        received = np.union1d(bank[owner+"/visible"],bank[owner+"/inferred"])
        need(np.array_equal(union([winner,*wraps]),received),f"{owner}: winning geometry lost at handoff")
    need(refs=={k for k in bank if k.startswith("completion/")},"Undeclared owner completion geometry")
