"""Single-pass Stage 03 comparisons for rigid surfaces and local gaps."""
from copy import deepcopy
from dataclasses import dataclass, replace
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from scipy import ndimage

from wrist_reconstruction.alpha_wrap import backend_version, wrap_in_worker
from wrist_reconstruction.assembly.connectivity import material_groups, assembly_groups
from wrist_reconstruction.assembly.evidence import material_fronts
from wrist_reconstruction.assembly.fitting import joined
from wrist_reconstruction.assembly.material import compound_material, shell_groups
from wrist_reconstruction.surfaces import Surface
from . import BRIDGE_SELECTION, NUMERICAL_ERRORS, failure_note, reward
from wrist_reconstruction.settings import settings
from .bridge_quality import measure
from .geometry import union
from .wrap_geometry import blocked_cells, bridge_cells, cells_in, reserved_cells, mesh_part, unchanged_faces

EMPTY = np.empty(0,np.int64)


def opportunities(name, spec, work, material, layers):
    """Compare whole solids or declared fixed sites with observed material."""
    if material is None:
        return [], "missing_material"
    assembly=material.diagnostics.get("assembly")
    if assembly:
        if not any(j["type"]=="fixed" and j.get("attachment_status")=="unresolved" for j in assembly["joints"]):
            return [], "fixed_joins_already_satisfied" if any(j["type"]=="fixed" for j in assembly["joints"]) else "no_unresolved_fixed_join"
        locations={p.local_id:p.key for p in work.parts if p.key in work.selected[name].choices}
        pieces={p["id"]:mesh_part(material.surface,p["material_faces"]) for p in assembly["parts"]}
        sites=[]
        for i,joint in enumerate(assembly["joints"]):
            if joint["type"]!="fixed" or joint.get("attachment_status")!="unresolved":
                continue
            ends=(joint["parent"],joint["child"])
            observed=[layers.get("parts/"+locations.get(k,""),EMPTY) for k in ends]
            sites.append((i,ends,union(observed) if all(len(x) for x in observed) else EMPTY,
                          [pieces[k] for k in ends]))
        return sites,None
    if spec["topology"]["type"]!="solid" or spec["connectivity"]!="continuous" or (spec.get("assembly") or {}).get("parts"):
        return [],"preserve_fitted_topology"
    if spec["representation"]=="single" and shell_groups(material.surface)!=1:
        return [],"disconnected_primitive"
    return [(None,(),layers[name+"/visible"],[])],None


def compare_wrists(work, name, candidate, fronts):
    """Check all owners in all native images using the first visible surface."""
    prospective={**fronts,name:material_fronts(work.views,candidate)}
    changes={}
    for side in work.views:
        baseline=np.minimum.reduce([v[side] for v in fronts.values()])
        altered=np.minimum.reduce([v[side] for v in prospective.values()])
        counts=dict(new_conflict_px=0,lost_witness_px=0,new_exterior_px=0,lost_mask_px=0)
        for obj,old in fronts.items():
            first,second=old[side],prospective[obj][side]
            if obj!=name and not np.any((baseline!=altered) & np.isfinite(first)):
                continue
            eye=work.eyes[obj].get(side)
            if eye is None:
                line=work.sightlines[side]
                def unmasked(depth,scene):
                    take=np.isfinite(depth) & (depth<=scene+line.tolerance)
                    y,x=np.nonzero(take)
                    free,foreign,_=line.classify(obj,y,x,depth[y,x])
                    take[y,x]=free|foreign
                    return take
                counts["new_conflict_px"]+=int((unmasked(second,altered)&~unmasked(first,baseline)).sum())
                continue
            f0=np.where(first<=baseline+eye.z_band,first,np.inf)
            f1=np.where(second<=altered+eye.z_band,second,np.inf)
            if np.array_equal(f0,f1):
                continue
            _,v0,m0=eye.grade(f0,details=True)
            _,v1,m1=eye.grade(f1,details=True)
            counts["new_conflict_px"]+=int((m1["conflict"] & ~m0["conflict"]).sum())
            counts["lost_witness_px"]+=int((m0["raw"] & ~m1["raw"]).sum())
            counts["new_exterior_px"]+=int((v1 & ~v0 & (eye.distance>eye.band)).sum())
            lost=v0 & eye.mask & ~v1
            if lost.any():
                counts["lost_mask_px"]+=int((lost & (ndimage.distance_transform_edt(~v1)>eye.band)).sum()) if v1.any() else int(lost.sum())
        changes[side]=counts
    return changes,prospective


def score_bridge(work, name, occupied, bridge, prior_inferred, fronts, prospective, before, after, quality, cfg):
    """Score the incumbent and local connector in the same scene and units."""
    from .scene import image_terms, join_errors
    weights = dict(settings().hierarchy.scene_reward, opening_obstruction=cfg.opening_weight)
    ranked = {}
    for label, cells, images, groups in (("incumbent",occupied,fronts,before),
                                        ("bridge",np.union1d(occupied,bridge),prospective,after)):
        terms = image_terms(images,work.eyes,fronts)
        _, fragmentation = join_errors(cells,[],work.lattice)
        changed = label == "bridge"
        hidden = np.union1d(prior_inferred,bridge) if changed else prior_inferred
        terms.update(attachment=(groups-1)/(before-1), structure=fragmentation,
                     penetration=quality["penetration_fraction"] if changed else 0.,
                     opening_obstruction=quality["opening_fraction"] if changed else 0.,
                     hidden_volume=np.intersect1d(hidden,cells).size/max(1,len(cells)))
        ranked[label] = dict(terms=terms,reward=reward(terms,weights))
    return ranked

def assemble_link(index, endpoints, bridge, exterior, fit):
    """Append a fixed-link bridge and retain every previous face index and aperture."""
    if material_groups([endpoints[0],bridge,endpoints[1]])!=1:
        raise ValueError("Bridge does not contact both fitted endpoint materials at export precision")
    diagnostics=deepcopy(fit.diagnostics)
    assembly=diagnostics["assembly"]
    edge=assembly["joints"][index]
    if edge["type"]!="fixed" or edge.get("attachment_status")!="unresolved":
        raise ValueError("Only an unresolved fixed joint can receive a bridge")
    start=len(fit.surface.faces)
    edge["attachment_status"]="inferred_connection"
    edge["attachment"]={"source":"stage03_alpha_wrap","material_faces":[start,start+len(bridge.faces)]}
    result=joined([fit.surface,bridge])
    if "connected_material_groups" in diagnostics:
        diagnostics["connected_material_groups"]=assembly_groups(result,assembly)
    return joined([exterior,bridge]),replace(fit,surface=result,diagnostics=diagnostics)


@dataclass(frozen=True)
class BridgeSite:
    owner: str
    joint_index: int | None
    incident: set
    endpoints: list
    occupied: np.ndarray
    groups: int


def evaluate_route(site, bridge, stats, exclusions, row, work, selected, prepared, layers,
                   spec, fronts, cfg, shell_policy, offset, patches):
    name, occupied, before = site.owner, site.occupied, site.groups
    lattice = work.lattice
    row.update(stats,proposed_cells=len(bridge))
    if not len(bridge):
        row["reason"]=("wrap_does_not_span_existing_fragments" if not stats["joins_inside_wrap"] else
                       "bridge_intersects_protected_geometry" if not stats["joins_clear_of_other_geometry"] else
                       "no_wrist_supported_path_inside_wrap" if not stats["joins_permitted_by_wrists"] else
                       "no_local_connector")
        return None
    added=np.setdiff1d(bridge,np.union1d(layers[name+"/visible"],layers[name+"/inferred"]))
    if not len(added):
        row["reason"]="no_new_inferred_cells"
        return None
    if site.endpoints:
        # Seat the connector just inside each observed end. A one-cell face neighbour
        # is the overlap needed for the exported material solids to meet.
        coords=lattice.indices(bridge)
        nearby=[]
        for axis in range(3):
            for step in (-1,1):
                shift=coords.copy(); shift[:,axis]+=step
                valid=((shift>=0)&(shift<lattice.shape)).all(axis=1)
                nearby.append(np.ravel_multi_index(shift[valid].T,lattice.shape))
        seats=np.intersect1d(union(nearby),np.setdiff1d(occupied,exclusions))
        delta=lattice.mesh(np.union1d(bridge,seats))
    else:
        delta=lattice.mesh(bridge)
    patches.append(delta)
    if site.endpoints:
        as_written=Surface(delta.points.astype(np.float32),delta.faces)
        end_surfaces=[Surface(m.points.astype(np.float32),m.faces) for m in site.endpoints]
        ext,candidate=assemble_link(site.joint_index,end_surfaces,as_written,selected[name],prepared[name])
        after=material_groups([*end_surfaces,as_written])
    else:
        ext=lattice.mesh(np.union1d(occupied,bridge))
        candidate,_=compound_material(ext,spec,work.views,shell_policy)
        after=shell_groups(candidate.surface)
    row["groups_after"]=after
    if after>=before:
        row["reason"]="no_connectivity_improvement"
        return None
    previous=prepared[name].surface
    if site.endpoints:
        # assemble_link appends faces, leaving all original triangles and indexing intact.
        same=(np.array_equal(previous.faces,candidate.surface.faces[:len(previous.faces)]) and
              np.array_equal(previous.points.astype(np.float32),
                  candidate.surface.points[:len(previous.points)].astype(np.float32)))
        if not same:
            raise ValueError("Fixed-link candidate changed the original indexed mesh")
        row["preserved_faces"],row["changed_remote_faces"]=len(previous.faces),0
    else:
        row["preserved_faces"],row["changed_remote_faces"]=unchanged_faces(
            previous,candidate.surface,bridge,lattice)
    if row["changed_remote_faces"]:
        row["reason"]="geometry_changed_outside_local_patch"
        return None
    exported=Surface(candidate.surface.points.astype(np.float32),candidate.surface.faces)
    row["wrists"],next_fronts=compare_wrists(work,name,exported,fronts)
    quality=measure(name,site.incident,delta,previous,exported,selected,prepared,lattice.pitch,offset)
    row["quality"]=quality
    comparison=score_bridge(work,name,occupied,bridge,layers[name+"/inferred"],
                            fronts,next_fronts,before,after,quality,cfg)
    row["comparison"]=comparison
    # The physical contract has priority. Both wrists, aperture and modeled
    # penetration already contribute to the comparison on the same captured scene.
    gain=comparison["bridge"]["reward"]-comparison["incumbent"]["reward"]
    row["reason"]="connectivity_improved"
    return (gain,ext,candidate,next_fronts,added)


def refine(work, instances, specs, prepared, selected, report, layers, cfg, shell_policy):
    """Compare the incumbent with distinct direct and clearance-seeking connectors at each rigid site."""
    from .decisions import cell_digest
    lattice=work.lattice
    alpha,offset=lattice.pitch*cfg.alpha_pitches,lattice.pitch*cfg.offset_pitches
    receipt=dict(alpha_m=alpha,offset_m=offset,cgal_version=backend_version(),selection=BRIDGE_SELECTION,owners={})
    baseline={k:v.surface for k,v in prepared.items() if v is not None}
    figures={}
    fronts={}
    with TemporaryDirectory() as temp:
        for name in sorted(instances):
            rows=receipt["owners"][name]=[]
            fit=prepared.get(name)
            try:
                sites,reason=opportunities(name,instances[name],work,fit,layers)
            except NUMERICAL_ERRORS as exc:
                rows.append(dict(outcome="failed",reason=failure_note(exc)))
                continue
            if not sites:
                rows.append(dict(outcome="skipped",reason=reason))
                continue
            for index,incident,observed,endpoints in sites:
                row=dict(outcome="retained",site=list(incident))
                rows.append(row)
                if not len(observed):
                    row["reason"]="missing_observed_endpoint"
                    continue
                try:
                    complete = not endpoints and shell_groups(fit.surface)==1
                    source = fit.surface if complete else lattice.mesh(observed)
                    env,error=wrap_in_worker(Path(temp),source,alpha,offset,cfg.worker_timeout_s)
                    if error:
                        row.update(outcome="failed",reason=error)
                        continue
                    figures.setdefault(name,{}).setdefault('envelopes',[]).append(env)
                    if complete:
                        from .surface_wrap import compare
                        if not fronts:
                            fronts={k:material_fronts(work.views,Surface(m.surface.points.astype(np.float32),m.surface.faces))
                                    for k,m in prepared.items() if m is not None}
                        trial,fronts=compare(name,env,work,selected,prepared,layers,fronts,cfg,
                                             specs[name],shell_policy,offset,template=instances[name]["representation"]=="single")
                        receipt.setdefault("surfaces",{})[name]=trial
                        row.update(outcome="compared",reason="whole_surface_"+trial["selected"])
                        report["objects"][name]["surface_selection"]=trial["selected"]
                        continue
                    domain=cells_in(env,lattice)
                    if not len(domain):
                        row["reason"]="empty_metric_envelope"
                        continue
                    incident_ids=set(incident)
                    reserved=reserved_cells(name,domain,layers)
                    if endpoints:
                        from .wrap_geometry import bounds
                        ends=[cells_in(m,lattice,bounds(domain,lattice)) for m in endpoints]
                        if not all(len(k) for k in ends):
                            row["reason"]="fitted_endpoint_outside_wrap"
                            continue
                        occupied=union(ends)
                        before=material_groups(endpoints)
                    else:
                        occupied=np.union1d(observed,layers[name+"/inferred"])
                        before=shell_groups(prepared[name].surface)
                    row["groups_before"]=before
                    if before<=1:
                        row["reason"]="already_connected"
                        continue
                    if not fronts:
                        fronts={k:material_fronts(work.views,Surface(m.surface.points.astype(np.float32),m.surface.faces))
                                for k,m in prepared.items() if m is not None}
                    site=BridgeSite(name,index,incident_ids,endpoints,occupied,before)
                    routes={}
                    graded={}
                    previous_geometry={}
                    for route in ("clearance_first","direct"):
                        trial={"outcome":"retained"}
                        routes[route]=trial
                        try:
                            exclusions = (blocked_cells(name,incident_ids,lattice,domain,selected,prepared,reserved,min(offset,lattice.pitch))
                                          if route=="clearance_first" else reserved)
                            if route=="clearance_first":
                                clearance_exclusions=exclusions
                            if route=="direct" and "clearance_first" in previous_geometry and np.array_equal(reserved,clearance_exclusions):
                                trial["same_as"]="clearance_first"
                                continue
                            bridge,stats=bridge_cells(name,occupied,domain,lattice,work.eyes[name],work.sightlines,exclusions)
                            # Endpoint seating also depends on the route exclusions for fixed links.
                            signature=(bridge.tobytes(),np.intersect1d(occupied,exclusions).tobytes() if endpoints else b"")
                            other=next((k for k,v in previous_geometry.items() if v==signature),None)
                            if other is not None and (len(bridge) or stats=={k:routes[other].get(k) for k in stats}):
                                trial["same_as"]=other
                                continue
                            result=evaluate_route(site,bridge,stats,exclusions,trial,work,selected,prepared,layers,
                                                  specs[name],fronts,cfg,shell_policy,offset,
                                                  figures[name].setdefault("patches",[]))
                            previous_geometry[route]=signature
                            if result is not None:
                                key=f"route/{name}/{len(rows)-1}/{route}"
                                trial["candidate_ref"]=key
                                layers[key]=result[-1]
                                graded[route]=result
                        except NUMERICAL_ERRORS as exc:
                            trial.update(outcome="failed",reason=failure_note(exc))
                    if graded:
                        primary=min(graded,key=lambda key:(routes[key]["groups_after"],-graded[key][0]))
                    else:
                        # Keep a scored rejection visible when the other route never reached the grader.
                        primary=next((k for k,x in routes.items() if "comparison" in x),None)
                        if primary is None:
                            primary=next((k for k,x in routes.items() if x["outcome"]!="failed" and "same_as" not in x),"clearance_first")
                    row.update(routes.pop(primary), route=primary, other_routes=routes)
                    if primary not in graded:
                        continue
                    _,ext,candidate,next_fronts,added=graded[primary]
                    after=row["groups_after"]
                    key=f"wrap/{name}/{len(rows)-1}"
                    row.update(outcome="accepted",reason="connectivity_improved",added_ref=key,
                               added_cells=len(added),sha256=cell_digest(EMPTY,added))
                    layers[key]=added
                    layers[name+"/inferred"]=np.union1d(layers.get(name+"/inferred",EMPTY),added)
                    selected[name],prepared[name]=ext,candidate
                    composition=report["objects"][name].get("composition")
                    if not endpoints and composition is not None:
                        composition["connected_regions"]=after
                    fronts=next_fronts
                except NUMERICAL_ERRORS as exc:
                    row.update(outcome="failed",reason=failure_note(exc))
    return receipt,baseline,figures
