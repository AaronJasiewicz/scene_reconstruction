"""Run local fitting, exclusive association and scene completion against one frozen set of cameras."""
from dataclasses import dataclass, replace
import json
from time import monotonic
import numpy as np
from wrist_reconstruction.diagnostics import review as render_review
from wrist_reconstruction.assembly.evidence import grade_surface, prepare_evidence
from wrist_reconstruction.assembly.material import compound_material
from wrist_reconstruction.coverage.workers import masked_views
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.render.meshes import write_mesh_views
from wrist_reconstruction.render.overlays import write_overlay
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import load_surfaces, save_surfaces, Surface
from .association import associate, retry_parts
from .crops import build_parts
from .parts import search_parts
from .review import crops_sheet, grade_sheet, object_sheet
from .scene import scene_search


from importlib.resources import files
from . import NUMERICAL_ERRORS, failure_note, handoff

GUIDANCE = files(__package__).joinpath("WORKFLOW.md").read_text().split("## Numerical stages")[0]


@dataclass
class VisibleFit:
    parts: list
    selected: dict
    eyes: dict
    views: dict
    lattice: object
    log: dict
    sightlines: dict
    repaired_masks: dict
    whole: dict
    whole_failures: dict

    def assembly_inputs(self, instances):
        """Resolve the winning round's native masks and metric cells for each named joint tree."""
        parts = {p.key: p for p in self.parts}
        result = {}
        for owner, fit in self.selected.items():
            if not (instances.get(owner, {}).get("assembly") or {}).get("parts"):
                continue
            inputs = result[owner] = {}
            for key, candidate in fit.choices.items():
                if candidate is None:
                    continue
                part = parts[key]
                if part.owner != owner or part.local_id in inputs:
                    raise ValueError(f"{owner}: inconsistent named part {key}")
                masks = self.repaired_masks[key] if candidate.round_no == 2 else part.masks
                inputs[part.local_id] = dict(ref=key+"/"+handoff.choice(candidate), masks=masks,
                    visible=self.lattice.xyz(candidate.visible), envelope=self.lattice.xyz(candidate.envelope))
        return result


def run_visible(args, root, instances, prompts, obs, frame):
    start=monotonic()
    work=root/"hierarchy"
    cfg=settings().hierarchy
    _,views=masked_views(args.case,prompts,root/"masks.npz")
    margins=obs["visibility_margins"]
    clouds=load_surfaces(root/"candidate_input.npz")[0]
    from .whole import prepare, sample
    eyes={n:prepare_evidence(views,n,margins) for n in instances}
    whole,failures=prepare(instances,eyes,clouds,cfg)
    parts,parents=build_parts(instances,views,margins,args.checkpoint,args.device,work/"crops",
                              getattr(args,"hierarchy_group_views",{}),whole=whole)
    crop_time=monotonic()
    from .sightlines import prepare_sightlines
    sightlines=prepare_sightlines(views,margins)
    lattice,pools,local=search_parts(parts,parents,views,margins,clouds,cfg,args.workers,sightlines=sightlines,whole=whole)
    if lattice is not None:
        sample(whole,lattice,eyes,sightlines,cfg)
    parent = handoff.pass_parts(root,1,"hierarchy/00_input.json",parts,lattice,pools,local)
    part_time=monotonic()
    selected,objects=associate(parts,pools,instances,eyes,views,lattice,cfg,args.workers)
    rounds=[dict(round=1,parts=local,objects=objects)]
    # The decoder already produced the alternate. Keep the unflagged wrist's primary mask.
    changed_wrists={}
    revised={}
    pending=retry_parts(parts,selected,eyes,changed_wrists=changed_wrists) if cfg.max_rounds>1 else []
    parent = handoff.pass_objects(root,1,parent,selected,objects,pending,[])
    links = [parent]
    if pending:
        revised={p.key:replace(p,masks={s:(p.alternate[s] if s in changed_wrists.get(p.key,[]) else mask)
                                            for s,mask in p.masks.items()}) for p in pending}
        lattice,extra,local=search_parts(list(revised.values()),parents,views,margins,clouds,cfg,args.workers,lattice=lattice,sightlines=sightlines)
        parent = handoff.pass_parts(root,2,parent,list(revised.values()),lattice,extra,local,changed_wrists=changed_wrists)
        group_ids={p.group for p in pending}
        affected=[revised.get(p.key,p) for p in parts if p.group in group_ids]
        alternatives=dict(pools)
        for k,variants in extra.items():
            ordered=sorted([*pools[k],*variants],key=lambda c:-c.score)
            distinct=[]
            for c in ordered:
                if all(not (np.array_equal(c.visible,old.visible) and np.array_equal(c.envelope,old.envelope))
                       for old in distinct):
                    distinct.append(c)
            alternatives[k]=distinct[:cfg.retain_parts]
        trial,objects=associate(affected,alternatives,instances,eyes,views,lattice,cfg,args.workers)
        accepted=[]
        comparisons={}
        for group in sorted(group_ids):
            owners=sorted({p.owner for p in affected if p.group==group})
            def group_grade(fits):
                per_owner=[sum(c is not None for c in fits[n].choices.values()) for n in owners]
                # Always compare the same frozen whole-object observations, including
                # excess and free space. A changed crop cannot grade its own improvement.
                errors=[]
                for n in owners:
                    for side,eye in eyes[n].items():
                        metrics,_=eye.grade(fits[n].fronts[side])
                        errors.append(1-metrics["iou"]+(metrics["foreign_surface_px"]+
                                      metrics["free_space_px"])/metrics["mask_px"])
                return sum(count>0 for count in per_owner),sum(per_owner),-sum(errors)
            before, after = group_grade(selected), group_grade(trial)
            comparisons[group]=dict(incumbent=before, challenger=after)
            if after>before:
                selected.update({n:trial[n] for n in owners})
                accepted.append(group)
        parent = handoff.pass_objects(root,2,parent,selected,objects,[],accepted,comparisons=comparisons)
        links.append(parent)
        rounds.append(dict(round=2,parts=local,objects=objects,accepted_groups=accepted))
    log=dict(frame=frame,object_handoffs=links,
             concurrency_limit=args.workers,rounds=rounds,
             seconds=dict(crops=round(crop_time-start,3),initial_parts=round(part_time-crop_time,3),
                          association_and_local_retries=round(monotonic()-part_time,3)))
    render_review(crops_sheet, root,parts,tuple(views))
    render_review(object_sheet, root,selected,views,eyes,lattice,frame)
    return VisibleFit(parts,selected,eyes,views,lattice,log,sightlines,{k:p.masks for k,p in revised.items()},whole,failures)


def empty_inventory(root, instances, report):
    """Export a checked observation-only outcome when the reader found no localized targets."""
    from types import SimpleNamespace
    parent = handoff.pass_parts(root,1,"hierarchy/00_input.json",[],None,{}, {})
    selected={n:SimpleNamespace(method="no_localized_observation",choices={}) for n in instances}
    parent=handoff.pass_objects(root,1,parent,selected,{},[],[])
    banks={n+"/"+layer:np.empty(0,np.int64) for n in instances for layer in ("visible","inferred")}
    scene_parent = parent
    if handoff.version() == 4:
        from .repair import run
        scene_parent = run(root, parent, instances, {}, {}, {}, {}, report)
    scene=handoff.pass_scene(root,scene_parent,{"reason":"No localized targets"},banks)
    handoff.write_json(root/"hierarchy/search.json",dict(object_handoffs=[parent],scene_handoff=scene,
                       evaluations=dict(part=0,object=0,scene=0)))
    report["hierarchical_search"]="hierarchy/search.json"


def observation_baseline(root, scene, prompts, corrected, work, obs):
    from wrist_reconstruction.observation.build import write_raw_support
    cloud_file=root/"candidate_input.npz"
    clouds=load_surfaces(cloud_file)[0]
    obs["raw_support"]=write_raw_support(root,scene,prompts,clouds,corrected,work.views,obs["visibility_margins"])
    cloud_file.unlink()
    save_surfaces(root/"selected.npz",{},scene["frame"],"hierarchy_seeds")
    return {"objects":{n:{} for n in prompts},"task":scene["task_id"],"frame":scene["frame"]}


from .contract import needs_template


def finish(root, work, instances, prompts, specs, prepared, report, jobs):
    start=monotonic()
    cfg=settings()
    selected,frame,_=load_surfaces(root/"selected.npz")
    parent = work.log["object_handoffs"][-1]
    handoff.read(root, parent, "objects")
    policy={k:v for k,v in cfg.topology.items() if v is not None}
    # Reuse the requested shell constructor on the retained exterior when a ranked
    # shape family had no usable seed. Preserve each declared aperture and joint.
    for name, fit in work.selected.items():
        spec=specs[name]
        if prepared.get(name) is None and instances[name]["representation"]=="single":
            from .recovery import recover_single
            try:
                candidates={}
                recovery,note=recover_single(name,instances[name],spec,fit,work,policy,candidates=candidates)
                if candidates:
                    ref=f"assembly_candidates/{name}.recovery.npz"
                    (root/ref).parent.mkdir(exist_ok=True)
                    save_surfaces(root/ref,candidates,frame,"retained_metric_sections")
                    note["candidate_meshes_ref"]=ref
            except NUMERICAL_ERRORS as exc:
                recovery,note=None,{"reason":failure_note(exc)}
            row=report["objects"].setdefault(name,{})
            row["material_recovery"]=note
            if recovery is not None:
                selected[name],prepared[name]=recovery
                row.update(source="retained_metric_sections",family=note["family"])
        # A voxel union cannot substitute for an explicitly ranked primitive or joint tree.
        if (prepared.get(name) is not None or spec["type"]!="hollow" or
                instances[name]["representation"]!="compound" or
                (instances[name].get("assembly") or {}).get("parts") or work.lattice is None):
            continue
        cells=[c.envelope for c in fit.choices.values() if c is not None]
        if not cells:
            continue
        try:
            ext=work.lattice.mesh(np.unique(np.concatenate(cells)))
            candidate,_=compound_material(ext,spec,work.views,policy)
            scores,_=grade_surface(work.eyes[name],candidate.surface)
        except NUMERICAL_ERRORS as exc:
            row = report["objects"].setdefault(name, {})
            row["retained_exterior_fallback"] = {"reason": str(exc)}
            if (instances[name].get("assembly") or {}).get("mode") != "residual_compound" or not spec.get("openings"):
                continue
            from .recovery import recover_open_body
            bank = {}
            clouds, _, _ = load_surfaces(root/"observed.npz")
            recovered, note = recover_open_body(name, spec, work.eyes[name], work.views,
                                                 clouds.get(name, Surface.empty()), policy, bank)
            row["material_recovery"] = note
            if recovered is None:
                continue
            ref = f"assembly_candidates/{name}.recovery.npz"
            (root/ref).parent.mkdir(exist_ok=True)
            save_surfaces(root/ref, bank, frame, "residual_body_from_masks")
            note["candidate_meshes_ref"] = ref
            selected[name], prepared[name] = recovered
            label = "residual_body/" + note["winner"]
            row.update(source=label, family="compound")
            row.pop("unresolved", None)
            if "worker_selection" in report:
                workers = report["worker_selection"]
                entry = workers["objects"][name]
                entry["winner"] = label
                for key, trial in note["trials"].items():
                    strategy = "residual_body/" + key
                    if "views" in trial:
                        entry["scores"][strategy] = trial["views"]
                        if strategy not in workers["order"]:
                            workers["order"].append(strategy)
                    else:
                        entry.setdefault("topology_rejections", {})[strategy] = trial["reason"]
        else:
            prepared[name],selected[name]=candidate,ext
            report["objects"].setdefault(name,{})["retained_exterior_fallback"]={"result":"topology_admitted","wrists":scores}
    if handoff.version() == 4:
        from .repair import run
        repair_start = monotonic()
        parent = run(root, parent, instances, selected, prepared, work.views, work.eyes, report)
        work.log["seconds"]["assembly_repair"] = round(monotonic()-repair_start, 3)
    layers={}
    if work.lattice is None:
        visible, completed, scene = {}, {}, {"reason":"No region has metric support in this capture"}
    else:
        visible,completed,scene=scene_search(work.selected,work.parts,instances,work.views,work.eyes,
                                          work.lattice,prepared,cfg.hierarchy,jobs,sightlines=work.sightlines,candidate_bank=layers,whole=work.whole,exteriors=selected)
        work.whole_failures.update({n:item.error for n,item in work.whole.items() if item.error})
        if work.whole_failures:
            scene["whole_failures"]=work.whole_failures
    work.log["scene"]=scene
    if completed:
        from .owner_completion import complete_owners
        scene["owner_completion"] = complete_owners(work,instances,completed,selected,prepared,layers)
    for n,fit in work.selected.items():
        # Arrays contain indices into one documented metric lattice. Reconstruct
        # material from actual accepted cells, preserving the visible/inferred split.
        layers[n+"/visible"]=visible.get(n,fit.cells)

        for k,c in fit.choices.items():
            if c is not None:
                layers["parts/"+k]=c.visible
        row=report["objects"].setdefault(n,{})
        if not needs_template(instances[n]):
            method=scene.get("by_owner",{}).get(n,{}).get("selected","")
            if method.startswith("whole_"):
                # Whole-mask surfaces are independent of the local voxel samples.
                # Verify support in the actual original region projections.
                from .whole import region_support
                support=region_support(work,fit,completed[n])
                row["region_support_px"]=support
                missing=[k for k,v in support.items() if not any(v.values())]
            else:
                missing=[p for p,c in fit.choices.items() if c is None or
                         not np.intersect1d(c.visible,layers[n+"/visible"]).size]
            if missing:
                row["parts_without_owned_material"]=missing
        if needs_template(instances[n]):
            if n not in scene.get("topology_templates",[]):
                layers[n+"/inferred"]=np.empty(0,np.int64)
            continue
        cells=completed.get(n,np.empty(0,np.int64))
        layers[n+"/inferred"]=np.setdiff1d(cells,layers[n+"/visible"])
        if not len(cells):
            row["unresolved"]="No visible metric cells for the assigned parts"
            continue
        try:
            mesh=work.lattice.mesh(cells)
            material,count=compound_material(mesh,specs[n],work.views,policy)
        except NUMERICAL_ERRORS as exc:
            row["unresolved"]=str(exc)
            continue
        selected[n],prepared[n]=mesh,material
        label="assembly/hierarchy/"+scene["by_owner"][n]["selected"]
        row.pop("unresolved",None)
        row.update(source=label,family="compound",composition=dict(selection="selected",connected_regions=count,
                   localized_wrists=list(work.eyes[n]),unverified_attachment=False))
        if "worker_selection" in report:
            workers=report["worker_selection"]
            workers["objects"][n]["winner"]=label
            workers["objects"][n]["scores"][label]=grade_surface(work.eyes[n],material.surface)[0]
            if label not in workers["order"]:
                workers["order"].append(label)
    bridges=None
    if cfg.hierarchy.wrap_bridge.enabled and work.lattice is not None and scene.get("selected")!="retained_visible":
        from .wrap_bridges import refine
        from .wrap_review import render
        bridge_start=monotonic()
        bridges,before,figures=refine(work,instances,specs,prepared,selected,report,layers,cfg.hierarchy.wrap_bridge,policy)
        work.log["seconds"]["local_wrap_bridges"]=round(monotonic()-bridge_start,3)
        render_review(render, root/"wrap_bridges.png",before,figures,prepared,bridges)
    scene_ref = handoff.pass_scene(root,parent,scene,layers,bridges=bridges)
    save_surfaces(root/"selected.npz",selected,frame,"hierarchical_material")
    aligned={n:selected.get(n,Surface.empty()) for n in prompts}
    report["wrist_iou"]=render_review(write_overlay, root/"wrists.png",work.views,prompts,{"selected":aligned},outline_masks=True) or {}
    render_review(write_mesh_views, root)
    work.log["seconds"]["scene_search_and_diagnostics"]=round(monotonic()-start,3)
    rounds=work.log["rounds"]
    work.log["evaluations"]={"part":sum(len(r.get("workers",{})) for step in rounds for r in step["parts"].values()),
                             "object":sum(len(r["workers"]) for step in rounds for r in step["objects"].values()),
                             "scene":scene.get("distinct_geometries",len(scene.get("workers",{})))}
    render_review(grade_sheet, root,work.log)
    summary = {k:work.log[k] for k in ("seconds","concurrency_limit","evaluations")}
    summary.update(object_handoffs=work.log["object_handoffs"],scene_handoff=scene_ref)
    if handoff.version() == 4:
        summary["assembly_repair"] = report["assembly_repair"]
    handoff.write_json(root/"hierarchy/search.json",summary)
    report["hierarchical_search"]="hierarchy/search.json"
