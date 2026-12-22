"""Fit part assemblies in the capture frame and grade their projected union against both wrists."""
from dataclasses import replace
import numpy as np
from wrist_reconstruction.coverage.workers import masked_views
from wrist_reconstruction.material.admission import MaterialFit, construct_material
from wrist_reconstruction.render.worker_scores import write_score_panels
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import load_surfaces, save_surfaces, Surface
from .attachments import attach
from wrist_reconstruction.capture import CAMERAS
from .fitting import fit_part, joined, triangulate


def describe_joints(assembly, poses, views):
    joints = []
    for edge in assembly["joints"]:
        parent, child = edge["parent"], edge["child"]
        local = np.linalg.inv(poses[parent])
        row = dict(parent=parent, child=child, type=edge["type"],
                   T_parent_from_child_at_capture=(local @ poses[child]).tolist())
        if edge["type"] != "fixed":
            row["axis_status"] = "unlocalized"
            localized = [s for s in views if len(edge["axis_pixels"][s])==2]
            if len(localized) >= 2:
                try:
                    points = np.array([triangulate(views,{s:edge["axis_pixels"][s][i] for s in localized}) for i in range(2)])
                    error = max(np.linalg.norm(project(views[s],points)[0]-edge["axis_pixels"][s], axis=1).max() for s in localized)
                    distance = np.linalg.norm(points[1]-points[0])
                    row["axis_reprojection_error_px"] = float(error)
                    if error <= settings().assembly.joint_reprojection_px and distance >= settings().assembly.min_axis_span_mm/1000:
                        row.update(axis_status="stereo_estimate",origin_parent_m=(local[:3,:3]@points[0]+local[:3,3]).tolist(),
                                   axis_parent=(local[:3,:3]@(points[1]-points[0])/distance).tolist())
                except ValueError:
                    pass  # Keep the captured relative pose when stereo cannot establish an axis.
        joints.append(row)
    return joints


def assemble_material(parts, fits, view, topology, policy, factor, joints, sealed_owner, bridges=(), *, retain_partial=False):
    if (topology["type"]=="hollow" and not topology["openings"]) != (sealed_owner is not None):
        raise ValueError("A sealed assembly needs exactly one evidenced cavity owner")
    mouths = topology.get("openings", [])
    apertures, details, matrices, material, exterior = {}, [], {}, [], []
    offset = material_offset = 0
    for part,(mesh,pose,sizes) in zip(parts, fits):
        owner = part["opening_indices"]
        ext = Surface((mesh.points-pose[:3,3])*factor+pose[:3,3],mesh.faces)
        spec = {"type":"hollow", "openings":[mouths[k] for k in owner]} if owner or part["id"]==sealed_owner else {"type":"solid"}
        if part["shape"] == "bowl" and len(owner) == 1:
            from .bowl import open_bowl
            built = open_bowl(ext, pose, sizes*factor, spec["openings"][0], view, policy)
        else:
            built = construct_material(ext,spec,view,policy)
        for k,mouth,stats in zip(owner,built.apertures,built.diagnostics.get("openings", [])):
            apertures[k]=(replace(mouth,triangles=mouth.triangles+offset), stats)
        detail = dict(id=part["id"],shape=part["shape"],semiaxes_m=(sizes*factor).tolist(),
                      topology=("open_hollow" if owner else "sealed_hollow" if part["id"]==sealed_owner else "solid"),
                      exterior_faces=[offset,offset+len(ext.faces)],
                      material_faces=[material_offset,material_offset+len(built.surface.faces)])
        if owner or part["id"]==sealed_owner:
            detail.update(opening_indices=owner, thickness=built.diagnostics["thickness"])
        details.append(detail)
        matrices[part["id"]]=pose
        exterior.append(ext);material.append(built.surface)
        offset+=len(ext.faces); material_offset+=len(built.surface.faces)
    for joint_index,bridge in bridges:
        joints[joint_index]["attachment"]["material_faces"]=[material_offset,material_offset+len(bridge.faces)]
        exterior.append(bridge)
        material.append(bridge)
        material_offset+=len(bridge.faces)
    root=next(i for i in matrices if i not in {e["child"] for e in joints})
    geometry=dict(shape="articulated" if any(e["type"]!="fixed" for e in joints) else ("compound" if len(parts)>1 else "simple"),
                  root=root, T_platform_from_root=matrices[root].tolist(), parts=details, joints=joints)
    ordered=[apertures[k] for k in range(len(mouths))]
    diagnostics=dict(geometry="part_assembly", cavity_access=bool(ordered), through_openings=len(ordered),
                     openings=[v[1] for v in ordered], assembly=geometry)
    combined = joined(exterior)
    if ordered:
        from .aperture_fit import assembly_gaps
        assembly_gaps(combined, ordered, view)
        conflicts = [{"opening":i, "camera":role, "gap_px":gap}
                     for i, (_, stats) in enumerate(ordered)
                     for role, gap in stats["assembled_gap_px"].items()
                     if gap > policy["anchor_tolerance_px"]]
        if conflicts:
            if not retain_partial:
                raise ValueError(f"Another link obscures an observed opening marker: {conflicts}")
            diagnostics["opening_conflicts"] = conflicts
    return combined, MaterialFit(joined(material),[v[0] for v in ordered],diagnostics)


def fit_annotated(name, assembly, topology, eyes, views, cloud, margins, history, *, continuous=False, retained=None, candidate_meshes=None, neighbors=(), retain_partial=False):
    from .connectivity import axial_reseats, assembly_groups
    from .evidence import grade_surface, loss
    from wrist_reconstruction.observation.occlusion import OcclusionTrialConstraint
    cfg = settings()
    if not eyes:
        raise ValueError("An assembly needs at least one localized wrist")
    from .aperture_fit import oriented_openings
    mouths = oriented_openings(topology.get("openings", []), views, history)
    topology = dict(topology, openings=mouths)
    owners = [index for part in assembly["parts"] for index in part["opening_indices"]]
    if sorted(owners) != list(range(len(mouths))):
        raise ValueError("Each parent opening must belong to exactly one part")
    # Preserve the established part and aperture fit. Apply capture-specific ray
    # uncertainty to the new compound comparisons and continuation search.
    constraints = {s:OcclusionTrialConstraint.prepare(views[s],name,cfg.fit.silhouette_band_px,
                   cfg.fit.occluder_gap_mm/1000,"depth",
                   foreground_agreement=cfg.observation.occluder_support_agreement_mm/1000) for s in eyes}
    if len(eyes)==1:
        from wrist_reconstruction.rgbd import deproject, transform_points
        side,eye=next(iter(eyes.items()))
        pixels,cam=deproject(eye.stable_target,eye.view["depth"],eye.view["K"])
        if not len(cam) and not retained:
            raise ValueError("Single-wrist assembly lacks coherent raw metric depth")
        cloud=Surface(transform_points(cam,eye.view["T"]),Surface.empty().faces,pixels,
                      np.full(len(cam),CAMERAS.index(side)))
    fits = []
    observation_fits = []
    missing = {}
    for part in assembly["parts"]:
        openings = [mouths[i] for i in part["opening_indices"]]
        aperture_review = {}
        seed = (retained or {}).get(part["id"])
        if seed is not None:
            history.setdefault("part_sources", {})[part["id"]] = seed["ref"]
        try:
            fit = fit_part(name,part,views,cloud,openings,constraints,aperture_review=aperture_review,seed=seed)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError,RuntimeError) as first_error:
            masks = seed["masks"] if seed is not None else {}
            from wrist_reconstruction.rgbd import deproject, transform_points
            points,pixels,wrists = [],[],[]
            for s,e in eyes.items():
                if s not in masks:
                    continue
                xy,cam=deproject(e.stable_target & masks[s],e.view["depth"],e.view["K"])
                if len(xy):
                    points.append(transform_points(cam,e.view["T"]))
                    pixels.append(xy)
                    wrists.append(np.full(len(xy),CAMERAS.index(s)))
            repair=history.setdefault("part_repairs",{}).setdefault(part["id"],{})
            repair.update(first_error=str(first_error),raw_samples=sum(len(p) for p in points))
            if not points and seed is None:
                repair["outcome"]="no_coherent_raw_repair_samples"
                missing[part["id"]]=str(first_error)
                continue
            local=Surface(np.concatenate(points),Surface.empty().faces,np.concatenate(pixels),np.concatenate(wrists)) if points else cloud
            try:
                fit=fit_part(name,part,views,local,openings,constraints,aperture_review=aperture_review)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError,RuntimeError) as last_error:
                repair.update(outcome="failed",reason=str(last_error))
                missing[part["id"]]=str(last_error)
                continue
            repair["outcome"]="recovered"
        if aperture_review:
            history.setdefault("aperture_refits", {})[part["id"]] = aperture_review
        fits.append(fit)
        observation_fit=fit
        if seed is not None and len(cloud.points):
            try:
                observation_fit=fit_part(name,part,views,cloud,openings,constraints)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError,RuntimeError) as error:
                history.setdefault("observation_fit_errors",{})[part["id"]]=str(error)
        observation_fits.append(observation_fit)
    if missing:
        detail=", ".join(f"{key} ({reason})" for key,reason in missing.items())
        raise ValueError(f"{name}: required assembly material missing at {detail}")
    scores, panels, variants = {}, {s:{} for s in views}, {}
    trials=[("assembly",fits)]
    witnesses = []
    part_grades = {}
    if any(a is not b for a,b in zip(fits,observation_fits)):
        import cv2
        from .evidence import prepare_evidence
        for part in assembly["parts"]:
            local = {}
            for side,eye in eyes.items():
                polygon = part["outlines"][side]
                if not polygon:
                    continue
                mask = np.zeros(eye.mask.shape,np.uint8)
                cv2.fillPoly(mask,[np.asarray(polygon,np.int32)],1)
                crop = eye.mask & mask.astype(bool)
                if crop.any():
                    local[side]=dict(views[side],masks={**views[side]["masks"],name:crop})
            witnesses.append(prepare_evidence(local,name,margins))
    def part_cost(i,fit,scale):
        key=(i,id(fit),scale)
        if key not in part_grades:
            mesh,pose,_=fit
            scaled=Surface((mesh.points-pose[:3,3])*scale+pose[:3,3],mesh.faces)
            grades,_=grade_surface(witnesses[i],scaled)
            part_grades[key]={side:v["iou"] for side,v in grades.items()}
        iou=part_grades[key]
        return 1-min(iou.values()) if iou else 0.
    if witnesses:
        trials.append(("assembly/original_observations",observation_fits))
        # One bounded independent choice per part avoids a Cartesian product.
        mixed=[min((a,b),key=lambda fit:part_cost(i,fit,1.)) for i,(a,b) in enumerate(zip(fits,observation_fits))]
        if any(a is not b for a,b in zip(mixed,fits)) and any(a is not b for a,b in zip(mixed,observation_fits)):
            trials.append(("assembly/part_observations",mixed))
        history["part_observation_choice"]={p["id"]:("retained" if chosen is base else "original_observations")
                                            for p,chosen,base in zip(assembly["parts"],mixed,fits)}
    if continuous and len(eyes)>=2:
        trials.extend((f"assembly/joint_fit/{pid}",f) for pid,f in axial_reseats(
            assembly["parts"],fits,assembly["joints"],views,name,cfg.assembly.radial_segments))
    route_history = {}
    for prefix,part_fits,factor in ((p,f,k) for p,f in trials for k in cfg.assembly.candidate_scales):
        poses={p["id"]:fit[1] for p,fit in zip(assembly["parts"],part_fits)}
        joints=describe_joints(assembly,poses,views)
        label=f"{prefix}/scale_{factor:g}"
        components = [Surface((m.points-t[:3,3])*factor+t[:3,3],m.faces) for m,t,_ in part_fits]
        trial = [(m,t,axes*factor) for m,t,axes in part_fits]
        try:
            bridges, edges = attach(assembly["parts"],components,trial,joints,views,name,constraints,margins,eyes=eyes,
                                    preserve_export_contact=True, retained=retained,neighbors=neighbors,routes=route_history.setdefault(label,[]))
        except ValueError as exc:
            history[label]={"rejection":str(exc)}
            continue
        # Every constructed fixed link remains part of its owner's candidate.
        kept = bridges
        grades,images = grade_surface(eyes,joined([*components,*(m for _,m in kept)]))
        scores[label] = grades
        for side, image in images.items():
            panels[side][label] = image
        variants[label] = (factor,edges,kept,part_fits)
    decision = {"scores":scores,"identical_meshes":{},"winner":None}
    policy = {k:v for k,v in cfg.topology.items() if v is not None}
    incumbent = None
    for label in scores:
        factor,edges,kept,part_fits = variants[label]
        try:
            exterior, material = assemble_material(assembly["parts"],part_fits,views,topology,policy,
                factor,edges,assembly.get("sealed_cavity_part"),kept,retain_partial=retain_partial)
            grades, images = grade_surface(eyes,material.surface)
        except (ValueError,RuntimeError) as exc:
            history[label]={"rejection":str(exc)}
            continue
        history[label]={"depth_order":grades,"fixed_connections":route_history[label]}
        if any(eye.contour is not None for eye in eyes.values()):
            scores[label] = grades
            for side, image in images.items():
                panels[side][label] = image
        export_precision = Surface(material.surface.points.astype(np.float32), material.surface.faces)
        groups = assembly_groups(export_precision, material.diagnostics["assembly"])
        missing = sum(edge["attachment_status"]=="unresolved" for edge in edges)
        evidence_loss=loss(grades,cfg.composition)
        if witnesses:
            local=[part_cost(i,f,factor) for i,f in enumerate(part_fits) if witnesses[i]]
            if local:
                mask_weight=cfg.hierarchy.object_reward.mask
                evidence_loss=(evidence_loss+mask_weight*np.mean(local))/(1+mask_weight)
            history[label]["part_wrist_iou"]={p["id"]:part_grades[i,id(f),factor]
                                             for i,(p,f) in enumerate(zip(assembly["parts"],part_fits)) if witnesses[i]}
        conflicts = material.diagnostics.get("opening_conflicts", [])
        if conflicts:
            history[label]["opening_conflicts"] = conflicts
        key = (bool(conflicts), groups if continuous else 0, missing, float(evidence_loss))
        history[label].update(material_groups=groups, unresolved_joins=missing, rank=key)
        if candidate_meshes is not None:
            candidate_meshes[label] = material.surface
        if incumbent is None or key<incumbent[0]:
            material.diagnostics["connected_material_groups"]=groups
            incumbent=(key,label,exterior,material)
    if incumbent is None:
        return decision,panels,None,None
    _,decision["winner"],exterior,material=incumbent
    return decision,panels,exterior,material


def apply_assemblies(case, root, instances, prompts, specs, observations, report, prepared, *, retained=None, boundary_weight=None):
    from .evidence import prepare_evidence
    from .selection import try_composition
    from wrist_reconstruction.render.compound import write_compound_evidence
    from wrist_reconstruction.render.meshes import write_mesh_views
    from wrist_reconstruction.render.overlays import write_overlay
    assemblies = {n:v["assembly"] for n,v in instances.items() if v.get("assembly")}
    if not assemblies:
        return
    _,views = masked_views(case,prompts,root/"masks.npz")
    clouds,frame,_ = load_surfaces(root/"observed.npz")
    selected,_,backend = load_surfaces(root/"selected.npz")
    panels, decisions, evidence = {}, {}, {}
    margins = observations["visibility_margins"]
    for name,assembly in assemblies.items():
        row = report["objects"].setdefault(name,{})
        row.pop("unresolved",None)
        eyes = evidence[name] = prepare_evidence(views, name, margins, boundary_weight=boundary_weight,
                                                registration_px=observations.get("contour_registration_px"))
        decision = {"scores":{},"identical_meshes":{},"winner":None}
        images = {s:{} for s in views}
        if "parts" in assembly:
            history = row["assembly_trials"] = {}
            try:
                from wrist_reconstruction.material.shell import as_poly
                neighbors = [as_poly(f.surface) for other,f in prepared.items() if other!=name and f is not None]
                bank = {}
                decision,images,ext,material = fit_annotated(name,assembly,specs[name],eyes,views,
                                                             clouds.get(name,Surface.empty()),margins,history,
                                                             continuous=instances[name].get("connectivity")=="continuous",
                                                             retained=(retained or {}).get(name),candidate_meshes=bank,neighbors=neighbors,
                                                             retain_partial=bool(instances[name].get("representation")))
                if bank:
                    from pathlib import Path
                    ref = Path("assembly_candidates") / (name+".npz")
                    (root/ref).parent.mkdir(exist_ok=True)
                    save_surfaces(root/ref,bank,frame,"named_assembly_candidates")
                    row["candidate_meshes_ref"] = str(ref)
                if material is None:
                    row["unresolved"] = "No topology-valid annotated material with visible support"
                else:
                    selected[name],prepared[name]=ext,material
                    row.update(family=material.diagnostics["assembly"]["shape"],source=decision["winner"])
            except (ValueError,ArithmeticError,np.linalg.LinAlgError,RuntimeError) as exc:
                row["unresolved"] = str(exc)
        result = None
        if not (instances[name].get("representation") and "parts" in assembly):
            try:
                alternatives={}
                result = try_composition(name,assembly,specs[name],views,eyes,clouds.get(name),row,selected,prepared,
                                         continuous=instances[name].get("connectivity")=="continuous",candidates=alternatives)
                if alternatives:
                    ref=f"assembly_candidates/{name}.composition.npz"
                    (root/ref).parent.mkdir(exist_ok=True)
                    save_surfaces(root/ref,alternatives,frame,"composition_candidates")
                    row["composition"]["candidate_meshes_ref"]=ref
            except (ValueError,ArithmeticError,np.linalg.LinAlgError,RuntimeError) as exc:
                row["unresolved"]=f"{type(exc).__name__}: {exc}"
        if result is not None:
            grades, projected = result
            label = row["source"]
            decision["winner"] = label
            decision["scores"][label] = grades
            for side,pixels in projected.items():
                images[side][label] = pixels
        decisions[name],panels[name] = decision,images
        if "worker_selection" in report:
            workers=report["worker_selection"]
            workers["order"].extend(k for k in decision["scores"] if k not in workers["order"])
            earlier = workers["objects"][name]
            if earlier.get("stage02_incumbent"):
                workers["objects"][name] = dict(decision, exterior_before_assembly=earlier)
            else:
                earlier.update(decision)
            workers["objects"][name]["topology_rejections"]={
                k:v["rejection"] for k,v in row.get("assembly_trials",{}).items() if "rejection" in v}
    save_surfaces(root/"selected.npz",selected,frame,backend)
    write_score_panels(root/"assembly_candidates.png",views,decisions,panels)
    write_compound_evidence(root/"compound_depth.png",evidence,prepared)
    aligned={n:selected.get(n,Surface.empty()) for n in prompts}
    report["wrist_iou"]=write_overlay(root/"wrists.png",views,prompts,{"selected":aligned},outline_masks=True)
    write_mesh_views(root)
