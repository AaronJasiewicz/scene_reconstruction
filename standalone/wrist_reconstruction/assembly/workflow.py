"""Fit part assemblies in the capture frame and grade their projected union against both wrists."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import distance_transform_edt
from wrist_reconstruction.coverage.workers import masked_views, score_objects, worker_order
from wrist_reconstruction.material.admission import MaterialFit, construct_material
from wrist_reconstruction.render.worker_scores import write_score_panels
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import load_surfaces, save_surfaces, Surface
from .attachments import attach
from .contract import SIDES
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
            if all(len(edge["axis_pixels"][s])==2 for s in SIDES):
                try:
                    points = np.array([triangulate(views,{s:edge["axis_pixels"][s][i] for s in SIDES}) for i in range(2)])
                    error = max(np.linalg.norm(project(views[s],points)[0]-edge["axis_pixels"][s], axis=1).max() for s in SIDES)
                    distance = np.linalg.norm(points[1]-points[0])
                    row["axis_reprojection_error_px"] = float(error)
                    if error <= settings().assembly.joint_reprojection_px and distance >= settings().assembly.min_axis_span_mm/1000:
                        row.update(axis_status="stereo_estimate",origin_parent_m=(local[:3,:3]@points[0]+local[:3,3]).tolist(),
                                   axis_parent=(local[:3,:3]@(points[1]-points[0])/distance).tolist())
                except ValueError:
                    pass  # Keep the captured relative pose when stereo cannot establish an axis.
        joints.append(row)
    return joints


def assemble_material(parts, fits, view, topology, policy, factor, joints, sealed_owner, bridges=()):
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
        from wrist_reconstruction.raster import projected_front_depth
        for side, wrist in view.items():
            anchors = [mouth for mouth, _ in ordered if side in mouth.pixels]
            if not anchors:
                continue
            front = projected_front_depth(wrist,combined)
            for mouth in anchors:
                cap = projected_front_depth(wrist,Surface(combined.points,combined.faces[mouth.triangles]))
                visible = np.isfinite(cap) & (cap == front)
                x,y = mouth.pixels[side]
                if not visible.any() or distance_transform_edt(~visible)[y,x] > policy["anchor_tolerance_px"]:
                    raise ValueError(f"{mouth.region}: another link obscures the observed opening in {side}")
    return combined, MaterialFit(joined(material),[v[0] for v in ordered],diagnostics)


def check_masks(views, name, distances, margins, projections):
    """Measure uncovered area and calibrated-band excess independently in each wrist."""
    result = {}
    for side in SIDES:
        mask = views[side]["masks"][name]
        projected = projections[side]
        outside = projected & (distances[side] > margins[side]["margin_px"])
        intersection = int((mask & projected).sum())
        result[side] = dict(exterior_fraction=float(outside.sum()/max(1,projected.sum())),
                            coverage=float(intersection/mask.sum()),
                            iou=float(intersection/(mask | projected).sum()))
    return result


def meets_masks(checks):
    cfg = settings().assembly
    return all(v["exterior_fraction"] <= cfg.max_exterior_fraction and
               v["coverage"] >= cfg.min_mask_coverage for v in checks.values())


def apply_assemblies(case, root, instances, prompts, specs, observations, report, prepared):
    assemblies={n:v["assembly"] for n,v in instances.items() if v.get("assembly")}
    if not assemblies:
        return
    cfg=settings()
    scene,views=masked_views(case,prompts,root/"masks.npz")
    clouds,frame,_=load_surfaces(root/"observed.npz")
    selected,_,backend=load_surfaces(root/"selected.npz")
    panels, decisions = {}, {}
    for name,assembly in assemblies.items():
        row=report["objects"].setdefault(name,{})
        row.pop("unresolved",None)
        topology=specs[name]
        history={}
        try:
            if any(name not in views[s]["masks"] for s in SIDES):
                raise ValueError("Assembled silhouette requires the parent mask from each wrist")
            mouths=topology.get("openings",[])
            owners=[i for part in assembly["parts"] for i in part["opening_indices"]]
            if sorted(owners)!=list(range(len(mouths))):
                raise ValueError("Each parent opening must belong to exactly one part")
            from wrist_reconstruction.observation.occlusion import OcclusionTrialConstraint
            constraints={s:OcclusionTrialConstraint.prepare(views[s],name,cfg.fit.silhouette_band_px,
                           cfg.fit.occluder_gap_mm/1000,"depth",
                           foreground_agreement=cfg.observation.occluder_support_agreement_mm/1000) for s in SIDES}
            fits=[fit_part(name,p,views,clouds[name],[mouths[k] for k in p["opening_indices"]],constraints)
                  for p in assembly["parts"]]
            poses={p["id"]:f[1] for p,f in zip(assembly["parts"],fits)}
            joints=describe_joints(assembly,poses,views)
            candidates, variants = {}, {}
            for factor in cfg.assembly.candidate_scales:
                key=f"assembly/scale_{factor:g}"
                components=[Surface((m.points-t[:3,3])*factor+t[:3,3],m.faces) for m,t,_ in fits]
                trial_fits=[(m,t,axes*factor) for m,t,axes in fits]
                try:
                    bridges, joint_info = attach(assembly["parts"],components,trial_fits,joints,views,name,
                                                 constraints,observations["visibility_margins"])
                except ValueError as exc:
                    history[key]={"rejection":str(exc)}
                    continue
                candidates[key]={name:joined([*components,*(m for _,m in bridges)])}
                variants[key]=(factor,joint_info,bridges)
            if not candidates:
                raise ValueError("No fixed-connection hypothesis fits both wrists")
            results,visible=score_objects(views,candidates,[name],margins=observations["visibility_margins"])
            decision=results[name]
            decisions[name]=decision;panels[name]=visible[name]
            decision["winner"]=None
            if "worker_selection" in report:
                order=report["worker_selection"]["order"]
                order.extend(k for k in candidates if k not in order)
            distances={s:distance_transform_edt(~views[s]["masks"][name]) for s in SIDES}
            priority = sorted(worker_order(decision["scores"]), key=lambda key: sum(
                edge["attachment_status"] == "unresolved" for edge in variants[key][1]))
            for label in priority:
                original=decision["identical_meshes"].get(label,label)
                footprint={s:visible[name][s][original] for s in SIDES}
                gates = check_masks(views,name,distances,observations["visibility_margins"],footprint)
                history[label]=dict(exterior=gates)
                if not meets_masks(gates):
                    continue
                try:
                    ext, mat=assemble_material(assembly["parts"], fits, views, topology, {k:v for k,v in cfg.topology.items() if v is not None},variants[label][0],variants[label][1],assembly.get("sealed_cavity_part"),variants[label][2])
                except (ValueError,RuntimeError) as exc:
                    history[label]["rejection"]=str(exc)
                    continue
                _, material_panels = score_objects(views,{"material":{name:mat.surface}},[name])
                footprint = {s:material_panels[name][s]["material"] for s in SIDES}
                final_checks = check_masks(views,name,distances,observations["visibility_margins"],footprint)
                history[label]["material"]=final_checks
                if not meets_masks(final_checks):
                    history[label]["rejection"]="Finished material fails the whole-object silhouettes"
                    continue
                selected[name]=ext;prepared[name]=mat
                row.update(family=mat.diagnostics["assembly"]["shape"],source=label)
                decision["winner"]=label
                break
            if decision["winner"] is None:
                raise ValueError("No assembly met both wrist silhouette and material checks")
        except (ValueError,np.linalg.LinAlgError) as exc:
            row["unresolved"]=str(exc)
        row["assembly_trials"]=history
        if name in decisions:
            selection=report.get("worker_selection",{}).get("objects",{})
            if name in selection:
                selection[name].update(decisions[name])
                selection[name]["topology_rejections"]={k:d["rejection"] for k,d in history.items() if "rejection" in d}
    save_surfaces(root/"selected.npz",selected,frame,backend)
    if decisions:
        write_score_panels(root/"assembly_candidates.png",views,decisions,panels)
    from wrist_reconstruction.render.meshes import write_mesh_views
    from wrist_reconstruction.render.overlays import write_overlay
    aligned={n:selected.get(n,Surface.empty()) for n in prompts}
    report["wrist_iou"]=write_overlay(root/"wrists.png",views,prompts,{"selected":aligned},outline_masks=True)
    write_mesh_views(root)
