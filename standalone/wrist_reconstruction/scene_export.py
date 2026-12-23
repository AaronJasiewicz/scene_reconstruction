"""Publish the selected material and a compact, capture-bound observation record per entity."""
import json

import numpy as np
import pyvista as pv

from wrist_reconstruction.diagnostics import review as render_review
from wrist_reconstruction.capture import camera_roles
from wrist_reconstruction.rgbd import load_view
from wrist_reconstruction.surfaces import Surface, load_surfaces
from wrist_reconstruction.render.meshes import render_material_views
from wrist_reconstruction.render.cross_wrist import write_cross_wrist


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_export_views(root, scene, objects, cameras):
    """Use the same original packets and saved masks for publication and offline reprojection."""
    mask_path = root / "masks.npz"
    context = {}
    masks = {s: {} for s in camera_roles(scene["transforms"])}
    has_assembly = any(spec.get("assembly") for spec in objects.values())
    if mask_path.is_file():
        with np.load(mask_path, allow_pickle=False) as archive:
            for key in archive.files:
                side, _, name = key.partition("/")
                if side not in masks or not name or name == "capture_key":
                    continue
                if name in objects:
                    masks[side][name] = archive[key]
                if has_assembly:
                    prompt = objects.get(name,{}).get("views",{}).get(side,{})
                    context.setdefault(name,{})[side] = prompt if isinstance(prompt,dict) else {}
    if has_assembly and mask_path.is_file():
        # Include the full saved scene for depth ordering on a subset replay.
        from wrist_reconstruction.observation.samples import load_segmented_views
        views = load_segmented_views(cameras,scene["transforms"],context,saved_masks=mask_path)
    else:
        views = {s:dict(load_view(cameras/s, scene["transforms"][s]),masks=masks[s]) for s in masks}
    return views, masks


def publish_scene(root, scene, decisions, report, material, cameras):
    """Read back material surfaces, reconcile the requested IDs and publish scene-relative references."""
    objects = decisions["objects"]
    meshes, frame, _ = load_surfaces(root / "topology/selected.npz")
    if frame != scene["frame"] or meshes.keys() - objects.keys() or material["objects"].keys() != objects.keys():
        raise ValueError("Material and semantic inventory or capture frame disagree")
    views, masks = read_export_views(root, scene, objects, cameras)
    cloud = load_surfaces(root / "observed.npz")[0] if (root / "observed.npz").exists() else {}
    (root / "objects").mkdir()
    (root / "meshes").mkdir()
    rows = []
    hierarchical = "hierarchical_search" in report
    if hierarchical:
        from wrist_reconstruction.hierarchy.contract import attributes
        from wrist_reconstruction.hierarchy.handoff import read
        scene_receipt = read(root, "hierarchy/03_scene.json", "scene")
        parent = scene_receipt["parent"]
        if scene_receipt["version"] == 4:
            parent = read(root, parent, "assembly_repair")["parent"]
        ownership = read(root, parent, "objects")["ownership"]
    exported = {}
    evidence_arrays = {}

    def publish_owner(index, name, spec):
        topology = material["objects"][name]
        kind = topology["type"]
        # The legacy solid fallback is an occupancy assumption, not a confirmed material decision.
        if kind == "hollow":
            declared = spec.get("topology", {})
            opening_count = len(declared["openings"]) if "openings" in declared else topology.get("through_openings")
            if declared.get("type") == "sealed_hollow":
                opening_count = 0
            kind = "sealed_hollow" if opening_count == 0 else "open_hollow"
        wrist_rows = {}
        for side in views:
            view = spec["views"][side]
            mask = masks[side].get(name)
            if isinstance(view, dict):
                state = view.get("visibility", "localized")
                mask_pixels = int(mask.sum()) if mask is not None else 0
                measured = int(np.count_nonzero(mask & (views[side]["depth"] > 0))) if mask_pixels else 0
                wrist_rows[side] = [state, mask_pixels, measured]
            else:
                wrist_rows[side] = [view or "legacy_unlocalized"]
        escaped = name.replace("~", "~0").replace("/", "~1")
        item = {"entity_id": name, "design": kind, "observations": wrist_rows,
                "annotation_ref": f"semantics.json#/objects/{escaped}"}
        if hierarchical:
            contract = attributes(spec)
            item["representation"] = contract["representation"]
            if contract["design"] != kind:
                raise ValueError(f"{name}: fitted material changed the declared topology")
        if "relevance" in spec:
            item["relevance"] = spec["relevance"]
        mesh = meshes.get(name)
        valid = mesh is not None and len(mesh.faces) > 0 and np.isfinite(mesh.points).all()
        valid = valid and topology["classification_source"] != "occupied_material_assumption"
        if valid and topology["geometry"] == "part_assembly":
            valid = (topology.get("through_openings") == (0 if kind == "solid" else opening_count)
                     and bool(topology.get("cavity_access")) == (kind == "open_hollow"))
        elif valid and kind != "solid":
            valid = (topology.get("geometry") == "uniform_shell" and topology.get("through_openings") == opening_count
                     and bool(topology.get("cavity_access")) == (kind == "open_hollow"))
        elif valid:
            valid = topology["geometry"] == "occupied_exterior"
        composition = report["objects"].get(name,{}).get("composition",{})
        if valid and composition.get("selection") == "selected":
            item["composition_ref"] = f"report.json#/objects/{escaped}/composition"
        if valid:
            path = f"meshes/{index}.ply"
            faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
            pv.PolyData(mesh.points, faces).save(root / path, recompute_normals=False)
            check = pv.read(root / path)
            if check.n_cells != len(mesh.faces) or check.n_points != len(mesh.points):
                raise ValueError(f"{name}: written material mesh failed read-back")
            exported[name] = Surface(check.points, check.faces.reshape(-1, 4)[:, 1:])
            item["mesh_ref"] = path
            if spec.get("assembly"):
                from wrist_reconstruction.assembly.evidence import prepare_evidence, vertex_evidence
                eyes = prepare_evidence(views,name,report["observations"]["visibility_margins"])
                evidence_arrays[str(index)] = vertex_evidence(eyes,exported[name],tuple(views))
                item["depth_evidence_ref"] = f"compound_evidence.npz#{index}"
            if "assembly" in topology:
                item["geometry"] = topology["assembly"]
        else:
            item["failure"] = topology.get("reason") or report["objects"][name].get("exterior_fit_note") or "Material design unverified"
        object_path = f"objects/{index}.json"
        status = "material" if valid else "missing_material"
        if "composition_ref" in item and (composition.get("unverified_attachment") or
                                          composition["connected_regions"] > 1 or len(composition["localized_wrists"]) < 2):
            status = "partial_material"
        for joint in item.get("geometry", {}).get("joints", []):
            if joint.get("attachment_status") == "unresolved" or joint.get("axis_status") == "unlocalized":
                status = "partial_material"
        if "connectivity" in spec:
            label = spec["connectivity"]
            item["connectivity"] = {"expected":label,"result":"missing_material" if hierarchical else "unresolved"}
            if valid:
                if label == "continuous":
                    if "assembly" in topology:
                        from wrist_reconstruction.assembly.connectivity import assembly_groups
                        groups = assembly_groups(exported[name], topology["assembly"])
                    elif kind == "sealed_hollow" and topology["geometry"] == "uniform_shell":
                        # Both surface skins bound a single admitted shell.
                        groups = 1
                    elif hierarchical:
                        from wrist_reconstruction.assembly.material import shell_groups
                        groups = shell_groups(exported[name])
                    else:
                        groups = int(check.connectivity().cell_data["RegionId"].max()) + 1
                    item["connectivity"]["material_groups"] = groups
                    if groups != 1:
                        status = "partial_material"
                elif item.get("geometry", {}).get("shape") != "articulated":
                    status = "partial_material"
                if status=="material":
                    item["connectivity"]["result"]="satisfied"
        if hierarchical:
            problems = []
            if not valid:
                problems.append(item["failure"])
            elif spec.get("connectivity")=="continuous" and item["connectivity"].get("material_groups") != 1:
                problems.append("disconnected_material")
            if valid:
                for issue in report.get("observations", {}).get("issues", []):
                    if issue.get("owner",name) == name and issue["stage"] not in problems:
                        problems.append(issue["stage"])
                if topology.get("support_error"):
                    problems.append("support_measurement_failed")
                if topology.get("opening_conflicts"):
                    problems.append("opening_landmark_obstructed")
                joints = item.get("geometry",{}).get("joints",[])
                from wrist_reconstruction.semantics.connectivity import captured_pose_only
                if captured_pose_only(spec):
                    item["motion_scope"] = "captured_pose_only"
                    problems.append("unsupported_joint")
                elif any(j.get("axis_status")=="unlocalized" or j.get("attachment_status")=="unresolved" for j in joints):
                    problems.append("unsupported_joint")
                assembly = spec.get("assembly") or {}
                if assembly.get("parts"):
                    declared = {p["id"]:p["shape"] for p in assembly["parts"]}
                    actual = {p["id"]:p["shape"] for p in item.get("geometry",{}).get("parts",[])}
                    edges = lambda seq: {(j["parent"],j["child"],j["type"]) for j in seq}
                    if declared!=actual or edges(assembly["joints"])!=edges(joints):
                        problems.append("declared_parts_or_joints_missing")
                if (report["objects"][name].get("parts_without_owned_material") or
                        any(not isinstance(c,str) for c in ownership[name]["parts"].values())):
                    problems.append("part_without_metric_support")
                if status=="partial_material" and not problems:
                    problems.append("insufficient_attachment_evidence")
                status="partial_material" if problems else "material"
            if problems:
                item["admission_issues"] = problems
            item["planning_use"] = "material_geometry" if status=="material" else "inspection_only"
            if valid:
                item["connectivity"]["result"] = ("disconnected" if "disconnected_material" in problems else
                    "unsupported_joint" if any(p in problems for p in ("unsupported_joint","declared_parts_or_joints_missing"))
                    else "satisfied")
        write_json(root / object_path, item)
        return [name, object_path, status]

    for index, (name, spec) in enumerate(objects.items(), start=1):
        try:
            row = publish_owner(index, name, spec)
        except Exception as exc:
            if not hierarchical:
                raise
            # A local read-back or metadata failure cannot publish an unverified PLY.
            # Keep its bytes as diagnostics and visit every remaining owner.
            exported.pop(name, None)
            evidence_arrays.pop(str(index), None)
            path = root / f"meshes/{index}.ply"
            if path.exists():
                path.rename(path.with_suffix(".unverified"))
            reason = f"{type(exc).__name__}: {exc}"
            ref = f"objects/{index}.json"
            write_json(root/ref, dict(entity_id=name, design=spec["topology"]["type"],
                                       representation=spec["representation"], failure=reason,
                                       connectivity=dict(expected=spec["connectivity"],result="missing_material"),
                                       admission_issues=["owner_export_failed"], planning_use="inspection_only"))
            row = [name, ref, "missing_material"]
        rows.append(row)
    if evidence_arrays:
        from wrist_reconstruction.assembly.evidence import EVIDENCE_BITS
        np.savez_compressed(root/"compound_evidence.npz",wrists=np.asarray(tuple(views)),
                            bits=np.asarray(EVIDENCE_BITS),**evidence_arrays)
    withheld = decisions.get("withheld_observations", [])
    status = "complete" if rows and not withheld and all(row[2] == "material" for row in rows) else "partial"
    write_json(root / "scene.json", {"task_id": scene["task_id"], "context_id": scene["context_id"],
               "frame": frame, "units": "m", "capture_ref":"semantics.json#/capture",
               "transforms": {side: scene["transforms"][side] for side in views}, "status":status,
               **({"withheld_observations": withheld} if withheld else {}),
               "entities":{"columns":["entity_id","object_ref","result"], "rows":rows}})
    if exported:
        sheet = root / "topology/meshes.png"
        same = (sheet.is_file() and list(exported) == list(meshes) and all(
            np.array_equal(m.points, meshes[n].points) and np.array_equal(m.faces, meshes[n].faces)
            for n,m in exported.items()))
        render_review(render_material_views, root, exported, frame, scene_file="diagnostic_scene.png",
                              individuals=not same, individuals_file="exported_meshes.png")
        if same:
            render_review((root / "exported_meshes.png").hardlink_to, sheet)
    if objects:
        render_review(write_cross_wrist, root / "cross_wrist.png", views, masks, cloud, objects)
    if "hierarchical_search" in report:
        from wrist_reconstruction.hierarchy.verification import verify_export
        verify_export(root,exported,views,masks,report["observations"].get("visibility_margins"),status)
        status = json.loads((root/"scene.json").read_text())["status"]
    from wrist_reconstruction.review_index import write_review_index
    render_review(write_review_index, root, status)
    return status
