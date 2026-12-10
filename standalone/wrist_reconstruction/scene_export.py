"""Publish the selected material and a compact, capture-bound observation record per entity."""
import json

import numpy as np
import pyvista as pv

from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.rgbd import load_view
from wrist_reconstruction.surfaces import Surface, load_surfaces
from wrist_reconstruction.render.meshes import render_material_views
from wrist_reconstruction.render.cross_wrist import write_cross_wrist


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def publish_scene(root, scene, decisions, report, material, cameras):
    """Read back material surfaces, reconcile the requested IDs and publish scene-relative references."""
    objects = decisions["objects"]
    meshes, frame, _ = load_surfaces(root / "topology/selected.npz")
    if frame != scene["frame"] or meshes.keys() - objects.keys() or material["objects"].keys() != objects.keys():
        raise ValueError("Material and semantic inventory or capture frame disagree")
    views = {side: load_view(cameras / side, scene["transforms"][side]) for side in SIDES}
    masks = {s: {} for s in SIDES}
    if (root / "masks.npz").exists():
        with np.load(root / "masks.npz", allow_pickle=False) as archive:
            for side in SIDES:
                masks[side] = {n: archive[f"{side}/{n}"] for n in objects if f"{side}/{n}" in archive}
    cloud = load_surfaces(root / "observed.npz")[0] if (root / "observed.npz").exists() else {}
    (root / "objects").mkdir()
    (root / "meshes").mkdir()
    rows = []
    exported = {}
    for index, (name, spec) in enumerate(objects.items(), start=1):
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
        for side in SIDES:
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
        if valid:
            path = f"meshes/{index}.ply"
            faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
            pv.PolyData(mesh.points, faces).save(root / path, recompute_normals=False)
            check = pv.read(root / path)
            if check.n_cells != len(mesh.faces) or check.n_points != len(mesh.points):
                raise ValueError(f"{name}: written material mesh failed read-back")
            exported[name] = Surface(check.points, check.faces.reshape(-1, 4)[:, 1:])
            item["mesh_ref"] = path
            if "assembly" in topology:
                item["geometry"] = topology["assembly"]
        else:
            item["failure"] = topology.get("reason") or report["objects"][name].get("exterior_fit_note") or "Material design unverified"
        object_path = f"objects/{index}.json"
        write_json(root / object_path, item)
        status = "material" if valid else "missing_material"
        for joint in item.get("geometry", {}).get("joints", []):
            if joint.get("attachment_status") == "unresolved" or joint.get("axis_status") == "unlocalized":
                status = "partial_material"
        rows.append([name, object_path, status])
    status = "complete" if rows and all(row[2] == "material" for row in rows) else "partial"
    write_json(root / "scene.json", {"task_id": scene["task_id"], "context_id": scene["context_id"],
               "frame": frame, "units": "m", "capture_ref":"semantics.json#/capture",
               "transforms": {side: scene["transforms"][side] for side in SIDES}, "status":status,
               "entities":{"columns":["entity_id","object_ref","result"], "rows":rows}})
    if exported:
        sheet = root / "topology/meshes.png"
        same = (sheet.is_file() and list(exported) == list(meshes) and all(
            np.array_equal(m.points, meshes[n].points) and np.array_equal(m.faces, meshes[n].faces)
            for n,m in exported.items()))
        render_material_views(root, exported, frame, scene_file="diagnostic_scene.png",
                              individuals=not same, individuals_file="exported_meshes.png")
        if same:
            (root / "exported_meshes.png").hardlink_to(sheet)
    if objects:
        write_cross_wrist(root / "cross_wrist.png", views, masks, cloud, objects)
    from wrist_reconstruction.review_index import write_review_index
    write_review_index(root, status)
    return status
