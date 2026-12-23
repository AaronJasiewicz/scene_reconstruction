"""Apply captured topology decisions after exterior fitting and preserve the original mesh archive."""
import json
from dataclasses import dataclass, field
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from wrist_reconstruction.diagnostics import review as render_review
from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.semantics.instances import capture_info
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import load_view
from wrist_reconstruction.capture import camera_roles
from wrist_reconstruction.surfaces import load_surfaces, save_surfaces
from wrist_reconstruction.render.meshes import write_mesh_views
from wrist_reconstruction.render.overlays import COLORS
from wrist_reconstruction.semantics.topology import material_spec, topology_decisions
from wrist_reconstruction.material.envelope import observation_envelope
from wrist_reconstruction.material.admission import construct_material
from wrist_reconstruction.render.material import write_openings, write_sections


@dataclass
class MaterialScene:
    """One capture's exterior, occupied material and localized aperture geometry."""
    exterior: dict
    material: dict
    opened: dict
    report: dict
    views: dict
    specs: dict
    reservations: dict = field(default_factory=dict)
    support_cache: dict = field(default_factory=dict)

    def supports(self, name):
        """Cache the pixel attribution for this exact mesh; recompute after a contact refinement."""
        from wrist_reconstruction.material.evidence import pixel_support
        mesh = self.material[name]
        entry = self.support_cache.get(name)
        if entry is None or entry[0] is not mesh:
            masks, counts = pixel_support(name, mesh, self.views)
            self.support_cache[name] = mesh, masks
            self.report["objects"][name]["depth_pixels"] = counts
        return self.support_cache[name][1]


def topology_specs(case, semantic, hypotheses=None):
    """Resolve the capture-bound topology annotations used for the exterior."""
    frozen = semantic["capture"]
    _, specs = topology_decisions(semantic["objects"])
    for key, spec in list(specs.items()):
        if spec.get("type") in ("open_hollow", "sealed_hollow", "hollow"):
            specs[key] = material_spec(spec, semantic["objects"][key].get("views", {}), legacy=True)
    sources = {key: semantic["origin"] for key in specs}
    # Original replays can predate topology. A capture-bound annotation supplies missing decisions.
    annotation_path = Path(hypotheses) if hypotheses is not None else Path(case)/"topology.json"
    if hypotheses is not None or annotation_path.is_file():
        saved = json.loads(annotation_path.read_text())
        if saved["capture"] != frozen:
            raise ValueError("Topology hypotheses belong to a different capture")
        if hypotheses is not None and set(saved["objects"])-set(semantic["objects"]):
            raise ValueError("Topology file contains instances outside these semantics")
        for key, spec in saved["objects"].items():
            if key not in semantic["objects"]:
                continue
            if spec.get("type") in ("open_hollow", "sealed_hollow", "hollow"):
                spec = material_spec(spec, semantic["objects"][key].get("views", {}), legacy=True)
            current = specs.get(key)
            binary = isinstance(current,dict) and current.get("type") in ("solid","hollow")
            if hypotheses is not None and binary and (spec.get("type") != current["type"] or len(spec.get("openings", [])) != len(current.get("openings", []))):
                raise ValueError(f"{key}: supplied topology contradicts the captured semantic decision")
            if key in semantic["objects"] and (hypotheses is not None or not binary):
                specs[key], sources[key] = spec, saved["source"]
    return specs, sources


def shell_scene(case, exterior_dir, output, *, hypotheses=None, postprocess=None, prepared=None):
    """Replay one exterior and its capture-bound aperture hypotheses into a new material scene."""
    exterior_dir, output = Path(exterior_dir), Path(output)
    if output.exists():
        raise FileExistsError(output)
    scene, cameras = case_sources(Path(case))
    frozen,_ = capture_info(scene,cameras)
    semantic = json.loads((exterior_dir/"semantics.json").read_text())
    if semantic["capture"] != frozen:
        raise ValueError("Exterior and wrist images belong to different captures")
    specs, sources = topology_specs(case, semantic, hypotheses)
    exterior, frame, _ = load_surfaces(exterior_dir/"selected.npz")
    if frame != scene["frame"]:
        raise ValueError("Exterior mesh and opening directions must use the same frame")
    policy = {k: v for k, v in settings().topology.items() if v is not None}
    if (exterior_dir/"masks.npz").is_file():
        from wrist_reconstruction.observation.samples import load_segmented_views
        with np.load(exterior_dir/"masks.npz", allow_pickle=False) as archive:
            prompts = {n: {s: row["views"][s] for s in camera_roles(scene["transforms"]) if f"{s}/{n}" in archive}
                       for n, row in semantic["objects"].items()}
        views = load_segmented_views(cameras, scene["transforms"], prompts, saved_masks=exterior_dir/"masks.npz")
    else:
        views = {side:load_view(cameras/side,scene["transforms"][side]) for side in camera_roles(scene["transforms"])}
    prepared = prepared or {}
    report = {"task":scene["task_id"],"frame":frame,"policy":policy,"objects":{}}
    material, opened, reservations = {}, {}, {}
    observations = {}
    names = list(dict.fromkeys([*exterior,*semantic["objects"]]))
    if any(n not in exterior or not len(exterior[n].faces) for n in names) and (exterior_dir/"observed.npz").is_file():
        observations, observed_frame, _ = load_surfaces(exterior_dir/"observed.npz")
        if observed_frame != frame:
            raise ValueError("Exterior and measured samples use different frames")
    for name in names:
        spec = specs.get(name)
        binary = isinstance(spec,dict) and spec.get("type") in ("solid","hollow")
        kind = spec["type"] if binary else "solid"
        record = report["objects"][name] = {
            "type":kind, "classification_source":sources[name] if binary else "occupied_material_assumption",
            "geometry":"material_unavailable", "cavity_access":False}
        if name not in exterior or not len(exterior[name].faces):
            mesh, basis = observation_envelope(observations.get(name), semantic["objects"].get(name,{}),
                                                views, policy["voxel_mm"])
            record["reservation"] = basis
            record["reason"] = "No admissible fitted exterior"
            record["planning_use"] = "occupancy_only"
            if mesh is None:
                annotations = semantic["objects"].get(name, {}).get("views", {})
                boxes = {s:v["box"] for s,v in annotations.items() if s in views and isinstance(v, dict)}
                record["native_pixel_boxes"] = boxes or {
                    s:[0,0,v["depth"].shape[1]-1,v["depth"].shape[0]-1] for s,v in views.items()}
            else:
                reservations[name] = mesh
            continue
        try:
            fit = prepared.get(name) or construct_material(exterior[name], spec if binary else {"type":kind}, views, policy)
        except Exception as exc:
            reservations[name] = exterior[name]
            record.update(reservation="fitted_exterior", reason=str(exc), planning_use="occupancy_only")
            continue
        material[name] = fit.surface
        record.update(fit.diagnostics)
        if kind == "hollow":
            opened[name] = fit.apertures

    state = MaterialScene(exterior, material, opened, report, views, specs, reservations)
    render_extra = postprocess(state) if postprocess is not None else None
    write_material_scene(output, state, render_extra)
    return report


def write_material_scene(output, state, render_extra=None):
    """Publish material and its matching views together in a fresh directory."""
    if output.exists():
        raise FileExistsError(output)
    names = list(dict.fromkeys([*state.exterior, *state.report["objects"]]))
    palette = {name:COLORS[i % len(COLORS)] for i,name in enumerate(names)}
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest=Path(temp)/"material"
        dest.mkdir()
        save_surfaces(dest/"selected.npz", state.material, state.report["frame"], "material_shell")
        if state.reservations:
            save_surfaces(dest/"reservations.npz", state.reservations, state.report["frame"], "occupancy_only")
        support = {}
        for name in state.material:
            try:
                support.update({f"{side}/{name}": mask for side, mask in state.supports(name).items()})
            except Exception as exc:
                state.report["objects"][name]["support_error"] = f"{type(exc).__name__}: {exc}"
        if support:
            np.savez_compressed(dest/"material_support.npz", **support)
        (dest/"report.json").write_text(json.dumps(state.report,indent=2,allow_nan=False)+"\n")
        render_review(write_mesh_views, dest)
        if render_extra is not None:
            render_extra(dest)
        if state.opened:
            render_review(write_sections, dest/"sections.png",state.exterior,state.material,state.opened,palette)
        if any(state.opened.values()):
            render_review(write_openings, dest/"openings.png",state.views,state.exterior,state.opened,palette,state.specs)
        dest.rename(output)
