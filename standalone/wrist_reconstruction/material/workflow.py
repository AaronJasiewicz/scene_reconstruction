"""Apply captured topology decisions after exterior fitting and preserve the original mesh archive."""
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.semantics.instances import capture_info
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import load_view
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.surfaces import load_surfaces, save_surfaces
from wrist_reconstruction.render.meshes import write_mesh_views
from wrist_reconstruction.render.overlays import COLORS
from wrist_reconstruction.semantics.topology import topology_decisions
from wrist_reconstruction.material.envelope import observation_envelope
from wrist_reconstruction.material.shell import HollowMeshGenerator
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


def topology_specs(case, semantic, hypotheses=None):
    """Resolve the capture-bound topology annotations used for the exterior."""
    frozen = semantic["capture"]
    _, specs = topology_decisions(semantic["objects"])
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
            current = specs.get(key)
            binary = isinstance(current,dict) and current.get("type") in ("solid","hollow")
            if key in semantic["objects"] and (hypotheses is not None or not binary):
                specs[key], sources[key] = spec, saved["source"]
    return specs, sources


def shell_scene(case, exterior_dir, output, *, hypotheses=None, postprocess=None):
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
    views = {side:load_view(cameras/side,scene["transforms"][side]) for side in SIDES}
    policy = {k: v for k, v in settings().topology.items() if v is not None}
    generator = HollowMeshGenerator(policy)
    report = {"task":scene["task_id"],"frame":frame,"policy":policy,"objects":{}}
    material, opened = {}, {}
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
            "geometry":"occupied_exterior", "cavity_access":False}
        if name not in exterior or not len(exterior[name].faces):
            mesh, basis = observation_envelope(observations.get(name), semantic["objects"].get(name,{}),
                                                views, policy["voxel_mm"])
            record["geometry"] = basis
            record["planning_use"] = "occupancy_only"
            if mesh is None:
                annotations = semantic["objects"].get(name, {}).get("views", {})
                boxes = {s:v["box"] for s,v in annotations.items() if s in views and v}
                record["native_pixel_boxes"] = boxes or {
                    s:[0,0,v["depth"].shape[1]-1,v["depth"].shape[0]-1] for s,v in views.items()}
            else:
                material[name] = mesh
            continue
        material[name] = exterior[name]
        if kind == "solid":
            continue
        try:
            if (not isinstance(spec.get("openings"),list)
                or spec.get("wall_thickness_type","approximately_uniform") != "approximately_uniform"):
                raise ValueError("A uniform shell requires annotated mouths or an explicitly sealed interior")
            bottom = spec.get("closed_bottom")
            if "closed_bottom" in spec and type(bottom) is not bool:
                raise ValueError("closed_bottom must be a boolean")
            surface, apertures, info = generator.generate(exterior[name], spec["openings"], views, closed_bottom=bottom)
            record.update(info, geometry="uniform_shell", cavity_access=bool(apertures))
            record["openings"] = [dict(region=a.region, direction=a.normal.round(5).tolist(),
                                       center_m=a.center.round(6).tolist(), patch_area_mm2=round(a.area*1e6,2),
                                       pixels=a.pixels, anchor_gap_px=a.errors,
                                       **({} if a.pixels else {"localization":"unique_directional_cap_assumption"})) for a in apertures]
            if bottom is not None:
                record["closed_bottom"] = bottom
            opened[name] = apertures
            material[name] = surface
        except ValueError as exc:
            record["envelope_reason"] = str(exc)
            record["planning_use"] = "exterior_only"

    state = MaterialScene(exterior, material, opened, report, views, specs)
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
        (dest/"report.json").write_text(json.dumps(state.report,indent=2,allow_nan=False)+"\n")
        write_mesh_views(dest)
        if render_extra is not None:
            render_extra(dest)
        if state.opened:
            write_sections(dest/"sections.png",state.exterior,state.material,state.opened,palette)
        if any(state.opened.values()):
            write_openings(dest/"openings.png",state.views,state.exterior,state.opened,palette,state.specs)
        dest.rename(output)
