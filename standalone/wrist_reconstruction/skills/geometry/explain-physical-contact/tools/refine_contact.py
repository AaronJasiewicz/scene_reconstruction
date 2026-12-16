#!/usr/bin/env python3
"""Test selected physical contact against frozen two-wrist material geometry.

Read the task-bound decision, metric meshes, masks and sensor samples. The solver
checks separated surface pairs and re-estimates eligible shape parameters only
where those pairs are missing. A selected run publishes a new material directory
with the admitted scene and its diagnostics. An empty selection produces no files.
"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from wrist_reconstruction.material.workflow import MaterialScene

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.semantics.instances import capture_info
from wrist_reconstruction.settings import load_settings, use_settings
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._requests import select_requests


def _read_material(case: Path, root: Path, semantics: dict, report: dict, views: dict) -> "MaterialScene":
    """Load the selected material and restore its aperture patches.

    Inputs: matching capture, completed nominal run, frozen semantics, fit report and wrist views.
    Returns: material scene with the original exteriors, shells and aperture annotations.
    """
    from wrist_reconstruction.material.openings import localize
    from wrist_reconstruction.material.shell import HollowMeshGenerator
    from wrist_reconstruction.material.workflow import MaterialScene, topology_specs
    from wrist_reconstruction.surfaces import load_surfaces

    folder = root / report["material_scene"]
    material, frame, _ = load_surfaces(folder / "selected.npz")
    exterior, exterior_frame, _ = load_surfaces(root / "selected.npz")
    material_report = json.loads((folder / "report.json").read_text())
    if frame != exterior_frame or frame != report["frame"] or frame != material_report["frame"]:
        raise ValueError("Material and exterior must share the captured scene frame")
    if "relations" in material_report:
        raise ValueError("Select the original nominal material run to avoid refining a previous correction twice")
    specs, _ = topology_specs(case, semantics)
    reservations = load_surfaces(folder / "reservations.npz")[0] if (folder / "reservations.npz").is_file() else {}
    opened = {}
    for name, row in material_report["objects"].items():
        if (row.get("planning_use") in ("occupancy_only", "exterior_only") or
                (row["type"] == "hollow" and row.get("geometry") not in ("uniform_shell","part_assembly"))):
            if name in material:
                reservations[name] = material.pop(name)
            row.update(geometry="material_unavailable", planning_use="occupancy_only", cavity_access=False)
        elif row.get("geometry") == "part_assembly" and row["type"]=="hollow":
            from dataclasses import replace
            from wrist_reconstruction.surfaces import Surface
            mouths = {}
            for part in row["assembly"]["parts"]:
                start, end = part["exterior_faces"]
                component = Surface(exterior[name].points,exterior[name].faces[start:end])
                for i in part.get("opening_indices", []):
                    spec = dict(specs[name]["openings"][i],direction=row["openings"][i]["direction"])
                    mouth = localize(component,spec,views,material_report["policy"])
                    mouths[i]=replace(mouth,triangles=mouth.triangles+start)
            opened[name]=[mouths[i] for i in range(len(mouths))]
        elif row.get("geometry") == "uniform_shell":
            _, oriented = HollowMeshGenerator.oriented_exterior(exterior[name])
            opened[name] = [localize(oriented, mouth, views, material_report["policy"])
                            for mouth in specs[name]["openings"]]
    return MaterialScene(exterior, material, opened, material_report, views, specs, reservations)


def _observations(cameras: Path, transforms: dict, root: Path, objects: dict, frame: str) -> tuple:
    """Read the saved wrist masks and immutable sensor samples without rerunning reconstruction.

    Inputs: calibrated camera packets, transforms, run folder, semantic records and expected frame.
    Returns: segmented wrist views and raw surfaces, or empty evidence for a run without observations.
    """
    import numpy as np
    from wrist_reconstruction.observation.samples import load_segmented_views
    from wrist_reconstruction.capture import camera_roles
    from wrist_reconstruction.surfaces import load_surfaces

    masks = root / "masks.npz"
    observed = root / "observed.npz"
    if not observed.exists() and not masks.exists():
        return {}, {}
    samples, raw_frame, _ = load_surfaces(observed)
    if frame != raw_frame:
        raise ValueError("Contact evidence and material must share a frame")
    with np.load(masks, allow_pickle=False) as archive:
        prompts = {n: {s: row["views"][s] for s in camera_roles(transforms) if f"{s}/{n}" in archive}
                   for n, row in objects.items()}
    return load_segmented_views(cameras, transforms, prompts, saved_masks=masks), samples


def _apply(selection: dict, fit: dict, state: "MaterialScene", views: dict, raw: dict) -> Callable:
    """Test the selected contacts and attach the outcomes to their exported material.

    Inputs: directed requests, fitted families, material scene, wrist views and measured points.
    Returns: renderer for the contact section. Only admitted geometry updates the supplied material.
    """
    from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._refinement import refine_scene
    from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._sections import write_contacts

    from wrist_reconstruction.material.evidence import supported_samples
    raw = {name: supported_samples(raw[name], state.supports(name))
           for name in selection if name in state.material and name in raw}
    before, previews = state.material.copy(), {}
    alternatives = {name: list(options.items()) for name, options in fit.get("alternative_fits", {}).items()}
    # Reservations constrain motion near unresolved objects; only material can explain contact.
    collision_scene = {**state.reservations, **state.material}
    result = refine_scene(selection, collision_scene, state.exterior, state.opened, state.report["objects"],
                          fit["objects"], alternatives, raw, views, state.specs, state.report["policy"], previews)
    state.material.update({name: collision_scene[name] for name in state.material})
    state.report["relations"] = result
    return partial(write_contacts, before=before, final=state.material, relations=result, previews=previews)


def apply_to_material(case: Path, root: Path, selection: dict, fit: dict, state: "MaterialScene") -> Callable:
    """Run the same selected skill during a fresh reconstruction, using its in-memory materials.

    Inputs: original case, staged run, validated requests, fit report and material scene.
    Returns: renderer for the contact section in the material output directory.
    """
    scene, cameras = case_sources(case)
    semantics = json.loads((root / "semantics.json").read_text())
    views, raw = _observations(cameras, scene["transforms"], root, semantics["objects"], scene["frame"])
    return _apply(selection, fit, state, views, raw)


def refine_contact(case: Path, run: Path, decision: Path, output: Path, *, config: Path | None = None) -> dict:
    """Explain a selected physical relationship in a completed reconstruction.

    Inputs: original RGB-D case, nominal run, capture-bound decision, new output path and optional profile.
    Returns: selection outcomes and material path, or a skip reason. Source artifacts remain available.
    """
    semantics = json.loads((run / "semantics.json").read_text())
    scene, cameras = case_sources(case)
    frozen, _ = capture_info(scene, cameras)
    if semantics.get("capture") != frozen:
        raise ValueError("Saved scene and wrist capture differ")
    selected = select_requests(decision, frozen, semantics["instruction"], semantics["objects"])
    if not selected:
        return {"outcome": "skipped", "reason": "No physically justified contact was selected"}
    fit = json.loads((run / "report.json").read_text())
    if (fit["task"], fit["context"], fit["frame"]) != (scene["task_id"], scene["context_id"], scene["frame"]):
        raise ValueError("Saved fit and capture must share a task, context and frame")
    # Restore the original camera/fit tolerances; allow an explicit experiment to override individual fields.
    from wrist_reconstruction.settings import read_yaml, save_profile
    profile = load_settings(run / fit["settings"], read_yaml(config) if config else None)
    if not profile.relations.enabled:
        return {"outcome": "skipped", "reason": "Contact refinement disabled in the effective profile"}
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    from wrist_reconstruction.material.workflow import write_material_scene
    from wrist_reconstruction.observation.uncertainty import use_depth_profile
    depth_path = run / "depth_uncertainty.json"
    with use_settings(profile), use_depth_profile(json.loads(depth_path.read_text()) if depth_path.exists() else None):
        views, raw = _observations(cameras, scene["transforms"], run, semantics["objects"], scene["frame"])
        if not views:
            from wrist_reconstruction.capture import camera_roles
            from wrist_reconstruction.rgbd import load_view
            views = {s: load_view(cameras/s, scene["transforms"][s]) for s in camera_roles(scene["transforms"])}
        state = _read_material(case, run, semantics, fit, views)
        render = _apply(selected, fit, state, views, raw)
        output.parent.mkdir(parents=True, exist_ok=True)
        state.report["settings"] = save_profile(profile, output)
        write_material_scene(output, state, render)
    return {"material": str(output), "subjects": {name: row["outcome"]
            for name, row in state.report["relations"]["subjects"].items()}}


def _parser() -> argparse.ArgumentParser:
    """Build the public CLI. Inputs: none. Returns: a parser with explicit input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Original calibrated wrist capture")
    parser.add_argument("run", type=Path, help="Completed nominal reconstruction")
    parser.add_argument("decision", type=Path, help="Reviewed physical-contact hypotheses")
    parser.add_argument("output", type=Path, help="Fresh material output directory")
    parser.add_argument("--config", type=Path, help="Overrides to the saved run's profile")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one selected operation. Inputs: CLI arguments. Returns: zero on completion or skip, two on input error."""
    args = _parser().parse_args(argv)
    try:
        result = refine_contact(args.case, args.run, args.decision, args.output, config=args.config)
    except (ValueError, KeyError, OSError) as exc:
        print(f"Contact refinement: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
