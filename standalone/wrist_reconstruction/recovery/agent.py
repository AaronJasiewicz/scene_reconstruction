"""One forward-only recovery pass. The primary export is already closed and immutable."""
import json
from time import monotonic

import numpy as np

from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.diagnostics import review, collect_reviews
from wrist_reconstruction.hierarchy.handoff import digest_file, write_json
from wrist_reconstruction.observation.build import _configured_margins
from wrist_reconstruction.semantics.instances import capture_info
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface, load_surfaces
from .reader import read_once


def read(path):
    return json.loads(path.read_text())


def blocked(scene, decisions, reason):
    """Only explicit absence is actionable. A weak score or a review flag is never a trigger."""
    known = decisions.get("objects", {})
    states = {n:s for n, _, s in scene.get("entities", {}).get("rows", [])}
    targets = {n:dict(observation=row, reason=reason or "missing_material") for n,row in known.items()
               if states.get(n, "missing_material") == "missing_material"}
    for issue in decisions.get("withheld_observations", []):
        row = issue.get("observation")
        name = row.get("id") if isinstance(row, dict) else None
        if isinstance(name, str) and name and name not in known and name not in states:
            targets[name] = dict(observation=row, reason=issue["reason"])
    return targets


def read_ply(path):
    import pyvista as pv
    mesh = pv.read(path)
    if not mesh.n_cells or not mesh.is_all_triangles or not np.isfinite(mesh.points).all():
        raise ValueError("Invalid inspection mesh")
    return Surface(mesh.points.copy(), mesh.faces.reshape(-1,4)[:,1:].copy())


def supplement_masks(args, cameras, scene, views, owners, issues):
    """Only segment absent masks. An existing witness cannot be replaced by a repair."""
    prompts = {n:{s:p for s,p in row["views"].items() if isinstance(p,dict) and n not in views[s]["masks"]}
               for n,row in owners.items()}
    prompts = {n:p for n,p in prompts.items() if p}
    if not prompts:
        return
    from wrist_reconstruction.observation.build import _segment_instances
    from wrist_reconstruction.observation.mobilesam import load_predictor, segment
    predictor = load_predictor(args.checkpoint, args.device)
    extra = _segment_instances(cameras, scene, prompts, predictor, segment, issues)
    for side, view in views.items():
        view["masks"].update(extra[side]["masks"])


def reconstruct_missing(args, source, directory, decisions, primary, targets, ledger, retained):
    from wrist_reconstruction.scene_export import read_export_views
    from wrist_reconstruction.material.shell import as_poly
    from wrist_reconstruction.observation.samples import save_masks
    from wrist_reconstruction.hierarchy.verification import wrist_measurements, draw_verification
    from wrist_reconstruction.render.meshes import render_material_views
    from .fit import fit_missing

    scene, cameras = case_sources(args.case)
    capture, sizes = capture_info(scene, cameras)
    if capture != decisions["capture"]:
        raise ValueError("Changed capture identity")
    ledger.update(capture=capture, frame=scene["frame"], units="m")
    inventory = decisions.get("objects", {})
    views, _ = read_export_views(source, scene, inventory, cameras)
    report = read(source/"report.json") if (source/"report.json").is_file() else {}
    margins = report.get("observations", {}).get("visibility_margins") or _configured_margins(views)
    if not margins or set(margins) != set(sizes):
        raise ValueError("Missing camera uncertainty records")
    for name, row in targets.items():
        detail = report.get("objects", {}).get(name, {})
        row["fit_note"] = detail.get("exterior_fit_note", detail.get("unresolved"))
    write_json(directory/"request.json", dict(capture=capture, targets=targets))
    # No extra model request during an explicit offline replay.
    owners = {n:inventory[n] for n in targets if n in inventory}
    if not args.semantics and settings().recovery.read_images:
        event = ledger["reader"] = dict(model=args.model)
        try:
            owners.update(read_once(args, directory, cameras, capture, sizes, margins, targets, event))
        except Exception as exc:
            event["error"] = f"{type(exc).__name__}: {exc}"
    ledger["objects"] = {n:dict(status="missing_material", reason="No validated recovery evidence")
                         for n in targets}
    for name, row in owners.items():
        ledger["objects"][name] = dict(status="missing_material", observation=row)
    try:
        supplement_masks(args, cameras, scene, views, owners, ledger["issues"])
    except Exception as exc:
        ledger["issues"].append(dict(stage="supplement_masks", reason=str(exc)))
    save_masks(directory/"masks.npz", views)
    clouds = {}
    if (source/"observed.npz").is_file():
        clouds, frame, _ = load_surfaces(source/"observed.npz")
        if frame != scene["frame"]:
            raise ValueError("Observation frame mismatch")
    meshes = {}
    # Use only the admitted file references and validated scene frame for context.
    for name, ref, status in primary.get("entities", {}).get("rows", []):
        if status != "missing_material":
            path = source/read(source/ref)["mesh_ref"]
            meshes[name] = read_ply(path)
            ledger["meshes"][name] = dict(path=str(path.relative_to(args.output)),
                                           sha256=digest_file(path), source="primary")
    fit_views = views
    if getattr(args, "fit_depth", "measured") == "stereo_only":
        fit_views = {s:dict(view, depth=np.zeros_like(view["depth"])) for s,view in views.items()}
    peers = [as_poly(m) for m in meshes.values()]
    for index,(name, owner) in enumerate(owners.items(), 1):
        start = monotonic()
        entry = ledger["objects"][name]
        try:
            mesh = fit_missing(name, owner, fit_views, margins, clouds.get(name, Surface.empty()),
                               entry, peers, retained.get(name))
            path = directory/f"{index}.ply"
            as_poly(mesh).save(path, recompute_normals=False)
            check = read_ply(path)
            if len(check.faces) != len(mesh.faces) or len(check.points) != len(mesh.points):
                raise ValueError("Recovery mesh read-back mismatch")
            ledger["meshes"][name] = dict(path=str(path.relative_to(args.output)),
                                           sha256=digest_file(path), source="inferred")
            meshes[name] = check
            entry["status"] = "inspection_only"
        except Exception as exc:
            entry["reason"] = f"{type(exc).__name__}: {exc}"
        entry["seconds"] = round(monotonic()-start, 3)
    if not any(row["source"]=="inferred" for row in ledger["meshes"].values()):
        return
    ordered = list(dict.fromkeys([*inventory, *owners]))
    meshes = {n:meshes[n] for n in ordered if n in meshes}
    layers = {s:v["image"].copy() for s,v in views.items()}
    ledger["verification"] = wrist_measurements(list(meshes), meshes, views, margins, layers)
    review(render_material_views, args.output, meshes, scene["frame"],
           scene_file="12_inspection_scene.png", individuals_file="13_inspection_meshes.png")
    review(draw_verification, args.output/"14_inspection_reprojection.png", layers, list(meshes))


def attempt(args, source=None, *, retained=None):
    """Called once by the CLI after normal publication, never from a worker or a constructor."""
    root = args.output
    interrupted = source is not None
    source = source or root
    primary = read(source/"scene.json") if (source/"scene.json").is_file() else {}
    failure = read(source/"failure.json") if interrupted else {}
    if (source/"semantics.json").is_file():
        decisions = read(source/"semantics.json")
    elif (source/"rejected_observations.json").is_file():
        rejected = read(source/"rejected_observations.json")
        decisions = dict(capture=rejected["capture"], withheld_observations=[
            dict(observation=row, reason=failure["reason"]) for row in rejected["response"]["objects"] or []])
    elif failure.get("failing_phase") == "visual_reader" and not args.semantics:
        scene, cameras = case_sources(args.case)
        decisions = dict(capture=capture_info(scene, cameras)[0])
    else:
        return
    # A late export/audit failure must not trigger re-fitting of owners with
    # already-written meshes, even if the primary scene index was interrupted.
    if interrupted and (source/"objects").is_dir():
        rows = []
        for i, name in enumerate(decisions.get("objects", {}), 1):
            ref = f"objects/{i}.json"
            ply = f"meshes/{i}.ply"
            try:
                item = read(source/ref)
                if item["entity_id"] == name and item.get("mesh_ref") == ply:
                    read_ply(source/ply)
                    rows.append([name,ref,"partial_material"])
            except (KeyError, OSError, ValueError, RuntimeError):
                continue
        primary = dict(entities=dict(rows=rows))
    targets = blocked(primary, decisions, failure.get("reason"))
    if not targets and failure.get("failing_phase") not in ("visual_reader","visual_annotation"):
        return
    directory = root/"recovery"
    directory.mkdir()
    print("Terminal recovery for " + (", ".join(targets) or "missing inventory"), flush=True)
    start = monotonic()
    ledger = dict(version=1, planning_ready=False, path_base="run", issues=[], meshes={},
                  trigger=failure.get("failing_phase","missing_output"), reader=None)
    with collect_reviews() as issues:
        try:
            reconstruct_missing(args,source,directory,decisions,primary,targets,ledger,retained or {})
        except Exception as exc:
            ledger["issues"].append(dict(stage="recovery", reason=f"{type(exc).__name__}: {exc}"))
        ledger["issues"].extend(issues)
    ledger["seconds"] = round(monotonic()-start, 3)
    write_json(directory/"scene.json", ledger)
    count = sum(row["source"] == "inferred" for row in ledger["meshes"].values())
    with (root/"00_REVIEW.md").open("a") as out:
        out.write(f"\n## Terminal recovery\n\n{count} additional mesh(es) for inspection only. "
                  "See the [combined manifest and evidence](recovery/scene.json). "
                  "Paths in that manifest are relative to the run folder.\n\n")
        for name, result in ledger.get("objects", {}).items():
            ref = ledger["meshes"].get(name, {}).get("path")
            out.write(f"- [{name}]({ref}) (inferred)\n" if ref else f"- {name} has no verified recovery mesh.\n")
        for path in sorted(root.glob("1[234]_inspection_*.png")):
            out.write(f"- [{path.name}]({path.name})\n")
    print(f"Recovered {count} inspection meshes in {ledger['seconds']} s. See {directory}/scene.json")
    return ledger
