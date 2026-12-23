"""Persist the numerical boundaries between one visual read, two bounded search rounds and export."""
import hashlib
import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
import numpy as np
from wrist_reconstruction.capture import camera_roles


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_json(value, level=0):
    """Keep scalar score rows and coordinate vectors inline in operator-facing records."""
    indent="  "*level
    if isinstance(value, dict) and any(isinstance(v,(list,dict)) and len(v) for v in value.values()):
        rows=[json.dumps(k,ensure_ascii=False)+": "+compact_json(v,level+1) for k,v in value.items()]
        return "{\n"+",\n".join(indent+"  "+s for s in rows)+"\n"+indent+"}"
    if isinstance(value,list) and any(isinstance(v,dict) for v in value):
        return "[\n"+",\n".join(indent+"  "+compact_json(v,level+1) for v in value)+"\n"+indent+"]"
    return json.dumps(value,ensure_ascii=False,allow_nan=False)


def write_json(path, value):
    """Round-trip serialization rejects NaN and publishes each completed handoff atomically."""
    tmp = path.with_suffix(".writing")
    tmp.write_text(compact_json(value)+"\n")
    tmp.replace(path)


@lru_cache(maxsize=1)
def validator():
    import fastjsonschema
    schema = files(__package__).joinpath("handoff.schema.json").read_text()
    validate = fastjsonschema.compile(json.loads(schema), use_default=False)
    repair = files(__package__).joinpath("repair.schema.json").read_text()
    validate_repair = fastjsonschema.compile(json.loads(repair), use_default=False)

    def check(value):
        if isinstance(value, dict) and value.get("stage") == "assembly_repair":
            return validate_repair(value)
        validate(value)
        if value["stage"] == "objects" and value["next"] != "local_refinement":
            if (value["version"] == 4) != (value["next"] == "assembly_repair"):
                raise ValueError("Invalid assembly repair transition")
        return value
    return check


def version():
    from wrist_reconstruction.settings import settings
    return 4 if settings().hierarchy.get("assembly_repair") else 3


def location(root, ref):
    if not isinstance(ref, str) or not ref or Path(ref).is_absolute() or ".." in Path(ref).parts:
        raise ValueError(f"Invalid run-relative reference {ref!r}")
    path = (root / ref).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing handoff artifact {ref}")
    return path


def read(root, ref, expected):
    value = json.loads(location(root, ref).read_text())
    validator()(value)
    if value["stage"] != expected:
        raise ValueError(f"{ref} has stage {value['stage']}, expected {expected}")
    return value


def emit(root, filename, stage, *, verify=None, **fields):
    value = dict(version=version(), stage=stage, **fields)
    validator()(value)
    if verify is not None:
        verify(value)
    path = root / "hierarchy" / filename
    write_json(path, value)
    return path.relative_to(root).as_posix()


def start(root, args, capture, cameras, scene, proposals, instances, instruction, cfg, *, subjects=None, withheld=()):
    folder = root / "hierarchy"
    folder.mkdir()
    proposal=dict(capture=capture,instruction=instruction,format="wrist_observations_v2",objects=proposals)
    if withheld:
        proposal["withheld_observations"] = withheld
    if subjects is not None:
        proposal["subjects"] = subjects
    write_json(folder / "proposals.json",proposal)
    hashes = {f"{s}/{f}": digest_file(cameras / s / f) for s in camera_roles(scene["transforms"])
              for f in ("rgb.png", "depth.png", "frame.json", "camera.json")}
    hashes["camera_transforms"] = hashlib.sha256(json_bytes(scene["transforms"])).hexdigest()
    hashes["proposals"] = hashlib.sha256(json_bytes(proposal)).hexdigest()
    package=Path(__file__).resolve().parents[1]
    source=hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        source.update(path.relative_to(package).as_posix().encode()+b"\0"+bytes.fromhex(digest_file(path)))
    from .contract import attributes
    hashes["object_contract"] = hashlib.sha256(json_bytes({n:attributes(row) for n,row in instances.items()})).hexdigest()
    hashes["physical_observations"] = hashlib.sha256(json_bytes(instances)).hexdigest()
    hashes["implementation"]=source.hexdigest()
    if cfg.hierarchy.wrap_bridge.enabled:
        from wrist_reconstruction.alpha_wrap import backend_version
        hashes["cgal_wrap_runtime"]=hashlib.sha256(json_bytes(backend_version())).hexdigest()
    import cv2, scipy, torch, vtkmodules.vtkCommonCore as vtk
    import platform
    runtime=[platform.python_version(),np.__version__,scipy.__version__,cv2.__version__,torch.__version__,vtk.vtkVersion.GetVTKVersion()]
    hashes["numerical_runtime"]=hashlib.sha256(json_bytes(runtime)).hexdigest()
    hashes["mobile_sam"] = digest_file(args.checkpoint)
    for n in ("depth_anything_v2_vitb.pth", "prior_depth_anything_vitb_1_1.pth"):
        if args.prior_weights and (args.prior_weights / n).is_file():
            hashes[n] = digest_file(args.prior_weights / n)
    if args.depth_profile:
        hashes["depth_uncertainty"] = hashlib.sha256(json_bytes(args.depth_profile)).hexdigest()
    controls = args.case / "visibility_controls.npz"
    if controls.is_file() and cfg.observation.visibility_margins.left_wrist.margin_px is None:
        hashes["visibility_controls"] = digest_file(controls)
    # A proposal exported by this pipeline binds its observation bytes even if an old
    # capture identifier is mistakenly reused for different pixels or camera transforms.
    previous = args.semantics.parent/"00_input.json" if args.semantics else None
    if previous and args.semantics.name=="proposals.json" and previous.is_file():
        saved=json.loads(previous.read_text())
        validator()(saved)
        for key in ["camera_transforms",*(f"{s}/{f}" for s in camera_roles(scene["transforms"]) for f in ("rgb.png","depth.png","frame.json","camera.json"))]:
            if saved["source_sha256"].get(key)!=hashes[key]:
                raise ValueError(f"Frozen visual proposal does not match the capture bytes for {key}")
    from . import BRIDGE_SELECTION
    plan = cfg.hierarchy
    bridge_policy = {"bridge_selection":BRIDGE_SELECTION} if plan.wrap_bridge.enabled else {}
    return emit(root, "00_input.json", "input", frame=scene["frame"], units="m",
                fit_depth=getattr(args,"fit_depth","measured"), objects=list(instances), proposals_ref="hierarchy/proposals.json", semantics_ref="semantics.json",
                profile=hashlib.sha256(json_bytes(cfg.as_dict())).hexdigest(), source_sha256=hashes,
                workers=dict(part=list(plan.part_workers), object=list(plan.object_workers), scene=list(plan.scene_workers),
                             concurrency=args.workers, max_rounds=plan.max_rounds, **bridge_policy))


def pass_parts(root, round_no, parent, parts, lattice, pools, trials, *, changed_wrists=None):
    """Handoff retained visible and candidate-envelope indices on one calibrated grid."""
    read(root, parent, "input" if round_no == 1 else "objects")
    arrays, rows = {}, {}
    for p in parts:
        row = trials[p.key]
        methods = {}
        for name, result in row.get("workers", {}).items():
            methods[name] = result if "reward" in result else {"reason": result.get("result","no_metric_support")}
        kept = []
        for candidate in pools[p.key]:
            key = f"r{round_no}/{candidate.method}"
            candidate.round_no = round_no
            arrays[f"{p.key}/{key}/visible"] = candidate.visible
            arrays[f"{p.key}/{key}/envelope"] = candidate.envelope
            kept.append(key)
        info = dict(provisional_owner=p.owner, region=p.local_id, group=p.group, crops=p.crop_info,
                    workers=methods, retained=kept, outcome="retained" if kept else "unsupported")
        if changed_wrists is not None:
            info["replaced_wrists"]=changed_wrists[p.key]
        if not kept:
            info["reason"] = row.get("unlocalized", "No worker produced visible metric support")
        rows[p.key] = info
    bank = f"hierarchy/parts_r{round_no}.npz"
    np.savez_compressed(root / bank, **arrays)
    grid = (dict(pitch_m=lattice.pitch, base_cells=lattice.base.tolist(), shape=list(lattice.shape))
            if lattice is not None else {"reason":"No region has a metric depth or stereo bracket"})
    from .audit import check_bank
    from .decisions import check_part
    from wrist_reconstruction.settings import settings
    def verify(row):
        grid_size=int(np.prod(lattice.shape,dtype=np.int64)) if lattice is not None else 0
        check_bank(root,row,"hierarchy/crops",{}, {},grid_size)
        for key,part in rows.items():
            check_part(key,part,settings().hierarchy,round_no)
    return emit(root,f"01_parts_r{round_no}.json","parts",verify=verify,round=round_no,parent=parent,bank=bank,
                lattice=grid,parts=rows)


def choice(candidate):
    if candidate is None:
        return {"reason":"No retained visible metric hypothesis for this part"}
    return f"r{candidate.round_no}/{candidate.method}"


def assignment(fit):
    return {p:choice(candidate) for p, candidate in fit.choices.items()}


def pass_objects(root, round_no, parent, selected, trials, pending, accepted, *, comparisons=None):
    from .audit import check_claims
    stage=read(root, parent, "parts")
    known,groups,part_owners={},{},{}
    for number in range(1,round_no+1):
        block=stage if number==round_no else read(root,f"hierarchy/01_parts_r{number}.json","parts")
        for key,row in block["parts"].items():
            groups[key]=row["group"]
            part_owners[key]=row["provisional_owner"]
            known.setdefault(key,set()).update(row["retained"])
    semantic=json.loads((root/"semantics.json").read_text())["objects"]
    owners={n:(spec.get("mask_group") or n,n) for n,spec in semantic.items()}
    ownership={n:dict(worker=f.method,parts=assignment(f)) for n,f in selected.items()}
    check_claims(ownership,owners,groups,known)
    from .decisions import check_association
    from wrist_reconstruction.settings import settings
    previous=None if round_no==1 else read(root,"hierarchy/02_objects_r1.json","objects")["ownership"]
    def verify(row):
        check_association(row,part_owners,owners,settings().hierarchy,previous)
    return emit(root, f"02_objects_r{round_no}.json", "objects", verify=verify, round=round_no, parent=parent,
                next="local_refinement" if pending else ("assembly_repair" if version() == 4 else "scene"), retry=[p.key for p in pending],
                accepted_groups=sorted(accepted), comparisons=comparisons or {}, trials=trials,
                ownership=ownership)


def pass_scene(root, parent, decision, arrays, *, bridges=None):
    if version() == 4:
        receipt = read(root, parent, "assembly_repair")
        from .repair import verify
        from wrist_reconstruction.settings import settings
        stage = read(root, receipt["parent"], "objects")
        verify(root, receipt, receipt["parent"], list(stage["ownership"]), settings().hierarchy.assembly_repair)
        if stage["next"] != "assembly_repair" or stage["retry"]:
            raise ValueError("Invalid predecessor for assembly repair")
    else:
        stage = read(root, parent, "objects")
    if version() != 4 and stage["next"] != "scene":
        raise ValueError("A local retry is still pending in the association handoff")
    if "selected" in decision:
        from .decisions import verify_scene
        from wrist_reconstruction.settings import settings
        verify_scene(decision,settings().hierarchy,arrays,bridges=bridges)
        from .owner_completion import verify_completion
        verify_completion(decision.get("owner_completion",{}),arrays,stage["ownership"],
                          settings().hierarchy.scene_reward.hidden_volume)
    fields={}
    if bridges is not None:
        from .decisions import verify_bridges
        verify_bridges(bridges, arrays, stage["ownership"])
        fields["wrap_bridges"]=bridges
    bank = "hierarchy/cells.npz"
    np.savez_compressed(root / bank, **arrays)
    return emit(root, "03_scene.json", "scene", parent=parent, cells=bank, decision=decision, **fields)
