"""Reconstruct exterior object meshes from a frozen calibrated wrist RGB-D pair."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from wrist_reconstruction.settings import load_settings, save_profile, settings, use_settings


def run(args):
    """Read calibrated RGB-D and semantic inputs, then publish the complete metric scene atomically."""
    # Keep the CPU kernels and the seed-sensitive depth solve on the same execution profile.
    # The original 6 mm observation threshold can turn tiny floating-point changes into a different fit.
    cfg = settings()
    import torch
    torch.use_deterministic_algorithms(cfg.runtime.deterministic_algorithms)
    torch.set_num_threads(cfg.runtime.torch_threads)
    from wrist_reconstruction.capture import case_sources
    from wrist_reconstruction.surfaces import save_surfaces
    from wrist_reconstruction.observation.build import observe, select_depth
    from wrist_reconstruction.coverage.workflow import reconstruct_objects
    from wrist_reconstruction.semantics.landmarks import PAIRED_END_GUIDANCE, extract_ends
    from wrist_reconstruction.semantics.topology import topology_decisions
    from wrist_reconstruction.semantics.cache import frozen_request
    from wrist_reconstruction.material.openings import GUIDANCE
    from wrist_reconstruction.material.workflow import shell_scene
    from wrist_reconstruction.material.shell import validate_policy
    validate_policy({k: v for k, v in cfg.topology.items() if v is not None})
    from wrist_reconstruction.semantics.instances import capture_info, inputs

    start = monotonic()
    scene, cameras = case_sources(args.case)
    capture, sizes = capture_info(scene, cameras)
    instruction = args.instruction
    infer_contacts = getattr(args, "infer_contacts", False) and cfg.relations.enabled
    guidance = PAIRED_END_GUIDANCE + "\n" + GUIDANCE
    options = {}
    if infer_contacts:
        from wrist_reconstruction.skills.geometry.explain_physical_contact.tools import _requests
        if not args.semantics:
            from wrist_reconstruction.semantics.annotations import response_schema
            guidance += "\n" + _requests.skill_guidance()
            options = {"schema": _requests.scene_schema(response_schema()), "annotate": _requests.attach_selections}
    if args.semantics:
        saved = json.loads(args.semantics.read_text())
        if saved["capture"] != capture or (instruction and instruction != saved["instruction"]):
            raise ValueError("Saved semantics belong to a different capture or instruction")
        objects, instruction, origin = saved["objects"], saved["instruction"], "replayed_semantics"
        if saved.get("format") == "wrist_observations_v1":
            from wrist_reconstruction.semantics.annotations import unpack_response
            objects = unpack_response({"objects":[dict(row, id=name) for name, row in objects.items()]})
    else:
        objects, origin = frozen_request(cameras, sizes, instruction, args.model, args.semantic_timeout,
                                         guidance=guidance, capture=capture, scene=scene, **options)
    # Older captures can contain hypotheses embedded in ordinary semantic records.
    instances = {name: {k: v for k, v in row.items() if k != "relations"} for name, row in objects.items()}
    relation_file = getattr(args, "relations", None)
    contact_requests = {}
    if relation_file is not None and cfg.relations.enabled:
        from wrist_reconstruction.skills.geometry.explain_physical_contact.tools.refine_contact import select_requests
        contact_requests = select_requests(relation_file, capture, instruction, instances)
    elif infer_contacts:
        if args.semantics:
            if "subjects" not in saved and not any("relations" in row for row in objects.values()):
                raise ValueError("This replay has no saved contact decision. Use --instruction for a fresh read or --relations with a reviewed decision")
            default = {name: row["relations"] for name, row in objects.items() if "relations" in row}
            contact_requests = _requests.physical_requests(saved.get("subjects", default), instances)
        else:
            contact_requests = {name: row["relations"] for name, row in objects.items() if "relations" in row}
    # Validate semantic topology before allocating SAM, PriorDA or fitting workers.
    from wrist_reconstruction.material.workflow import topology_specs
    specs, _ = topology_specs(args.case, {"objects": instances, "capture": capture, "origin": origin})
    stripped, _ = topology_decisions(instances)
    numerical, landmarks = extract_ends(stripped, sizes)
    prompts, ranks, corrected, unmatched = inputs(numerical, sizes)
    assembly_names = {n for n in ranks if instances[n].get("assembly")}
    for name in assembly_names:
        ranks[name] = []  # Preserve the declared parts and joints in the assembly worker.
    corrected = select_depth(corrected, objects) & prompts.keys()
    decided = monotonic()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent, prefix=".reconstruction-") as tmp:
        # Stage all outputs together; only a completed reconstruction becomes visible.
        root = Path(tmp) / "run"
        root.mkdir()
        decisions = {"capture":capture, "instruction":instruction, "origin":origin, "objects":instances}
        if not args.semantics or saved.get("format") == "wrist_observations_v1":
            decisions["format"] = "wrist_observations_v1"
        if infer_contacts or (relation_file and cfg.relations.enabled):
            decisions["subjects"] = contact_requests
        if origin in ("visual_request", "cached_visual_request"):
            decisions["model"] = args.model
        (root / "semantics.json").write_text(json.dumps(decisions, indent=2, allow_nan=False) + "\n")
        prepared = {}
        obs = {}
        if prompts:
            rank = getattr(args, "rank_by_mask", False)
            obs = observe(args.case, prompts, corrected, args.checkpoint, args.prior_weights, args.device,
                          root, share_clouds=rank)
            fit_start = monotonic()
            if rank:
                from wrist_reconstruction.coverage.workers import ranked_fit
                report = ranked_fit(args.case, root, prompts, ranks, corrected, landmarks, obs,
                                    args.depth_profile, args.workers, prepared, assembly_names=assembly_names)
            else:
                report = reconstruct_objects(args.case, prompts, ranks, root / "masks.npz", root / "observed.npz", root,
                                             policy=dict(cfg.coverage), landmarks=landmarks)
        else:
            fit_start = monotonic()
            report = {"task":scene["task_id"], "context":scene["context_id"], "frame":scene["frame"], "objects":{}}
            save_surfaces(root / "selected.npz", {}, scene["frame"], "e81_image_reconstruction")
        report["objects"].update(unmatched)
        if assembly_names:
            from wrist_reconstruction.assembly.workflow import apply_assemblies
            apply_assemblies(args.case, root, instances, prompts, specs, obs, report, prepared)
        postprocess = None
        if contact_requests:
            from functools import partial
            from wrist_reconstruction.skills.geometry.explain_physical_contact.tools.refine_contact import apply_to_material
            postprocess = partial(apply_to_material, args.case, root, contact_requests, report)
        from wrist_reconstruction.observation.uncertainty import use_depth_profile
        with use_depth_profile(args.depth_profile):
            material = shell_scene(args.case, root, root / "topology", postprocess=postprocess, prepared=prepared)
        if "worker_selection" in report:
            from wrist_reconstruction.coverage.workers import score_material
            score_material(args.case, root, prompts, report["worker_selection"])
        if contact_requests:
            report["relations"] = {name: row["outcome"] for name,row in material["relations"]["subjects"].items()}
        for name, result in material["objects"].items():
            row = report["objects"].setdefault(name, {})
            if "unresolved" in row:
                row["exterior_fit_note"] = row.pop("unresolved")
            row["planning_geometry"] = result["geometry"]
        report["material_scene"] = "topology"
        if getattr(args, "depth_profile", None) is not None:
            (root / "depth_uncertainty.json").write_text(json.dumps(args.depth_profile, indent=2, allow_nan=False) + "\n")
            report["depth_uncertainty"] = "depth_uncertainty.json"
        report["observations"] = obs
        report["settings"] = save_profile(cfg, args.output)
        report["runtime"] = {"device": args.device, "torch": str(torch.__version__),
                             "torch_threads": torch.get_num_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
        from wrist_reconstruction.scene_export import publish_scene
        report["scene_status"] = publish_scene(root, scene, decisions, report, material, cameras)
        report["times_s"] = {"semantics":round(decided-start,3),
                             "observations":round(fit_start-decided,3),
                             "fit_and_render":round(monotonic()-fit_start,3),
                             "total":round(monotonic()-start,3)}
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        root.rename(args.output)
    return report


def main(argv=None):
    """Resolve the run profile and invoke reconstruction with the selected input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Calibrated case containing both wrist RGB and depth images")
    parser.add_argument("output", type=Path, help="New experiment directory")
    parser.add_argument("--instruction", help="Objects or task to interpret in the images")
    parser.add_argument("--semantics", type=Path, help="Reuse a previously saved semantic decision for this exact capture")
    parser.add_argument("--checkpoint", type=Path, required=True, help="MobileSAM TinyViT checkpoint")
    parser.add_argument("--prior-weights", type=Path, help="Local PriorDA model weights directory")
    contacts = parser.add_mutually_exclusive_group()
    contacts.add_argument("--infer-contacts", action="store_true", help="Let the scene reader select physically justified contacts in its existing request")
    contacts.add_argument("--relations", type=Path, help="Reviewed task- and capture-bound contact hypotheses")
    parser.add_argument("--config", type=Path, help="Experiment YAML overriding the packaged reconstruction parameters")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override runtime.device")
    parser.add_argument("--visibility-margins", type=Path, help="Per-wrist calibrated margin_px and depth_margin_mm JSON, in place of case controls")
    parser.add_argument("--model", help="Model for a fresh scene-level visual request")
    parser.add_argument("--semantic-timeout", type=int, help="Maximum seconds for the optional visual model request")
    parser.add_argument("--depth-uncertainty", type=Path, help="Empirical wrist depth scatter profile for raw support gates")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank-by-mask", action="store_true", dest="rank_by_mask", default=True,
                      help="Grade independent seeds and fitted candidates in the frozen scene (default)")
    mode.add_argument("--single-fit", action="store_false", dest="rank_by_mask",
                      help="Run the historical single E8.1 fitting path")
    parser.add_argument("--workers", type=int, help="Maximum concurrent fit or scoring jobs (default: worker_pool.concurrency)")
    args = parser.parse_args(argv)
    if args.workers is not None and (not args.rank_by_mask or args.workers < 1):
        parser.error("--workers requires --rank-by-mask and a positive worker count")
    if args.output.exists():
        parser.error("Choose a new output directory")
    if not args.semantics and not args.instruction:
        parser.error("Supply a task instruction for this capture")
    overrides = {}
    if args.device is not None:
        overrides["runtime"] = {"device": args.device}
    for field, value in (("model", args.model), ("timeout_s", args.semantic_timeout)):
        if value is not None:
            overrides.setdefault("semantics", {})[field] = value
    try:
        if args.visibility_margins:
            margins = json.loads(args.visibility_margins.read_text())
            if not isinstance(margins, dict) or set(margins) != {"left_wrist", "right_wrist"}:
                raise ValueError("Supply visibility margins for both wrists")
            if any(not isinstance(row, dict) or set(row) != {"margin_px", "depth_margin_mm"} for row in margins.values()):
                raise ValueError("Supply both margin_px and depth_margin_mm for each wrist")
            overrides["observation"] = {"visibility_margins": margins}
        cfg = load_settings(args.config, overrides)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.model, args.semantic_timeout, args.device = cfg.semantics.model, cfg.semantics.timeout_s, cfg.runtime.device
    if args.rank_by_mask and set(cfg.worker_pool.depth_support) == {"calibrated"} and not args.depth_uncertainty:
        parser.error("The calibrated worker requires --depth-uncertainty")
    args.workers = args.workers or cfg.worker_pool.concurrency
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg.runtime.openblas_threads)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(cfg.runtime.torch_threads)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = cfg.runtime.cublas_workspace
    from wrist_reconstruction.observation.uncertainty import use_depth_profile
    args.depth_profile = json.loads(args.depth_uncertainty.read_text()) if args.depth_uncertainty else None
    with use_settings(cfg), use_depth_profile(None if args.rank_by_mask else args.depth_profile):
        report = run(args)
    print(f"{report['scene_status']} material scene in {report['times_s']['total']} s at {args.output}")
    if report["scene_status"] != "complete":
        raise SystemExit(2)
