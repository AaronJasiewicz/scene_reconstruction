"""Reconstruct exterior object meshes from calibrated wrist RGB-D images and an optional head RGB-D image."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from wrist_reconstruction.settings import load_settings, save_profile, settings, use_settings


def run(args):
    """Use the frozen capture for verification, with an optional stereo-only fitting input."""
    from wrist_reconstruction.capture import fitting_capture
    from wrist_reconstruction.diagnostics import collect_reviews
    seeds = {}
    with fitting_capture(args.case,getattr(args,"fit_depth","measured")) as fit_case, collect_reviews() as issues:
        report = reconstruct(args,fit_case,review_issues=issues, retained=seeds)
    terminal_review(args, report, retained=seeds)
    return report


def terminal_review(args, report, *, source=None, retained=None):
    if not (getattr(args, "hierarchical", False) and settings().recovery.enabled
            and report["scene_status"] != "complete"):
        return
    try:
        from wrist_reconstruction.recovery.agent import attempt
        result = attempt(args, source, retained=retained)
        if result is not None:
            report["times_s"]["total"] = round(report["times_s"]["total"] + result["seconds"], 3)
    except Exception as exc:
        # The primary transaction has already closed. No return to the search.
        print(f"Recovery unavailable ({type(exc).__name__}: {exc}). Primary output preserved.")


def reconstruct(args, fit_case, *, review_issues=None, retained=None):
    """All numerical constructors read fit_case. The final wrist check reads the original capture."""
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
    steps = {}
    step_start = start

    def finish_step(name):
        nonlocal step_start
        now = monotonic()
        steps[name] = round(now - step_start, 3)
        step_start = now

    scene, cameras = case_sources(args.case)
    capture, sizes = capture_info(scene, cameras)
    if getattr(args, "with_head", False) and "head" not in sizes:
        raise ValueError("--with-head requires a calibrated transforms.head and cameras/head packet")
    if "head" in sizes:
        from wrist_reconstruction.rgbd import load_view
        for role in sizes:
            load_view(cameras / role, scene["transforms"][role])
        if len({str(row[0]) for row in capture["frames"].values()}) != len(sizes):
            raise ValueError("The three camera packets must have distinct serials")
    instruction = args.instruction
    infer_contacts = getattr(args, "infer_contacts", False) and cfg.relations.enabled
    guidance = PAIRED_END_GUIDANCE + "\n" + GUIDANCE
    options = {}
    withheld = []
    hierarchical = getattr(args, "hierarchical", False)
    if hierarchical:
        from wrist_reconstruction.hierarchy import workflow as hierarchy
        from wrist_reconstruction.semantics.annotations import response_schema
        guidance += "\n" + hierarchy.GUIDANCE
        options["schema"] = response_schema(hierarchy=True, roles=tuple(sizes))
    if infer_contacts:
        from wrist_reconstruction.skills.geometry.explain_physical_contact.tools import _requests
        if not args.semantics:
            from wrist_reconstruction.semantics.annotations import response_schema
            guidance += "\n" + _requests.skill_guidance()
            options = {"schema": _requests.scene_schema(response_schema(hierarchy=hierarchical, roles=tuple(sizes))), "annotate": _requests.attach_selections}
    if hierarchical:
        from wrist_reconstruction.hierarchy.contract import prepare
        from wrist_reconstruction.observation.build import _configured_margins
        from wrist_reconstruction.observation.visibility import registration_margins
        prepared_input = {}
        def validate_proposal(records):
            if not isinstance(records,dict) or not all(isinstance(row,dict) for row in records.values()):
                raise ValueError("A hierarchical proposal requires named object records")
            bands = {}
            if any(o.get("visible_regions") for o in records.values()):
                margins = _configured_margins(sizes)
                if margins is None:
                    import numpy as np
                    from wrist_reconstruction.rgbd import load_view
                    wrists = {s:load_view(cameras/s, scene["transforms"][s]) for s in sizes}
                    with np.load(args.case/"visibility_controls.npz", allow_pickle=False) as controls:
                        margins = registration_margins(wrists, controls, scene["task_id"], scene["context_id"])
                bands = {s:v["margin_px"] for s,v in margins.items()}
            prepared_input["owners"], prepared_input["groups"] = prepare(records, sizes, bands)
            return prepared_input["owners"]
        options["validate"] = validate_proposal
        from wrist_reconstruction.semantics.batch import partition

        def read_rows(entries, schema=None):
            admitted, issues = partition(entries, sizes, validate_proposal, schema=schema)
            withheld.extend(issues)
            if not admitted:
                error = ValueError("No valid visual records. See rejected_observations.json")
                error.rejected_observations = dict(capture=capture, instruction=instruction,
                                                   sizes=sizes, response={"objects":entries})
                raise error
            return admitted
    if args.semantics:
        saved = json.loads(args.semantics.read_text())
        if saved["capture"] != capture or (instruction and instruction != saved["instruction"]):
            raise ValueError("Saved semantics belong to a different capture or instruction")
        instruction, origin = saved["instruction"], "replayed_semantics"
        objects = saved.get("objects")
        if hierarchical:
            withheld.extend(saved.get("withheld_observations", []))
        if hierarchical and "response" in saved:
            if saved.get("sizes") != {s:list(shape) for s,shape in sizes.items()}:
                raise ValueError("Observation image dimensions differ from this capture")
            objects = read_rows(saved["response"]["objects"], options["schema"])
        elif hierarchical and saved.get("format") == "wrist_observations_v2" and not infer_contacts:
            objects = read_rows([dict(row, id=name) if isinstance(row,dict) else {"id":name,"invalid":row}
                                 for name,row in objects.items()])
        elif saved.get("format") in ("wrist_observations_v1","wrist_observations_v2"):
            from wrist_reconstruction.semantics.annotations import unpack_response
            objects = unpack_response({"objects":[dict(row, id=name) for name, row in objects.items()]},
                                      sizes=sizes, require_connectivity=saved["format"] == "wrist_observations_v2")
    else:
        try:
            objects, origin = frozen_request(cameras, sizes, instruction, args.model, args.semantic_timeout,
                                             guidance=guidance, capture=capture, scene=scene, **options)
        except Exception as exc:
            rejected = getattr(exc, "rejected_observations", None)
            if not hierarchical or not rejected or infer_contacts:
                raise
            objects = read_rows(rejected["response"]["objects"], options["schema"])
            origin = "visual_request"
    if withheld:
        print(f"Retained {len(withheld)} invalid observations for inspection. "
              f"Continuing with {len(objects)} validated records.", flush=True)
    if origin in ("visual_request", "cached_visual_request"):
        source = "cached" if origin == "cached_visual_request" else "new"
        print(f"Validated {len(objects)} {source} visual records. Starting numerical reconstruction.", flush=True)
    if any(v.get("visible_regions") for v in objects.values()) and not hierarchical:
        raise ValueError("Pooled visible-region observations require --hierarchical")
    if hierarchical:
        proposals = objects
        if args.semantics:
            validate_proposal(proposals)
        objects, args.hierarchy_group_views = prepared_input["owners"], prepared_input["groups"]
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
    from wrist_reconstruction.semantics.connectivity import validate_connectivity
    for instance in instances.values():
        validate_connectivity(instance, required=False)
    stripped, _ = topology_decisions(instances)
    numerical, landmarks = extract_ends(stripped, sizes)
    prompts, ranks, corrected, unmatched = inputs(numerical, sizes)
    assembly_names = {n for n in ranks if instances[n].get("assembly")}
    for name in assembly_names:
        ranks[name] = []  # Preserve the declared parts and joints in the assembly worker.
    if hierarchical:
        # Keep the calibrated topology constructors for apertures and moving links.
        template_names = {n for n, spec in instances.items() if hierarchy.needs_template(spec)}
        for name in ranks.keys() - template_names:
            ranks[name] = []
    stereo_only=getattr(args,"fit_depth","measured")=="stereo_only"
    corrected = set() if stereo_only else select_depth(corrected, objects) & prompts.keys()
    decided = monotonic()
    finish_step("visual_interpretation_and_validation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    from wrist_reconstruction.hierarchy.transaction import staging
    with staging(args.output, hierarchical) as tmp:
        # Stage all outputs together; only a completed reconstruction becomes visible.
        root = Path(tmp) / "run"
        root.mkdir()
        decisions = {"capture":capture, "instruction":instruction, "origin":origin, "objects":instances}
        if withheld:
            decisions["withheld_observations"] = withheld
        if not args.semantics:
            decisions["format"] = "wrist_observations_v2"
        elif saved.get("format") in ("wrist_observations_v1","wrist_observations_v2"):
            decisions["format"] = saved["format"]
        if infer_contacts or (relation_file and cfg.relations.enabled):
            decisions["subjects"] = contact_requests
        if origin in ("visual_request", "cached_visual_request"):
            decisions["model"] = args.model
        (root / "semantics.json").write_text(json.dumps(decisions, indent=2, allow_nan=False) + "\n")
        if hierarchical:
            from wrist_reconstruction.hierarchy import handoff
            handoff.start(root,args,capture,cameras,scene,proposals,instances,instruction,cfg,
                          subjects=contact_requests if infer_contacts or relation_file else None, withheld=withheld)
        visible = None
        prepared = {}
        obs = {}
        if prompts:
            rank = getattr(args, "rank_by_mask", False)
            margins=None
            if stereo_only and _configured_margins(sizes) is None:
                from wrist_reconstruction.observation.build import measured_margins
                from wrist_reconstruction.rgbd import load_view
                calibration_views={s:load_view(cameras/s,scene["transforms"][s]) for s in sizes}
                margins=measured_margins(calibration_views,args.case/"visibility_controls.npz",scene["task_id"],scene["context_id"])
            obs = observe(fit_case, prompts, corrected, args.checkpoint, args.prior_weights, args.device,
                          root, visibility_margins=margins, share_clouds=rank)
            obs["fit_depth"]=getattr(args,"fit_depth","measured")
            corrected = set(obs["corrected_entities"])
            fit_start = monotonic()
            finish_step("observation_and_input_handoff")
            if hierarchical:
                from copy import copy
                fitting_args=copy(args)
                fitting_args.case=fit_case
                visible = hierarchy.run_visible(fitting_args, root, instances, prompts, obs, scene["frame"])
                if cfg.hierarchy.compare_retained_exterior:
                    from wrist_reconstruction.coverage.contours import capture_registration
                    obs["contour_registration_px"] = capture_registration(args.case, visible.views, scene)
                    obs["contour_uncertainty_source"] = ("capture_controls_and_sampling" if obs["contour_registration_px"]
                                                         else "camera_sampling_only")
                finish_step("visible_parts_and_association")

            if hierarchical and not any(ranks.values()):
                report = hierarchy.observation_baseline(root,scene,prompts,corrected,visible,obs)
            elif rank:
                from wrist_reconstruction.coverage.workers import ranked_fit
                try:
                    report = ranked_fit(fit_case, root, prompts, ranks, corrected, landmarks, obs,
                                        args.depth_profile, args.workers, prepared, assembly_names=assembly_names,
                                        visible_stage=visible if cfg.hierarchy.compare_retained_exterior else None)
                except ValueError as exc:
                    if not hierarchical or not str(exc).startswith("No fitting worker completed"):
                        raise
                    report=hierarchy.observation_baseline(root,scene,prompts,corrected,visible,obs)
                    report["template_fit_failure"]=str(exc)
            else:
                report = reconstruct_objects(fit_case, prompts, ranks, root / "masks.npz", root / "observed.npz", root,
                                             policy=dict(cfg.coverage), landmarks=landmarks)
        else:
            fit_start = monotonic()
            finish_step("observation_and_input_handoff")
            report = {"task":scene["task_id"], "context":scene["context_id"], "frame":scene["frame"], "objects":{}}
            save_surfaces(root / "selected.npz", {}, scene["frame"], "e81_image_reconstruction")
        if hierarchical and not prompts:
            hierarchy.empty_inventory(root,instances,report)
        finish_step("exterior_candidates_and_grading")
        report["objects"].update(unmatched)
        active_instances = ({n:spec for n,spec in instances.items() if n in template_names} if hierarchical else instances)
        if any(record.get("assembly") for record in active_instances.values()):
            from wrist_reconstruction.assembly.workflow import apply_assemblies
            seeds = visible.assembly_inputs(active_instances) if visible is not None else {}
            if retained is not None:
                retained.update(seeds)
            boundary_weight = cfg.hierarchy.exterior_boundary_weight if visible is not None and cfg.hierarchy.compare_retained_exterior else None
            apply_assemblies(fit_case, root, active_instances, prompts, specs, obs, report, prepared,
                             retained=seeds, boundary_weight=boundary_weight)
            finish_step("assembly_fit")
        if visible is not None:
            hierarchy.finish(root, visible, instances, prompts, specs, prepared, report, args.workers)
            finish_step("scene_completion_and_diagnostics")
        postprocess = None
        if contact_requests:
            from functools import partial
            from wrist_reconstruction.skills.geometry.explain_physical_contact.tools.refine_contact import apply_to_material
            postprocess = partial(apply_to_material, fit_case, root, contact_requests, report)
        from wrist_reconstruction.observation.uncertainty import use_depth_profile
        with use_depth_profile(args.depth_profile):
            material = shell_scene(fit_case, root, root / "topology", postprocess=postprocess, prepared=prepared)
        finish_step("shells_and_material_construction")
        if "worker_selection" in report:
            from wrist_reconstruction.coverage.workers import score_material
            score_material(fit_case, root, prompts, report["worker_selection"], margins=obs.get("visibility_margins"))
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
        finish_step("material_scoring_and_metadata")
        from wrist_reconstruction.scene_export import publish_scene
        report["scene_status"] = publish_scene(root, scene, decisions, report, material, cameras)
        if review_issues:
            report["review_issues"] = review_issues
        finish_step("export_and_review_images")
        if hierarchical:
            # Give the audit the same candidate ledger an independent replay sees.
            handoff.write_json(root / "report.json", report)
            from wrist_reconstruction.hierarchy.audit import audit
            report["handoff_audit"] = audit(root,inspection=True,profile=cfg.as_dict())
            finish_step("handoff_audit")
        report["step_seconds"] = steps
        report["times_s"] = {"semantics":round(decided-start,3),
                             "observations":round(fit_start-decided,3),
                             "fit_and_render":round(monotonic()-fit_start,3),
                             "total":round(monotonic()-start,3)}
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        # Publication and planning admission are separate. Missing owners already
        # have a record, a reason and a partial status verified by the audit.
        root.rename(args.output)
    return report


def main(argv=None):
    """Resolve the run profile and invoke reconstruction with the selected input and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Calibrated case containing both wrist RGB and depth images")
    parser.add_argument("output", type=Path, help="New experiment directory")
    parser.add_argument("--with-head", action="store_true", help="Require a calibrated head RGB-D packet in addition to the wrists")
    parser.add_argument("--instruction", help="Objects or task to interpret in the images")
    parser.add_argument("--semantics", type=Path, help="Reuse a previously saved semantic decision for this exact capture")
    parser.add_argument("--checkpoint", type=Path, required=True, help="MobileSAM TinyViT checkpoint")
    parser.add_argument("--prior-weights", type=Path, help="Local PriorDA model weights directory")
    contacts = parser.add_mutually_exclusive_group()
    contacts.add_argument("--infer-contacts", action="store_true", help="Let the scene reader select physically justified contacts in its existing request")
    contacts.add_argument("--relations", type=Path, help="Reviewed task- and capture-bound contact hypotheses")
    parser.add_argument("--config", type=Path, help="Experiment YAML overriding the packaged reconstruction parameters")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override runtime.device")
    parser.add_argument("--visibility-margins", type=Path, help="Override profile margins with per-camera margin_px and depth_margin_mm JSON")
    parser.add_argument("--model", help="Model for a fresh scene-level visual request")
    parser.add_argument("--semantic-timeout", type=int, help="Maximum seconds for the optional visual model request")
    parser.add_argument("--fit-depth",choices=("measured","stereo_only"),default="measured",
                        help="Stereo-only fits use RGB, masks and calibration; original depth is reserved for final verification")
    parser.add_argument("--depth-uncertainty", type=Path, help="Empirical wrist depth scatter profile for raw support gates")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank-by-mask", action="store_true", dest="rank_by_mask", default=True,
                      help="Grade independent seeds and fitted candidates in the frozen scene (default)")
    mode.add_argument("--single-fit", action="store_false", dest="rank_by_mask",
                      help="Run the historical single E8.1 fitting path")
    parser.add_argument("--workers", type=int, help="Maximum concurrent fit or scoring jobs (default: worker_pool.concurrency)")
    parser.add_argument("--hierarchical", action="store_true",
                        help="Run crop-level, physical-object and scene hypothesis searches with separate rewards")
    parser.add_argument("--assembly-repair", action=argparse.BooleanOptionalAction, default=None,
                        help="Stage 02.05 local assembly comparison before scene completion")
    parser.add_argument("--no-recovery-agent", action="store_true", help="Keep only the normal ranked results")
    parser.add_argument("--stage03-wrap", action=argparse.BooleanOptionalAction, default=None,
                        help="Evaluate a local CGAL bridge in Stage 03 of the hierarchical reconstruction")
    args = parser.parse_args(argv)
    if args.fit_depth=="stereo_only" and not args.hierarchical:
        parser.error("--fit-depth stereo_only requires the hierarchical route")
    if args.hierarchical and not args.rank_by_mask:
        parser.error("--hierarchical requires ranked material admission")

    if args.workers is not None and (not args.rank_by_mask or args.workers < 1):
        parser.error("--workers requires --rank-by-mask and a positive worker count")
    if args.output.exists():
        parser.error("Choose a new output directory")
    if not args.semantics and not args.instruction:
        parser.error("Supply a task instruction for this capture")
    overrides = {}
    if args.no_recovery_agent:
        overrides["recovery"] = {"enabled":False}
    if args.stage03_wrap is not None:
        overrides["hierarchy"]={"wrap_bridge":{"enabled":args.stage03_wrap}}
    if args.assembly_repair is not None:
        overrides.setdefault("hierarchy", {})["assembly_repair"] = {"enabled":args.assembly_repair}
    if args.device is not None:
        overrides["runtime"] = {"device": args.device}
    for field, value in (("model", args.model), ("timeout_s", args.semantic_timeout)):
        if value is not None:
            overrides.setdefault("semantics", {})[field] = value
    try:
        if args.visibility_margins:
            margins = json.loads(args.visibility_margins.read_text())
            if not isinstance(margins, dict) or set(margins) not in ({"left_wrist", "right_wrist"}, {"left_wrist", "right_wrist", "head"}):
                raise ValueError("Supply visibility margins for every camera")
            if any(not isinstance(row, dict) or set(row) != {"margin_px", "depth_margin_mm"} for row in margins.values()):
                raise ValueError("Supply both margin_px and depth_margin_mm for each camera")
            # A two-view override must not silently supply a default head in a three-view run.
            margins.setdefault("head", {"margin_px": None, "depth_margin_mm": None})
            overrides["observation"] = {"visibility_margins": margins}
        cfg = load_settings(args.config, overrides)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if cfg.hierarchy.get("assembly_repair") and not args.hierarchical:
        parser.error("Stage 02.05 requires --hierarchical")
    if cfg.hierarchy.wrap_bridge.enabled and not args.hierarchical:
        parser.error("Stage 03 wrap bridges require --hierarchical")
    args.model, args.semantic_timeout, args.device = cfg.semantics.model, cfg.semantics.timeout_s, cfg.runtime.device
    if args.rank_by_mask and set(cfg.worker_pool.depth_support) == {"calibrated"} and not args.depth_uncertainty:
        parser.error("The calibrated worker requires --depth-uncertainty")
    args.workers = args.workers or cfg.worker_pool.concurrency
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg.runtime.openblas_threads)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(cfg.runtime.torch_threads)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = cfg.runtime.cublas_workspace
    from wrist_reconstruction.observation.uncertainty import use_depth_profile
    args.depth_profile = json.loads(args.depth_uncertainty.read_text()) if args.depth_uncertainty else None
    start = monotonic()
    with use_settings(cfg), use_depth_profile(args.depth_profile if args.hierarchical or not args.rank_by_mask else None):
        try:
            report = run(args)
        except Exception as exc:
            if not args.hierarchical or isinstance(exc, FileExistsError):
                raise
            from wrist_reconstruction.hierarchy.transaction import interrupted_review
            interrupted = interrupted_review(args.output, exc)
            if interrupted.parent != args.output:
                parser.exit(1,f"Input unavailable. See {interrupted}/failure.json ({exc})\n")
            print(f"Primary handoff interrupted. See {interrupted}/failure.json ({exc})")
            report = dict(scene_status="partial", times_s=dict(total=round(monotonic()-start,3)))
            terminal_review(args, report, source=interrupted)
    print(f"{report['scene_status']} material scene in {report['times_s']['total']} s at {args.output}")
    if report["scene_status"] != "complete":
        raise SystemExit(2)
