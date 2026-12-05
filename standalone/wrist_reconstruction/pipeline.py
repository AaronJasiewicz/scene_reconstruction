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
    if args.semantics:
        saved = json.loads(args.semantics.read_text())
        if saved["capture"] != capture or (instruction and instruction != saved["instruction"]):
            raise ValueError("Saved semantics belong to a different capture or instruction")
        objects, instruction, origin = saved["objects"], saved["instruction"], "replayed_semantics"
    else:
        objects, origin = frozen_request(cameras, sizes, instruction, args.model, args.semantic_timeout,
                                         guidance=PAIRED_END_GUIDANCE + "\n" + GUIDANCE, capture=capture, scene=scene)
    stripped, _ = topology_decisions(objects)
    numerical, landmarks = extract_ends(stripped, sizes)
    prompts, ranks, corrected, unmatched = inputs(numerical, sizes)
    corrected = select_depth(corrected, objects) & prompts.keys()
    decided = monotonic()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent, prefix=".reconstruction-") as tmp:
        # Stage all outputs together; only a completed reconstruction becomes visible.
        root = Path(tmp) / "run"
        root.mkdir()
        decisions = {"capture":capture, "instruction":instruction, "origin":origin, "objects":objects}
        if origin in ("visual_request", "cached_visual_request"):
            decisions["model"] = args.model
        (root / "semantics.json").write_text(json.dumps(decisions, indent=2, allow_nan=False) + "\n")
        obs = {}
        if prompts:
            obs = observe(args.case, prompts, corrected, args.checkpoint, args.prior_weights, args.device,
                          root)
            fit_start = monotonic()
            report = reconstruct_objects(args.case, prompts, ranks, root / "masks.npz", root / "observed.npz", root,
                                         policy=dict(cfg.coverage), landmarks=landmarks)
        else:
            fit_start = monotonic()
            report = {"task":scene["task_id"], "context":scene["context_id"], "frame":scene["frame"], "objects":{}}
            save_surfaces(root / "selected.npz", {}, scene["frame"], "e81_image_reconstruction")
        report["objects"].update(unmatched)
        material = shell_scene(args.case, root, root / "topology")
        for name, result in material["objects"].items():
            row = report["objects"].setdefault(name, {})
            if "unresolved" in row:
                row["exterior_fit_note"] = row.pop("unresolved")
            row["planning_geometry"] = result["geometry"]
        report["material_scene"] = "topology"
        report["observations"] = obs
        report["settings"] = save_profile(cfg, args.output)
        report["runtime"] = {"device": args.device, "torch": str(torch.__version__),
                             "torch_threads": torch.get_num_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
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
    parser.add_argument("--config", type=Path, help="Experiment YAML overriding the packaged reconstruction parameters")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override runtime.device")
    parser.add_argument("--visibility-margins", type=Path, help="Per-wrist calibrated margin_px and depth_margin_mm JSON, in place of case controls")
    parser.add_argument("--model", help="Model for a fresh scene-level visual request")
    parser.add_argument("--semantic-timeout", type=int, help="Maximum seconds for the optional visual model request")
    args = parser.parse_args(argv)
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
    os.environ["OPENBLAS_NUM_THREADS"] = str(cfg.runtime.openblas_threads)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(cfg.runtime.torch_threads)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = cfg.runtime.cublas_workspace
    with use_settings(cfg):
        report = run(args)
    total = len(report["objects"])
    count = sum(row.get("coverage", {}).get("qualified", False) for row in report["objects"].values())
    print(f"{total} planning representations; {count}/{total} exteriors meet two-view coverage "
          f"in {report['times_s']['total']} s at {args.output}")
