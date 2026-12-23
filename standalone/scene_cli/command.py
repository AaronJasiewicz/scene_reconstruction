"""Capture both wrists and the fixed head, then run hierarchical reconstruction."""
import argparse
from datetime import datetime, timezone
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .realman_capture import capture_process
from .preview import confirm_capture
from .rig import DEFAULT_RIG, load_rig
from .weights import cache_dir
from wrist_reconstruction import pipeline
from wrist_reconstruction.capture import CAMERAS, case_sources

PACKAGE = Path(__file__).resolve().parent
PROFILE = PACKAGE / "three_camera.yaml"
DEFAULT_INSTRUCTION = (
    "Reconstruct every individual movable object in the center work area of the tabletop. "
    "Include the small objects and any separate items partially obscured by others. "
    "Exclude the table itself, its surface, background, robot and calibration equipment. "
    "Preserve physical ownership, continuity and usable openings. "
    "Use all three camera views for every object and structural part visible in them. "
    "Identify objects from these images alone."
)


def validate_case(case):
    from wrist_reconstruction.rgbd import load_view
    scene, folders = case_sources(case)
    serials = set()
    for role in CAMERAS:
        transform = scene.get("transforms", {}).get(role)
        if not transform or transform.get("T_platform_from_camera") is None:
            raise ValueError(f"Missing metric transform for {role}")
        view = load_view(folders / role, transform)
        serials.add(view["capture_key"][0])
    if len(serials) != len(CAMERAS):
        raise ValueError("The three views require distinct camera serials")


def capture(case, rig, packets):
    """Only publish a new input after all three packets pass the numerical reader."""
    case.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=case.parent, prefix=".capture-") as temp:
        target = Path(temp) / case.name
        capture_process(target, rig=rig, packets=packets)
        validate_case(target)
        if case.exists():
            raise FileExistsError(case)
        target.rename(case)


def check_runtime(args):
    required = ("numpy", "cv2", "scipy", "skimage", "PIL", "pyvista", "vtkmodules",
                "fastjsonschema", "torch", "torchvision", "torch_cluster", "timm",
                "mobile_sam", "prior_depth_anything", "_wrist_pcl", "CGAL")
    missing = [module for module in required if find_spec(module) is None]
    files = [args.checkpoint, args.prior_weights / "depth_anything_v2_vitb.pth",
             args.prior_weights / "prior_depth_anything_vitb_1_1.pth"]
    missing.extend(str(path) for path in files if not path.is_file() or not path.stat().st_size)
    if not args.semantics and not shutil.which("codex"):
        missing.append("codex CLI")
    if missing:
        raise ValueError("Missing reconstruction dependencies: " + ", ".join(missing))
    if args.check:
        from wrist_reconstruction.settings import load_settings
        cfg = load_settings(PROFILE)
        from importlib import import_module
        for module in (*required, "CGAL.CGAL_Alpha_wrap_3"):
            import_module(module)
        if not args.semantics:
            subprocess.run(["codex", "login", "status"], check=True)
            sem = cfg.semantics
            from wrist_reconstruction.semantics.codex_reader import local_catalog
            with TemporaryDirectory() as tmp:
                local = sem.model_catalog == "prefer_bundled" and local_catalog(tmp, args.model or sem.model, sem.timeout_s)
                print(f"Visual reader {args.model or sem.model} using " +
                      ("the bundled Codex model list." if local else "normal Codex discovery."))
        print("Reconstruction imports and local weight paths OK.")


def main(argv=None):
    cache = cache_dir()
    source = PACKAGE.parent
    workspace = source if (source / "pyproject.toml").is_file() else Path.cwd()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check dependencies and calibration offline, without acquiring images")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-only", action="store_true", help="Save a calibrated input without running inference")
    mode.add_argument("--case", type=Path, help="Reuse a portable three-camera input without contacting the robot")
    parser.add_argument("--no-preview", action="store_true", help="Capture immediately without opening the live camera window")
    parser.add_argument("--rig", type=Path, help="Override the packaged RealMan rig for acquisition or packet conversion")
    parser.add_argument("--packets", type=Path, help="Import state.json and aligned camera packets, computing new transforms offline")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--instruction", help="Replace the default movable tabletop objects instruction")
    choices.add_argument("--semantics", type=Path, help="With --case, replay matching hierarchy/proposals.json or rejected_observations.json offline")
    parser.add_argument("--no-recovery-agent", action="store_true", help="Skip terminal inspection recovery")
    parser.add_argument("--assembly-repair", action="store_true", help="Try one bounded Stage 02.05 assembly comparison")
    parser.add_argument("--model", help="Override the configured visual reader for a fresh interpretation")
    parser.add_argument("--workspace", type=Path, default=workspace, help="Parent of inputs/ and output/")
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get(
        "SAM_CHECKPOINT", cache / "mobile_sam.pt"))
    parser.add_argument("--prior-weights", type=Path, default=os.environ.get(
        "PRIOR_WEIGHTS", cache))
    args = parser.parse_args(argv)
    if args.case and (args.rig or args.packets):
        parser.error("--case preserves its own calibration and cannot be combined with --rig or --packets")
    if args.semantics and (not args.case or not args.semantics.is_file()):
        parser.error("--semantics requires --case and an existing proposal file")
    if args.model is not None and (not args.model.strip() or args.capture_only or args.semantics):
        parser.error("--model requires a fresh visual request and a non-empty model name")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must contain a task")
    if args.capture_only and args.instruction is not None:
        parser.error("--instruction requires reconstruction")
    try:
        if not args.capture_only:
            check_runtime(args)
        rig = None if args.case else load_rig(args.rig or DEFAULT_RIG)
        if not (args.case or args.packets or args.check or args.no_preview):
            print("Arrange the objects in the preview. Enter captures, Esc cancels.", flush=True)
            if not confirm_capture(rig):
                print("Cancelled. No capture saved.")
                return
        workspace = args.workspace.resolve()
        run = datetime.now(timezone.utc).strftime("scene_%Y%m%dT%H%M%S_%fZ")
        case = args.case.resolve() if args.case else workspace / "inputs" / run
        if args.case:
            validate_case(case)
        elif args.check:
            if args.packets:
                with TemporaryDirectory() as temp:
                    capture(Path(temp) / run, rig, args.packets)
            else:
                capture_process(None, rig=rig)
        else:
            if not args.packets:
                print("Acquiring left wrist, right wrist and head RGB-D. Keep the rig still.", flush=True)
            capture(case, rig, args.packets)
        if args.check:
            print("Offline checks passed. No cameras or controllers were contacted.")
            return
        print(f"Input    {case}", flush=True)
        if args.capture_only:
            return
        output = workspace / "output" / run
        print(f"Output   {output}", flush=True)
        if not args.semantics:
            print("Checking for saved observations before requesting a fresh visual reading.", flush=True)
        request = (["--semantics", str(args.semantics)] if args.semantics else
                   ["--instruction", args.instruction or DEFAULT_INSTRUCTION])
        if args.model:
            request.extend(["--model", args.model])
        try:
            pipeline.main([str(case), str(output), "--with-head", "--hierarchical", "--config", str(PROFILE),
                           "--checkpoint", str(args.checkpoint), "--prior-weights", str(args.prior_weights),
                           *(["--no-recovery-agent"] if args.no_recovery_agent else []),
                           *(["--assembly-repair"] if args.assembly_repair else []), *request])
        except SystemExit as exc:
            review = output / "00_REVIEW.md"
            if exc.code == 2 and review.is_file():
                print(f"Inspection only. Review the meshes and admission issues in {review}")
            raise
        print(f"Review   {output / '00_REVIEW.md'}")
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"{exc.cmd[0]} exited with code {exc.returncode}. See the diagnostic above.\n")
    except (OSError, ValueError, ImportError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Scene reconstruction: {exc}\n")


if __name__ == "__main__":
    main()
