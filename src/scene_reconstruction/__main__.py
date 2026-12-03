"""Replay and compare geometry methods on a saved RGB-D task, or open a saved surface."""
import argparse
from pathlib import Path

from .reconstruction import BACKENDS


def main(argv=None):
    """Run the offline reconstruction or display its saved mesh."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    run = commands.add_parser("replay", help="Reconstruct and reproject both saved wrist views")
    run.add_argument("task", type=Path)
    run.add_argument("--prompts", type=Path, help="Default: prompts.json in the case directory")
    run.add_argument("--output", type=Path, help="Default: output/<case> under the current directory")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--backend", choices=list(BACKENDS), nargs="+", default=["pyvista"],
                     help="Run one or more meshers on the same segmentation and metric samples")
    run.add_argument("--spacing-mm", type=float, default=3)
    run.add_argument("--agreement-mm", type=float, required=True, help="Maximum other-wrist optical Z residual")
    run.add_argument("--max-edge-mm", type=float, required=True, help="Longest measured triangle edge")
    ingest = commands.add_parser("import-harbor", help="Copy the two frozen wrists and prompts into a portable case")
    ingest.add_argument("task", type=Path)
    ingest.add_argument("--prompts", type=Path, required=True)
    ingest.add_argument("--output", type=Path, help="Default: input/<task> under the current directory")
    view = commands.add_parser("view", help="Orbit the saved partial meshes, or save a still")
    view.add_argument("mesh", type=Path)
    view.add_argument("--screenshot", type=Path)
    view.add_argument("--wrist", choices=["left", "right"], help="Show measured triangles from one camera")
    view.add_argument("--checked-only", action="store_true", help="Show only triangles supported in both images")
    args = parser.parse_args(argv)
    if args.command == "view":
        from .views import show_scene
        show_scene(args.mesh, args.screenshot, args.wrist, args.checked_only)
    elif args.command == "import-harbor":
        from .cases import import_harbor
        print(import_harbor(args.task, args.prompts, args.output or Path("input") / args.task.name))
    else:
        from .replay import replay
        replay(args.task, args.prompts or args.task / "prompts.json", args.output or Path("output") / args.task.name,
               args.checkpoint, args.device,
               args.spacing_mm / 1000, args.agreement_mm / 1000, args.max_edge_mm / 1000, args.backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
