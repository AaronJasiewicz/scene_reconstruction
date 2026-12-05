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
    run.add_argument("--output", type=Path, help="Default: outputs/<case> under the current directory")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--depth-correction", choices=("raw", "interpolate", "dfnet", "priorda"), default="raw")
    run.add_argument("--prior-weights", type=Path, help="Directory containing both PriorDA ViT-B weights (default: model hub)")
    run.add_argument("--exclude-target-priors", action="store_true", help="Withhold selected object depths from the PriorDA input")
    run.add_argument("--dfnet-checkpoint", type=Path,
                     default=Path.home() / ".cache/scene_reconstruction/dfnet/checkpoint.tar")
    run.add_argument("--correct-entities", nargs="+", help="Apply correction to these prompt names (default: all)")
    run.add_argument("--device", default="cpu")
    run.add_argument("--backend", choices=list(BACKENDS), nargs="+", default=["pyvista"],
                     help="Run one or more meshers on the same segmentation and metric samples")
    visibility = run.add_mutually_exclusive_group()
    visibility.add_argument("--visibility-controls", type=Path, help="Paired registration and shared-surface controls for this capture")
    visibility.add_argument("--silhouette-margin-px", type=float, help="Explicit pixel tolerance for a sensitivity run, using --agreement-mm in depth")
    run.add_argument("--spacing-mm", type=float, default=3)
    run.add_argument("--agreement-mm", type=float, required=True, help="Maximum other-wrist optical Z residual")
    run.add_argument("--max-edge-mm", type=float, required=True, help="Longest measured triangle edge")
    check = commands.add_parser("filter-cloud", help="Test existing PCL points against opposite-wrist measured free space")
    check.add_argument("task", type=Path)
    check.add_argument("source", type=Path, help="Original replay directory with pcl.npz")
    mode = check.add_mutually_exclusive_group()
    mode.add_argument("--opposite-mask", action="store_true",
                      help="Show four source/destination projections and refit with opposite-view occlusion")
    mode.add_argument("--strict-mask", action="store_true", help="Intersect the original wrist masks and refit PyVista")
    mode.add_argument("--controls", type=Path, help="Default: visibility_controls.npz in the case directory")
    check.add_argument("--masks", type=Path, help="Use a saved instance-mask archive")
    check.add_argument("--checkpoint", type=Path, help="Original MobileSAM weights for older runs without saved masks")
    check.add_argument("--output", type=Path, help="Default: a sibling directory named for the selected filter")
    ingest = commands.add_parser("import-harbor", help="Copy the two frozen wrists and prompts into a portable case")
    ingest.add_argument("task", type=Path)
    ingest.add_argument("--prompts", type=Path, required=True)
    ingest.add_argument("--output", type=Path, help="Default: inputs/<task> under the current directory")
    view = commands.add_parser("view", help="Orbit the saved partial meshes, or save a still")
    view.add_argument("mesh", type=Path)
    view.add_argument("--screenshot", type=Path)
    view.add_argument("--wrist", choices=["left", "right"], help="Show measured triangles from one camera")
    view.add_argument("--checked-only", action="store_true", help="Show only triangles supported in both images")
    args = parser.parse_args(argv)
    if args.command == "view":
        from .views import show_scene
        show_scene(args.mesh, args.screenshot, args.wrist, args.checked_only)
    elif args.command == "filter-cloud":
        if args.opposite_mask:
            from .opposite_refit import refit_opposite
            output = args.output or args.source.with_name(args.source.name + "_opposite_refit")
            refit_opposite(args.task, args.source, output, args.checkpoint, args.masks)
            print(output / "pyvista.npz")
        elif args.strict_mask:
            from .strict_refit import refit_masks
            output = args.output or args.source.with_name(args.source.name + "_strict_refit")
            refit_masks(args.task, args.source, output, args.checkpoint, args.masks)
            print(output / "pyvista.npz")
        else:
            from .filter_cloud import filter_cloud
            output = args.output or args.source.with_name(args.source.name + "_visibility")
            report = filter_cloud(args.task, args.source, output, args.controls or args.task / "visibility_controls.npz",
                                  args.checkpoint, args.masks)
            print(f"{output}: visibility test {report['filter_seconds']} s")
    elif args.command == "import-harbor":
        from .cases import import_harbor
        print(import_harbor(args.task, args.prompts, args.output or Path("inputs") / args.task.name))
    else:
        from .replay import replay
        case_name = args.task.name
        if args.depth_correction != "raw":
            case_name += f"_{args.depth_correction}"
        if args.exclude_target_priors:
            case_name += "_masked"
        if args.visibility_controls is not None:
            case_name += "_visibility_replay"
        if args.silhouette_margin_px is not None:
            case_name += f"_visibility_{args.silhouette_margin_px:g}px_{args.agreement_mm:g}mm"
        replay(args.task, args.prompts or args.task / "prompts.json", args.output or Path("outputs") / case_name,
               args.checkpoint, args.device,
               args.spacing_mm / 1000, args.agreement_mm / 1000, args.max_edge_mm / 1000, args.backend,
               args.depth_correction, args.dfnet_checkpoint, args.correct_entities,
               args.prior_weights, args.exclude_target_priors, args.silhouette_margin_px, args.visibility_controls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
