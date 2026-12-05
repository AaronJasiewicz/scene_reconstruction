"""Fit the E6/E8.1 semantic hypotheses with two-view silhouette coverage."""
import argparse
import math
from pathlib import Path

from ..e81.__main__ import main as reconstruct
from ..e81.settings import read_yaml


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--coverage-config", type=Path, default=Path(__file__).with_name("parameters.yaml"))
    parser.add_argument("--topology-config", type=Path, help="Override the post-fit material policy")
    args, remaining = parser.parse_known_args()
    policy = read_yaml(args.coverage_config)
    band = policy.get("coverage_band_px")
    order = policy.get("refit_order")
    if (set(policy) != {"coverage_band_px", "refit_order"} or type(band) not in (int, float)
            or not math.isfinite(band) or band < 0 or not isinstance(order, list)
            or not all(isinstance(s, str) and s in ("conditioned_e6", "paired_ends", "constrain_rays") for s in order)
            or len(set(order)) != len(order)):
        parser.error("Expected nonnegative coverage_band_px and unique refit_order entries: conditioned_e6, paired_ends, constrain_rays")

    from .landmarks import PAIRED_END_GUIDANCE, extract_ends
    from ..topology import topology_decisions
    from ..topology.openings import GUIDANCE
    from ..topology.decisions import frozen_request
    landmarks = {}
    def prepare(objects, sizes):
        stripped, _ = topology_decisions(objects)
        parsed, ends = extract_ends(stripped, sizes)
        landmarks.update(ends)
        return parsed

    topology_config = args.topology_config

    def fit(*args):
        from .workflow import reconstruct_objects
        return reconstruct_objects(*args, policy=policy, landmarks=landmarks)

    def finalize(case, output, report):
        from ..topology.workflow import shell_scene
        material = shell_scene(case, output, output / "topology", config=topology_config)
        for name, result in material["objects"].items():
            row = report["objects"].setdefault(name, {})
            if "unresolved" in row:
                row["exterior_fit_note"] = row.pop("unresolved")
            row["planning_geometry"] = result["geometry"]
        report["material_scene"] = "topology"

    reconstruct(remaining, fitter=fit, guidance=PAIRED_END_GUIDANCE + "\n" + GUIDANCE, prepare=prepare,
                visual_request=frozen_request, finalize=finalize,
                description=__doc__ + " Use --coverage-config FILE for the two-view policy.")


if __name__ == "__main__":
    main()
