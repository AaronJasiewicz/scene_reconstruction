"""Use the normal E8.1 observation and fitting stages, then review each proposed mesh."""
from pathlib import Path
from wrist_reconstruction.exterior.fit import fit


def reconstruct_objects(case, prompts, ranks, masks, observed, output, *, policy, landmarks):
    """Fit captured instances. Export the best proposals with separate completeness verdicts."""
    from wrist_reconstruction.coverage.review import CoverageReview
    review = CoverageReview(policy, landmarks)
    report = fit(case, prompts, ranks, masks, observed, output, review=review, backend="two_view_fit")
    report["coverage_policy"] = policy
    if review.panels:
        from wrist_reconstruction.render.coverage import write_panels
        from wrist_reconstruction.render.meshes import write_mesh_views
        write_panels(Path(output)/"coverage.png", review.panels)
        write_mesh_views(output)
    return report
