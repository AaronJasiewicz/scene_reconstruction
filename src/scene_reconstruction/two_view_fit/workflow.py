"""Use the normal E8.1 observation and fitting stages, then review each proposed mesh."""
from pathlib import Path

from ..e81.fitting import fit


def reconstruct_objects(case, prompts, ranks, masks, observed, output, *, policy, landmarks):
    """Fit captured instances. Export the best proposals with separate completeness verdicts."""
    from .review import CoverageReview
    review = CoverageReview(policy, landmarks)
    report = fit(case, prompts, ranks, masks, observed, output, review=review, backend="two_view_fit")
    report["coverage_policy"] = policy
    if review.panels:
        from .visuals import write_panels
        from .mesh_views import write_mesh_views
        write_panels(Path(output)/"coverage.png", review.panels)
        write_mesh_views(output)
    return report
