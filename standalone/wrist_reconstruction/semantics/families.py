"""Validate the configured semantic shape shortlist."""
from wrist_reconstruction.settings import settings


def validate_ranks(ranks, entities):
    """Require a complete per-entity ranked shortlist containing supported family names only."""
    if not isinstance(ranks, dict) or set(ranks) != set(entities):
        raise ValueError("Supply ranked hypotheses for every instance")
    sem = settings().semantics
    for name, options in ranks.items():
        if (not isinstance(options, list) or not sem.minimum_families <= len(options) <= sem.maximum_families or
                not all(isinstance(v, str) and v in sem.enabled_families for v in options) or len(set(options)) != len(options)):
            raise ValueError(f"{name}: expected {sem.minimum_families}–{sem.maximum_families} distinct enabled representations")
