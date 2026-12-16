"""Select the starting mesh for E8.1 after the original E6 shape family decision."""
import numpy as np
from wrist_reconstruction.settings import settings
from wrist_reconstruction.exterior.boundary import audit_passes
from wrist_reconstruction.exterior.shapes import envelope_distance
from wrist_reconstruction.exterior.centerline import stations
from wrist_reconstruction.observation.visibility import SIDES


def _evidence(candidate, tube, bounds, heldout):
    """Measure an E6 mesh in each original wrist and its envelope against held-out depth cells."""
    audits = [boundary.validate(candidate["mesh"], exterior=True) for boundary in bounds]
    geometry = stations(candidate["controls"], tube)
    distance = np.abs(envelope_distance(heldout, geometry, tube))
    evidence = {
        "visible_iou": [row["visible_iou"] for row in audits],
        "heldout_median_mm": float(np.median(distance) * 1000),
        "violating_pixels": [row["violating_pixels"] for row in audits],
        "max_exterior_px": [row["max_exterior_px"] for row in audits],
        "off_camera_vertices": [row["off_camera_vertices"] for row in audits],
        "mesh_within_e6_boundary": all(audit_passes(row) for row in audits),
    }
    percentile = settings().selection.depth_percentile
    if percentile != 50:
        evidence["heldout_score_mm"] = float(np.percentile(distance, percentile) * 1000)
    return evidence


def _preferred_source(seed, fit):
    """Replace the constrained fit only when the seed dominates both observation cues."""
    policy = settings().selection
    if policy.seed_policy == "fit_only":
        return "fit"
    if policy.seed_policy == "admitted_only" and not seed["mesh_within_e6_boundary"]:
        return "fit"
    reduce_wrist = min if policy.seed_wrist_metric == "worst" else np.mean
    seed_iou, fit_iou = reduce_wrist(seed["visible_iou"]), reduce_wrist(fit["visible_iou"])
    score = "heldout_median_mm" if policy.depth_percentile == 50 else "heldout_score_mm"
    seed_depth, fit_depth = seed[score], fit[score]
    iou_gain, depth_gain = seed_iou - fit_iou, fit_depth - seed_depth
    if (iou_gain >= 0 and depth_gain >= 0
            and (iou_gain > policy.seed_min_iou_gain or depth_gain > policy.seed_min_depth_gain_mm)):
        return "seed"
    return "fit"


def choose(alternatives, views):
    """Choose seed or fit within each already selected family and return per-object evidence.

    Each entry contains seed and fit meshes and their control arrays, both E6
    camera boundaries in capture order, and held-out metric points in metres.
    Return the source per instance and the measured basis for each decision.
    The E6 audit accompanies the selected shape; an out-of-boundary seed can
    remain a provisional shape estimate. Semantic relations do not supply
    unmeasured metric evidence for this choice.
    """
    if not set(SIDES).issubset(views):
        raise ValueError("Selection requires the two original wrist views")
    choices, diagnostics = {}, {}
    for name, entry in alternatives.items():
        if len(entry["bounds"]) != len(SIDES) or len(entry["heldout"]) == 0:
            raise ValueError(f"{name}: selection requires two boundaries and held-out depth")
        tube = entry["family"].endswith("swept_tube")
        evidence = {
            source: _evidence(entry[source], tube, entry["bounds"], entry["heldout"])
            for source in ("seed", "fit")
        }
        source = _preferred_source(evidence["seed"], evidence["fit"])
        choices[name] = source
        diagnostics[name] = {
            "source": source, "provisional_boundary": not evidence[source]["mesh_within_e6_boundary"],
            "evidence": evidence,
        }
    return choices, diagnostics
