"""Compare the E6 shape with end-conditioned sweeps using every localized view."""
import numpy as np
from wrist_reconstruction.exterior.shapes import envelope_distance, fit_shape, mesh_from_stations
from wrist_reconstruction.exterior.centerline import stations
from wrist_reconstruction.coverage.metrics import coverage_constraints, evaluate, score
from wrist_reconstruction.coverage.initialization import condition_ends
from wrist_reconstruction.semantics.landmarks import align_ends
from wrist_reconstruction.capture import CAMERAS


def preferred(new, old, baseline, tolerance):
    """Qualify a complete model first. For partial models, reduce missing area within the original evidence."""
    rank = score(new, tolerance)
    if rank == (False, 0., 0):
        return score(old, tolerance) != rank
    if rank[0] or rank[2] >= score(old, tolerance)[2]:
        return False
    for side, row in new.items():
        ref = baseline[side]
        if row["visible_iou"] < ref["visible_iou"]:
            return False
        gaps = [row["max_gap_px"], *row.get("paired_end_gaps_px", [])]
        original = [ref["max_gap_px"], *ref.get("paired_end_gaps_px", [])]
        if any(a is None or (b is not None and a > b+tolerance) for a,b in zip(gaps, original)):
            return False
    return True


def sweep_observations(candidate, landmarks):
    """Associate the two ends from ordered E6 stereo matches or paired semantic landmarks."""
    bounds = candidate["bounds"]
    paths, stereo = candidate["stereo_observations"]
    roles = [b.view.get("role", CAMERAS[i]) for i,b in enumerate(bounds)]
    tips = [np.rint(p[[0,-1],:2]).astype(int) if p is not None else np.empty((0,2), int)
            for p in paths]
    origin = "stereo_medial_paths"
    if landmarks is not None:
        # Legacy two-camera annotations refer only to the wrists, even in a three-camera run.
        indices = [i for i,s in enumerate(roles) if s in CAMERAS[:len(landmarks)] and len(tips[i])]
        if len(indices) >= 2:
            semantic = np.array([landmarks[CAMERAS.index(roles[i])] for i in indices])
            if all(bounds[i].original[uv[:,1], uv[:,0]].all() for i,uv in zip(indices, semantic)):
                for i,uv in zip(indices, align_ends(semantic, [tips[i] for i in indices])):
                    tips[i] = uv
                origin = "semantic_paired_ends"
            else:
                origin = "stereo_medial_paths_after_out_of_mask_landmark"
    evidence = {"end_source": origin, "path_match_span": stereo["span"],
                "end_cameras": roles, "end_pixels": [p.tolist() for p in tips]}
    return paths, tips, evidence


class CoverageReview:
    """Preserve the accepted baseline and collect visible evidence for each replacement."""
    def __init__(self, policy, landmarks=None):
        self.policy = policy
        self.landmarks = landmarks or {}
        self.panels = {}

    def __call__(self, name, candidate, mesh, controls):
        family, bounds, seed = candidate["family"], candidate["bounds"], candidate["seed"]
        tube = family.endswith("swept_tube")
        tolerance = self.policy["coverage_band_px"]
        paths, tips, evidence = sweep_observations(candidate, self.landmarks.get(name)) if tube else (None, None, {})
        seed_rows, seed_panels, _ = evaluate(bounds, seed["mesh"], seed["controls"], tips, tolerance)
        original, panels, misses = evaluate(bounds, mesh, controls, tips, tolerance)
        rows, best_panels, new_seed_panels = original, panels, seed_panels
        evidence.update(seed=seed_rows, original=original, trials=[])
        source = "e81"
        chosen_family = family

        if tube and self.policy["refit_order"] and score(original, tolerance) != (False, 0., 0):
            initial, changed = condition_ends(seed["controls"], paths, tips, bounds, tolerance, family == "uniform_swept_tube")
            try:
                seed_mesh = mesh_from_stations(stations(initial, True), True)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                evidence["conditioning_error"] = str(exc)
                initial, changed = seed["controls"], [False, False]
            else:
                conditioned, new_seed_panels, _ = evaluate(bounds, seed_mesh, initial, tips, tolerance)
                evidence.update(conditioned_seed=conditioned, ends_reseeded=changed)
            witnesses = [set(items) for items in misses]
            original_controls = controls
            for method in self.policy["refit_order"]:
                if method == "conditioned_e6" and not any(changed):
                    continue
                extra = start = None
                if method == "paired_ends":
                    extra = coverage_constraints(bounds, [set() for _ in bounds], tips, tolerance)
                    start = original_controls
                elif method == "constrain_rays":
                    extra = coverage_constraints(bounds, witnesses, tips, tolerance)
                    start = controls
                record = {"method": method, "passed_exterior": False, "retained": False}
                evidence["trials"].append(record)
                try:
                    fitted, info = fit_shape(family, initial, bounds, candidate["train"], candidate["heldout"],
                                             initial=start, coverage_margin=extra,
                                             corroborated=candidate.get("corroborated"), prior=candidate.get("prior"))
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    # An optional refit must not invalidate an already audited mesh.
                    record["error"] = str(exc)
                    continue
                if fitted is None:
                    continue
                record["passed_exterior"] = True
                proposal = np.asarray(info["controls_xyzr_m"])
                checked, images, gaps = evaluate(bounds, fitted, proposal, tips, tolerance)
                record["missed_px"] = {s:v["missed_px"] for s,v in checked.items()}
                if preferred(checked, rows, original, tolerance):
                    mesh, controls, rows, best_panels, source = fitted, proposal, checked, images, method
                    record["retained"] = True
                    for pool, new in zip(witnesses, gaps):
                        pool.update(new)
                if score(rows, tolerance) == (False, 0., 0):
                    break
            if score(rows, tolerance) != (False, 0., 0):
                for alternative in candidate.get("alternatives", []):
                    if not alternative["family"].endswith("swept_tube"):
                        continue
                    other = alternative["fit"]
                    checked, images, _ = evaluate(bounds, other["mesh"], other["controls"], tips, tolerance)
                    if score(checked, tolerance) == (False, 0., 0):
                        mesh, controls, rows, best_panels = other["mesh"], other["controls"], checked, images
                        chosen_family, source = alternative["family"], "alternate_e6_family"
                        break
        self.panels[name] = (tuple(rows), [seed_panels, new_seed_panels, panels, best_panels])
        evidence.update(final=rows, final_source=source, qualified=score(rows, tolerance) == (False, 0., 0))
        if tube:
            error = 1000 * np.abs(envelope_distance(candidate["heldout"], stations(controls, True), True))
            evidence["final_heldout_p50_p90_mm"] = np.percentile(error, [50, 90]).round(3).tolist()
        details = {"coverage": evidence, "family": chosen_family}
        if not evidence["qualified"]:
            details["unresolved"] = "Partial silhouette coverage, unmatched end, or exterior boundary violation"
        return mesh, controls, details
