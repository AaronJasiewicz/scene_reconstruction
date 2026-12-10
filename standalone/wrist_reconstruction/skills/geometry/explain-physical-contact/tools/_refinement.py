"""Refine task-selected subjects against fixed, reconstructed material in dependency order."""
from time import monotonic

import numpy as np

from wrist_reconstruction.material.openings import localize
from wrist_reconstruction.exterior.boundary import measured_split
from wrist_reconstruction.exterior.depth_evidence import corroborated_cells, max_surface_error_mm
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._constraints import Evidence, region_points
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._geometry import MeshField, Shape, intersecting_material
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._solver import check_time, contact_readout, propose, validate
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface


def target_regions(subject, requests, material, exterior, openings, reports, cfg):
    """Sample each requested target region in scene coordinates and set its site separation.

    Inputs: subject, directed requests, scene geometry, material reports and profile.
    Returns: requested regions, target sites and minimum separation in metres.
    """
    regions = []
    for request in requests:
        target = request["target"]
        wall = reports[target].get("thickness", {}).get("uniform_thickness_mm", 0.)
        points = region_points(request, material[target], exterior[target], openings.get(target, []), wall, cfg)
        span = min(np.ptp(points, axis=0).max(), np.ptp(material[subject].points, axis=0).max())
        regions.append((request, points, cfg.site_separation_fraction * span))
    return regions


def search_family(shape, regions, evidence, reference, field_values, others, trial, cfg, deadline):
    """Return an admitted parameter step, or the evaluated mesh closest to the requested sites.

    Inputs: family, target regions, evidence, reference distances, other materials and deadline.
    Returns: admitted step and mesh if available, plus the closest rejected proposal.
    """
    failed = closest = None
    worst_gap = np.inf
    required = sum(request["sites"] for request, _, _ in regions)
    trial["search"] = []
    for priority in cfg.proposal_contact_weights:
        proposal = propose(shape, regions, evidence, reference, cfg, deadline,
                           failed=failed, contact_priority=priority)
        scales = iter(cfg.admission_scales)
        scale = next(scales)
        lower = upper = None
        remaining = cfg.bracket_steps
        while scale is not None:
            check_time(deadline)
            step = proposal * scale
            mesh = shape.surface(step)
            reason, metrics = validate(mesh, field_values, evidence, regions, others, cfg, deadline)
            if reason is None:
                trial.update(metrics, scale=scale)
                return (step, mesh), closest
            gaps = [g for contact in metrics["contacts"] for g in contact["gaps_mm"]]
            if len(gaps) == required and max(gaps) < worst_gap:
                worst_gap = max(gaps)
                closest = (worst_gap, mesh, metrics, reason)
            trial["search"].append(dict(scale=scale, reason=reason,
                                        gaps_mm=[r["gaps_mm"] for r in metrics["contacts"]],
                                        **{k: v for k, v in metrics.items() if k != "contacts"}))
            if reason == "contact gap or insufficient sites":
                lower = scale
                if upper is None:
                    failed = mesh
                    break
            else:
                upper, failed = scale, mesh
            if lower is None:
                scale = next(scales, None)
            elif remaining:
                scale = (lower + upper) / 2
                remaining -= 1
            else:
                break
    trial["reason"] = reason
    return None, closest


def refine_subject(name, record, material, exterior, openings, reports, fits, alternatives,
                   raw, views, specs, policy, cfg, deadline):
    """Publish a validated subject or retain its nominal geometry with a diagnostic proposal.

    Inputs: one selected subject with its record, shared material scene, alternative fits and capture evidence.
    Returns: closest rejected mesh for display when available; updates an admitted subject in place.
    """
    check_time(deadline)
    requests = record["requests"]
    if name not in material or name not in raw or not len(raw[name].points):
        raise ValueError("Subject lacks a metric material or measured surface")
    participants = {name, *(r["target"] for r in requests)}
    if any(obj not in material or reports[obj].get("planning_use") in ("occupancy_only", "exterior_only")
           for obj in participants):
        raise ValueError("Contact needs resolved material geometry for each participant")

    reference = MeshField(material[name])
    regions = target_regions(name, requests, material, exterior, openings, reports, cfg)
    record["before"], _ = contact_readout(reference, regions, cfg)
    others = {obj: mesh for obj, mesh in material.items() if obj != name}
    if all(r["met"] for r in record["before"]) and not any(
            intersecting_material(material[name], m) for m in others.values()):
        record["outcome"] = "already_satisfied"
        return None

    if reports[name].get("geometry") == "part_assembly":
        record["reason"] = "Contact measured at the captured link poses; joint-aware contact refinement is unavailable"
        return None

    evidence = Evidence(name, views, raw[name], material[name])
    record["samples"] = {"corroborated": int(evidence.reliable.sum()),
                         "single_view": int((~evidence.reliable).sum())}
    field_values = reference(evidence.xyz) * 1000
    fit = fits.get(name, {})
    hollow = reports[name]["type"] == "hollow"
    candidates = [(fit.get("family", "mesh"), fit.get("xyz_radius_m", []))]
    if not hollow:
        candidates.extend(alternatives.get(name, []))

    bound = settings().fit.corroborated_surface_bound_mm
    if bound is not None:
        train, _ = measured_split(raw[name], views, name)
        guards = train[corroborated_cells(train, views, name)]
    closest = None
    for family, controls in candidates:
        check_time(deadline)
        trial = {"family": family}
        record["attempts"].append(trial)
        try:
            shape = Shape(material[name], family, controls, rigid=hollow)
            accepted, candidate = search_family(shape, regions, evidence, reference, field_values,
                                                others, trial, cfg, deadline)
            if candidate is not None and (closest is None or candidate[0] < closest[0]):
                closest = candidate
            if accepted is None:
                continue
            step, mesh = accepted
            new_exterior = mesh
            if hollow:
                new_exterior = Surface(shape.transform(exterior[name].points, step), exterior[name].faces)
                mouths = [localize(new_exterior, spec, views, policy) for spec in specs[name]["openings"]]
            else:
                from wrist_reconstruction.material.admission import construct_material
                construct_material(mesh, {"type": "solid"}, views, policy)
            if bound is not None and len(guards):
                maximum = max_surface_error_mm(new_exterior, guards)
                trial["maximum_guard_error_mm"] = maximum
                if maximum > bound:
                    trial["reason"] = "Refined exterior exceeds the calibrated raw depth bound"
                    continue
            check_time(deadline)
            if hollow:
                for old, new in zip(reports[name]["openings"], mouths):
                    old.update(center_m=new.center.tolist(), direction=new.normal.tolist(), anchor_gap_px=new.errors)
                openings[name] = mouths
            exterior[name], material[name] = new_exterior, mesh
            record["outcome"] = "refined"
            parameters = record["parameters"] = {"family": family, "xyz_radius_m": shape.parameters(step).tolist()}
            if shape.rigid:
                parameters.update(pivot_m=shape.origin.tolist(), translation_mm=step[:3].tolist(),
                                  rotation_vector_deg=step[3:6].tolist())
            return None
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            trial["reason"] = str(exc)

    record["reason"] = "No admitted parameter correction"
    if closest is not None:
        _, mesh, metrics, reason = closest
        check_time(deadline)
        if "wrists" not in metrics:
            metrics["wrists"] = evidence.image_audit(mesh, cfg)
        record["closest_rejected"] = {**metrics, "first_failed_check": reason}
        return mesh
    return None


def refine_scene(groups, material, exterior, opened, reports, fits, alternatives, raw, views, specs, policy,
                 previews=None):
    """Update accepted scene meshes in place. Return outcomes and search time per scene.

    Inputs: selected pairs, nominal scene and openings, fit parameters, frozen observations and optional preview mapping.
    Returns: per-subject outcomes and elapsed seconds; publishes admitted material changes in place.
    """
    start = monotonic()
    cfg = settings().relations
    deadline = start + cfg.budget_s
    results = {}
    pending = dict(sorted(groups.items()))
    while pending:
        ready = [s for s, rows in pending.items() if not any(r["target"] in pending for r in rows)]
        if not ready:
            for name, rows in pending.items():
                results[name] = dict(outcome="retained", requests=rows,
                                     reason="Cyclic or dependent contact hypotheses require an anchored reference")
            break
        for name in ready:
            record = results[name] = dict(requests=pending.pop(name), outcome="retained", attempts=[])
            try:
                rejected = refine_subject(name, record, material, exterior, opened, reports, fits,
                                          alternatives, raw, views, specs, policy, cfg, deadline)
                if previews is not None and rejected is not None:
                    previews[name] = rejected
            except (TimeoutError, ValueError) as exc:
                record["reason"] = str(exc)
    return {"subjects": results, "seconds": round(monotonic() - start, 3)}
