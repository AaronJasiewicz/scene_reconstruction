"""Last-resort material proposals using the ordinary part bank, joins and reward."""
import cv2
import numpy as np

from wrist_reconstruction.assembly.contract import SHAPES
from wrist_reconstruction.assembly.evidence import prepare_evidence
from wrist_reconstruction.assembly.fitting import triangulate
from wrist_reconstruction.assembly.workflow import fit_annotated
from wrist_reconstruction.hierarchy.contract import attributes
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.semantics.topology import material_spec
from wrist_reconstruction.settings import Group, settings, use_settings
from .scope import recovery_scope


def opening_search(spec, views, margins, log):
    """Allow only the observed disagreement of corresponding opening markers, up to the profile limit."""
    cfg = settings()
    base = cfg.topology.anchor_tolerance_px
    gaps = {}
    for i, mouth in enumerate(spec.get("openings", [])):
        pixels = mouth["pixels"]
        if len(pixels) < 2:
            continue
        try:
            center = triangulate(views, pixels)
            for role, point in pixels.items():
                uv, z = project(views[role], center[None])
                gap = float(np.linalg.norm(uv[0]-point))
                if np.isfinite(gap) and z[0] > 0:
                    gaps[f"{i}/{role}"] = gap
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
    bound = min(row["margin_px"] for row in margins.values()) * cfg.recovery.max_extra_registration_bands
    effective = max(base, min(base + bound, max(gaps.values(), default=0.)))
    log["opening_search"] = dict(default_px=base, effective_px=effective, reprojection_px=gaps,
                                 maximum_increase_px=bound)
    profile = cfg.as_dict()
    profile["topology"]["anchor_tolerance_px"] = effective
    return Group(profile)


def part_plan(owner, eyes, roles):
    """Use the declared tree, or trace an unpartitioned basic shape from the visible masks."""
    assembly = owner.get("assembly") or {}
    if assembly.get("parts"):
        return assembly
    if attributes(owner)["representation"] != "single":
        return None
    basic = next((f for f in owner["families"] if f in SHAPES), None)
    if not basic:
        return None
    outlines = {role: [] for role in roles}
    for side, eye in eyes.items():
        points = np.column_stack(np.where(eye.mask)[::-1]).astype(np.int32)
        if len(points):
            outlines[side] = cv2.convexHull(points)[:, 0].tolist()
    topology = owner["topology"]
    indices = list(range(len(topology.get("openings", []))))
    return dict(parts=[dict(id="body", shape=basic, outlines=outlines, opening_indices=indices)],
                joints=[], sealed_cavity_part="body" if topology["type"] == "sealed_hollow" else None)


def fit_missing(name, owner, views, margins, cloud, log, neighbors, retained):
    eyes = prepare_evidence(views, name, margins)
    if not eyes:
        raise ValueError("No localized image evidence")
    spec = material_spec(owner["topology"], owner["views"], legacy=False)
    plan = part_plan(owner, eyes, views)
    continuous = owner["connectivity"] == "continuous"
    with recovery_scope(), use_settings(opening_search(spec, views, margins, log)):
        if plan:
            log.update(method="annotated_part_bank", plan=plan, trials={})
            decision, _, _, material = fit_annotated(
                name, plan, spec, eyes, views, cloud, margins, log["trials"],
                continuous=continuous, neighbors=neighbors, retained=retained, retain_partial=True)
            log["selection"] = decision["winner"]
        elif owner.get("assembly", {}).get("mode") == "residual_compound":
            from wrist_reconstruction.assembly.selection import try_composition
            selected, prepared = {}, {}
            log["method"] = "residual_composition"
            try_composition(name, owner["assembly"], spec, views, eyes, cloud, log,
                            selected, prepared, continuous=continuous)
            material = prepared.get(name)
        else:
            raise ValueError("No compatible primitive or reviewed part contours")
    if material is None:
        raise ValueError("No valid material from the recovery candidates")
    info = material.diagnostics
    if (info.get("through_openings", 0) != len(spec.get("openings", [])) or
            bool(info.get("cavity_access")) != bool(spec.get("openings"))):
        raise ValueError("Material disagrees with the declared openings")
    log["material"] = info
    return material.surface
