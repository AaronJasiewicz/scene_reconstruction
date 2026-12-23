"""Finite material search between independent part fits and whole-owner grading."""
from dataclasses import dataclass
from heapq import nsmallest

import cv2
import numpy as np

from wrist_reconstruction.material.admission import MaterialFit, construct_material
from wrist_reconstruction.surfaces import Surface
from .bowl import open_bowl
from .evidence import grade_surface, prepare_evidence


FIT_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError)


def build_part(part, fit, factor, openings, sealed_owner, views, policy):
    """The same constructor supplies every finalist and the assembled material."""
    mesh, pose, sizes = fit
    origin = pose[:3, 3]
    ext = Surface((mesh.points-origin)*factor+origin, mesh.faces)
    dims = sizes*factor
    mouths = [openings[i] for i in part["opening_indices"]]
    if part["shape"] == "bowl" and len(mouths) == 1:
        material = open_bowl(ext, pose, dims, mouths[0], views, policy)
    else:
        hollow = bool(mouths) or part["id"] == sealed_owner
        spec = dict(type="hollow", openings=mouths) if hollow else dict(type="solid")
        material = construct_material(ext, spec, views, policy)
    return (ext, pose, dims), material


def part_witnesses(part, name, eyes, margins):
    """Grade every source on the same initial part annotation and parent mask."""
    local = {}
    for side, eye in eyes.items():
        polygon = part["outlines"][side]
        if not polygon:
            continue
        mask = np.zeros(eye.mask.shape, np.uint8)
        cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 1)
        crop = eye.mask & mask.astype(bool)
        if crop.any():
            local[side] = dict(eye.view, masks={**eye.view["masks"], name:crop})
    return prepare_evidence(local, name, margins)


@dataclass(frozen=True)
class PartCandidate:
    label: str
    fit: tuple
    material: MaterialFit
    iou: dict
    cost: float


def shortlist(pools, count):
    """Top additive local combinations, stable in source order. No full product."""
    beam = [(0., ())]
    for pool in pools:
        beam = nsmallest(count, ((cost+c.cost, prefix+(c,)) for cost,prefix in beam for c in pool),
                        key=lambda item: item[0])
    return [parts for _, parts in beam]


def material_trials(name, assembly, sources, baselines, topology, eyes, views, margins, cfg, history):
    """Construct once per distinct scaled hypothesis. Failed builds stay in the ledger."""
    parts = assembly["parts"]
    scales = cfg.assembly.candidate_scales
    policy = {k:v for k,v in cfg.topology.items() if v is not None}
    ledger = history["part_candidates"] = {}
    pools, indexed = [], []
    for i, part in enumerate(parts):
        records = ledger[part["id"]] = {}
        witnesses = part_witnesses(part, name, eyes, margins)
        pool, lookup, seen = [], {}, {}
        # Keep the existing source combinations, including joint proposals, in order.
        proposals = [(prefix, fits[i]) for prefix, fits in baselines] + list(sources[i].items())
        for source, fit in proposals:
            mesh, pose, axes = fit
            key = (mesh.points.tobytes(), mesh.faces.tobytes(), pose.tobytes(), axes.tobytes())
            for factor in scales:
                label = f"{source}/scale_{factor:g}"
                index = (source, factor)
                if (key, factor) in seen:
                    before = seen[key, factor]
                    lookup[index] = lookup[before]
                    records[label] = {"same_as": f"{before[0]}/scale_{factor:g}"}
                    continue
                seen[key, factor] = index
                try:
                    scaled, built = build_part(part,fit,factor,topology.get("openings", []),
                                               assembly.get("sealed_cavity_part"),views,policy)
                    grades,_ = grade_surface(witnesses,built.surface)
                    iou = {s:g["iou"] for s,g in grades.items()}
                    cost = 1-min(iou.values()) if iou else 0.
                except FIT_ERRORS as exc:
                    records[label] = {"failure": str(exc)}
                    lookup[index] = None
                    continue
                item = PartCandidate(label, scaled, built, iou, cost)
                lookup[index] = item
                pool.append(item)
                records[label] = dict(iou=iou, loss=cost, semiaxes_m=scaled[2].tolist())
                if "grid_layout" in built.diagnostics:
                    records[label]["grid_layout"] = dict(built.diagnostics["grid_layout"],
                                                         grid_xyz=built.diagnostics["grid_xyz"])
                if "thickness" in built.diagnostics:
                    records[label]["wall_mm"] = built.diagnostics["thickness"]["uniform_thickness_mm"]
        pools.append(pool)
        indexed.append(lookup)

    seen = set()
    for prefix,_ in baselines:
        for factor in scales:
            label = f"{prefix}/scale_{factor:g}"
            rows = tuple(options[prefix, factor] for options in indexed)
            missing = [part["id"] for part, row in zip(parts,rows) if row is None]
            if missing:
                history[label] = {"rejection": "Material construction failed for " + ", ".join(missing)}
                continue
            key = tuple(c.label for c in rows)
            if key not in seen:
                seen.add(key)
                yield label, rows
    # Preserve the equal-scale mixed-source comparison independently of the
    # shortlist. A failed source never displaces a constructible alternative.
    if any(prefix == "assembly/original_observations" for prefix,_ in baselines):
        for factor in scales:
            pairs = [[options[source,factor] for source in ("assembly","assembly/original_observations")
                      if options[source,factor] is not None] for options in indexed]
            if all(pairs):
                rows = tuple(min(pair, key=lambda c: c.cost) for pair in pairs)
                key = tuple(c.label for c in rows)
                if key not in seen:
                    seen.add(key)
                    yield f"assembly/part_observations/scale_{factor:g}", rows
    for i, rows in enumerate(shortlist(pools, cfg.assembly.material_shortlist)):
        key = tuple(c.label for c in rows)
        if key not in seen:
            seen.add(key)
            yield f"assembly/material_{i+1}", rows
