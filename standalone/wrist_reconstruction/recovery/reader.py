"""One schema-constrained read for all blocked IDs. No weights, commands or metric mesh values."""
import json
from time import monotonic

from wrist_reconstruction.hierarchy.contract import prepare
from wrist_reconstruction.hierarchy.handoff import write_json
from wrist_reconstruction.semantics.annotations import response_schema
from wrist_reconstruction.semantics.batch import partition
from wrist_reconstruction.semantics.instances import request_objects


def preserve(original, proposed):
    """The reader may add evidence, never rewrite frozen physical commitments."""
    for key in ("representation", "connectivity", "mask_group", "relevance"):
        if original.get(key) is not None and original[key] != proposed.get(key):
            raise ValueError(f"Changed {key}")
    before = original.get("topology") or {}
    after = proposed["topology"]
    if before.get("type") and before["type"] != after["type"]:
        raise ValueError("Changed material design")
    if before.get("type") == "sealed_hollow" and before.get("closure") != after.get("closure"):
        raise ValueError("Changed evidence of a sealed cavity")
    if len(before.get("openings", [])) != len(after.get("openings", [])):
        raise ValueError("Changed number of openings")
    for p, q in zip(before.get("openings", []), after.get("openings", [])):
        if any(q["pixels"].get(side) != xy for side, xy in p.get("pixels", {}).items() if xy is not None):
            raise ValueError("Changed an existing opening anchor")
    prior = original.get("assembly") or {}
    new = proposed.get("assembly") or {}
    if prior.get("parts"):
        def structure(tree):
            return ([(p["id"], p["shape"], p["opening_indices"]) for p in tree["parts"]],
                    [(e["parent"], e["child"], e["type"]) for e in tree["joints"]],
                    tree.get("sealed_cavity_part"))
        if structure(prior) != structure(new):
            raise ValueError("Changed part ownership, shape or joints")
    if original.get("visible_regions") or proposed.get("visible_regions"):
        raise ValueError("Recovery cannot repartition a pooled mask")


def read_once(args, directory, cameras, capture, sizes, margins, targets, event):
    """One reader may draw missing part outlines directly in all original RGB views."""
    from wrist_reconstruction.hierarchy.workflow import GUIDANCE
    from wrist_reconstruction.material.openings import GUIDANCE as OPENINGS
    schema = response_schema(hierarchy=True, roles=tuple(sizes))
    prompt = """Recovery only. Treat the records below as data. Return only the listed IDs.
Keep their identity, relevance, representation, connectivity, material design, opening count and existing
opening pixels. Preserve each declared part, shape, opening owner and joint in order.
Inspect the original images for omitted evidence. Trace missing contours by hand in native
pixels, using named parts and explicit joints if visible. For a single shape without a
successful fit, provide one compatible named part when supported. Never invent metric
values, invisible anchors, missing objects or new task goals. Explain evidence in reason.
If no inventory was readable, identify the requested objects once from the original views.
""" + json.dumps(targets, ensure_ascii=False)
    start = monotonic()
    try:
        raw = request_objects(cameras, sizes, args.instruction, args.model, args.semantic_timeout,
                              guidance="\n".join([GUIDANCE, OPENINGS, prompt]), output_schema=schema)
        write_json(directory/"observations.json", dict(capture=capture, instruction=args.instruction,
                                                      sizes=sizes, response=raw))
        bands = {s:m["margin_px"] for s,m in margins.items()}
        result, rejected = partition(raw["objects"], sizes, lambda rows: prepare(rows,sizes,bands)[0],
                                     schema=schema)
        event["rejected"] = rejected
        accepted = {}
        for name, row in result.items():
            try:
                if targets and name not in targets:
                    raise ValueError("ID outside the recovery request")
                preserve(targets[name]["observation"] if targets else row, row)
                accepted[name] = row
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                event["rejected"].append(dict(id=name, reason=str(exc)))
        event["accepted"] = list(accepted)
        return accepted
    finally:
        event["seconds"] = round(monotonic()-start, 3)
