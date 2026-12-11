"""Reconstruct material topology from a fitted exterior and semantic opening hypotheses."""



def topology_decisions(records):
    """Separate semantic topology from the E8.1 exterior inputs, preserving saved raw decisions."""
    if not isinstance(records, dict) or any(not isinstance(row, dict) for row in records.values()):
        raise ValueError("Expected named semantic instance records")
    return ({key: {k:v for k,v in row.items() if k not in ("topology", "relevance", "connectivity", "mask_group", "visible_regions", "region_parts", "representation")} for key,row in records.items()},
            {key:row["topology"] for key,row in records.items() if "topology" in row})


def material_spec(spec, views, *, legacy):
    """Validate the semantic design before deriving the shell generator's binary input."""
    kind = spec.get("type")
    if kind == "solid" and set(spec) == {"type"}:
        return dict(spec)
    if kind == "hollow" and legacy and spec.get("openings"):
        return dict(spec)
    if kind not in ("open_hollow", "sealed_hollow"):
        raise ValueError("Choose solid, open_hollow or evidenced sealed_hollow")
    if not isinstance(spec.get("task_use"), str) or not spec["task_use"].strip():
        raise ValueError("A modeled cavity needs a specific task use")

    def anchor(side, point):
        view = views.get(side)
        if not isinstance(view, dict) or not isinstance(point, list) or len(point) != 2 or any(type(v) != int for v in point):
            return False
        x, y = point
        x0, y0, x1, y1 = view["box"]
        return x0 <= x <= x1 and y0 <= y <= y1

    if kind == "sealed_hollow":
        closure = spec.get("closure", {})
        if (set(spec) != {"type", "task_use", "construction", "closure"}
                or not isinstance(spec["construction"], str) or not spec["construction"].strip()
                or not isinstance(closure, dict) or not isinstance(closure.get("cue"), str)
                or not closure["cue"].strip() or not anchor(closure.get("wrist"), closure.get("pixel"))):
            raise ValueError("Sealed hollow needs an identified cavity construction and localized closure evidence")
        return {"type":"hollow", "openings":[]}
    mouths = spec.get("openings")
    if set(spec) != {"type", "task_use", "openings"} or not isinstance(mouths, list) or not mouths:
        raise ValueError("An open hollow requires at least one localized opening")
    for mouth in mouths:
        pixels = mouth.get("pixels", {})
        if not pixels or not all(anchor(side, point) for side, point in pixels.items()):
            raise ValueError("Each opening requires an interior pixel in an observed wrist")
    return {"type":"hollow", "openings":mouths}
