"""Describe distinct object identities, wrist observations and task-relevant material designs."""
from copy import deepcopy
from wrist_reconstruction.capture import WRISTS, camera_roles
from wrist_reconstruction.semantics.topology import material_spec
from wrist_reconstruction.semantics.connectivity import KINDS, validate_connectivity



def response_schema(*, hierarchy=False, roles=WRISTS):
    """Return a closed JSON Schema for a variable number of named instances and rim landmarks."""
    def record(**fields):
        return {"type":"object", "properties":fields, "required":list(fields), "additionalProperties":False}

    def array(item):
        return {"type":"array", "items":item}

    def optional(item):
        return {"anyOf":[item, {"type":"null"}]}

    def wrists(item):
        return record(**dict.fromkeys(roles, item))

    text = {"type":"string"}
    integers = array({"type":"integer"})
    numbers = array({"type":"number"})
    clicks = array(integers)
    view = {"anyOf": [record(visibility={"type":"string","enum":["visible","partly_occluded"]}, box=integers,
                             positive=clicks, negative=clicks), {"type":"string","enum":["occluded","out_of_view"]}]}
    opening = record(region=text, direction=numbers, pixels=wrists(optional(integers)),
                     rim_edges=wrists(array(array(numbers))))
    topology = {"anyOf":[record(type={"type":"string","enum":["solid"]}),
                         record(type={"type":"string","enum":["open_hollow"]}, task_use=text, openings=array(opening)),
                         record(type={"type":"string","enum":["sealed_hollow"]}, task_use=text,
                                construction=text, closure=record(wrist={"type":"string","enum":list(roles)},
                                                                  pixel=integers, cue=text))]}
    # Polygons describe each visible part in native pixels. Stereo axis landmarks are
    # needed only for a movable joint; all metric quantities are reconstructed later.
    from wrist_reconstruction.assembly.contract import SHAPES
    part = record(id=text, shape={"type":"string","enum":list(SHAPES)},
                  outlines=wrists(array(integers)), opening_indices=integers)
    joint = record(parent=text, child=text, type={"type":"string","enum":["fixed","revolute","prismatic"]},
                   axis_pixels=wrists(array(integers)))
    assembly = {"anyOf": [record(mode={"type":"string","enum":["residual_compound"]}),
                           record(parts=array(part), joints=array(joint), sealed_cavity_part=optional(text)),
                           {"type":"null"}]}
    instance = record(id=text, relevance=array({"type":"string","enum":["target","destination","support","obstacle","reference"]}), reason=text, families=array(text), depth={"type":"string","enum":["raw","masked_priorda"]},
                      views=wrists(view), connectivity={"type":"string","enum":list(KINDS)}, assembly=assembly, paired_ends=optional(array(array(integers))), topology=topology)
    if hierarchy:
        from wrist_reconstruction.hierarchy.contract import REPRESENTATIONS
        instance["properties"]["representation"] = {"type":"string","enum":list(REPRESENTATIONS)}
        instance["required"].append("representation")
        instance["properties"]["mask_group"] = optional(text)
        region = record(id=text, anchor=optional(text), outlines=wrists(array(integers)))
        instance["properties"]["visible_regions"] = array(region)
        instance["required"].extend(["mask_group","visible_regions"])
    return record(objects=array(instance))


def unpack_response(response, *, require_connectivity=False, sizes=None):
    """Adapt schema-enforced rows to the saved per-instance format shared with legacy replays."""
    objects = {}
    for entry in response["objects"]:
        row = deepcopy(entry)
        name = row.pop("id")
        # A crop touching the right or bottom edge may use the exclusive image
        # extent. Convert only those box endpoints to SAM's last pixel center.
        if sizes is not None:
            for role, view in row["views"].items():
                if role in sizes and isinstance(view, dict) and isinstance(view.get("box"), list) and len(view["box"]) == 4:
                    box = view["box"]
                    for j, extent in enumerate(sizes[role]):
                        if type(box[j+2]) is int and box[j+2] == extent:
                            box[j+2] = extent-1
        if not name or name in objects:
            raise ValueError(f"Expected a distinct nonempty instance ID: {name!r}")
        if row.get("paired_ends") is None:
            row.pop("paired_ends", None)
        if row.get("assembly") is None:
            row.pop("assembly", None)
        if row.get("mask_group") is not None and (not isinstance(row["mask_group"],str) or not row["mask_group"].strip()):
            raise ValueError(f"{name}: mask_group must be a nonempty proposal ID or null")
        validate_connectivity(row, required=require_connectivity)
        topology = row["topology"]
        for mouth in topology.get("openings", []):
            mouth["pixels"] = {s:p for s,p in mouth["pixels"].items() if p is not None}
            mouth["rim_edges"] = {s:p for s,p in mouth["rim_edges"].items() if p}
        material_spec(topology, row["views"], legacy=False)
        if (set(row["views"]) != set(camera_roles(sizes if sizes is not None else row["views"])) or
                any(not isinstance(view, dict) and view not in ("occluded", "out_of_view")
                    for view in row["views"].values())):
            raise ValueError(f"{name}: each camera needs an observation")
        if not any(isinstance(v, dict) for v in row["views"].values()):
            raise ValueError(f"{name}: identified instance needs a localization in at least one camera")
        if any(isinstance(v, dict) and v.get("visibility") not in ("visible", "partly_occluded")
               for v in row["views"].values()):
            raise ValueError(f"{name}: localized observations need visible or partly_occluded")
        roles = row.get("relevance", [])
        if not roles or len(set(roles)) != len(roles) or set(roles) - {"target","destination","support","obstacle","reference"}:
            raise ValueError(f"{name}: supply distinct task roles")
        objects[name] = row
    return objects
