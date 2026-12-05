"""Constrain the single visual request to a binary topology and native-image observations."""



def response_schema():
    """Return a closed JSON Schema for a variable number of named instances and rim landmarks."""
    def record(**fields):
        return {"type":"object", "properties":fields, "required":list(fields), "additionalProperties":False}

    def array(item):
        return {"type":"array", "items":item}

    def optional(item):
        return {"anyOf":[item, {"type":"null"}]}

    def wrists(item):
        return record(left_wrist=item, right_wrist=item)

    text = {"type":"string"}
    integers = array({"type":"integer"})
    numbers = array({"type":"number"})
    clicks = array(integers)
    view = record(box=integers, positive=clicks, negative=clicks)
    opening = record(region=text, direction=numbers, pixels=wrists(optional(integers)),
                     rim_edges=wrists(array(array(numbers))))
    topology = {"anyOf":[record(type={"type":"string","enum":["solid"]}),
                         record(type={"type":"string","enum":["hollow"]}, openings=array(opening))]}
    instance = record(id=text, reason=text, families=array(text), depth={"type":"string","enum":["raw","masked_priorda"]},
                      views=wrists(optional(view)), paired_ends=optional(array(array(integers))), topology=topology)
    return record(objects=array(instance))


def unpack_response(response):
    """Adapt schema-enforced rows to the saved per-instance format shared with legacy replays."""
    objects = {}
    for entry in response["objects"]:
        row = dict(entry)
        name = row.pop("id")
        if not name or name in objects:
            raise ValueError(f"Expected a distinct nonempty instance ID: {name!r}")
        if row.get("paired_ends") is None:
            row.pop("paired_ends", None)
        topology = row["topology"]
        if topology["type"] not in ("solid","hollow"):
            raise ValueError(f"Invalid binary topology for {name}")
        for mouth in topology.get("openings", []):
            mouth["pixels"] = {s:p for s,p in mouth["pixels"].items() if p is not None}
            mouth["rim_edges"] = {s:p for s,p in mouth["rim_edges"].items() if p}
        objects[name] = row
    return objects
