"""Contain malformed visual records before numerical ownership is frozen."""
from collections import Counter

from .annotations import unpack_response

INVALID = (ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError)


def partition(entries, sizes, validate, *, schema=None):
    """Check independent records, then validate the union once. Never infer IDs or joints."""
    if not isinstance(entries, list) or not entries:
        return {}, []
    check = None
    if schema is not None:
        import fastjsonschema
        check = fastjsonschema.compile(schema["properties"]["objects"]["items"], use_default=False)
    # Keep a valid inventory (including cross-owner references) together.
    try:
        if check:
            for entry in entries:
                check(entry)
        objects = unpack_response({"objects":entries}, require_connectivity=True, sizes=sizes)
        validate(objects)
        return objects, []
    except INVALID:
        pass
    ids = Counter(row["id"] for row in entries if isinstance(row, dict) and isinstance(row.get("id"), str))
    accepted, withheld = {}, []
    # An expanded group can own several physical IDs. Keep its membership atomic.
    claims = {}
    for index, entry in enumerate(entries):
        try:
            if check:
                check(entry)
            name = entry["id"]
            if not isinstance(name, str) or ids[name] != 1:
                raise ValueError("Missing or repeated observation identity")
            group = unpack_response({"objects":[entry]}, require_connectivity=True, sizes=sizes)
            owners = validate(group)
            accepted[index] = group
            for key in set(owners) | {name}:
                claims.setdefault(key, []).append(index)
        except INVALID as exc:
            withheld.append(dict(index=index, observation=entry, reason=str(exc) or type(exc).__name__))
    ambiguous = {index for rows in claims.values() if len(rows)>1 for index in rows}
    for index in sorted(ambiguous):
        accepted.pop(index)
        withheld.append(dict(index=index, observation=entries[index], reason="Ambiguous physical ownership"))
    objects = {key:row for group in accepted.values() for key,row in group.items()}
    if objects:
        validate(objects)
    return objects, sorted(withheld, key=lambda row:row["index"])
