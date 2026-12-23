"""One physical instance per semantic record. Connectivity applies within that ID."""
KINDS = ("continuous", "articulated")


def captured_pose_only(row):
    """Owner has movable parts, with no identifiable kinematic tree in this capture."""
    return (row.get("connectivity") == "articulated"
            and row.get("representation") == "compound_articulated"
            and row.get("assembly") == {"mode": "residual_compound"})


def validate_connectivity(row, *, required):
    if not required and "connectivity" not in row:
        return
    kind = row.get("connectivity")
    if kind not in KINDS:
        raise ValueError("Choose continuous or articulated for each physical instance")
    assembly = row.get("assembly") or {}
    movable = any(edge["type"] in ("prismatic","revolute") for edge in assembly.get("joints", []))
    if (kind == "articulated") != movable and not captured_pose_only(row):
        raise ValueError("Articulated instances require a declared movable joint; continuous instances have fixed parts")
