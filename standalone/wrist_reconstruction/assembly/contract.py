"""Image-space parts and explicit joint connectivity for one physical instance."""
from numbers import Integral

from wrist_reconstruction.capture import WRISTS as SIDES
SHAPES = ("box", "cylinder", "ellipsoid", "bowl")


def validate(assembly, sizes):
    if assembly == {"mode":"residual_compound"}:
        return
    if not isinstance(assembly, dict) or set(assembly) - {"parts","joints","sealed_cavity_part"} or not {"parts","joints"} <= assembly.keys():
        raise ValueError("Choose residual_compound or describe named parts and joints")
    parts, joints = assembly["parts"], assembly["joints"]
    ids = [p["id"] for p in parts]
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("An assembly needs one or more distinct named parts")

    def pixels(row, counts):
        if set(row) != set(sizes):
            raise ValueError("Each observation requires one entry per camera")
        for side, points in row.items():
            w, h = sizes[side]
            if not isinstance(points, list) or not counts(len(points)) or any(
                len(p) != 2 or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in p)
                or not (0 <= p[0] < w and 0 <= p[1] < h) for p in points
            ):
                raise ValueError(f"Invalid native pixels for {side}")
    for part in parts:
        if part["shape"] not in SHAPES:
            raise ValueError(f"Unsupported part shape {part['shape']}")
        pixels(part["outlines"], lambda n: n == 0 or n >= 3)
        if not any(part["outlines"].values()):
            raise ValueError(f"{part['id']} needs a visible outline")
        if any(type(k) is not int or k < 0 for k in part["opening_indices"]):
            raise ValueError("Opening references must be nonnegative integer indices")

    if assembly.get("sealed_cavity_part") is not None and assembly["sealed_cavity_part"] not in ids:
        raise ValueError("Sealed cavity must name one of the declared parts")
    parents = {}
    for joint in joints:
        parent, child = joint["parent"], joint["child"]
        if parent not in ids or child not in ids or child in parents or joint["type"] not in ("fixed","revolute","prismatic"):
            raise ValueError("Invalid joint type or part association")
        parents[child] = parent
        pixels(joint["axis_pixels"], lambda n: n == 0 or (n == 2 and joint["type"] != "fixed"))
    if len(parents) != len(ids) - 1:
        raise ValueError("Parts must form a single rooted joint tree")
    for child in ids:
        seen = set()
        while child in parents:
            if child in seen:
                raise ValueError("Cyclic part attachment")
            seen.add(child)
            child = parents[child]
