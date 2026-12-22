"""Image-space parts and explicit joint connectivity for one physical instance."""
from numbers import Integral

from wrist_reconstruction.capture import WRISTS as SIDES
SHAPES = ("box", "cylinder", "ellipsoid", "bowl")


def validate_pixels(points, size, path, *, joint_type=None):
    """Check pixel centers at their native resolution, with the full annotation path."""
    w, h = size
    if not isinstance(points, list):
        raise ValueError(f"{path}: expected a list of [x, y] pairs, got {points!r}")
    if not points:
        return
    if joint_type == "fixed":
        raise ValueError(f"{path}: a fixed joint requires [], got {points!r}")
    if joint_type and len(points) != 2:
        raise ValueError(f"{path}: a movable axis requires [] or two points, got {points!r}")
    if not joint_type and len(points) < 3:
        raise ValueError(f"{path}: a polygon requires [] or at least three points, got {points!r}")
    for i, point in enumerate(points):
        if (not isinstance(point, (list, tuple)) or len(point) != 2
                or not all(isinstance(n, Integral) and not isinstance(n, bool) for n in point)
                or not (0 <= point[0] < w and 0 <= point[1] < h)):
            raise ValueError(f"{path}[{i}]: got {point!r}, expected integer [x, y] "
                             f"with x=0..{w-1}, y=0..{h-1}")
    if not joint_type and len(set(map(tuple, points))) < 3:
        raise ValueError(f"{path}: fewer than three distinct polygon vertices in {points!r}")


def _observations(row, sizes, path, *, joint_type=None):
    if not isinstance(row, dict) or set(row) != set(sizes):
        raise ValueError(f"{path}: expected one entry per camera {list(sizes)}")
    for role, size in sizes.items():
        validate_pixels(row[role], size, f"{path}.{role}", joint_type=joint_type)


def validate(assembly, sizes):
    if assembly == {"mode":"residual_compound"}:
        return
    if not isinstance(assembly, dict) or set(assembly) - {"parts","joints","sealed_cavity_part"} or not {"parts","joints"} <= assembly.keys():
        raise ValueError("Choose residual_compound or describe named parts and joints")
    parts, joints = assembly["parts"], assembly["joints"]
    ids = [p["id"] for p in parts]
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("An assembly needs one or more distinct named parts")

    for part in parts:
        if part["shape"] not in SHAPES:
            raise ValueError(f"Unsupported part shape {part['shape']}")
        _observations(part["outlines"], sizes, f"assembly.parts[{part['id']}].outlines")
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
        _observations(joint["axis_pixels"], sizes, f"assembly.joints[{parent}->{child}].axis_pixels",
                      joint_type=joint["type"])
    if len(parents) != len(ids) - 1:
        raise ValueError("Parts must form a single rooted joint tree")
    for child in ids:
        seen = set()
        while child in parents:
            if child in seen:
                raise ValueError("Cyclic part attachment")
            seen.add(child)
            child = parents[child]
