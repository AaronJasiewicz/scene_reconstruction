"""Handle optional paired image landmarks supplied in the same visual decision as the ranked families."""
import numpy as np
from wrist_reconstruction.capture import CAMERAS


PAIRED_END_GUIDANCE = """Choose one physical shape that can explain each visible region across all views,
including a narrow or asymmetric end. Mention any region the first family may miss in the reason.
When the two physical ends of a swept object can be identified in both wrist images, optionally add
"paired_ends":[[[left_x,left_y],[right_x,right_y]],[[left_x,left_y],[right_x,right_y]]].
Each pair denotes the same physical end. When both ends are also visible in the head image,
append [head_x,head_y] to each end. Use observed pixels on the extremity. Omit the field
if an end is hidden or the correspondence is ambiguous. Supply no metric radii or dimensions."""


def extract_ends(objects, sizes):
    """Split optional paired endpoint pixels out of the evidence, preserving original semantic records."""
    if not isinstance(objects, dict):
        raise ValueError("Expected named semantic instances")
    stripped, ends = {}, {}
    for name, row in objects.items():
        if not isinstance(row, dict):
            raise ValueError(f"{name}: expected an instance record")
        stripped[name] = {k: v for k, v in row.items() if k != "paired_ends"}
        if "paired_ends" not in row:
            continue
        uv = np.asarray(row["paired_ends"])
        if uv.shape not in ((2, 2, 2), (2, 3, 2)) or not np.issubdtype(uv.dtype, np.integer):
            raise ValueError(f"{name}: paired_ends needs two ends with wrist pixels and optional head pixels")
        by_wrist = uv.transpose(1, 0, 2)
        for side, points in zip(CAMERAS, by_wrist):
            if side not in sizes:
                raise ValueError(f"{name}: paired endpoint supplied for absent {side}")
            if (points < 0).any() or (points >= sizes[side]).any() or np.array_equal(*points):
                raise ValueError(f"{name}: invalid or coincident endpoint pixels in {side}")
        ends[name] = by_wrist
    return stripped, ends


def align_ends(semantic, numerical):
    """Orient the two named ends against the E6 parameter order with one permutation for both cameras."""
    reverse = semantic[:, ::-1]
    numeric = np.asarray(numerical)
    return reverse if np.sum((reverse-numeric)**2) < np.sum((semantic-numeric)**2) else semantic
