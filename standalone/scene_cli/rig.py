"""Portable RM65-B capture geometry. All lengths are metres in platform_base_link."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from wrist_reconstruction.capture import CAMERAS
from wrist_reconstruction.rgbd import _check_transform

DEFAULT_RIG = Path(__file__).with_name("realman.json")
SIDES = ("left", "right")


def six(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError("Expected six finite arm coordinates")
    return vector


def load_rig(path=DEFAULT_RIG):
    rig = json.loads(Path(path).read_bytes())
    if (rig["schema"] != "realman-rgbd-rig-v1" or rig["arm_geometry"]["model"] != "RM65-B"
            or rig["length_units"] != "m" or rig["frame"] != "platform_base_link"):
        raise ValueError("Expected an RM65-B platform calibration in metres")
    streams = rig["cameras"]["streams"]
    for role in CAMERAS:
        if streams[role]["role"] != role or not streams[role]["serial"]:
            raise ValueError(f"Missing camera identity for {role}")
    if len({streams[r]["serial"] for r in CAMERAS}) != len(CAMERAS):
        raise ValueError("Camera serials must be unique")
    for key in ("a_m", "d_m", "alpha_deg", "theta_offset_deg"):
        six(rig["arm_geometry"][key])
    if set(rig["arms"]) != set(SIDES) or rig["lift_source"] not in SIDES:
        raise ValueError("Both arm calibrations and a lift source are required")
    if not rig["calibration_id"]:
        raise ValueError("Calibration ID is required")
    for arm in rig["arms"].values():
        for key in ("T_platform_from_nominal_sdk_base", "T_tool_from_camera"):
            if _check_transform(arm[key]) is None:
                raise ValueError(f"Missing {key}")
        if not np.isfinite(arm["j1_model_add_deg"]):
            raise ValueError("Invalid J1 offset")
    if _check_transform(rig["head"]["T_platform_from_head_color_optical"]) is None:
        raise ValueError("Missing fixed head transform")
    check_head(rig, rig["head"]["reference_head_state"])
    return rig


def rigid(rotation, xyz=(0., 0., 0.)):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation.as_matrix(), xyz
    return result


def flange_from_joints(geometry, joints_deg):
    """Native SDK flange FK with the RM65-B modified DH chain from HARBOR_DOCK."""
    result = np.eye(4)
    for angle, a, d, alpha in zip(six(joints_deg) + six(geometry["theta_offset_deg"]),
                                  geometry["a_m"], geometry["d_m"], geometry["alpha_deg"], strict=True):
        rx = Rotation.from_euler("x", alpha, degrees=True)
        rz = Rotation.from_euler("z", angle, degrees=True)
        result = result @ rigid(rx * rz, [a, 0, 0] + rx.apply([0, 0, d]))
    return result


def check_head(rig, state):
    """Check registered optical alignment from feedback. A setpoint alone cannot establish it."""
    fixed = rig["head"]
    reference = fixed["reference_head_state"]["measured"]
    tolerance = fixed["feedback_tolerance_servo_units"]
    tracking_limit = rig["capture"].get("head_settled_tolerance_counts")
    for axis in ("pitch", "yaw"):
        count, target = state["measured"][axis], state["commanded"][axis]
        if any(type(v) not in (int, float) or not np.isfinite(v) for v in (count, target)):
            raise ValueError(f"Missing or invalid head {axis} feedback or target")
        if abs(count - reference[axis]) > tolerance:
            raise ValueError(f"Fixed head {axis} mismatch. Measured {count}, required "
                             f"{reference[axis]} ± {tolerance} counts (commanded {target}). "
                             "Check the camera mounting and calibration before recapturing.")
        if tracking_limit is not None and abs(count - target) > tracking_limit:
            raise ValueError(f"Head {axis} has not settled. Measured {count}, commanded {target}, "
                             f"maximum tracking error {tracking_limit} counts.")



def camera_transforms(rig, state):
    """Reproduce the calibrated native pose convention, or use raw joints for both arms."""
    check_head(rig, state["head"])
    arms = state["arms"]
    has_pose = ["pose" in arms[side]["state"] for side in SIDES]
    if any(has_pose) and not all(has_pose):
        raise ValueError("Supply both native Arm_Tip poses or only raw joint angles for both arms")
    poses = {}
    for side in SIDES:
        arm, record = rig["arms"][side], arms[side]
        if (record.get("work", {}).get("name", "Base") != "Base"
                or record.get("tool", {}).get("name", "Arm_Tip") != "Arm_Tip"
                or any(record.get("tool", {}).get("pose", []))):
            raise ValueError(f"{side} requires Base and zero-offset Arm_Tip")
        native = record["state"]
        if all(has_pose):
            pose = six(native["pose"])
            flange = rigid(Rotation.from_euler("xyz", pose[3:]), pose[:3])
        else:
            flange = flange_from_joints(rig["arm_geometry"], native["joint"])
        zero = rigid(Rotation.from_euler("z", arm["j1_model_add_deg"], degrees=True))
        base = np.asarray(arm["T_platform_from_nominal_sdk_base"]) @ zero
        poses[side + "_wrist"] = (base @ flange @ arm["T_tool_from_camera"]).tolist()
    poses["head"] = rig["head"]["T_platform_from_head_color_optical"]
    return {role: dict(camera_frame=role + "_color_optical_frame", T_platform_from_camera=poses[role])
            for role in CAMERAS}
