"""Read-only RealMan state acquisition and packaging of one three-camera case."""
from contextlib import ExitStack
import json
import socket
import time

import cv2
import numpy as np

from wrist_reconstruction.capture import CAMERAS
from .receiver import capture_frames, check_stream
from .rig import SIDES, camera_transforms, check_head, six


def sdk():
    try:
        from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
    except ImportError as exc:
        raise ImportError("Live capture requires the robotic-arm SDK. Install the live extra.") from exc
    return RoboticArm, rm_thread_mode_e.RM_TRIPLE_MODE_E


def read_head(rig):
    head, limits = rig["head"], rig["capture"]
    deadline = time.monotonic() + limits["head_settle_timeout_s"]
    counts, command = [], None
    last_error = None
    with socket.create_connection((head["host"], head["port"]), head["timeout_s"]) as sock, \
            sock.makefile("rb") as stream:
        while time.monotonic() < deadline:
            sock.sendall(b'{"cmd":"state"}\n')
            state = json.loads(stream.readline())
            if not state.get("ok"):
                raise ValueError(f"Head state unavailable: {state}")
            try:
                check_head(rig, state)
            except ValueError as exc:
                counts.clear()
                last_error = exc
            else:
                last_error = None
                if state["commanded"] != command:
                    counts.clear()
                    command = state["commanded"]
                counts.append([state["measured"][axis] for axis in ("pitch", "yaw")])
                n = limits["head_stable_reads"]
                if len(counts) >= n and np.ptp(counts[-n:], axis=0).max() <= limits["max_readback_delta_counts"]:
                    return state
            time.sleep(limits["head_read_s"])
    if last_error is not None:
        raise last_error
    raise TimeoutError("Head feedback did not settle")


def checked(reply):
    status, data = reply
    if status:
        raise RuntimeError(f"RealMan state query returned SDK code {status}")
    return data


def read_arms(controllers, source):
    def lift_position():
        lift = checked(controllers[source].rm_get_lift_state())
        if lift["err_flag"] != 0 or not np.isfinite(lift["pos"]):
            raise ValueError(f"Invalid lift feedback: {lift}")
        return lift["pos"]

    height = lift_position()
    arms = {}
    for side, controller in controllers.items():
        state = checked(controller.rm_get_current_arm_state())
        if any(str(error) != "0" for error in state["err"]["err"]):
            raise ValueError(f"{side} controller alarm: {state['err']}")
        six(state["joint"])
        six(state["pose"])
        tool = checked(controller.rm_get_current_tool_frame())
        work = checked(controller.rm_get_current_work_frame())
        if tool["name"] != "Arm_Tip" or np.any(six(tool["pose"])) or work["name"] != "Base":
            raise ValueError(f"{side} requires Base and zero-offset Arm_Tip")
        arms[side] = dict(state=state, tool=tool, work=work, lift_mm=height)
    if height != lift_position():
        raise ValueError("Lift moved while reading arm state")
    return arms


def stationary(rig, before, after):
    for side in SIDES:
        a, b = before["arms"][side], after["arms"][side]
        if any(a.get(k) != b.get(k) for k in ("lift_mm", "tool", "work")):
            raise ValueError("Lift or reference frame changed during capture")
        delta = six(a["state"]["joint"]) - six(b["state"]["joint"])
        if np.max(np.abs(delta)) > rig["capture"]["arm_still_deg"]:
            raise ValueError(f"{side} arm moved during capture")
    check_head(rig, before["head"])
    check_head(rig, after["head"])
    if before["head"]["commanded"] != after["head"]["commanded"]:
        raise ValueError("Head target changed during capture")
    for axis in ("pitch", "yaw"):
        delta = before["head"]["measured"][axis] - after["head"]["measured"][axis]
        if abs(delta) > rig["capture"]["max_readback_delta_counts"]:
            raise ValueError("Head moved during capture")


def acquire(rig):
    factory, mode = sdk()
    with ExitStack() as stack:
        controllers = {}
        for side in SIDES:
            config = rig["arms"][side]
            robot = factory(mode)
            handle = robot.rm_create_robot_arm(config["host"], config["port"])
            if handle is None or handle.id < 0:
                raise ConnectionError(f"Cannot read {side} arm at {config['host']}")
            stack.callback(robot.rm_delete_robot_arm)
            controllers[side] = robot
        before = dict(head=read_head(rig), arms=read_arms(controllers, rig["lift_source"]))
        frames = capture_frames(rig)
        after = dict(arms=read_arms(controllers, rig["lift_source"]), head=read_head(rig))
    stationary(rig, before, after)
    stamps = [f["timestamp"] for f in frames.values()]
    return frames, dict(**before, after=after, sender_skew_ms=1000 * (max(stamps) - min(stamps)))


def read_packets(root, rig):
    """Import aligned sensor packets and raw pose feedback without using any old scene transform."""
    state = json.loads((root / "state.json").read_bytes())
    if "after" in state:
        stationary(rig, state, state["after"])
    frames = {}
    for role in CAMERAS:
        directory = root / "cameras" / role
        info = json.loads((directory / "camera.json").read_bytes())
        check_stream(info, rig["cameras"]["streams"][role])
        meta = directory / "frame.json"
        packet = json.loads(meta.read_bytes()) if meta.is_file() else {}
        if packet and (packet["camera_id"] != role or str(packet["camera_serial"]) != str(info["serial"])):
            raise ValueError(f"Mismatched packet identity for {role}")
        frames[role] = dict(camera_info=info, timestamp=packet.get("sender_timestamp_s"),
                            sequence=packet.get("frame_sequence"),
                            color=cv2.imread(str(directory / "rgb.png"), cv2.IMREAD_UNCHANGED),
                            depth=cv2.imread(str(directory / "depth.png"), cv2.IMREAD_UNCHANGED))
    stamps = [f["timestamp"] for f in frames.values() if f["timestamp"] is not None]
    if stamps and (len(stamps) != len(CAMERAS) or not np.isfinite(stamps).all()
                   or np.ptp(stamps) * 1000 > rig["capture"]["max_sender_skew_ms"]):
        raise ValueError("Inconsistent sender timestamps in recorded camera set")
    return frames, state


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save_packets(target, rig, frames, state):
    transforms = camera_transforms(rig, state)
    height = state["arms"][rig["lift_source"]].get("lift_mm")
    if height is not None and height != rig["head"]["reference_lift_position_mm"]:
        print(f"Warning: lift {height} mm differs from head registration height. Output is platform-relative.")
    target.mkdir()
    for role in CAMERAS:
        frame = frames[role]
        info = frame["camera_info"]
        folder = target / "cameras" / role
        folder.mkdir(parents=True)
        for key, name, dtype, shape in (("color", "rgb", np.uint8, (info["height"], info["width"], 3)),
                                        ("depth", "depth", np.uint16, (info["height"], info["width"]))):
            image = frame[key]
            if image is None or image.dtype != dtype or image.shape != shape or (key == "depth" and not image.any()):
                raise ValueError(f"Invalid {role} {name} data")
            if not cv2.imwrite(str(folder / (name + ".png")), image):
                raise OSError(f"Could not write {role} {name}")
        write_json(folder / "camera.json", info)
        write_json(folder / "frame.json", dict(
            camera_id=role, coordinate_frame=transforms[role]["camera_frame"], camera_serial=info["serial"],
            frame_sequence=frame["sequence"], sender_timestamp_s=frame["timestamp"],
            calibration_id=rig["calibration_id"], depth=dict(aligned_to_rgb=True, depth_scale_m=info["depth_scale"])))
    source = "native_arm_tip" if "pose" in state["arms"]["left"]["state"] else "raw_joint_fk"
    write_json(target / "rig.json", rig)
    write_json(target / "state.json", {**state, "pose_source": source, "calibration_id": rig["calibration_id"]})
    write_json(target / "scene.json", dict(task_id=target.name, context_id="capture",
                                           frame=rig["frame"], transforms=transforms))


def capture_process(target, *, rig, packets=None):
    head = rig["head"]
    print(f"Calibration {rig['calibration_id']}, required head feedback "
          f"{head['reference_head_state']['measured']} ± {head['feedback_tolerance_servo_units']} count(s)", flush=True)
    if target is None:
        sdk()
        return
    frames, state = read_packets(packets, rig) if packets else acquire(rig)
    save_packets(target, rig, frames, state)
    print(f"Head measured {state['head']['measured']}, commanded {state['head']['commanded']}", flush=True)
