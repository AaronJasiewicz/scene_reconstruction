"""Check the real client and the packaged rig using in-memory RCAM streams and SDK replies."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scene_cli import command, receiver
from scene_cli.realman_capture import stationary
from scene_cli.rig import camera_transforms, flange_from_joints, load_rig, SIDES


class Stream(io.BytesIO):
    def recv(self, n):
        return self.read(min(109, n))

    def settimeout(self, value):
        pass


def rcam_stream(info):
    def message(kind, body):
        return receiver.HEADER.pack(b"RCAM", 1, kind, 0, len(body)) + body
    color = cv2.imencode(".png", np.full((480, 640, 3), (16, 24, 32), np.uint8))[1].tobytes()
    depth = cv2.imencode(".png", np.full((480, 640), 800, np.uint16))[1].tobytes()
    data = message(1, json.dumps(info).encode())
    for stamp in (1., 1., 2.):
        data += message(2, receiver.FRAME.pack(stamp, len(color), len(depth)) + color + depth)
    return Stream(data)


class RigTest(unittest.TestCase):
    def setUp(self):
        self.rig = load_rig()
        sample = Path(__file__).resolve().parents[1] / "examples/realman/state.json"
        self.state = json.loads(sample.read_bytes())

    def test_j1_corrected_exactly_once_and_pose_conventions_agree(self):
        by_joints = camera_transforms(self.rig, self.state)
        for side in SIDES:
            cfg = self.rig["arms"][side]
            native = self.state["arms"][side]["state"]
            q = np.array(native["joint"])
            flange = flange_from_joints(self.rig["arm_geometry"], q)
            native["pose"] = [*flange[:3, 3], *Rotation.from_matrix(flange[:3, :3]).as_euler("xyz")]
            q[0] += dict(left=1.45, right=5.30)[side]
            expected = cfg["T_platform_from_nominal_sdk_base"] @ flange_from_joints(
                self.rig["arm_geometry"], q) @ cfg["T_tool_from_camera"]
            np.testing.assert_allclose(by_joints[side + "_wrist"]["T_platform_from_camera"], expected, atol=1e-12)
        by_pose = camera_transforms(self.rig, self.state)
        for role in by_joints:
            np.testing.assert_allclose(by_pose[role]["T_platform_from_camera"],
                                       by_joints[role]["T_platform_from_camera"], atol=1e-12)

    def test_unregistered_head_mixed_sources_and_motion_rejected(self):
        after = json.loads(json.dumps(self.state))
        after["arms"]["right"]["state"]["joint"][1] += 1
        with self.assertRaisesRegex(ValueError, "moved"):
            stationary(self.rig, self.state, after)
        after["head"]["measured"]["pitch"] += 8
        with self.assertRaisesRegex(ValueError, "pitch"):
            camera_transforms(self.rig, after)
        self.state["arms"]["right"]["state"]["pose"] = [0] * 6
        with self.assertRaisesRegex(ValueError, "both"):
            camera_transforms(self.rig, self.state)

    def test_fixed_head_uses_measured_pose_and_preserves_optical_transform(self):
        expected = camera_transforms(self.rig, self.state)
        self.state["head"] = dict(ok=True, commanded=dict(pitch=301, yaw=497),
                                  measured=dict(pitch=299, yaw=499))
        stationary(self.rig, self.state, self.state)
        self.assertEqual(camera_transforms(self.rig, self.state), expected)
        self.state["head"]["measured"]["yaw"] = 498
        with self.assertRaisesRegex(ValueError, "yaw mismatch"):
            camera_transforms(self.rig, self.state)

    def test_still_feedback_does_not_allow_a_changing_or_unsettled_target(self):
        after = json.loads(json.dumps(self.state))
        after["head"]["commanded"]["yaw"] = 497
        with self.assertRaisesRegex(ValueError, "target changed"):
            stationary(self.rig, self.state, after)
        after["head"]["commanded"]["yaw"] = 450
        with self.assertRaisesRegex(ValueError, "has not settled"):
            camera_transforms(self.rig, after)

    def test_head_motion_within_registered_band_still_rejected(self):
        after = json.loads(json.dumps(self.state))
        self.state["head"]["measured"]["yaw"] = 499
        after["head"]["measured"]["yaw"] = 501
        with self.assertRaisesRegex(ValueError, "Head moved"):
            stationary(self.rig, self.state, after)

    def test_reject_swapped_stream_or_different_preset(self):
        info = self.rig["cameras"]["streams"]["left_wrist"]
        for key in ("serial", "depth_visual_preset"):
            with self.assertRaisesRegex(ValueError, key):
                receiver.check_stream({**info, key: "changed"}, info)

    def test_three_publishers_to_saved_case_and_offline_conversion(self):
        endpoints = self.rig["cameras"]
        streams = {port: rcam_stream(endpoints["streams"][role]) for role, port in endpoints["ports"].items()}
        head = self.state["head"]
        head["commanded"]["yaw"] = 497
        head["measured"]["yaw"] = 499
        class Head(Stream):
            def sendall(self, data):
                if json.loads(data) != {"cmd": "state"}:
                    raise AssertionError("Only state reads are permitted")

            def makefile(self, mode):
                return self

        def connect(address, *args):
            if address[1] == self.rig["head"]["port"]:
                return Head((json.dumps(dict(head, ok=True)).encode() + b"\n") * 3)
            return streams[address[1]]

        class Controller:
            id = 1

            def __init__(self, mode):
                pass

            def rm_create_robot_arm(self, host, port):
                return self

            def rm_delete_robot_arm(self):
                pass

            def rm_get_lift_state(self):
                return 0, dict(pos=300, err_flag=0)

            def rm_get_current_arm_state(self):
                return 0, dict(joint=[0]*6, pose=[0]*6, err={"err": ["0"]})

            def rm_get_current_tool_frame(self):
                return 0, dict(name="Arm_Tip", pose=[0]*6)

            def rm_get_current_work_frame(self):
                return 0, dict(name="Base")

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            with patch("scene_cli.realman_capture.sdk", return_value=(Controller, None)), \
                    patch("socket.create_connection", side_effect=connect), patch("time.sleep"):
                command.main(["--capture-only", "--no-preview", "--workspace", tmp])
            case, = (Path(tmp) / "inputs").iterdir()
            command.validate_case(case)
            recorded = json.loads((case / "state.json").read_bytes())
            self.assertEqual(recorded["head"]["measured"], head["measured"])
            self.assertEqual(recorded["after"]["head"]["commanded"], head["commanded"])
            for role in endpoints["ports"]:
                record = json.loads((case / "cameras" / role / "frame.json").read_bytes())
                self.assertEqual(record["sender_timestamp_s"], 2.)
                self.assertEqual(record["frame_sequence"], 2)
            (case / "state.json").write_text(json.dumps(self.state))
            (case / "scene.json").unlink()
            workspace = Path(tmp) / "offline"
            with patch("scene_cli.realman_capture.sdk", side_effect=AssertionError):
                command.main(["--capture-only", "--workspace", str(workspace), "--packets", str(case)])
            converted, = (workspace / "inputs").iterdir()
            scene = json.loads((converted / "scene.json").read_bytes())
            self.assertEqual(scene["transforms"], camera_transforms(self.rig, self.state))
