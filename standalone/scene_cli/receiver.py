"""RGB-D packet reader for the RealMan rig's RCAM v1 RGB-D publishers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import socket
import struct
import time

import cv2
import numpy as np

from wrist_reconstruction.capture import CAMERAS

HEADER = struct.Struct("!4sBBHI")
FRAME = struct.Struct("!dII")


def exact(sock, length, deadline):
    data = bytearray()
    while len(data) < length:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("RGB-D capture deadline expired")
        sock.settimeout(remaining)
        block = sock.recv(length - len(data))
        if not block:
            raise ConnectionError("RGB-D publisher closed the stream")
        data.extend(block)
    return data


def check_stream(info, expected):
    for key in ("role", "serial", "width", "height", "fx", "fy", "cx", "cy",
                "depth_scale", "depth_aligned_to_color", "distortion_model",
                "distortion_coefficients", "fps", "depth_visual_preset"):
        if info[key] != expected[key]:
            raise ValueError(f"{expected['role']} {key} differs from the selected calibration")


def read_frame(sock, role, expected, deadline, previous):
    """Require fresh sender timestamps and unchanged intrinsics between packets."""
    info = previous["camera_info"] if previous else None
    while True:
        magic, version, kind, _, size = HEADER.unpack(exact(sock, HEADER.size, deadline))
        if magic != b"RCAM" or version != 1 or kind not in (1, 2):
            raise ValueError(f"Unexpected RCAM header on {role}")
        payload = exact(sock, size, deadline)
        received = time.monotonic()
        if kind == 1:
            info = json.loads(payload)
            check_stream(info, expected)
            continue
        if not info or len(payload) < FRAME.size:
            raise ValueError(f"Missing camera metadata or frame header for {role}")
        stamp, n_color, n_depth = FRAME.unpack_from(payload)
        if not np.isfinite(stamp) or not n_depth or not n_color or size != FRAME.size + n_color + n_depth:
            raise ValueError(f"Expected paired RGB and depth on {role}")
        if previous and stamp <= previous["timestamp"]:
            continue
        color = cv2.imdecode(np.frombuffer(payload, np.uint8, n_color, FRAME.size), cv2.IMREAD_COLOR)
        depth = cv2.imdecode(np.frombuffer(payload, np.uint8, n_depth, FRAME.size+n_color), cv2.IMREAD_UNCHANGED)
        shape = (info["height"], info["width"])
        if (color is None or depth is None or depth.dtype != np.uint16 or not depth.any()
                or depth.shape != shape or color.shape != (*shape, 3)):
            raise ValueError(f"Invalid {role} RGB or aligned depth")
        return dict(camera_info=info, timestamp=stamp, received=received, color=color, depth=depth,
                    sequence=previous["sequence"] + 1 if previous else 1)


def pending_roles(frames, limits):
    """Use the same freshness and synchronization limits in the preview and acquisition."""
    missing = [role for role in CAMERAS if role not in frames]
    if missing:
        return missing
    newest = max(f["timestamp"] for f in frames.values())
    last = max(f["received"] for f in frames.values())
    now = time.monotonic()
    return [role for role, f in frames.items()
            if f["sequence"] < 2 or now-f["received"] > limits["max_age_s"]
            or last-f["received"] > limits["max_receive_skew_s"]
            or (newest-f["timestamp"])*1000 > limits["max_sender_skew_ms"]]


def capture_frames(rig):
    """Freeze three advancing streams within the configured sender and receipt skew."""
    cameras, limits = rig["cameras"], rig["capture"]
    deadline = time.monotonic() + limits["startup_timeout_s"]
    with ExitStack() as stack:
        sockets = {}
        for role in CAMERAS:
            endpoint = (cameras["host"], cameras["ports"][role])
            try:
                sockets[role] = stack.enter_context(socket.create_connection(endpoint, deadline-time.monotonic()))
            except OSError as exc:
                raise ConnectionError(f"Check the {role} camera publisher on {endpoint}: {exc}") from exc
        with ThreadPoolExecutor(max_workers=len(CAMERAS)) as workers:
            frames = {}
            pending = CAMERAS
            while time.monotonic() < deadline:
                jobs = {r: workers.submit(read_frame, sockets[r], r, cameras["streams"][r], deadline, frames.get(r))
                        for r in pending}
                frames.update({role: job.result() for role, job in jobs.items()})
                pending = pending_roles(frames, limits)
                if not pending:
                    return frames
    raise TimeoutError("No matching three-camera RGB-D set before the capture deadline")
