"""Freshness, preview shutdown and headless behavior without a desktop or robot."""
from contextlib import contextmanager
import threading
import time
import unittest
from unittest.mock import patch

from scene_cli import preview
from scene_cli.rig import load_rig


class PreviewTest(unittest.TestCase):
    def setUp(self):
        self.rig = load_rig()
        self.limits = self.rig["capture"]

    def test_preview_and_capture_require_three_fresh_streams(self):
        now = time.monotonic()
        frames = {role: dict(sequence=2, received=now, timestamp=1.) for role in preview.CAMERAS}
        with patch("time.monotonic", return_value=now):
            self.assertFalse(preview.pending_roles(frames, self.limits))
            for change in (dict(received=now - 2 * self.limits["max_age_s"]), dict(sequence=1),
                           dict(timestamp=1. - 2 * self.limits["max_sender_skew_ms"] / 1000)):
                self.assertEqual(preview.pending_roles({**frames, "head": {**frames["head"], **change}},
                                                       self.limits), ["head"])
            del frames["left_wrist"]
            self.assertEqual(preview.pending_roles(frames, self.limits), ["left_wrist"])

    def test_preview_releases_sockets_even_when_a_read_is_blocked(self):
        closed = set()
        ready = threading.Barrier(len(preview.CAMERAS) + 1, timeout=5)

        class Feed:
            def __init__(self):
                self.stop = threading.Event()

            def shutdown(self, how):
                self.stop.set()

        @contextmanager
        def connect(endpoint, timeout):
            try:
                yield Feed()
            finally:
                closed.add(endpoint[1])

        def read(sock, role, expected, deadline, previous):
            if previous is None:
                return dict(sequence=1)
            ready.wait()
            sock.stop.wait(5)
            raise ConnectionError("closed")

        with patch.object(preview.socket, "create_connection", side_effect=connect), \
                patch.object(preview, "read_frame", side_effect=read):
            with preview.preview_streams(self.rig) as snapshot:
                ready.wait()
                self.assertEqual(set(snapshot()), set(preview.CAMERAS))
        self.assertEqual(closed, set(self.rig["cameras"]["ports"].values()))

    def test_displayless_terminal_requires_explicit_opt_out(self):
        with patch.dict("os.environ", {"DISPLAY": ""}), patch.object(preview, "preview_streams") as streams:
            with self.assertRaisesRegex(RuntimeError, "--no-preview"):
                preview.confirm_capture(self.rig)
        streams.assert_not_called()
