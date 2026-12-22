"""The automatic path must keep every camera, capture once and preserve failed inputs."""
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scene_cli import command
from wrist_reconstruction.settings import settings


class SceneCommand(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        preview = patch.object(command, "confirm_capture", return_value=True)
        self.preview = preview.start()
        self.addCleanup(preview.stop)

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return command.main(["--workspace", str(self.root), *args])

    @patch.object(command, "check_runtime")
    @patch.object(command, "capture_process")
    @patch.object(command, "validate_case")
    def test_once_then_standard_pipeline(self, validate, adapter, _runtime):
        def acquire(path, **kwargs):
            path.mkdir()
            (path / "scene.json").write_text("{}")
        adapter.side_effect = acquire

        def reconstruct(args):
            self.assertTrue((args.case / "scene.json").is_file())
            self.assertEqual(args.output, self.root / "output" / args.case.name)
            self.assertTrue(args.hierarchical and args.with_head and args.rank_by_mask)
            self.assertTrue(settings().hierarchy.wrap_bridge.enabled)
            self.assertEqual(settings().semantics.reasoning_effort, "medium")
            self.assertEqual(args.instruction, command.DEFAULT_INSTRUCTION)
            return {"scene_status": "complete", "times_s": {"total": 0}}
        with patch.object(command.pipeline, "run", side_effect=reconstruct) as run:
            self.invoke()
        self.preview.assert_called_once()
        adapter.assert_called_once()
        self.assertIs(self.preview.call_args.args[0], adapter.call_args.kwargs["rig"])
        validate.assert_called_once()
        run.assert_called_once()

    @patch.object(command, "check_runtime")
    @patch.object(command, "capture_process")
    @patch.object(command.pipeline, "main")
    def test_partial_capture_stops_before_semantics(self, pipeline, adapter, _runtime):
        def partial(path, **kwargs):
            path.mkdir()
            (path / "scene.json").write_text('{"transforms":{}}')
        adapter.side_effect = partial
        with self.assertRaises(SystemExit) as failure:
            self.invoke()
        self.assertEqual(failure.exception.code, 1)
        self.assertEqual(list((self.root / "inputs").iterdir()), [])
        pipeline.assert_not_called()

    @patch.object(command, "validate_case")
    @patch.object(command, "check_runtime")
    @patch.object(command, "capture_process")
    @patch.object(command.pipeline, "main")
    def test_replay_never_opens_robot(self, pipeline, adapter, _runtime, _validate):
        proposal = self.root / "proposals.json"
        proposal.write_text("{}")
        self.invoke("--case", str(self.root), "--semantics", str(proposal))
        adapter.assert_not_called()
        self.preview.assert_not_called()
        args = pipeline.call_args.args[0]
        self.assertIn("--semantics", args)
        self.assertNotIn("--instruction", args)

    @patch.object(command, "check_runtime")
    @patch.object(command, "capture_process")
    @patch.object(command.pipeline, "main")
    def test_requires_head(self, pipeline, adapter, _runtime):
        stereo = Path(__file__).resolve().parents[1] / "examples/task_00031"
        with self.assertRaisesRegex(ValueError, "head"):
            command.validate_case(stereo)
        with self.assertRaises(SystemExit):
            self.invoke("--case", str(stereo))
        pipeline.assert_not_called()
        adapter.assert_not_called()

    @patch.object(command, "validate_case")
    @patch.object(command, "capture_process", side_effect=lambda path, **kwargs: path.mkdir())
    @patch.object(command.pipeline, "main", side_effect=SystemExit(2))
    @patch.object(command, "check_runtime")
    def test_inspection_status_retains_frozen_input(self, _runtime, _pipeline, _adapter, _validate):
        with self.assertRaises(SystemExit) as failure:
            self.invoke("--instruction", "Reconstruct movable tools")
        self.assertEqual(failure.exception.code, 2)
        self.assertEqual(len(list((self.root / "inputs").glob("scene_*"))), 1)

    @patch.object(command, "validate_case")
    @patch.object(command, "check_runtime")
    def test_partial_run_prints_review_and_retains_exit_code(self, _runtime, _validate):
        def partial(args):
            output = Path(args[1])
            output.mkdir(parents=True)
            (output / "00_REVIEW.md").write_text("Inspect")
            raise SystemExit(2)

        stream = io.StringIO()
        with patch.object(command.pipeline, "main", side_effect=partial), redirect_stdout(stream):
            with self.assertRaises(SystemExit) as failure:
                command.main(["--workspace", str(self.root), "--case", str(self.root)])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("Inspection only", stream.getvalue())
        self.assertIn("00_REVIEW.md", stream.getvalue())

    @patch.object(command, "check_runtime")
    @patch.object(command, "capture_process")
    @patch.object(command.pipeline, "main")
    def test_cancel_before_acquisition(self, pipeline, adapter, _runtime):
        self.preview.return_value = False
        for args in ([], ["--capture-only"]):
            self.invoke(*args)
        self.assertEqual(self.preview.call_count, 2)
        self.assertEqual(list(self.root.iterdir()), [])
        adapter.assert_not_called()
        pipeline.assert_not_called()

    @patch.object(command, "capture_process")
    def test_offline_checks_and_packet_import_skip_preview(self, adapter):
        self.invoke("--capture-only", "--check")
        self.assertIsNone(adapter.call_args.args[0])
        with patch.object(command, "capture") as capture:
            self.invoke("--capture-only", "--packets", str(self.root))
            capture.assert_called_once()
        self.preview.assert_not_called()
