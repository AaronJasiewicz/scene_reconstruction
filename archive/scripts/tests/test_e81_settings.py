"""Profiles are replayable, have validated units/domains and affect only the active run."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scene_reconstruction.e81.settings import load_settings, save_profile, settings, use_settings


class ExperimentSettings(TestCase):
    def test_scoping_and_shared_snapshot_with_selective_depth_override(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "trial.yaml"
            path.write_text("observation:\n  depth_overrides: {glass: masked_priorda}\n  completion_raw_agreement_mm: 30\n")
            original = settings()
            cfg = load_settings(path)
            with use_settings(cfg):
                self.assertEqual(settings().observation.completion_raw_agreement_mm, 30)
                self.assertEqual(settings().observation.local_raw_agreement_mm, original.observation.local_raw_agreement_mm)
            self.assertIs(settings(), original)
            first = root / "run_a"
            first.mkdir()
            ref = save_profile(cfg, first)
            self.assertEqual(ref, save_profile(cfg, root / "run_b"))
            self.assertEqual(load_settings(first / ref), cfg)

    def test_rejects_unknown_duplicate_nonfinite_and_incoherent_settings(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.yaml"
            for value in (
                "observation: {not_a_threshold: 4}",
                "fit: {max_outside_pixels: 0, max_outside_pixels: 5}",
                "observation: {completion_raw_agreement_mm: .nan}",
                "observation: {local_support_window_px: 3, local_support_min_votes: 10}",
                "observation: {cell_size_mm: true}",
                "axis: {wall_cuts: 0}",
                "fit: {constraint_sections: [10]}",
            ):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    p.write_text(value)
                    load_settings(p)
