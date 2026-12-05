"""The E8.1 source choice uses two independent cues and preserves the fit under disagreement."""
import os
from pathlib import Path
import unittest

import numpy as np
from scene_reconstruction.surfaces import load_surfaces

from scene_reconstruction.e81.selection import _preferred_source


class SourceChoiceTests(unittest.TestCase):
    def test_seed_must_dominate_worst_wrist_overlap_and_depth(self):
        fit = {"visible_iou": [.70,.80], "heldout_median_mm": 5.}
        examples = [
            ([.75,.76], 4., "seed"),
            ([.75,.76], 5., "seed"),
            ([.70,.82], 4., "seed"),
            ([.65,.99], 4., "fit"),
            ([.75,.76], 6., "fit"),
            ([.70,.80], 5., "fit"),
        ]
        for overlap, depth, expected in examples:
            with self.subTest(overlap=overlap, depth=depth):
                seed = {"visible_iou": overlap, "heldout_median_mm": depth}
                self.assertEqual(_preferred_source(seed,fit), expected)

@unittest.skipUnless(os.getenv("E81_REPLAY"), "Set E81_REPLAY to a completed task_00031 controlled replay")
class ArchivedReproduction(unittest.TestCase):
    def test_regenerated_observations_and_final_meshes(self):
        replay = Path(os.environ["E81_REPLAY"])
        archive = Path(__file__).resolve().parents[1] / "output"
        for name, reference in (
            ("masks.npz", "archive/task_00031_priorda_masked/masks.npz"),
            ("observed.npz", "task_00031_relational_fit/observed.npz"),
        ):
            with self.subTest(stage=name), np.load(replay / name) as result, np.load(archive / reference) as expected:
                self.assertEqual(set(result.files), set(expected.files))
                for key in expected.files:
                    np.testing.assert_array_equal(result[key], expected[key], err_msg=key)
        actual, frame, _ = load_surfaces(replay / "selected.npz")
        expected, reference_frame, _ = load_surfaces(archive / "archive/task_00031_straight_profiles/e8_1.npz")
        self.assertEqual(frame, reference_frame)
        self.assertEqual(actual.keys(), expected.keys())
        for name, mesh in expected.items():
            with self.subTest(instance=name):
                np.testing.assert_array_equal(actual[name].points, mesh.points)
                np.testing.assert_array_equal(actual[name].faces, mesh.faces)
