"""Check calibrated skeleton matching, primitive envelopes and the rank-to-validation handoff."""
from importlib.util import find_spec
import unittest

import numpy as np

from scene_reconstruction.ranked_shapes import envelope_distance, select, validate_ranks
from scene_reconstruction.rgbd import project
from scene_reconstruction.stereo_centerline import medial_path, spline_basis, stereo_seed


class RankedShapeTests(unittest.TestCase):
    def test_reversed_stereo_paths_with_missing_ends(self):
        views = [dict(K=np.array([[260., 0., 80.], [0., 260., 70.], [0., 0., 1.]]), T=np.eye(4)) for _ in range(2)]
        views[1]["T"][0, 3] = .14
        t = np.linspace(0, 1, 45)
        centers = np.column_stack((.07*np.cos(t*2), t*.14, 1+.03*t))
        paths = [np.column_stack((project(v, centers)[0], np.full(len(t), 3.))) for v in views]
        paths[1] = paths[1][4:-3][::-1]
        control, stats = stereo_seed(views, paths, np.empty((0, 3)), 4)
        pairs = np.array(stats["pairs"])
        self.assertTrue(np.all(np.diff(pairs[:, 1]) < 0))
        self.assertTrue(np.allclose(pairs[:, 0] + pairs[:, 1], 41))
        self.assertLess(stats["reprojection_p50_p90_px"][1], .1)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers[4:-3], axis=0), axis=1))]
        fit = spline_basis(arc / arc[-1], len(control)) @ control
        self.assertLess(np.max(np.linalg.norm(fit[:, :3] - centers[4:-3], axis=1)), .003)

    def test_degenerate_stereo_baseline_has_no_matches(self):
        v = dict(K=np.eye(3), T=np.eye(4))
        pixels = np.column_stack((np.arange(10), np.arange(10), np.ones(10)))
        with self.assertRaisesRegex(ValueError, "Insufficient ordered"):
            stereo_seed([v, v], [pixels, pixels], np.empty((0, 3)), 2.)

    @unittest.skipUnless(find_spec("skimage"), "requires the shapes extra")
    def test_skeleton_and_basis_are_deterministic(self):
        mask = np.zeros((81, 105), bool)
        mask[26:44, 10:91] = True
        np.testing.assert_array_equal(medial_path(mask), medial_path(mask))
        b = spline_basis(np.linspace(0, 1, 16), 6)
        np.testing.assert_allclose(b.sum(1), 1)
        np.testing.assert_equal(b[[0, -1]][:, [0, -1]], np.eye(2))

    def test_family_specific_endcaps_and_selection(self):
        stations = np.array([[0., 0., 0., .01], [.1, 0., 0., .01]])
        point = np.array([[-.005, 0., 0.]])
        self.assertGreater(envelope_distance(point, stations, False)[0], 0)
        self.assertLess(envelope_distance(point, stations, True)[0], 0)
        good = {"visible_iou": [.8, .7], "heldout_p50_p90_mm": [5., 8.]}
        self.assertEqual(select({"cylinder": {}, "swept_tube": good}), "swept_tube")
        self.assertEqual(select({"cylinder": {}}), None)
        with self.assertRaises(ValueError):
            validate_ranks({"object": ["cylinder", "cylinder"]}, ["object"])
