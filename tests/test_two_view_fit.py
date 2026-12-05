import unittest
from types import SimpleNamespace

import numpy as np

from scene_reconstruction.surfaces import Surface
from scene_reconstruction.two_view_fit.coverage import (coverage_constraints, measure_mask,
                                                        score, visible_footprint)
from scene_reconstruction.two_view_fit.landmarks import align_ends, extract_ends


class CoverageTests(unittest.TestCase):
    def test_small_tip_fails_even_when_area_overlap_is_high(self):
        mask = np.zeros((60, 60), bool)
        mask[4:54, 4:48] = True
        mask[29, 48:58] = True
        projected = mask.copy()
        projected[:, 48:] = False
        row, missing, points = measure_mask(mask, projected, 2.)
        self.assertEqual(row["max_gap_px"], 10.)
        self.assertEqual(points, [(57, 29)])
        self.assertEqual(missing.sum(), 8)
        row, _, _ = measure_mask(mask, mask, 0)
        self.assertEqual(row["missed_px"], 0)

    def test_empty_footprint_cannot_cover_observations(self):
        mask = np.ones((4, 3), bool)
        row, _, witnesses = measure_mask(mask, ~mask, 1000)
        self.assertIsNone(row["max_gap_px"])
        self.assertEqual(row["missed_px"], 12)
        self.assertEqual(len(witnesses), 1)

    def test_pairing_uses_one_permutation_for_both_wrists(self):
        raw = {"item": {"paired_ends": [[[1, 2], [4, 5]], [[9, 8], [7, 6]]]}}
        rows, ends = extract_ends(raw, dict(left_wrist=(10, 10), right_wrist=(10, 10)))
        self.assertEqual(rows["item"], {})
        self.assertIn("paired_ends", raw["item"])
        self.assertTrue(np.array_equal(align_ends(ends["item"], ends["item"][:, ::-1]),
                                       ends["item"][:, ::-1]))
        with self.assertRaises(ValueError):
            extract_ends(raw, dict(left_wrist=(5, 5), right_wrist=(10, 10)))

    def test_other_end_cannot_explain_terminal_ray(self):
        k = np.array([[100., 0, 20], [0, 100., 20], [0, 0, 1]])
        view = {"K": k, "T": np.eye(4), "depth": np.ones((40, 40))}
        bounds = [SimpleNamespace(view=view, focal=100.)] * 2
        ends = np.array([[10, 20], [30, 20]])
        stations = np.array([[-.1, 0, 1, .02], [.1, 0, 1, .02]])
        for pair, ok in [([ends, ends], True), ([ends, ends[::-1]], False)]:
            margin = coverage_constraints(bounds, [set(), set()], pair, 0)(stations)
            self.assertEqual(bool((margin >= 0).all()), ok)

    def test_hidden_projection_cannot_fill_visible_mask(self):
        view = {"K": np.eye(3), "T": np.eye(4), "depth": np.ones((8, 8))}
        mesh = Surface(np.array([[1., 1, 1], [6., 1, 1], [1., 6, 1]]), np.array([[0, 1, 2]]))
        occ = np.ones((8, 8))
        b = SimpleNamespace(view=view, occ=occ, audit=SimpleNamespace(occluder=occ, foreground_depth=.5*occ),
                            depth_mm=6., original=occ.astype(bool))
        visible, _ = visible_footprint(b, mesh)
        self.assertFalse(visible.any())
        b.audit.occluder = None
        visible, _ = visible_footprint(b, mesh)
        self.assertTrue(visible.any())

    def test_qualification_requires_both_views(self):
        good = dict(inside_e6_boundary=True, max_gap_px=0, missed_px=0, paired_end_gaps_px=[0, 0])
        self.assertEqual(score({"left": good, "right": good}, 2.), (False, 0., 0))
        bad = dict(good, paired_end_gaps_px=[0, None])
        self.assertGreater(score({"left": good, "right": bad}, 2.)[1], 0)

    def test_paired_initialization_needs_two_nonparallel_views(self):
        from scene_reconstruction.two_view_fit.initialization import condition_ends
        k = np.array([[100., 0, 20], [0, 100., 20], [0, 0, 1]])
        ends = np.array([[12,20], [25,20]])
        seed = np.array([[-.06,0,1,.05],[0,0,1,.05]])
        def boundary(camera_x):
            pose = np.eye(4)
            pose[0, 3] = camera_x
            return SimpleNamespace(view={"K":k, "T":pose}, original=np.ones((40,40), bool),
                                   original_sdf=np.full((40,40), 5.), focal=100.)
        def path(uv):
            return np.column_stack((uv, np.full(len(uv), 4)))
        opposite = ends - [5,0]
        updated, valid = condition_ends(seed, [path(ends), path(opposite)], [ends, opposite],
                                        [boundary(0), boundary(.05)], 4., False)
        self.assertEqual(valid, [True, True])
        np.testing.assert_allclose(updated, [[-.08,0,1,.04],[.05,0,1,.04]], atol=1e-8)
        updated, valid = condition_ends(seed, [path(ends)] * 2, [ends] * 2,
                                        [boundary(0)] * 2, 4., False)
        self.assertEqual(valid, [False, False])
        np.testing.assert_array_equal(updated, seed)
