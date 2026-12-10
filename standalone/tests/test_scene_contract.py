"""Regression cases for discrete observations, raw points without faces and candidate ownership."""
import unittest
from unittest.mock import patch

import numpy as np

from wrist_reconstruction.coverage.workers import worker_order
from wrist_reconstruction.observation.pcl import reconstruct
from wrist_reconstruction.observation.raw_support import restrict_surface
from wrist_reconstruction.surfaces import Observation, Surface
from wrist_reconstruction.semantics.instances import inputs


class SceneContractTest(unittest.TestCase):
    def test_isolated_depth_sample_survives_both_face_filters(self):
        xy = np.array([[0, 0], [1, 0], [0, 1], [3, 2]])
        xyz = np.column_stack((xy * .001, np.ones(4)))
        obs = Observation(0, (3, 4), xy, xyz, xyz, np.ones(4, bool))
        with patch.dict("sys.modules", {"_wrist_pcl": unittest.mock.Mock()}):
            import _wrist_pcl
            _wrist_pcl.triangulate.return_value = np.array([[0, 1, 4]])
            mesh = reconstruct([obs], max_edge=.005)
        np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])
        np.testing.assert_array_equal(mesh.points, xyz)
        partial = restrict_surface(mesh, xyz, np.array([True, False, True, True]), .005)
        self.assertEqual(partial.faces.shape, (0, 3))
        np.testing.assert_array_equal(partial.pixel_xy, xy[[0, 2, 3]])

    def test_only_localized_eye_is_segmented(self):
        selection = {"box":[1,1,6,6],"positive":[[2,2]],"negative":[]}
        record = {"part":{"reason":"lift", "depth":"raw", "families":["cylinder","tapered_cylinder"],
                  "views":{"left_wrist":dict(selection,visibility="partly_occluded"),"right_wrist":"occluded"}}}
        prompts, _, _, _ = inputs(record, {"left_wrist":[8,8],"right_wrist":[8,8]})
        self.assertEqual(prompts, {"part":{"left_wrist":selection}})

    def test_conflict_and_common_depth_break_equal_mask_agreement(self):
        def score(free, depth):
            values = {"iou":.9, "free_space_px":free, "visible_px":10}
            return {"left_wrist":values, "right_wrist":values, "heldout_median_mm":depth}
        self.assertEqual(worker_order({"behind":score(0,8), "clear":score(0,2), "free":score(2,1)}),
                         ["clear", "behind", "free"])
