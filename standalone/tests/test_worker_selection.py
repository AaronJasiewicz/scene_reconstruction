"""Verify native-mask scoring and deterministic arbitration across wrists."""
import unittest
import numpy as np
from wrist_reconstruction.coverage.workers import score_mask, select_worker, score_objects
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.surfaces import Surface


class WorkerTests(unittest.TestCase):
    def test_intersection_union_penalizes_both_missing_and_excess(self):
        ref = np.array([True, True, False, False])
        mask = np.array([False, True, True, False])
        self.assertEqual(score_mask(ref, mask), {"intersection_px": 1, "union_px": 3, "iou": 1/3})

    def test_equal_wrist_weight_and_ties(self):
        def row(left, right):
            return {"left_wrist": {"iou": left}, "right_wrist": {"iou": right}}
        scores = {"first": row(1, .5), "second": row(.75, .75), "third": row(.75, .75)}
        self.assertEqual(select_worker(scores), "second")
        self.assertEqual(select_worker({"a": None, "b": row(0, 0)}), "b")
        self.assertIsNone(select_worker({"a": None, "b": None}))

    def test_select_individual_shapes_across_three_workers_in_parallel(self):
        def triangle(x):
            return Surface(np.array([[x, .1, 1.], [x+.2, .1, 1.], [x, .3, 1.]]), np.array([[0, 1, 2]]))
        first, second, miss = triangle(.1), triangle(.6), triangle(.35)
        view = {"T": np.eye(4), "K": np.diag([20., 20., 1.]), "depth": np.ones((24, 24))}
        view["masks"] = {name: np.isfinite(projected_front_depth(view, mesh))
                         for name, mesh in (("a", first), ("b", second))}
        candidates = {"baseline": {"a": first, "b": miss}, "second": {"a": miss, "b": second},
                      "third": {"a": first}}
        views = {side: view for side in SIDES}
        serial, _ = score_objects(views, candidates, ("a", "b"), 1)
        parallel, _ = score_objects(views, candidates, ("a", "b"), 3)
        self.assertEqual(serial, parallel)
        self.assertEqual([parallel[name]["winner"] for name in ("a", "b")], ["baseline", "second"])
        self.assertEqual(parallel["a"]["identical_meshes"], {"third": "baseline"})
        self.assertIsNone(parallel["b"]["scores"]["third"])


if __name__ == "__main__":
    unittest.main()
