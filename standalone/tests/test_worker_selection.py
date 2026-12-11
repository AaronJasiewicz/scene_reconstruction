"""Verify native-mask scoring and deterministic arbitration across wrists."""
import unittest
import numpy as np
from wrist_reconstruction.coverage.workers import score_mask, select_worker, score_objects, select_material
from wrist_reconstruction.coverage.contours import ObservedContour
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.surfaces import Surface


class WorkerTests(unittest.TestCase):
    def test_unsupported_outline_obeys_capture_scale_and_excludes_occlusion_cuts(self):
        mask = np.zeros((96, 128), bool)
        mask[16:80, 20:90] = True
        with_spur = mask.copy()
        with_spur[35:42, 90:116] = True
        lens = np.diag([200., 180., 1.])
        contour = ObservedContour(mask, lens, registration_px=2.)
        self.assertEqual(contour.unsupported_fraction(mask, None), 0.)
        cost = contour.unsupported_fraction(with_spur, None)
        self.assertGreater(cost, 0.)
        hidden = np.zeros_like(mask)
        hidden[36:60, 30:65] = True
        self.assertGreater(contour.unsupported_fraction(mask & ~hidden, None), 0.)
        self.assertEqual(contour.unsupported_fraction(mask & ~hidden, hidden), 0.)
        zoom = lambda x: x.repeat(2, axis=0).repeat(2, axis=1)
        fine = ObservedContour(zoom(mask), np.diag([400., 360., 1.]), registration_px=4.)
        self.assertAlmostEqual(cost, fine.unsupported_fraction(zoom(with_spur), None), delta=.005)

    def test_checkpoint_competes_by_reward_and_preserves_material_on_a_tie(self):
        def metric(iou, cost=0.):
            return dict(left_wrist={"iou":iou}, right_wrist={"iou":iou}, structure_cost=cost)
        votes = dict(scores={"evidence":dict(metric(1.), role="observation_only"),
                             "later":metric(.875, .125), "previous":metric(.75)}, identical_meshes={})
        build = lambda label: label
        self.assertEqual(select_material(votes, build, predecessors=["previous"]), "previous")
        self.assertEqual(votes["stage02_incumbent"], "previous")
        votes["scores"]["later"] = metric(.875)
        self.assertEqual(select_material(votes, build, predecessors=["previous"]), "later")

    def test_curved_branched_and_rectilinear_masks_use_one_rule(self):
        y, x = np.indices((96, 128))
        disk = (x - 57)**2 + (y - 46)**2 <= 28**2
        bracket = ((x >= 33) & (x <= 45) & (y >= 12) & (y <= 77)) | (
            (x >= 46) & (x <= 80) & (y >= 59) & (y <= 77))
        branch = ((np.abs(x - 64) < 4) & (y >= 43) & (y <= 85)) | (
            (np.abs(np.abs(x - 64) - (46 - y)) < 4) & (y > 12) & (y < 47))
        for mask in (disk, bracket, branch):
            with self.subTest(area=mask.sum()):
                view = ObservedContour(mask, np.diag([160., 180., 1.]), registration_px=1.5)
                self.assertEqual(view.unsupported_fraction(mask, None), 0.)
                extra = mask.copy()
                extra[35:42, 84:106] = True
                self.assertGreater(view.unsupported_fraction(extra, None), 0.)

    def test_contour_cost_is_independent_of_mesh_label_tessellation_and_free_space_margin(self):
        points = np.array([[.1,.1,1.],[.65,.1,1.],[.65,.55,1.],[.1,.55,1.]])
        first = Surface(points, np.array([[0,1,2],[0,2,3]]))
        second = Surface(points, np.array([[0,1,3],[1,2,3]]))
        view = {"T":np.eye(4),"K":np.diag([48.,48.,1.]),"depth":np.zeros((48,48))}
        observed = np.isfinite(projected_front_depth(view,first))
        observed[:,25:] = False
        view["masks"] = {"owner":observed}
        candidates = {"primitive":{"owner":first},"compound":{"owner":second}}
        costs = []
        for margin in (1, 8):
            scores,_ = score_objects({s:view for s in SIDES},candidates,["owner"],
                margins={s:{"margin_px":margin,"depth_margin_mm":0} for s in SIDES}, boundary_weight=1.)
            grades = scores["owner"]["scores"]
            costs.extend(grades[k]["structure_cost"] for k in candidates)
        self.assertGreater(costs[0],0.)
        np.testing.assert_allclose(costs,costs[0],rtol=0,atol=0)

    def test_failed_upgrade_keeps_best_admissible_predecessor(self):
        def metric(iou):
            return {"left_wrist":{"iou":iou}, "right_wrist":{"iou":iou}}
        votes = {"scores":{k:metric(v) for k,v in (("bad",.95),("weak",.5),("best",.8))},
                 "identical_meshes":{}}
        def build(label):
            if label == "bad":
                raise ValueError("Incompatible with the declared opening")
            return label
        self.assertEqual(select_material(votes,build,predecessors=["weak","best"]), "best")
        self.assertIn("bad", votes["topology_rejections"])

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
