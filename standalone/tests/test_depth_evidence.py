import unittest
import numpy as np
from wrist_reconstruction.exterior.depth_evidence import corroborated_cells, weighted_loss, max_surface_error_mm
from wrist_reconstruction.observation.raw_support import completion_cells
from wrist_reconstruction.surfaces import Surface


class LocalDepthTest(unittest.TestCase):
    def test_requires_two_stable_depths_inside_two_masks(self):
        points = np.array([[3., 3., 1.]])
        def view():
            return dict(T=np.eye(4), K=np.eye(3), depth=np.ones((7, 7)),
                        masks={"part": np.ones((7, 7), bool)})
        left, right = view(), view()
        views = dict(left_wrist=left, right_wrist=right)
        self.assertTrue(corroborated_cells(points, views, "part")[0])
        right["depth"][3, 3] = 0.
        self.assertFalse(corroborated_cells(points, views, "part")[0])
        right["depth"][:] = 1.1
        self.assertFalse(corroborated_cells(points, views, "part")[0])
        right["depth"][:] = 1.
        right["masks"]["part"][3, 3] = False
        self.assertFalse(corroborated_cells(points, views, "part")[0])

    def test_normalizations_and_zero_evidence(self):
        loss = np.array([4., 10.])
        for normalization in ("weight_sum", "sample_count"):
            self.assertEqual(weighted_loss(loss, None, normalization), 7.)
            self.assertEqual(weighted_loss(loss, np.zeros(2), normalization), 0.)
        np.testing.assert_equal(weighted_loss(loss, np.full(2, 0.1), "weight_sum"), 7.)
        self.assertAlmostEqual(weighted_loss(loss, np.full(2, 0.1), "sample_count"), .7)
        self.assertAlmostEqual(weighted_loss(loss, np.array([1., .5]), "weight_sum"), 6.)

    def test_exclude_measured_voxels_from_completion(self):
        weak = np.array([[.4,0.,0.], [1.2,0.,0.], [1.6,0.,0.]])
        raw = np.array([[.8,0.,0.]])
        np.testing.assert_allclose(completion_cells(weak, raw, 1.), [[1.4,0.,0.]])

    def test_final_guard_uses_mesh_triangles_in_mm(self):
        mesh = Surface(np.array([[0.,0,0],[1.,0,0],[0.,1,0]]), np.array([[0,1,2]]))
        self.assertAlmostEqual(max_surface_error_mm(mesh, np.array([[.2,.3,.004]])),4.)
