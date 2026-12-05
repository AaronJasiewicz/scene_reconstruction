"""Metric regressions on a known plane. Exercise camera math and optional offline reconstruction adapters."""
from importlib.util import find_spec
import unittest

import numpy as np

from scene_reconstruction.reconstruction import mesher
from scene_reconstruction.rgbd import transform_points, check_other_wrist, deproject, project
from scene_reconstruction.surfaces import Observation


class NumericalReplay(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[1000., 0., 2.], [0., 1000., 2.], [0., 0., 1.]])
        self.depth = np.ones((5, 5))
        self.depth[2, 2] = 0
        self.mask = np.ones_like(self.depth, dtype=bool)
        self.xy, self.xyz = deproject(self.mask, self.depth, self.K)

    def test_known_plane_and_rigid_transform(self):
        T = np.array([[0, -1, 0, 0.1], [1, 0, 0, -0.2], [0, 0, 1, 0.3], [0, 0, 0, 1]])
        points = transform_points(self.xyz, T)
        np.testing.assert_allclose(points[0], [.102, -.202, 1.3])
        target = {"K": self.K, "T": T, "depth": self.depth}
        uv, z = project(target, points)
        np.testing.assert_allclose(uv, self.xy, atol=1e-9)
        np.testing.assert_allclose(z, 1)
        self.assertEqual(len(points), 24)
        self.assertTrue(check_other_wrist(points, target, self.mask, .006)[0].all())

    def test_second_camera_parallax_mask_and_depth(self):
        T = np.eye(4)
        T[0, 3] = .001  # At Z=1 m, shifts the image a known one pixel to the left.
        target = {"K": self.K, "T": T, "depth": np.ones((5, 5))}
        points = np.array([[0., 0., 1.], [0., 0., -1.], [50., 0., 1.]])
        uv, _ = project(target, points)
        np.testing.assert_allclose(uv[0], [1., 2.])
        self.assertTrue(check_other_wrist(points, target, self.mask, .006)[0][0])
        for value in (np.nan, 0., 1.01):
            target["depth"][2, 1] = value
            self.assertFalse(check_other_wrist(points, target, self.mask, .006)[0].any())
        target["depth"][2, 1] = 1
        self.mask[2, 1] = False
        self.assertFalse(check_other_wrist(points, target, self.mask, .006)[0].any())

    @unittest.skipUnless(find_spec("_harbor_pcl"), "requires the optional PCL extension")
    def test_pcl_preserves_pixels_and_metric_edges(self):
        self.depth[0, 0] = 1.05
        xy, xyz = deproject(self.mask, self.depth, self.K)
        agrees = (xy[:, 0] >= 2)
        obs = Observation(0, self.depth.shape, xy, xyz, xyz, agrees)
        mesh = mesher("pcl")([obs], spacing=.003, max_edge=.006)
        self.assertGreater(len(mesh.faces), 0)
        self.assertTrue(mesh.checked.any())
        self.assertFalse(mesh.checked.all())
        u, v = mesh.pixel_xy.T
        np.testing.assert_allclose(mesh.points[:, 2], self.depth[v, u])
        self.assertFalse(np.any((u == 2) & (v == 2)))
        self.assertFalse(np.any((u == 0) & (v == 0)))
        edges = mesh.points[mesh.faces] - mesh.points[np.roll(mesh.faces, 1, axis=1)]
        self.assertLessEqual(np.linalg.norm(edges, axis=2).max(), .006)

    def test_no_depth_gives_no_geometry(self):
        xy, xyz = deproject(self.mask, np.zeros_like(self.depth), self.K)
        obs = Observation(0, self.depth.shape, xy, xyz, xyz, np.zeros(0, dtype=bool))
        for name, dependency in (("pcl", "_harbor_pcl"), ("pyvista", "pyvista")):
            with self.subTest(backend=name):
                if find_spec(dependency) is None:
                    self.skipTest(f"requires {dependency}")
                mesh = mesher(name)([obs], spacing=.003, max_edge=.006)
                self.assertEqual(mesh.faces.shape, (0, 3))
