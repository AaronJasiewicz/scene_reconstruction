"""Admit an intact primitive only when the space between its sampled vertices also passes."""
import unittest
import numpy as np

from scene_reconstruction.hard_hull import Boundary
from scene_reconstruction.surfaces import Surface


class MeshBoundaryTest(unittest.TestCase):
    def setUp(self):
        target = np.ones((21,21), bool)
        target[8:12,8:12] = False
        self.view = dict(K=np.diag([100.,100.,1.]), T=np.eye(4),
                         depth=np.ones(target.shape), masks={"target":target, "foreground":~target})
        self.uv = np.array([[1.,2.],[18.,2.],[10.,18.]])
    def mesh(self,z):
        return Surface(np.column_stack((self.uv*z/100, np.full(3,z))),np.array([[0,1,2]]))

    def test_triangle_crosses_hole_between_admissible_vertices(self):
        rule = Boundary(self.view, "target", 0, 6., False)
        mesh = self.mesh(1.1)
        self.assertTrue((rule.margin(mesh.points)>0).all())
        self.assertGreater(rule.validate(mesh)["violating_pixels"],0)
        self.assertEqual(Boundary(self.view,"target",2,6.,False).validate(mesh)["violating_pixels"],0)

    def test_confirmed_occlusion_requires_depth_order_and_reliable_return(self):
        rule = Boundary(self.view,"target",0,6.,True)
        self.assertGreater(rule.validate(self.mesh(.99))["violating_pixels"],0)
        self.assertGreater(rule.validate(self.mesh(1.005))["violating_pixels"],0)
        self.assertGreater(rule.validate(self.mesh(1.01))["hidden_outside_band_px"],0)
        self.view["depth"][9,9] = 0
        rule = Boundary(self.view,"target",0,6.,True)
        self.assertGreater(rule.validate(self.mesh(1.01))["violating_pixels"],0)

    def test_off_camera_is_bounded_even_when_no_native_pixel_is_painted(self):
        mesh=self.mesh(1.1)
        mesh.points[:,0]+=.5
        audit=Boundary(self.view,"target",2,6.,False).validate(mesh)
        self.assertEqual(audit["off_camera_vertices"],3)
        self.assertFalse(audit["surface_clear"])
