"""Pin the distinction between observed surface, predicted surface and occlusion."""
import unittest

import numpy as np

from scene_reconstruction.observation_first import classify_samples
from scene_reconstruction.rgbd import deproject_pixels
from scene_reconstruction.silhouette import SIDES, WristVisibility
from scene_reconstruction.silhouette_constraint import OcclusionTrialConstraint
from scene_reconstruction.surfaces import Surface


class PartialObservationTest(unittest.TestCase):
    def test_occlusion_preserves_measured_surface_but_cannot_promote_a_prediction(self):
        mask = np.ones((12,12),bool)
        right = mask.copy()
        right[:,7:] = False
        calibration = dict(K=np.diag([100.,100.,1.]),T=np.eye(4))
        left_view = dict(calibration,masks={"target":mask},depth=np.ones(mask.shape))
        right_view = dict(calibration,masks={"target":right,"other":~right},depth=np.where(right,1.,.4))
        views = dict(zip(SIDES,(left_view,right_view)))
        checks = {s:WristVisibility.prepare(v,0,.006) for s,v in views.items()}
        visible = {s:OcclusionTrialConstraint.prepare(v,"target",0,.006,"depth") for s,v in views.items()}
        xy = np.array([[2,2],[3,2],[2,3],[6,3],[8,3],[9,4]])
        z = np.array([1.002,1.002,1.002,.7,.7,1.002])
        points = deproject_pixels(xy,z,calibration["K"])
        mesh = Surface(points,np.array([[0,1,2],[2,3,4]]),xy,np.zeros(6,dtype=int))
        measured,predicted,partial,counts = classify_samples(mesh,"target",True,views,checks,visible,.006,.020)
        self.assertEqual(len(measured),4)
        np.testing.assert_allclose(measured[:,2],1.)
        np.testing.assert_array_equal(predicted,points[[3]])
        self.assertEqual(len(partial.faces),1)
        self.assertEqual(counts[SIDES[0]]["withheld_occluded"],1)
        self.assertEqual(sum(v for k,v in counts[SIDES[0]].items() if k!="input"),6)
