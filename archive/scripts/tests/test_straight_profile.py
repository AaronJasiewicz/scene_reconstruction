"""Analytic geometry checks for calibrated cross-sections and missing observations."""
import unittest

import numpy as np

from scene_reconstruction.rgbd import project
from scene_reconstruction.silhouette_primitives import shape_distance
from scene_reconstruction.straight_profile import WallSamples, fill_sections, make_profile, stereo_axis, tangent_samples, unit


class StraightProfileTests(unittest.TestCase):
    def test_intersect_observed_axis_planes(self):
        axis = unit(np.array([.05,.1,1.]))
        reference = make_profile(np.zeros(3),axis,.14,[.032,.032])
        samples = []
        for eye in (np.array([.45,.1,.27]),np.array([.05,-.46,.3])):
            front = unit(-eye)
            right = unit(np.cross(front,[0.,0.,1.]))
            T = np.eye(4)
            T[:3,:3] = np.column_stack((right,np.cross(front,right),front))
            T[:3,3] = eye
            view = {"K":np.array([[600.,0,320],[0,600,240],[0,0,1]]),"T":T}
            along = np.linspace(0,1,23)
            uv,_ = project(view,reference[0,:3]+along[:,None]*np.diff(reference[:,:3],axis=0))
            tangent = unit(uv[-1]-uv[0])
            side = np.array([-tangent[1],tangent[0]])*26.
            samples.append(WallSamples(view,np.stack((uv-side,uv+side),axis=1),np.ones((23,2),bool),
                                       along,np.empty((0,2)),np.empty(0,bool)))
        initial = reference.copy()
        initial[:,:3] += [.01,-.01,0.]
        center,direction,_ = stereo_axis(samples,initial)
        self.assertGreater(axis @ direction,.99999)
        self.assertLess(np.linalg.norm(np.cross(center,axis)),1e-5)
        samples[0].usable[:]=False
        with self.assertRaises(ValueError):
            stereo_axis(samples,initial)

    def test_metric_radius_from_perspective_tangent(self):
        eye = np.array([.4,0.,.2])
        radius = .025
        x = radius**2/eye[0]
        p = np.array([x,np.sqrt(radius**2-x*x),.06])
        height,r = tangent_samples(eye,unit(p-eye)[None],np.zeros(3),np.array([0.,0.,1.]))
        np.testing.assert_allclose([height[0],r[0]],[.06,radius],atol=1e-10)

    def test_interpolate_missing_sections_and_hold_unsupported_end(self):
        evidence=np.array([[np.nan,np.nan],[.02,.022],[np.nan,np.nan],[.026,.028]])
        fallback=np.full(4,.015)
        np.testing.assert_allclose(fill_sections(evidence,fallback,True),[.021,.021,.024,.027])
        np.testing.assert_allclose(fill_sections(evidence,fallback,False),[.015,.021,.015,.027])

    def test_continuous_straight_exterior_has_no_internal_caps(self):
        profile = make_profile(np.zeros(3),np.array([0.,0.,1.]),.10,[.02,.03,.04])
        pts = np.array([[0,0,0],[.03,0,0],[0,0,-.05],[.04,0,.05]])
        np.testing.assert_allclose(shape_distance(pts,profile,"frustum"),[-.03,0,0,0],atol=1e-9)
        self.assertEqual(np.diff(profile[:,3],n=2).round(10)[0],0)
