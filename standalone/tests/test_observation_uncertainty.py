"""Regression tests for the experiment's sensor binding, supported range and raw-depth votes."""
import unittest
from dataclasses import replace
import numpy as np
from wrist_reconstruction.observation.occlusion import reliable_depth
from wrist_reconstruction.observation.uncertainty import ObservationUncertainty, STREAM_KEYS, for_camera, use_depth_profile


class DepthScatterTests(unittest.TestCase):
    def setUp(self):
        self.model = ObservationUncertainty(.01, .0003, (.3, .9), 3.)

    def test_distance_and_interval(self):
        z = np.array([.2, .4, .8, 1.])
        sigma = self.model.depth_sigma(z)
        np.testing.assert_allclose(sigma, np.sqrt(.0003**2 + (.01*z**2)**2))
        expected = np.array([.006, 3*sigma[1], 3*sigma[2], .006])
        np.testing.assert_allclose(self.model.agreement(z, .006), expected)
        neighbor = np.array([.2, 1., .8, 1.])
        np.testing.assert_allclose(self.model.agreement(z, .006, neighbor),
                                   [.006, .006, 3*np.sqrt(2)*sigma[2], .006])

    def test_local_votes_and_fixed_control(self):
        depths = np.full((3, 3), .406)
        depths[1, 1] = .4
        mask = np.ones_like(depths, bool)
        self.assertTrue(reliable_depth(mask, depths, .008, width=3, min_votes=5)[1,1])
        tighter = replace(self.model, coefficient=.001)
        self.assertFalse(reliable_depth(mask, depths, .008, width=3, min_votes=5, uncertainty=tighter)[1,1])

    def test_profile_binding_and_scope(self):
        meta = {k: 1 for k in STREAM_KEYS}
        meta["role"] = "left_wrist"
        row = dict(meta, axial_quadratic_per_m=.01, quantization_sigma_m=.0003, training_range_m=[.3, .9])
        profile = {"wrists": {"left_wrist": row, "right_wrist": row}, "k": 3}
        with use_depth_profile(profile):
            self.assertEqual(self.model, for_camera(meta))
            with self.assertRaisesRegex(ValueError, "stream"):
                for_camera(dict(meta, depth_visual_preset=3))
        self.assertIsNone(for_camera(meta))


if __name__ == "__main__":
    unittest.main()
