"""Check the depth adapter's metric and pixel-grid contract without model weights."""
import unittest

import numpy as np

from scene_reconstruction.depth_correction import load_corrector


class DepthCorrection(unittest.TestCase):
    def test_prefill_keeps_metric_units_grid_and_raw_holes(self):
        depth = np.full((480, 640), .51)
        depth[100:200, 200:300] = 0
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
        output = load_corrector("interpolate", None, "cpu")(rgb, depth)
        self.assertEqual(output.shape, depth.shape)
        np.testing.assert_allclose(output, .51)
        self.assertEqual(depth[150, 250], 0)

    def test_no_metric_reference(self):
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "metric samples"):
            load_corrector("interpolate", None, "cpu")(rgb, np.zeros(rgb.shape[:2]))
