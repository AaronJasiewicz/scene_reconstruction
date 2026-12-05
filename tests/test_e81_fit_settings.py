"""Check that a YAML admission experiment changes the intended numerical gates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scene_reconstruction.e81.settings import load_settings, use_settings
from scene_reconstruction.hard_hull import Boundary, audit_passes
from scene_reconstruction.ranked_shapes import select
from scene_reconstruction.surfaces import Surface


class FitSettingsTest(unittest.TestCase):
    def test_raster_and_continuous_clearance_are_independent(self):
        mask = np.ones((21, 21), bool)
        mask[9:13, 9:13] = False
        view = dict(K=np.diag([100., 100., 1.]), T=np.eye(4), depth=np.ones(mask.shape),
                    masks={"item": mask})
        points = np.array([[3., 3., 100.], [17., 3., 100.], [10., 17., 100.]]) / 100
        mesh = Surface(points, np.array([[0, 1, 2]]))
        boundary = Boundary(view, "item", 0, 6., False)
        with use_settings(load_settings()):
            strict = boundary.validate(mesh)
            self.assertFalse(audit_passes(strict))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "boundaries.yaml"
            path.write_text("fit:\n  max_surface_exterior_px: 10\n")
            with use_settings(load_settings(path)):
                raster_fails = boundary.validate(mesh)
                self.assertTrue(raster_fails["surface_clear"])
                self.assertGreater(raster_fails["violating_pixels"], 0)
                self.assertFalse(audit_passes(raster_fails))
            with use_settings(load_settings(path, {"fit": {"max_outside_pixels": raster_fails["violating_pixels"]}})):
                self.assertTrue(audit_passes(boundary.validate(mesh)))

    def test_family_depth_gain_selects_incumbent_on_small_improvement(self):
        scores = {"cylinder": {"visible_iou": [.6, .7], "heldout_p50_p90_mm": [3., 5.]},
                  "tapered_cylinder": {"visible_iou": [.6, .8], "heldout_p50_p90_mm": [2.9, 4.]}}
        with use_settings(load_settings()):
            self.assertEqual(select(scores), "tapered_cylinder")
        with use_settings(load_settings(overrides={"fit": {"family_min_depth_gain_mm": .2}})):
            self.assertEqual(select(scores), "cylinder")
        # Old reports contain P50/P90; never substitute the median for an unavailable score.
        with use_settings(load_settings(overrides={"selection": {"depth_percentile": 65}})):
            with self.assertRaisesRegex(ValueError, "lacks held-out P65"):
                select(scores)
            for i, row in enumerate(scores.values()):
                row.update(heldout_percentile=65, heldout_score_mm=4. + i)
            self.assertEqual(select(scores), "cylinder")
