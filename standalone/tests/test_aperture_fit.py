import unittest

import numpy as np
from unittest.mock import patch

from wrist_reconstruction.assembly.aperture_fit import admitted_scale, refit_orientation
from wrist_reconstruction.assembly.fitting import basis, template
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.settings import settings


class ApertureOrientationTests(unittest.TestCase):
    def setUp(self):
        self.unit = template("bowl", 16)
        self.mid = np.array([0., 0., .5])
        self.sizes = np.array([.060, .055, .028])
        self.views = {}
        for side, x in (("left_wrist", -.13), ("right_wrist", .13)):
            pose = np.eye(4)
            pose[0, 3] = x
            self.views[side] = {"T": pose, "K": np.array([[360., 0, 160], [0, 360., 100], [0, 0, 1]]),
                                "depth": np.zeros((200, 320))}
        pixels = {s: np.rint(project(v, self.mid[None])[0][0]).astype(int).tolist() for s,v in self.views.items()}
        self.openings = [dict(region="entrance", direction=[.8, 0., -.6], pixels=pixels)]

    def admit(self, orientation):
        return admitted_scale("bowl", self.unit, self.mid, orientation, self.sizes, self.openings,
                              self.views, settings().topology, settings().assembly.candidate_scales)

    def test_one_hidden_wrist_recovers_with_the_same_dimensions(self):
        for side, view in self.views.items():
            # This interior point lies in the observed opening plane.
            point = self.mid + np.array([.018, 0., .024])
            self.openings[0]["pixels"][side] = np.rint(project(view, point[None])[0][0]).astype(int).tolist()
        start = basis(np.array([1., 0., .15]))
        self.assertIsNone(self.admit(start))
        log = {}
        rotation = refit_orientation("bowl", self.unit, self.mid, start, self.sizes, self.openings,
                                     self.views, lambda turn: list(turn), log)
        self.assertIsNotNone(self.admit(rotation))
        self.assertEqual(log["outcome"], "relocalized")
        self.assertEqual(log["starts"], 2)

    def test_existing_two_wrist_opening_is_retained_without_optimization(self):
        start = basis(np.array([.8, 0., -.6]))
        self.assertIsNotNone(self.admit(start))
        with patch("wrist_reconstruction.assembly.aperture_fit.minimize") as minimize:
            result = refit_orientation("bowl", self.unit, self.mid, start, self.sizes, self.openings,
                                       self.views, lambda turn: list(turn), {})
        self.assertIs(result, start)
        minimize.assert_not_called()
