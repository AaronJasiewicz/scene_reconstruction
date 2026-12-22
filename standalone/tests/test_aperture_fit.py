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


class AssemblyVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.view = {"T":np.eye(4), "K":np.array([[10.,0.,10.],[0.,10.,10.],[0.,0.,1.]]),
                     "depth":np.zeros((21,21))}

    def test_only_unanimous_back_facing_observations_can_reverse_a_prior(self):
        from wrist_reconstruction.assembly.aperture_fit import oriented_openings
        views = {"left_wrist":self.view, "head":self.view}
        record = {"direction":[0.,0.,1.],"pixels":{"left_wrist":[8,9]}}
        log = {}
        self.assertEqual(oriented_openings([record],views,log),[record])
        record["pixels"]["head"] = [12,11]
        result = oriented_openings([record],views,log)
        self.assertEqual(result[0]["direction"],[0.,0.,-1.])
        self.assertEqual(record["direction"],[0.,0.,1.])
        self.assertEqual(result[0]["pixels"],record["pixels"])
        self.assertEqual(set(log["opening_orientation"]["0"]["camera_dots"]), set(views))
        record["direction"] = [1.,0.,0.]
        self.assertEqual(oriented_openings([record],views,{}),[record])

    def test_sloping_occluder_does_not_hide_whole_patch(self):
        from types import SimpleNamespace
        from wrist_reconstruction.assembly.aperture_fit import assembly_gaps
        from wrist_reconstruction.surfaces import Surface
        # The triangles project onto each other. Only one corner of the second
        # is nearer than the first, so the center ray must see the aperture.
        rays = np.array([[-.7,-.7,1.],[.7,-.7,1.],[0.,.7,1.]])
        mesh = Surface(np.vstack([rays,rays*np.array([[.8],[1.6],[1.6]])]),
                       np.array([[0,1,2],[3,4,5]]))
        mouth = SimpleNamespace(region="rim",triangles=np.array([0]),pixels={"head":[10,10]})
        stats = {}
        assembly_gaps(mesh,[(mouth,stats)],{"head":self.view})
        self.assertEqual(stats["assembled_gap_px"]["head"],0.)
        mouth.pixels["head"] = [4,4]
        assembly_gaps(mesh,[(mouth,stats)],{"head":self.view})
        self.assertGreater(stats["assembled_gap_px"]["head"],0.)
        covered = Surface(np.vstack([rays,rays*.8]),mesh.faces)
        with self.assertRaisesRegex(ValueError,"fully obscured in head"):
            assembly_gaps(covered,[(mouth,{})],{"head":self.view})
