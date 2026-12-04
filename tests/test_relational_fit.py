"""Boundary normalization, independent seed confidence and geometry of support hypotheses."""
import unittest
from types import SimpleNamespace

import numpy as np

from scene_reconstruction.relational_fit import observation_frontier
from scene_reconstruction.scene_priors import ExteriorRule, contacts, seed_prior, validate_relations
from scene_reconstruction.stereo_centerline import extend_ends


class RelationalFitTests(unittest.TestCase):
    @staticmethod
    def audit(area, count, distance=1., off=0):
        return dict(footprint_px=area, violating_pixels=count, max_exterior_px=distance,off_camera_vertices=off)

    def test_per_view_area_and_distance_are_both_required(self):
        rule = ExteriorRule(.1,2.)
        self.assertTrue(rule.accepts({"left":self.audit(1000,1),"right":self.audit(80,0,0)}))
        self.assertFalse(rule.accepts({"left":self.audit(100000,0),"right":self.audit(999,1)}))
        self.assertFalse(rule.accepts({"left":self.audit(10000,1,2.1)}))
        self.assertFalse(rule.accepts({"left":self.audit(1000,0,0,1)}))
        self.assertFalse(rule.accepts({"left":self.audit(0,0,0)}))

    def test_relationship_cannot_restore_an_observationally_dominated_fit(self):
        def trial(left, right, depth, admitted=True):
            return dict(visible_iou=[left, right], heldout_mm=[depth,depth], admitted=admitted)
        candidates = {"extended":trial(.6,.7,10.), "prior":trial(.8,.8,5.),
                      "tradeoff":trial(.9,.6,4.), "outside":trial(1.,1.,0.,False)}
        self.assertEqual(observation_frontier(candidates), {"prior","tradeoff"})

    def test_competing_axis_weakens_orientation_prior(self):
        seed = np.array([[0.,0.,-.05,.03],[0.,0.,.05,.03]])
        other = seed.copy()
        other[:,:3] = seed[:,[2,1,0]]
        sure,a = seed_prior(seed,[(1.,seed),(20.,other)],False)
        uncertain,b = seed_prior(seed,[(1.,seed),(1.01,other)],False)
        self.assertLess(a["axis_sigma_deg"], b["axis_sigma_deg"])
        self.assertGreater(sure(other), uncertain(other))
        self.assertAlmostEqual(sure(seed),0.,places=8)

    def test_contacts_use_rim_and_lowest_point_of_tilted_footprint(self):
        support = np.array([[0.,0.,0.,.035],[0.,0.,.10,.035]])
        tube = np.array([[.035,0,.11,.01],[.035,.1,.11,.01]])
        shapes = {"base":(support,False),"item":(tube,True)}
        rels = [dict(object="item",type="supported_by",target="base",region="upper_rim"),
                dict(object="base",type="supported_by",target="table",region="plane")]
        validate_relations(rels,shapes)
        plane = np.array([0.,0.,1.,0.])
        self.assertTrue(all(abs(v)<1e-8 for v in contacts(rels,shapes,plane).values()))
        tube[:,2] -= .003
        support[1,0] += .01
        gaps = contacts(rels,shapes,plane)
        self.assertLess(gaps["base","table","plane"],0.)
        with self.assertRaises(ValueError):
            validate_relations([rels[0],rels[0]],shapes)

    def test_unmatched_endpoint_requires_raw_depth_and_other_wrist(self):
        path = np.array([[i,8.,2.] for i in range(4,15)])
        view = {"depth":np.ones((20,20)), "T":np.eye(4), "K":np.diag([100.,100.,1.])}
        b=SimpleNamespace(original=np.ones((20,20),bool),view=view,margin=lambda p:np.ones(len(p)))
        pairs=np.array([[2,0],[6,4],[10,8]])
        vals=np.array([[.06,.08,1.02,.02],[.10,.08,1.02,.02],[.14,.08,1.02,.02]])
        ext,info=extend_ends(vals,[path,path+np.array([2,0,0])],pairs,[b,b])
        self.assertGreater(len(ext),len(vals))
        self.assertEqual([x["added"] for x in info],[2,2])
        view["depth"][:]=0
        ext,_=extend_ends(vals,[path,path],pairs,[b,b])
        np.testing.assert_array_equal(ext,vals)
