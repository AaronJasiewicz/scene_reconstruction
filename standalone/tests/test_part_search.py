"""Numerical contracts for the Stage 02 named-part search."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wrist_reconstruction.assembly.aperture_fit import wall_guide_m
from wrist_reconstruction.assembly.evidence import WristEvidence
from wrist_reconstruction.assembly.fitting import template
from wrist_reconstruction.assembly.part_bank import material_trials, shortlist
from wrist_reconstruction.assembly.projection import PartProjection
from wrist_reconstruction.settings import load_settings, settings
from wrist_reconstruction.surfaces import Surface


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        target = np.zeros((60,90),bool)
        target[20:40,30:50] = True
        foreign = np.zeros_like(target)
        foreign[10:50,50:80] = True
        view = dict(K=np.diag([240.,240.,1.]),T=np.eye(4),depth=foreign*.4,
                    masks=dict(a=target,b=foreign))
        self.eye = WristEvidence.from_view(view, "a", {"margin_px":1., "depth_margin_mm":9.})
        self.proj = PartProjection.prepare(self.eye)
        self.dirs = np.array([[1.,0.],[-1.,0.]])
        self.support = np.array([49.,-30.])
        self.censored = self.proj.censored(np.column_stack(np.where(target)[::-1]),self.dirs,self.support)

    def test_foreground_agrees_with_material_grading_at_both_depths(self):
        np.testing.assert_array_equal(self.censored,[True,False])
        uv = np.array([[30.,30.],[49.,30.],[60.,30.]])
        for z in [.41,.405,.3]:
            depths = np.full(len(uv),z)
            missing, exterior = self.proj.terms(uv,depths,self.dirs,self.support,self.censored)
            front = np.full_like(self.eye.z_band,np.inf)
            front[30,60] = z
            row,_ = self.eye.grade(front)
            self.assertEqual(exterior[-1] == 0.,row['hidden_px']==1)
            np.testing.assert_array_equal(missing,[0.,0.])

    def test_truncation_keeps_coverage_and_visible_excess(self):
        uv = np.array([[23.,30.],[44.,30.]])
        coverage,_ = self.proj.terms(uv,np.ones(2),self.dirs,self.support,self.censored)
        np.testing.assert_array_equal(coverage,[-5.,7.])

    def test_unknown_foreground_does_not_prove_hidden(self):
        self.eye.foreground.fill(False)
        _,exterior = self.proj.terms(np.array([[60.,30.]]),np.ones(1),self.dirs,self.support,self.censored)
        self.assertGreater(exterior[0],0.)


class CandidateTest(unittest.TestCase):
    def test_width_guide_uses_native_camera_scale_and_distance(self):
        views = {"camera":dict(K=np.diag([500.,500.,1.]),T=np.eye(4))}
        lips = [dict(rim_edges={"camera":[[[10,5],[14,5]]]})]
        for z in [.5,1.]:
            width = wall_guide_m(lips,np.array([0.,0.,z]),views,settings().topology)
            self.assertAlmostEqual(width,z*4/500)

    def test_shortlist_is_bounded_stable_and_requires_every_part(self):
        pools = [[SimpleNamespace(cost=1.,label=(i,j)) for j in range(8)] for i in range(12)]
        winners = shortlist(pools,3)
        self.assertEqual(len(winners),3)
        self.assertEqual([r[-1].label[1] for r in winners],[0,1,2])
        self.assertEqual(shortlist(pools+[[]],3),[])
        with self.assertRaises(ValueError):
            load_settings(overrides={"assembly":{"material_shortlist":0}})

    def test_invalid_leading_hypothesis_preserves_secondary_open_shell(self):
        cfg = load_settings(overrides={"assembly":{"candidate_scales":[1.]}})
        view = dict(T=np.eye(4),K=np.array([[200,0,50],[0,200,50],[0,0,1.]]),depth=np.zeros((100,100)))
        part = dict(id="part",shape="bowl",opening_indices=[0])
        assembly = dict(parts=[part])
        spec = dict(type="hollow",openings=[dict(region="mouth",direction=[0.,0.,-1.],pixels={"head":[50,50]})])
        unit = template("bowl",cfg.assembly.radial_segments)
        def make(height):
            pose = np.diag([1.,-1.,-1.,1.])
            pose[2,3] = .5
            size = np.array([.055,.046,height])
            return Surface((unit.points*size)@pose[:3,:3].T+pose[:3,3],unit.faces),pose,size
        thin = make(.001)
        full = make(.035)
        history = {}
        with patch("wrist_reconstruction.assembly.part_bank.part_witnesses",return_value={}):
            rows = list(material_trials("a",assembly,[dict(second=full,repeat=full)],
                                        [("assembly",[thin])],spec,{},{"head":view},{},cfg,history))
        self.assertEqual(len(rows),1)
        self.assertEqual(len(rows[0][1][0].material.apertures),1)
        record = history["part_candidates"]["part"]
        self.assertIn("failure",record["assembly/scale_1"])
        self.assertEqual(record["repeat/scale_1"]["same_as"],"second/scale_1")

    def test_completed_alternative_reaches_assembly_when_rim_refinement_fails(self):
        from wrist_reconstruction.assembly.evidence import prepare_evidence
        from wrist_reconstruction.assembly.workflow import fit_annotated
        from wrist_reconstruction.hierarchy.audit import check_assembly_parts
        from wrist_reconstruction.settings import use_settings

        roles = ("left_wrist", "head")
        parts = [dict(id="piece", shape="bowl", opening_indices=[0],
                      outlines={s:[[23,23],[77,23],[77,77],[23,77]] for s in roles})]
        topology = dict(type="hollow", openings=[dict(region="mouth", direction=[0,0,-1],
                                                     pixels={s:[50,50] for s in roles})])
        mask = np.zeros((100,100),bool)
        mask[23:78,23:78] = True
        margins = {s:dict(margin_px=1,depth_margin_mm=2) for s in roles}
        views = {s:dict(T=np.eye(4),K=np.array([[200,0,50],[0,200,50],[0,0,1.]]),
                        depth=np.zeros((100,100)), masks={"item":mask}) for s in roles}
        eyes = prepare_evidence(views, "item", margins)
        def fail_late(*args, alternatives, **kwargs):
            pose = np.diag([1.,-1.,-1.,1.])
            pose[2,3] = .5
            unit = template("bowl",settings().assembly.radial_segments)
            for label,height in (("bad",.001),("good",.035)):
                size = np.array([.055,.046,height])
                mesh = Surface((unit.points*size)@pose[:3,:3].T+pose[:3,3],unit.faces)
                alternatives[label] = mesh,pose,size
            raise ValueError("late orientation failure")
        history = {}
        cfg = load_settings(overrides={"assembly":{"candidate_scales":[1.]}})
        with use_settings(cfg), patch("wrist_reconstruction.assembly.workflow.fit_part",side_effect=fail_late) as worker:
            decision,_,_,material = fit_annotated("item",dict(parts=parts,joints=[]),topology,
                                                  eyes,views,Surface.empty(),margins,history)
        self.assertEqual(worker.call_count,1)
        self.assertEqual(material.diagnostics["openings"][0]["assembled_gap_px"],dict.fromkeys(roles,0.))
        key = decision["winner"]
        self.assertEqual(history[key]["parts"]["piece"],"primary/good/scale_1")
        check_assembly_parts(parts,history,{key:history[key]})
        history[key]["parts"]["piece"] = "assembly/scale_1"
        with self.assertRaisesRegex(ValueError,"no matching material"):
            check_assembly_parts(parts,history,{key:history[key]})

    def test_alias_cycles_are_invalid(self):
        from wrist_reconstruction.hierarchy.audit import check_assembly_parts
        history = {"part_candidates":{"body":{"x":{"same_as":"y"},"y":{"same_as":"x"}}}}
        with self.assertRaisesRegex(ValueError, "indirect part alias"):
            check_assembly_parts([{"id":"body"}],history,{})
