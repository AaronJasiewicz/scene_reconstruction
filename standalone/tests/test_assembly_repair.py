"""One-way local comparison. All poses, masks and scores in this file are synthetic."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from wrist_reconstruction.assembly.repair_fit import propose
from wrist_reconstruction.hierarchy import handoff
from wrist_reconstruction.hierarchy.repair import decide, metrics, route, reasons
from wrist_reconstruction.settings import load_settings, use_settings


def profile(**options):
    return load_settings(overrides={"hierarchy":{"assembly_repair":dict(enabled=True, **options)}})


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.policy = profile().hierarchy.assembly_repair
        self.trials = [dict(strategy=s, status="scored", calls=10) for s in self.policy.strategies]

    def score(self, gap, intersection):
        count = dict(part_union=100, part_intersection=intersection, supported=100, lost=0,
                     lost_raw=0, new_conflicts=0, beyond_band=0)
        row = dict(gaps=[dict(a=0., b=gap)], bands=dict(a=2., b=2.), conflicts=[],
                   support=dict(a=count, b=deepcopy(count)), direct=True, groups=1, object_loss=0.2)
        if gap > 4:
            row["conflicts"].append(dict(opening=0, camera="b", gap_px=gap))
        row["grade"] = metrics(row, self.policy)
        return row

    def test_opt_in_and_policy(self):
        self.assertNotIn("assembly_repair", load_settings().hierarchy)
        with use_settings(profile()):
            self.assertEqual(handoff.version(), 4)
        self.assertEqual(handoff.version(), 3)
        for changes in (dict(strategies=["a"]), dict(strategies=["interface_pose"]*2),
                        dict(max_objective_calls=0), dict(worker_timeout_s=0.),
                        dict(loss_weights={k:0 for k in self.policy.loss_weights})):
            with self.assertRaises(ValueError):
                profile(**changes)

    def test_strict_independent_evidence_and_tie(self):
        old = self.score(8., 70)
        tied = self.score(4., 70)
        self.assertIn("no_independent_gain", reasons(old, tied))
        improvement = self.score(4., 80)
        scores = {"0":old, "1":improvement, "2":improvement}
        self.assertEqual(decide(self.trials, scores, []), (1,"improved"))
        self.assertEqual(decide(self.trials, scores, ["neighbor"]), (0,"scene_conflict"))
        improvement["grade"]["loss"] = old["grade"]["loss"]
        self.assertEqual(decide(self.trials, scores, []), (0,"no_improvement"))

    def test_contact_and_support_override_lower_loss(self):
        old = self.score(8., 70)
        new = self.score(0., 80)
        broken = deepcopy(new)
        broken["direct"] = False
        for field in ("beyond_band","lost_raw","new_conflicts"):
            trial = deepcopy(new)
            trial["support"]["a"][field] = 1
            self.assertEqual(decide(self.trials, {"0":old, "1":broken, "2":trial}, []),
                             (0, "protected_evidence"))

    def test_still_obstructed_is_not_mislabeled_as_clear(self):
        scores = {"0":self.score(8., 70), "1":self.score(6., 80)}
        self.assertEqual(decide(self.trials[:1], scores, []), (1, "improved"))
        self.assertTrue(scores["1"]["conflicts"])
        self.assertAlmostEqual(scores["1"]["grade"]["terms"]["opening"], 0.375)

    def test_crash_and_timeout_retain_incumbent_even_when_peer_wins(self):
        scores = {"0":self.score(8., 70), "1":self.score(3., 80)}
        for status in ("timed_out", "worker_crash"):
            self.trials[1]["status"] = status
            self.assertEqual(decide(self.trials, scores, []), (0, "resource_failure"))
        self.trials[1]["status"] = "numerical_failure"
        self.assertEqual(decide(self.trials, scores, []), (1, "improved"))

    def test_forward_and_missing_axis_do_not_invoke_worker(self):
        sample = SimpleNamespace(diagnostics={})
        with patch("wrist_reconstruction.hierarchy.repair.bounded") as worker:
            def check():
                return route("owner", {}, {}, {"owner":sample}, {}, {}, {}, {}, [])[0]
            self.assertEqual(check(), {"route":"forward","source":"prepared"})
            sample.diagnostics.update(assembly=dict(joints=[dict(child="part",axis_status="unlocalized")]))
            self.assertEqual(check()["reason"], "insufficient_axis_evidence")
            worker.assert_not_called()

    def test_strict_finite_difference_budget(self):
        job = dict(data={}, directions=np.eye(2), pose=np.eye(4), size=np.ones(3),
                   shape="box", depth_weight=1., segments=8, contact=np.eye(3))
        self.assertEqual(propose(job, "interface_pose", 1),
                         dict(status="resource_limit", calls=1, reason="objective_budget"))
        job["shape"] = "ellipsoid"
        self.assertEqual(propose(job, "anchored_extent", 10)["status"], "inapplicable")

    def test_scaled_box_edit_preserves_contact_and_native_pixel_bound(self):
        from wrist_reconstruction.assembly.fitting import template
        from wrist_reconstruction.rgbd import project
        # A part overlaps the right edge of a visible aperture. The contact is
        # on the opposite face. Repeat with all world lengths doubled.
        deltas = []
        for factor in (1., 2.):
            size = factor*np.array([.05,.03,.01])
            pose = np.eye(4)
            pose[2,3] = factor*.6
            unit = template("box", 16)
            data = {}
            directions = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
            for role, x in (("v1",-.11),("v2",.1),("v3",0.)):
                T = np.eye(4)
                T[0,3] = factor*x
                view = dict(K=np.array([[480.,0,200.],[0,480.,120.],[0,0,1.]]),T=T,
                            band=3.,xyz=[],rays=[([165,120],factor*.8)] if role=="v3" else [])
                sample = unit.points*size + pose[:3,3]
                sample[unit.points[:,0]<0,0] += factor*.008
                view["support"] = (project(view,sample)[0] @ directions.T).max(0)
                data[role] = view
            job = dict(data=data,directions=directions,pose=pose,size=size,shape="box",segments=16,
                       depth_weight=1.,tolerance=4.,contact=factor*np.array([[.05,-.02,.6],[.05,.02,.6]]))
            result = propose(job, "anchored_extent", 60)
            self.assertEqual(result["status"], "proposed")
            self.assertLessEqual(result["calls"], 60)
            before = unit.points*size + pose[:3,3]
            after = unit.points*result["size"] + result["pose"][:3,3]
            fixed = unit.points[:,0]>0
            np.testing.assert_allclose(before[fixed],after[fixed])
            self.assertLess(result["size"][0],size[0])
            deltas.append((after-before)/factor)
            for view in data.values():
                shifts = project(view,after)[0]-project(view,before)[0]
                self.assertLessEqual(np.max(np.linalg.norm(shifts,axis=1)),view["band"]+1e-10)
        np.testing.assert_allclose(*deltas)

    def test_receipt_must_be_contingent_on_final_object_round(self):
        from pathlib import Path
        import json
        example = Path(__file__).resolve().parents[1]/"docs/stage_02_05/example.receipt.json"
        value = json.loads(example.read_text())
        handoff.validator()(value)
        value["parent"] = "hierarchy/03_scene.json"
        with self.assertRaises(ValueError):
            handoff.validator()(value)
