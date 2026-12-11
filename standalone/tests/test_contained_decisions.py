"""Local numerical faults, frozen stereo evidence and independent decision regrading."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from wrist_reconstruction.capture import fitting_capture
from wrist_reconstruction.hierarchy import association, scene
from wrist_reconstruction.hierarchy.decisions import check_part, check_association, verify_costs
from wrist_reconstruction.hierarchy.geometry import Lattice
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.settings import settings


class ContainedDecisions(unittest.TestCase):
    def setUp(self):
        self.parts=[SimpleNamespace(key=n,owner=n,local_id=n,group="pair") for n in ("a","b")]
        self.instances={p.owner:{"topology":{"type":"solid"},"connectivity":"continuous","representation":"compound"} for p in self.parts}
        self.eyes={n:{} for n in self.instances}
        self.grid=object.__new__(Lattice)
        self.grid.pitch=.01
        self.grid.base=np.zeros(3,dtype=int)
        self.grid.shape=(5,5,5)
        self.config=settings().hierarchy
        self.pools={p.key:[] for p in self.parts}

    def associate(self, scorer):
        with patch.object(association,"evidence",return_value=({p.owner:p for p in self.parts},{})), \
             patch.object(association,"object_trial",side_effect=scorer):
            return association.associate(self.parts,self.pools,self.instances,self.eyes,{},self.grid,self.config,2)

    def test_bad_worker_is_local_and_all_failed_owners_keep_their_own_parts(self):
        def score(n,parts,method,*args):
            if (n=="a" and method!="mask") or (n=="b" and method!="metric"):
                raise RuntimeError("candidate failed")
            return association.ObjectFit(n,method,{p.key:None for p in parts},np.empty(0,int),{}, {},0.)
        wins,records=self.associate(score)
        self.assertEqual([wins[n].method for n in ("a","b")],["mask","metric"])
        self.assertIn("candidate failed",records["a"]["workers"]["identity"]["reason"])
        def fail(*args):
            raise RuntimeError("bad geometry")
        wins,records=self.associate(fail)
        self.assertEqual({n:tuple(v.choices) for n,v in wins.items()},{"a":("a",),"b":("b",)})
        self.assertTrue(all(v.method=="retained_parts" for v in wins.values()))
        self.assertTrue(all("reward" not in r for obj in records.values() for r in obj["workers"].values()))

    def test_scores_ties_and_rejected_repairs_are_checked(self):
        plan=dict(part_reward={"mask":1},part_workers=["one","two"],retain_parts=1)
        def trial(key): return dict(terms={"mask":.25},reward=-.25,geometry_sha256=key)
        row=dict(workers={"one":trial("x"),"two":trial("y")},retained=["r1/one"])
        check_part("p",row,plan,1)
        row["retained"]=["r1/two"]
        with self.assertRaisesRegex(ValueError,"tie"):
            check_part("p",row,plan,1)
        row["workers"]["one"]["reward"]=0.
        with self.assertRaisesRegex(ValueError,"reward"):
            verify_costs(row["workers"],plan["part_reward"],"p")
        rules={"object_workers":["a"],"object_reward":{"m":1},"partition_states":1}
        prev={"n":{"worker":"a","parts":{"p":"r1/one"}}}
        stages={"trials":{"n":{"selected":"a","workers":{"a":{"parts":{"p":"r2/one"},"terms":{"m":0},"reward":0}}}},
                "ownership":prev,"comparisons":{"g":{"incumbent":[1,1,-1.],"challenger":[1,1,-1.]}},
                "accepted_groups":[]}
        check_association(stages,{"p":"n"},{"n":("g","n")},rules,prev)
        stages["ownership"]={"n":{"worker":"a","parts":{"p":"r2/one"}}}
        with self.assertRaisesRegex(ValueError,"unsuccessful"):
            check_association(stages,{"p":"n"},{"n":("g","n")},rules,prev)

    def test_all_distinct_rewards_reach_association_and_old_rank_budgets_replay(self):
        from wrist_reconstruction.hierarchy.decisions import cell_digest
        methods = list(self.config.part_workers)
        rows = {method:dict(terms={"mask":i/len(methods)},reward=-i/len(methods),
                            geometry_sha256=cell_digest([i],[i])) for i,method in enumerate(methods)}
        rows[methods[-1]]["geometry_sha256"] = rows[methods[0]]["geometry_sha256"]
        self.assertIsNone(self.config.retain_parts)
        order = ["r1/"+m for m in methods[:-1]]
        for cap in (self.config.retain_parts,3):
            plan=dict(part_reward={"mask":1}, part_workers=methods,retain_parts=cap)
            record=dict(workers=rows,retained=order[:cap])
            check_part("patch",record,plan,1)
            with self.assertRaisesRegex(ValueError,"rank"):
                check_part("patch",dict(record,retained=record["retained"][:-1]),plan,1)

    def test_scene_reward_ranks_observed_extent_at_two_camera_ranges(self):
        from wrist_reconstruction.assembly.evidence import material_fronts, prepare_evidence
        from wrist_reconstruction.assembly.fitting import template
        from wrist_reconstruction.hierarchy import reward
        from wrist_reconstruction.hierarchy.scene import image_terms
        from wrist_reconstruction.surfaces import Surface
        unit = template("box",8)
        for z in (.75,1.35):
            with self.subTest(range_m=z):
                views = {}
                for i,side in enumerate(SIDES):
                    pose=np.eye(4)
                    pose[0,3]=i*.03
                    views[side]=dict(K=np.array([[400.,0.,50.],[0.,400.,50.],[0.,0.,1.]]),
                                     T=pose,depth=np.zeros((101,101)),masks={})
                def projected(scale):
                    surface=Surface(unit.points*np.array([.034,.022,.006])*scale+[.015,0.,z],unit.faces)
                    return material_fronts(views,surface)
                target=projected(1.)
                for side in SIDES:
                    views[side]["masks"]["fixture"]=np.isfinite(target[side])
                margins={s:dict(margin_px=1.,depth_margin_mm=2.) for s in SIDES}
                eyes={"fixture":prepare_evidence(views,"fixture",margins)}
                scores={}
                for scale,fronts in ((.62,projected(.62)),(1.,target),(.10,projected(.10))):
                    terms=image_terms({"fixture":fronts},eyes,{})
                    terms.update(attachment=0.,structure=0.,penetration=0.,hidden_volume=0.)
                    scores[scale]=reward(terms,self.config.scene_reward)
                self.assertEqual(sorted(scores,key=scores.get),[.10,.62,1.])

    def test_local_crop_predictor_failure_uses_observed_pixels_and_records_source(self):
        from wrist_reconstruction.hierarchy.crops import segment_crop
        from unittest.mock import Mock
        side=SIDES[0]
        mask=np.zeros((47,47),bool)
        mask[11:29,17:23]=True
        view=dict(image=np.zeros((47,47,3),np.uint8),depth=np.zeros(mask.shape))
        predictor=Mock()
        predictor.predict.side_effect=RuntimeError("test crop backend failure")
        with TemporaryDirectory() as d:
            selected,_,_,info=segment_crop(predictor,view,side,mask,mask.copy(),1.,Path(d))
        np.testing.assert_array_equal(selected,mask)
        self.assertEqual(info["source"],"visible_seed")
        self.assertIn("test crop backend failure",info["sam_error"])

    def test_impossible_wrist_totals_and_incorrect_material_count_fail_audit(self):
        from wrist_reconstruction.hierarchy.audit import check_wrist_counts, verify_material_groups
        from wrist_reconstruction.assembly.fitting import template
        row=dict(iou=0.,mask_px=100,uncovered_px=101,exterior_px=0,free_px=0,foreign_px=0,
                 agreeing_raw_px=0,corroborated_raw_px=0,ambiguous_front_px=0)
        with self.assertRaisesRegex(ValueError,"pixel counts"):
            check_wrist_counts(row,"item",SIDES[0])
        item=dict(design="solid",connectivity=dict(expected="continuous",material_groups=0,result="satisfied"))
        with self.assertRaisesRegex(ValueError,"differs from PLY"):
            verify_material_groups(template("box",8),item,{},"item")

    def test_hidden_completion_failure_preserves_the_visible_scene(self):
        views={s:{"K":np.eye(3),"T":np.eye(4),"depth":np.zeros((2,2))} for s in SIDES}
        fits={n:association.ObjectFit(n,"id",{},np.array([i]),{}, {},0.) for n,i in zip(self.instances,[17,23])}
        def hidden(n,*a):
            if n=="a": raise RuntimeError("bad span")
            return {k:np.empty(0,int) for k in ("thin","section","routed","raw","hull")},[]
        with patch.object(scene,"hidden_options",side_effect=hidden):
            observed,filled,report=scene.scene_search(fits,[],self.instances,views,self.eyes,self.grid,{},self.config,1)
        self.assertEqual(list(report["completion_failures"]),["a"])
        self.assertTrue(report["workers"]["visible"]["admissible"])
        np.testing.assert_array_equal(observed["a"],filled["a"])
        with patch.object(scene,"hidden_options",side_effect=hidden), patch.object(scene,"reward",side_effect=ValueError("nonfinite")):
            obs,kept,report=scene.scene_search(fits,[],self.instances,views,self.eyes,self.grid,{},self.config,1)
        self.assertEqual(report["selected"],"retained_visible")
        np.testing.assert_array_equal(kept["b"],obs["b"])

    def test_failed_decision_does_not_publish_a_completed_receipt(self):
        from wrist_reconstruction.hierarchy.handoff import emit
        with TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"hierarchy").mkdir()
            def reject(row):
                raise ValueError("invalid candidate")
            with self.assertRaisesRegex(ValueError,"invalid candidate"):
                emit(root,"03_scene.json","scene",verify=reject,parent="hierarchy/02_objects_r1.json",
                     cells="hierarchy/cells.npz",decision={"reason":"synthetic"})
            self.assertFalse((root/"hierarchy/03_scene.json").exists())

    def test_compound_fit_names_each_failed_part_before_returning_to_the_parent(self):
        from wrist_reconstruction.assembly import workflow
        from wrist_reconstruction.surfaces import Surface
        parts=[dict(id=k,opening_indices=[]) for k in ("left_patch","right_patch")]
        with patch.object(workflow,"fit_part",side_effect=ValueError("single wrist needs depth")) as worker, \
             patch("wrist_reconstruction.observation.occlusion.OcclusionTrialConstraint.prepare",return_value=None):
            history={}
            with self.assertRaisesRegex(ValueError,"left_patch.*right_patch"):
                workflow.fit_annotated("object",{"parts":parts},{"openings":[]},dict.fromkeys(SIDES),
                                       dict.fromkeys(SIDES),Surface.empty(),{},history)
            self.assertEqual(worker.call_count,2)
            self.assertTrue(all(v["raw_samples"]==0 for v in history["part_repairs"].values()))

    def test_missing_material_has_an_explicit_diagnostic_tile(self):
        from wrist_reconstruction.render.compound import write_compound_evidence
        from PIL import Image
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"panel.png"
            write_compound_evidence(path,{"one":{},"two":{}},{"two":None})
            with Image.open(path) as image:
                self.assertEqual(image.height,58+2*245)

    def test_optional_wrap_timeout_or_invalid_result_is_confined_to_one_candidate(self):
        import subprocess
        from wrist_reconstruction.alpha_wrap import wrap_in_worker
        from wrist_reconstruction.surfaces import Surface
        surface=Surface(np.eye(3),np.array([[0,1,2]]))
        with TemporaryDirectory() as tmp:
            directory=Path(tmp)
            def complete(args,**kwargs):
                np.savez(directory/"out.npz",points=surface.points,faces=surface.faces)
                return subprocess.CompletedProcess(args,0)
            def invalid(args,**kwargs):
                np.savez(directory/"out.npz",points=surface.points,faces=[[0,1,4]])
                return subprocess.CompletedProcess(args,0)
            for reason,producer in [("exceeded",subprocess.TimeoutExpired("CGAL",1)),("Invalid",invalid)]:
                with self.subTest(reason=reason),patch("subprocess.run",side_effect=producer):
                    rejected,error=wrap_in_worker(directory,surface,.01,.001,1)
                    self.assertFalse(len(rejected.faces))
                    self.assertIn(reason,error)
            with patch("subprocess.run",side_effect=complete):
                kept,error=wrap_in_worker(directory,surface,.015,.001,1)
                self.assertIsNone(error)
                np.testing.assert_array_equal(kept.faces,surface.faces)

    def test_stereo_control_preserves_rgb_and_withholds_every_raw_pixel(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"scene.json").write_text(json.dumps({"frame":"platform"}))
            for s in SIDES:
                wrist=root/"cameras"/s
                wrist.mkdir(parents=True)
                (wrist/"camera.json").write_text('{"width":6,"height":3}')
                (wrist/"rgb.png").write_bytes(b"identical RGB")
                cv2.imwrite(str(wrist/"depth.png"),np.full((3,6),750,np.uint16))
            with fitting_capture(root,"stereo_only") as masked:
                for s in SIDES:
                    with self.subTest(s=s):
                        self.assertEqual((masked/"cameras"/s/"rgb.png").read_bytes(),b"identical RGB")
                        self.assertFalse(cv2.imread(str(masked/"cameras"/s/"depth.png"),-1).any())
            self.assertTrue((cv2.imread(str(root/"cameras"/SIDES[0]/"depth.png"),-1)==750).all())
