"""Fault containment, contracts, a single rescue budget and immutable primary files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyvista as pv

from wrist_reconstruction.diagnostics import collect_reviews, review
from wrist_reconstruction.hierarchy.contract import prepare
from wrist_reconstruction.hierarchy.handoff import write_json
from wrist_reconstruction.hierarchy.transaction import staging, interrupted_review
from wrist_reconstruction.material.shell import as_surface, HollowMeshGenerator
from wrist_reconstruction.recovery.agent import attempt, blocked
from wrist_reconstruction.recovery.reader import preserve, read_once
from wrist_reconstruction.recovery.scope import recovering, recovery_scope
from wrist_reconstruction.semantics.annotations import response_schema
from wrist_reconstruction.semantics.batch import partition
from wrist_reconstruction.settings import settings


SIZES = dict(left_wrist=[40,32], right_wrist=[40,32], head=[40,32])
MARGINS = {s:dict(margin_px=3,depth_margin_mm=9) for s in SIZES}


def row(name):
    return dict(id=name, depth="raw", representation="single", relevance=["target"],
                topology=dict(type="solid"), families=["cylinder","tapered_cylinder"],
                assembly=None, connectivity="continuous", reason="straight sides",
                visible_regions=[], mask_group=None, paired_ends=None,
                views={s:dict(visibility="visible",box=[2,2,29,30],positive=[[9,10]],negative=[])
                       for s in SIZES})


def check(rows):
    return prepare(rows,SIZES,{s:3 for s in SIZES})[0]


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(output=self.root, instruction="items", model="unused", semantic_timeout=1)

    def test_bad_pixels_and_duplicates_do_not_exclude_a_peer(self):
        bad = row("bad")
        bad["views"]["head"]["positive"] = [[-1,4]]
        accepted, failed = partition([bad,row("dup"),row("dup"),row("peer")],SIZES,check,
                                     schema=response_schema(hierarchy=True,roles=tuple(SIZES)))
        self.assertEqual(list(accepted), ["peer"])
        self.assertEqual([x["index"] for x in failed], [0,1,2])

    def test_residual_articulation_preserves_motion_without_claiming_joint_support(self):
        from wrist_reconstruction.semantics.connectivity import captured_pose_only
        moving = dict(row("hinged"), representation="compound_articulated", families=[],
                      connectivity="articulated",assembly={"mode":"residual_compound"})
        good, bad = partition([moving,dict(moving,id="invalid",assembly=None)],SIZES,check)
        self.assertTrue(captured_pose_only(good["hinged"]))
        self.assertEqual([x["index"] for x in bad], [1])

    def test_inspection_mesh_and_success_never_request_recovery(self):
        primary = dict(entities=dict(rows=[["a","a.json","material"],["b","b.json","partial_material"]]))
        decisions = dict(objects={n:row(n) for n in "ab"})
        write_json(self.root/"scene.json",primary)
        write_json(self.root/"semantics.json",decisions)
        with patch("wrist_reconstruction.recovery.agent.reconstruct_missing") as branch:
            self.assertIsNone(attempt(self.args))
            branch.assert_not_called()
        self.assertFalse((self.root/"recovery").exists())
        primary["entities"]["rows"].append(["c","c.json","missing_material"])
        decisions["objects"]["c"] = row("c")
        self.assertEqual(list(blocked(primary,decisions,None)),["c"])

    def test_failed_rescue_preserves_primary_and_has_no_retry(self):
        path = self.root/"scene.json"
        write_json(path, dict(entities=dict(rows=[["a","a.json","missing_material"]])))
        write_json(self.root/"semantics.json", dict(objects={"a":row("a")}))
        before = path.read_bytes()
        with patch("wrist_reconstruction.recovery.agent.reconstruct_missing",side_effect=RuntimeError("test")) as call:
            result = attempt(self.args)
        call.assert_called_once()
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(result["planning_ready"])
        self.assertEqual(result["issues"][0]["reason"],"RuntimeError: test")

    def test_reader_only_repairs_requested_ids_in_one_batch(self):
        targets = {n:dict(observation=row(n)) for n in "ab"}
        with patch("wrist_reconstruction.recovery.reader.request_objects",
                   return_value=dict(objects=[row("a"), row("b"), row("extra")])) as reader:
            event = {}
            accepted = read_once(self.args,self.root,self.root,{},SIZES,MARGINS,targets,event)
        reader.assert_called_once()
        self.assertEqual(set(accepted),set(targets))
        self.assertEqual(event["rejected"][0]["id"],"extra")
        for changed in [dict(topology=dict(type="open_hollow")),dict(connectivity="articulated"),
                        dict(representation="compound")]:
            with self.assertRaises(ValueError):
                preserve(row("a"),dict(row("a"),**changed))

    def test_one_scope_no_leak_after_exception(self):
        with self.assertRaises(RuntimeError):
            with recovery_scope(), recovery_scope():
                self.fail("Nested rescue")
        self.assertFalse(recovering())

    def test_review_image_failure_is_local(self):
        def draw():
            raise ValueError("renderer")
        with collect_reviews() as issues:
            review(draw)
            self.assertEqual(review(lambda: "peer"),"peer")
        self.assertEqual(issues[0]["view"],"draw")

    def test_interrupted_handoff_keeps_existing_evidence_out_of_planning(self):
        output = self.root/"out"
        try:
            with staging(output,True) as tmp:
                run = Path(tmp)/"run"
                run.mkdir()
                write_json(run/"semantics.json",dict(objects={"a":row("a")}))
                (run/"witness").write_bytes(b"frozen")
                raise RuntimeError("interrupted")
        except RuntimeError as error:
            source = interrupted_review(output,error)
        self.assertEqual((source/"witness").read_bytes(),b"frozen")
        self.assertFalse(json.loads((output/"scene.json").read_text())["planning_ready"])
        self.assertFalse((output/"hierarchy/04_export.json").exists())

    def test_local_grid_only_activates_during_recovery_and_respects_budget(self):
        box = pv.Box(bounds=(-.03,.03,-.007,.007,-.009,.009)).triangulate().rotate_z(45)
        surface = as_surface(box)
        policy = {k:v for k,v in settings().topology.items() if v is not None}
        policy["max_grid_cells"] = 400000
        generator = HollowMeshGenerator(policy)
        with self.assertRaisesRegex(ValueError,"max_grid_cells"):
            generator.from_face_patches(surface, {})
        with recovery_scope():
            obj, _, info = generator.from_face_patches(surface, {})
        self.assertLessEqual(np.prod(info["grid_xyz"]),policy["max_grid_cells"])
        self.assertEqual(info["grid_layout"]["frame"],"principal_axes")
        np.testing.assert_allclose(obj.points.max(axis=0),surface.points.max(axis=0),atol=.001)

    def test_owner_write_failure_keeps_peer_compound_mesh_and_evidence(self):
        from wrist_reconstruction.scene_export import publish_scene
        good = dict(row("second"),families=[],representation="compound",assembly={"mode":"residual_compound"})
        records = {"first":row("first"), "second":good}
        material = dict(objects={n:dict(type="solid",classification_source="test",geometry="occupied_exterior")
                                 for n in records})
        scene = dict(frame="base",task_id="synthetic",context_id="test",transforms={})
        ownership = {n:dict(parts={"item":"present"}) for n in records}
        report = dict(objects={n:{} for n in records},hierarchical_search="marker",
                      observations={"visibility_margins":MARGINS})
        meshes = {n:as_surface(pv.Box().triangulate()) for n in records}
        original = pv.read
        def read_back(path):
            if path.name == "1.ply":
                raise ValueError("unreadable")
            return original(path)
        with patch("wrist_reconstruction.scene_export.read_export_views",return_value=({},{})), \
             patch("wrist_reconstruction.scene_export.load_surfaces",return_value=(meshes,"base","test")), \
             patch("wrist_reconstruction.hierarchy.handoff.read",
                   side_effect=[dict(parent="previous",version=3),dict(ownership=ownership)]), \
             patch("wrist_reconstruction.assembly.evidence.vertex_evidence",return_value=np.zeros(1)), \
             patch("wrist_reconstruction.hierarchy.verification.verify_export"), \
             patch("wrist_reconstruction.scene_export.render_material_views"), \
             patch("wrist_reconstruction.scene_export.write_cross_wrist"), \
             patch("wrist_reconstruction.scene_export.pv.read",side_effect=read_back):
            status = publish_scene(self.root,scene,dict(objects=records),report,material,None)
        self.assertEqual(status,"partial")
        self.assertTrue((self.root/"meshes/1.unverified").exists())
        self.assertTrue((self.root/"meshes/2.ply").exists())
        self.assertTrue((self.root/"compound_evidence.npz").exists())
        result = json.loads((self.root/"scene.json").read_text())
        self.assertEqual([r[2] for r in result["entities"]["rows"]],["missing_material","material"])

    def test_late_interruption_with_existing_mesh_never_refits(self):
        evidence = self.root/"diagnostics"
        (evidence/"objects").mkdir(parents=True)
        (evidence/"meshes").mkdir()
        write_json(evidence/"failure.json",dict(failing_phase="final_audit"))
        write_json(evidence/"semantics.json",dict(objects={"a":row("a")}))
        write_json(evidence/"objects/1.json",dict(entity_id="a",mesh_ref="meshes/1.ply"))
        pv.Box().triangulate().save(evidence/"meshes/1.ply")
        with patch("wrist_reconstruction.recovery.agent.reconstruct_missing") as branch:
            self.assertIsNone(attempt(self.args,evidence))
            branch.assert_not_called()

    def test_command_never_calls_agent_on_complete_or_disabled(self):
        from wrist_reconstruction.pipeline import terminal_review
        from wrist_reconstruction.settings import load_settings, use_settings
        self.args.hierarchical = True
        with patch("wrist_reconstruction.recovery.agent.attempt") as rescue:
            terminal_review(self.args,dict(scene_status="complete"))
            with use_settings(load_settings(overrides={"recovery":{"enabled":False}})):
                terminal_review(self.args,dict(scene_status="partial"))
            rescue.assert_not_called()

    def test_opening_allowance_bounded_by_calibration_and_does_not_change_default(self):
        from wrist_reconstruction.recovery.fit import opening_search
        pixels = {s:[1,1] for s in SIZES}
        spec = dict(openings=[dict(pixels=pixels)])
        base = settings().topology.anchor_tolerance_px
        with patch("wrist_reconstruction.recovery.fit.triangulate",return_value=np.zeros(3)), \
             patch("wrist_reconstruction.recovery.fit.project",return_value=(np.array([[200,100]]),np.ones(1))):
            trial = opening_search(spec, {s:{} for s in SIZES}, MARGINS, {})
        self.assertEqual(trial.topology.anchor_tolerance_px,base+3)
        self.assertEqual(settings().topology.anchor_tolerance_px,base)
        self.assertEqual(trial.topology.max_grid_cells,settings().topology.max_grid_cells)
