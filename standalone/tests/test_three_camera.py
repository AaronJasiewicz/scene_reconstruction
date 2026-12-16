"""Camera count and provenance across capture, semantic handoff and numerical work."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import cv2
import numpy as np

from wrist_reconstruction.assembly.fitting import template, triangulate
from wrist_reconstruction.capture import CAMERAS, WRISTS, camera_roles, fitting_capture
from wrist_reconstruction.coverage.workers import score_objects
from wrist_reconstruction.observation.samples import observe
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.semantics.annotations import unpack_response
from wrist_reconstruction.surfaces import Surface


class ThreeViews(unittest.TestCase):
    def setUp(self):
        self.views = {}
        for i, role in enumerate(CAMERAS):
            pose = np.eye(4)
            pose[:3, 3] = [(i-1)*.025, .02*(i==2), 0]
            self.views[role] = dict(role=role, T=pose, depth=np.ones((40,48)),
                                    K=np.array([[100.+i,0,24],[0,102.+i,20],[0,0,1.]]),
                                    masks={}, image=np.zeros((40,48,3), np.uint8))

    def test_metric_three_ray_and_head_right_pair(self):
        self.assertEqual(camera_roles(dict.fromkeys(WRISTS)), WRISTS)
        self.assertEqual(camera_roles(self.views), CAMERAS)
        xyz = np.array([[.01, .01, .7]])
        pixels = {s:project(v,xyz)[0][0] for s,v in self.views.items()}
        np.testing.assert_allclose(triangulate(self.views,pixels),xyz[0])
        np.testing.assert_allclose(triangulate(self.views,{s:pixels[s] for s in CAMERAS[1:]}),xyz[0])
        pixels["head"][0] += 1
        self.assertFalse(np.allclose(triangulate(self.views,pixels),xyz[0]))

    def test_absent_left_mask_keeps_head_depth_and_grade(self):
        box=template("box",8)
        surface=Surface(box.points*.04+[0,0,1.],box.faces)
        for s in CAMERAS[1:]:
            v=self.views[s]
            v["masks"]["item"]=np.isfinite(projected_front_depth(v,surface))
        decisions,_=score_objects(self.views,{"worker":{"item":surface}},["item"])
        score=decisions["item"]["scores"]["worker"]
        self.assertEqual(tuple(score),CAMERAS[1:])
        self.assertEqual(score["head"]["iou"],1.)
        self.views["head"]["depth"] *= 1.2
        samples,_=observe(self.views,{"item":{}})
        self.assertEqual(samples["item"]["head"].wrist,2)
        np.testing.assert_allclose(samples["item"]["head"].platform_xyz[:,2],1.2)

    def test_exclusive_crop_bound_is_normalized_without_changing_original(self):
        row = dict(id="item", topology={"type":"solid"}, relevance=["target"],
                   views=dict(left_wrist="out_of_view", right_wrist="occluded",
                              head=dict(visibility="visible",box=[20,14,48,40])))
        result = unpack_response({"objects":[row]},sizes=dict.fromkeys(CAMERAS,(48,40)))
        self.assertEqual(result["item"]["views"]["head"]["box"],[20,14,47,39])
        self.assertEqual(row["views"]["head"]["box"],[20,14,48,40])
        del row["views"]["head"]
        with self.assertRaises(ValueError):
            unpack_response({"objects":[row]},sizes=dict.fromkeys(CAMERAS,(48,40)))

    def test_depth_ablation_zeros_all_sources_without_altering_capture(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"scene.json").write_text(json.dumps({"transforms":dict.fromkeys(CAMERAS,{})}))
            for s in CAMERAS:
                folder=root/"cameras"/s
                folder.mkdir(parents=True)
                (folder/"camera.json").write_text(json.dumps(dict(width=4,height=3)))
                cv2.imwrite(str(folder/"depth.png"),np.ones((3,4),np.uint16))
            with fitting_capture(root,"stereo_only") as staged:
                for s in CAMERAS:
                    path=Path("cameras")/s/"depth.png"
                    self.assertFalse(cv2.imread(str(staged/path),-1).any())
                    self.assertTrue(cv2.imread(str(root/path),-1).all())

    def test_open_recovery_grades_admitted_material_in_every_localized_camera(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from wrist_reconstruction.assembly.evidence import prepare_evidence
        from wrist_reconstruction.hierarchy import recovery
        from wrist_reconstruction.settings import settings

        box=template("box",8)
        surface=Surface(box.points*.04+[0,0,1.],box.faces)
        for v in self.views.values():
            v["masks"]["item"]=np.isfinite(projected_front_depth(v,surface))
        margins={s:dict(margin_px=1,depth_margin_mm=1) for s in CAMERAS}
        eyes=prepare_evidence(self.views,"item",margins)
        request={"type":"hollow","openings":[{"direction":[0,0,1]}]}
        def fit(name,part,views,cloud,openings,constraints,**kw):
            self.assertTrue(kw["fit_rims"])
            self.assertEqual(set(part["outlines"]),set(CAMERAS))
            self.assertEqual(openings,request["openings"])
            if part["shape"] != "box":
                raise ValueError("No matching cap")
            return surface, np.eye(4), np.ones(3)

        bank={}
        with patch("wrist_reconstruction.assembly.fitting.fit_part",side_effect=fit), \
             patch.object(recovery,"construct_material",return_value=SimpleNamespace(surface=surface)) as shell:
            result,note=recovery.recover_open_body("item",request,eyes,self.views,Surface.empty(),{},bank)
        self.assertIsNotNone(result)
        self.assertTrue(note["simplified_exterior"])
        self.assertEqual(shell.call_count,len(settings().assembly.candidate_scales))
        self.assertIn(note["winner"],bank)
        self.assertEqual(set(note["trials"][note["winner"]]["views"]),set(CAMERAS))
        for call in shell.call_args_list:
            self.assertIs(call.args[1],request)
