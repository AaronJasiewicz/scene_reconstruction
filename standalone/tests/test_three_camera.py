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

    def test_shared_visibility_margins_and_explicit_replay(self):
        from unittest.mock import patch
        from wrist_reconstruction import pipeline
        from wrist_reconstruction.observation.build import _configured_margins

        with TemporaryDirectory() as temp:
            root = Path(temp)
            saved = root / "visibility_margins.json"
            historical = {s: dict(margin_px=i, depth_margin_mm=i*2)
                          for i,s in enumerate(CAMERAS, 1)}
            saved.write_text(json.dumps(historical))
            args = [str(root), str(root/"result"), "--instruction", "inspect",
                    "--checkpoint", "unused"]
            def check(args):
                self.assertEqual(args.visibility_margins, requested)
                for roles in (WRISTS, CAMERAS):
                    expected = {s: historical[s] if args.visibility_margins else
                                dict(margin_px=3, depth_margin_mm=9) for s in roles}
                    self.assertEqual(_configured_margins(roles), expected)
                return {"scene_status": "complete", "times_s": {"total": 0}}
            with patch.object(pipeline, "run", side_effect=check):
                requested = None
                pipeline.main(args)
                requested = saved
                pipeline.main(args + ["--visibility-margins", str(saved)])

    def test_e6_considers_every_seed_pair_and_grades_all_views(self):
        from types import SimpleNamespace
        from itertools import combinations
        from unittest.mock import patch
        from wrist_reconstruction.exterior.fit import _centerline_seed
        from wrist_reconstruction.coverage.review import sweep_observations

        paths = [np.array([[11,12,2],[13,13,2],[15,14,2]]) for _ in CAMERAS]
        masks = np.ones((40,48), bool)
        bounds = [SimpleNamespace(view=view, original=masks,
                                  validate=lambda mesh,exterior: {"visible_iou":float(mesh)})
                  for view in self.views.values()]
        seed = np.array([[-.1,0,1,.02],[.1,0,1,.02]])
        stats = {"pairs":[[0,2],[2,0]], "span":[1,1]}
        with patch("wrist_reconstruction.exterior.fit.medial_path",side_effect=paths), \
             patch("wrist_reconstruction.exterior.fit.stereo_seed",return_value=(seed,stats)), \
             patch("wrist_reconstruction.exterior.fit.mesh_from_stations",side_effect=[.5,.9,.7]):
            _, stereo, log = _centerline_seed(bounds, np.empty((0,3)))
        self.assertEqual([tuple(t["cameras"]) for t in log["trials"]], list(combinations(CAMERAS,2)))
        self.assertEqual(log["selected_pair"], ["left_wrist","head"])
        for trial in log["trials"]:
            self.assertEqual(tuple(trial["visible_iou"]), CAMERAS)
        _, tips, evidence = sweep_observations(dict(bounds=bounds,stereo_observations=stereo),None)
        self.assertEqual(tuple(evidence["end_cameras"]), CAMERAS)
        np.testing.assert_array_equal(tips[0], tips[2][::-1])

    def test_e6_three_axis_planes_and_all_cross_predictions(self):
        from types import SimpleNamespace
        from wrist_reconstruction.exterior.straight_axis import stereo_axis, axis_agreement
        centers = np.array([[0.,-.1,1.],[0.,.1,1.]])
        samples = []
        for i,v in enumerate(self.views.values()):
            v["T"][:3,3] = [-.25+.25*i, 0, 0]
            line = np.linspace(*project(v,centers)[0], 20)
            samples.append(SimpleNamespace(view=v, pixels=line[:,None,:]+[[-2,0],[2,0]],
                usable=np.ones((20,2),bool), along=np.linspace(0,1,20)))
        c,a,info = stereo_axis(samples, centers)
        np.testing.assert_allclose(c, [0,0,1], atol=1e-5)
        np.testing.assert_allclose(a, [0,1,0], atol=1e-5)
        self.assertEqual(len(info["paired_rows"]), 3)
        self.assertEqual(len(axis_agreement(samples, [(c,a)], .2)[0]), 6)
        samples[-1].pixels[:,:,0] += 1
        self.assertFalse(np.allclose(stereo_axis(samples,centers)[0], c))

    def test_three_camera_terminal_pixels_and_missing_branch(self):
        from wrist_reconstruction.semantics.landmarks import extract_ends
        from wrist_reconstruction.coverage.initialization import condition_ends
        from types import SimpleNamespace
        k = np.array([[100.,0,20],[0,100.,20],[0,0,1.]])
        ends = np.array([[12,20],[25,20]])
        seed = np.array([[-.06,0,1,.05],[0,0,1,.05]])
        bounds, tips = [], []
        for i,s in enumerate(CAMERAS):
            v = self.views[s]
            v["K"] = k
            v["T"][:3,3] = [.05*i,0,0]
            tips.append(ends - [5*i,0])
            bounds.append(SimpleNamespace(view=v, focal=100., original=np.ones((40,48),bool),
                                          original_sdf=np.full((40,48),5.)))
        record = {"thing":{"paired_ends":np.transpose(tips,(1,0,2)).tolist()}}
        _,px = extract_ends(record,dict.fromkeys(CAMERAS,(48,40)))
        np.testing.assert_array_equal(px["thing"],tips)
        paths=[np.column_stack([xy,[4,4]]) for xy in tips]
        adjusted, ok = condition_ends(seed,paths,tips,bounds,4.,False)
        self.assertEqual(ok,[True,True])
        np.testing.assert_allclose(adjusted[:,0],[-.08,.05],atol=1e-8)
        tips[2] = tips[2]+[1,0]
        self.assertFalse(np.allclose(condition_ends(seed,paths,tips,bounds,4.,False)[0],adjusted))
        paths[2] = None
        tips[2] = np.empty((0,2))
        np.testing.assert_allclose(condition_ends(seed,paths,tips,bounds,4.,False)[0],adjusted,atol=1e-8)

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
