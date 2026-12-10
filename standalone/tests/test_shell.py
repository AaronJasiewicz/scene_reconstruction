"""Regression cases for inward shelling, mouth connectivity and exterior-only ambiguity."""
import unittest
from pathlib import Path

import numpy as np
import pyvista as pv

from wrist_reconstruction.settings import settings
from wrist_reconstruction.material.shell import HollowMeshGenerator, as_surface, as_poly


def camera(direction):
    direction = np.asarray(direction, float)
    camera_z = -direction
    camera_x = np.cross([0,1,0], camera_z)
    pose = np.eye(4)
    pose[:3,:3] = np.column_stack((camera_x, np.cross(camera_z,camera_x), camera_z))
    pose[:3,3] = .18*direction
    return {"T":pose,"K":np.array([[200.,0,50],[0,200.,50],[0,0,1.]]),"depth":np.zeros((101,101))}


def opening(side, vector):
    return {"region":side,"direction":vector,"pixels":{side:[50,50]}}


class MaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        policy = {key: value for key, value in settings().topology.items() if value is not None}
        cls.generator = HollowMeshGenerator(policy)
        cls.box = as_surface(pv.Box(bounds=(-.018,.018,-.015,.015,-.021,.021)).triangulate())

    def test_box_open_top_closed_floor_and_metric_thickness(self):
        from wrist_reconstruction.rgbd import project
        view = camera([0,0,1])
        spec = opening("top",[0,0,1])
        edge, _ = project(view, np.array([[.018,0,.021],[.016,0,.021]]))
        spec["rim_edges"] = {"top": [edge.tolist()]}
        obj, _, info = self.generator.generate(self.box,[spec], {"top":view}, closed_bottom=True)
        self.assertAlmostEqual(info["thickness"]["uniform_thickness_mm"], 2., places=4)
        self.assertEqual(info["thickness"]["basis"], "rgb_edge_pairs")
        self.assertTrue(info["material_watertight"])
        self.assertEqual(info["through_openings"],1)
        poly=as_poly(obj)
        hit,_=poly.ray_trace([.00113,.00217,.050],[.00113,.00217,-.050])
        np.testing.assert_allclose(np.unique(hit[:,2].round(7)),[-.021,-.019],atol=.0003)
        hit,_=poly.ray_trace([-.05,.00217,.00113],[.05,.00217,.00113])
        np.testing.assert_allclose(np.sort(hit[:,0]),[-.018,-.016,.016,.018],atol=.0003)
        xyz=obj.points[obj.faces].astype(float)
        self.assertGreater(np.einsum("ij,ij->",xyz[:,0],np.cross(xyz[:,1],xyz[:,2])),0)

    def test_two_lateral_openings_form_one_passage(self):
        directions = {"west":[-1,0,0],"east":[1,0,0]}
        obj,_,info=self.generator.generate(self.box,[opening(k,d) for k,d in directions.items()],
                                           {k:camera(d) for k,d in directions.items()},closed_bottom=True)
        hit,_=as_poly(obj).ray_trace([-.05,.00217,.00113],[.05,.00217,.00113])
        self.assertEqual(info["through_openings"],2)
        self.assertTrue(info["cavity_reachable_from_outside"])
        self.assertEqual(len(hit),0)

    def test_sealed_shell_keeps_cavity_enclosed(self):
        _,_,info=self.generator.generate(self.box,[],{})
        self.assertEqual(info["through_openings"],0)
        self.assertFalse(info["cavity_reachable_from_outside"])

    def test_irregular_concave_mouth_follows_existing_mesh(self):
        points = np.array([[-.020,-.016,0],[.020,-.016,0],[.020,0,0],[0,0,0],[0,.016,0],[-.020,.016,0]])
        footprint = pv.PolyData(points,[6,0,1,2,3,4,5]).triangulate()
        prism = footprint.extrude([0,0,.032],capping=True).triangulate().clean()
        spec = opening("top",[0,0,1])
        spec["pixels"]["top"] = [64,44]  # inside the long arm of the L
        obj, mouths, info = self.generator.generate(as_surface(prism),[spec],{"top":camera([0,0,1])})
        self.assertAlmostEqual(mouths[0].area, .00096, places=7)
        self.assertEqual(info["through_openings"],1)
        poly=as_poly(obj)
        hit,_=poly.ray_trace([-.0113,.0082,.05],[-.0113,.0082,-.01])
        np.testing.assert_allclose(np.unique(hit[:,2].round(7)),[0,.0015],atol=.0003)
        hit,_=poly.ray_trace([.0113,.0082,.05],[.0113,.0082,-.01])
        self.assertEqual(len(hit),0)  # the corner outside the L stays empty

    def test_occluded_opening_uses_unique_directional_cap(self):
        spec = {"region":"mouth", "direction":[0,0,1], "pixels":{}}
        obj, mouths, info = self.generator.generate(self.box, [spec], {})
        self.assertTrue(len(obj.faces))
        self.assertEqual(mouths[0].pixels, {})
        self.assertEqual(info["through_openings"], 1)

    def test_curved_surface_with_no_cap_and_off_object_anchor(self):
        spec = opening("top",[0,0,1])
        views={"top":camera([0,0,1])}
        sphere=as_surface(pv.Sphere(radius=.022, theta_resolution=36, phi_resolution=32))
        with self.assertRaisesRegex(ValueError,"cap patches"):
            self.generator.generate(sphere,[spec],views)
        spec["pixels"]["top"]=[0,0]
        with self.assertRaisesRegex(ValueError,"cap patches"):
            self.generator.generate(self.box,[spec],views)

    def test_nonplanar_mouth_with_explicit_patch(self):
        obj = as_surface(pv.Sphere(radius=.022, theta_resolution=36, phi_resolution=32))
        tri = obj.points[obj.faces]
        ids = np.flatnonzero(tri[:,:,2].mean(axis=1) > .016)
        result, _, info = self.generator.from_face_patches(obj, {"north": ids})
        self.assertEqual(info["through_openings"],1)
        hits,_=as_poly(result).ray_trace([.00031,.00027,.05],[.00031,.00027,-.05])
        self.assertTrue(len(hits) >= 2 and np.all(hits[:,2]<0))

    def test_nonwatertight_or_underresolved_input_rejected(self):
        from wrist_reconstruction.surfaces import Surface
        with self.assertRaisesRegex(ValueError,"closed edge-manifold"):
            self.generator.generate(Surface(self.box.points,self.box.faces[:-1]),[],{})
        with self.assertRaises(ValueError):
            HollowMeshGenerator(dict(self.generator.policy,minimum_wall_cells=1))



class PlanningOutcomeTests(unittest.TestCase):
    def test_failed_hollow_is_reserved_and_legacy_solid_is_retained(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from wrist_reconstruction.surfaces import save_surfaces, load_surfaces
        from wrist_reconstruction.material.workflow import shell_scene
        fit = as_surface(pv.Box().triangulate())
        frozen = {"task":"fixture"}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rows = {"one":{"topology":{"type":"hollow", "openings":[{}]}}, "two":{"topology":{"type":"unknown"}}}
            (root/"semantics.json").write_text(json.dumps({"capture":frozen,"origin":"fixture","objects":rows}))
            save_surfaces(root/"selected.npz",dict.fromkeys(rows,fit),"base","fixture")
            with patch("wrist_reconstruction.material.workflow.case_sources",return_value=(
                    {"task_id":"fixture","frame":"base","transforms":dict.fromkeys(("left_wrist","right_wrist"))},root)), \
                 patch("wrist_reconstruction.material.workflow.capture_info",return_value=(frozen,{})), \
                 patch("wrist_reconstruction.material.workflow.load_view",return_value=camera([0,0,1])), \
                 patch("wrist_reconstruction.material.workflow.write_mesh_views"):
                out=shell_scene(root,root,root/"out")["objects"]
            self.assertEqual((out["one"]["type"],out["one"]["geometry"],out["one"]["cavity_access"]),
                             ("hollow","material_unavailable",False))
            self.assertEqual(out["two"]["classification_source"],"occupied_material_assumption")
            self.assertEqual(set(load_surfaces(root/"out"/"selected.npz")[0]), {"two"})
            self.assertEqual(set(load_surfaces(root/"out"/"reservations.npz")[0]), {"one"})
            for mesh in load_surfaces(root/"out"/"selected.npz")[0].values():
                np.testing.assert_array_equal(mesh.faces,fit.faces)

    def test_missing_exterior_keeps_metric_occupancy(self):
        from wrist_reconstruction.material.envelope import observation_envelope
        obj = as_surface(pv.Box().triangulate())
        result, method = observation_envelope(obj, {}, {}, .5)
        self.assertEqual(method, "observed_points_box")
        self.assertTrue(len(result.faces))
        view = camera([0,0,1])
        view["depth"][:]=.2
        result, method = observation_envelope(None, {"views":{"top":{"box":[10,20,50,40]}}}, {"top":view}, .5)
        self.assertEqual(method, "image_box_over_scene_depth")
        self.assertTrue(len(result.faces))
        view["depth"][:]=0
        result, method = observation_envelope(None, {}, {"top":view}, .5)
        self.assertIsNone(result)
        self.assertEqual(method, "image_ray_exclusion")

    def test_cached_scene_reads_model_once_and_invalidates_changed_image(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from wrist_reconstruction.semantics import cache as decisions
        with TemporaryDirectory() as temp:
            root=Path(temp)
            rgb=root/"left_wrist"/"rgb.png"
            rgb.parent.mkdir()
            rgb.write_bytes(b"first")
            def respond(*args, **kwargs):
                return {"objects":[]}
            with patch.dict("os.environ",{"XDG_CACHE_HOME":temp}), \
                 patch.object(decisions,"request_objects", wraps=respond) as request, \
                 patch.object(decisions.inspect,"getsource",return_value="fixture"):
                def read():
                    return decisions.frozen_request(root, {"left_wrist":[8,8]}, "pick", "model", 1,
                                             guidance="guide", capture={}, scene={"transforms":{}})
                self.assertEqual(read()[1],"visual_request")
                self.assertEqual(read()[1],"cached_visual_request")
                rgb.write_bytes(b"changed")
                self.assertEqual(read()[1],"visual_request")
                self.assertEqual(request.call_count,2)

    def test_fresh_annotations_require_visible_evidence_for_task_relevant_cavities(self):
        from wrist_reconstruction.semantics.annotations import unpack_response
        row = dict(id="item", relevance=["target"], families=[], reason="rim", depth="raw",
                   views={"left_wrist":{"visibility":"visible","box":[0,0,12,12]}, "right_wrist":"occluded"})
        def parse(topology):
            return unpack_response({"objects":[dict(row, topology=topology)]})["item"]["topology"]
        with self.assertRaises(ValueError):
            parse({"type":"hollow", "openings":[]})
        with self.assertRaises(ValueError):
            parse({"type":"open_hollow", "task_use":"insertion", "openings":[]})
        spec = {"type":"sealed_hollow", "task_use":"retain contents", "construction":"closed reservoir",
                "closure":{"wrist":"left_wrist","pixel":[4,4],"cue":"cap across the mouth"}}
        self.assertEqual(parse(spec), spec)
        spec["closure"]["wrist"] = "right_wrist"
        with self.assertRaises(ValueError):
            parse(spec)
