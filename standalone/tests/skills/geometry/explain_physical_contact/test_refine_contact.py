"""Regression cases for evidence-constrained material contact on unrelated geometric families."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from time import monotonic

import numpy as np
import pyvista as pv

from wrist_reconstruction.material.shell import as_surface
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._constraints import Evidence, witnesses
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._geometry import MeshField, intersecting_material
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._solver import validate
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._refinement import refine_scene
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools.refine_contact import refine_contact, select_requests
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface


def box(bounds):
    return as_surface(pv.Box(bounds=bounds).triangulate().subdivide(2))


def capture(mesh):
    """Two top views of the same block, with distinct extrinsics and real depth rays."""
    views = {}
    for wrist, offset in (("left_wrist", -.005), ("right_wrist", .005)):
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = [offset, 0, .35]
        view = dict(T=pose, K=np.array([[200., 0, 60], [0, 200., 60], [0, 0, 1]]),
                    depth=np.zeros((121, 121)))
        front = projected_front_depth(view, mesh)
        mask = np.isfinite(front)
        view.update(depth=np.where(mask, front, 0), masks={"piece": mask})
        views[wrist] = view
    return views


class RelationalTests(unittest.TestCase):
    def setUp(self):
        self.piece = box((-.027, .027, -.016, .016, .005, .020))
        self.plate = box((-.035, .035, -.020, .020, -.010, 0))
        self.request = dict(target="plate", type="supported_by", region="surface",
                            sites=2, task_reason="Check the supported pose before lifting.")

    def test_physical_selection_and_capture_identity(self):
        names = {"piece": {}, "plate": {}}
        request = dict(self.request, basis="load_bearing", observation="Two edges support the span above the floor.")
        with TemporaryDirectory() as temp:
            path = Path(temp)/"decision.json"
            def select(row, capture="left and right"):
                path.write_text(json.dumps({"capture": capture, "instruction": "lift", "subjects": {"piece": [row]}}))
                return select_requests(path, "left and right", "lift", names)
            self.assertEqual(select(request), {"piece": [request]})
            contact = {**request, "basis": "mechanical_engagement", "type": "touches"}
            contact.pop("sites")
            self.assertEqual(select(contact)["piece"][0]["sites"], 1)
            for change in (dict(target="piece"), dict(target="absent"), dict(sites=0),
                           dict(basis="observed_interface"), dict(observation="")):
                with self.assertRaises(ValueError):
                    select({**request, **change})
            with self.assertRaises(ValueError):
                select(request, capture="different capture")

    def test_one_scene_read_can_select_contact_and_cache_its_evidence(self):
        from unittest.mock import patch
        from wrist_reconstruction.semantics import cache
        from wrist_reconstruction.semantics.annotations import response_schema
        from wrist_reconstruction.skills.geometry.explain_physical_contact.tools import _requests
        annotation = {"reason": "visible", "connectivity": "continuous", "relevance":["target"], "families": [], "depth": "raw", "topology": {"type": "solid"},
                      "views": {"left_wrist":{"visibility":"visible","box":[0,0,6,6],"positive":[[2,2]],"negative":[]}, "right_wrist":"occluded"}, "paired_ends": None}
        raw = {"objects": [dict(id=name, **annotation) for name in ("piece", "plate")],
               "contacts": [dict(self.request, subject="piece", basis="load_bearing",
                                 observation="The piece spans the two upper edges with no lower support.")]}
        schema = _requests.scene_schema(response_schema())
        self.assertNotIn("contacts", response_schema()["properties"])
        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path/"left_wrist").mkdir()
            (path/"left_wrist/rgb.png").write_bytes(b"fixture")
            with patch.dict("os.environ", {"XDG_CACHE_HOME": temp}), \
                 patch.object(cache, "request_objects", return_value=raw) as request, \
                 patch.object(cache.inspect, "getsource", return_value="fixture"):
                args = dict(guidance=_requests.skill_guidance(), capture={}, scene={"transforms": {}},
                            schema=schema, annotate=_requests.attach_selections)
                results, origin = cache.frozen_request(path, {"left_wrist":[8, 8]}, "lift", "test", 1, **args)
                self.assertEqual(origin, "visual_request")
                self.assertEqual(results["piece"]["relations"][0]["basis"], "load_bearing")
                self.assertNotIn("relations", results["plate"])
                self.assertEqual(cache.frozen_request(path, {"left_wrist":[8, 8]}, "lift", "test", 1, **args),
                                 (results, "cached_visual_request"))
                request.assert_called_once()

    def test_two_overlapping_projections_do_not_request_contact(self):
        from wrist_reconstruction.capture import case_sources
        from wrist_reconstruction.semantics.instances import capture_info
        for view in capture(self.piece).values():
            plate_depth = projected_front_depth(view, self.plate)
            self.assertTrue(np.all(np.isfinite(plate_depth[view["masks"]["piece"]])))
        self.assertGreater(self.piece.points[:, 2].min(), self.plate.points[:, 2].max())
        case = Path(__file__).resolve().parents[4]/"examples/task_00031"
        capture_id, _ = capture_info(*case_sources(case))
        with TemporaryDirectory() as temp:
            run = Path(temp)
            (run/"semantics.json").write_text(json.dumps({"capture": capture_id, "instruction": "inspect",
                                                          "objects": {"piece": {}, "plate": {}}}))
            decision = run/"decision.json"
            for subjects in ({}, {"piece": [{"target": "plate", "basis": "projection_only"}]}):
                decision.write_text(json.dumps({"capture": capture_id, "instruction": "inspect", "subjects": subjects}))
                self.assertEqual(refine_contact(case, run, decision, run/"result")["outcome"], "skipped")
                self.assertFalse((run/"result").exists())

    def test_distinct_witnesses_and_containment(self):
        points = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(witnesses(points, np.zeros(3), 3, 0), [0, 2])
        self.assertFalse(intersecting_material(self.piece, self.plate))
        self.assertTrue(intersecting_material(self.piece, box((-.01, .01, -.01, .01, .008, .016))))

    def test_two_support_sites_on_unrecognized_rigid_shape(self):
        mats = {"piece": self.piece, "plate": self.plate}
        reports = {key: {"type": "solid"} for key in mats}
        # Only the top-center patch has bilateral metric observations.
        pts = np.array([[-.006, .002, .020], [.006, .002, .020]])
        raw = Surface(pts, np.empty((0, 3), dtype=int), wrist=np.array([0, 1]))
        outcome = refine_scene({"piece": [self.request]}, mats, mats.copy(), {}, reports,
                               {}, {}, {"piece": raw}, capture(self.piece), {}, {})["subjects"]["piece"]
        self.assertEqual(outcome["outcome"], "refined", outcome)
        self.assertEqual(outcome["samples"]["corroborated"], 2)
        result = outcome["attempts"][-1]
        sites = result["contacts"][0]
        self.assertTrue(sites["met"])
        target = np.asarray(sites["xyz_m"])
        subject = np.asarray(sites["subject_xyz_m"])
        np.testing.assert_allclose(1000*np.linalg.norm(target-subject, axis=1), sites["gaps_mm"])
        self.assertGreater(np.linalg.norm(target[0]-target[1]), 0)
        self.assertLessEqual(result["reliable_max_mm"], settings().relations.reliable_error_mm)
        self.assertFalse(intersecting_material(mats["piece"], self.plate))
        np.testing.assert_array_equal(mats["plate"].points, self.plate.points)

    def test_fixed_depth_can_veto_geometry_even_with_no_contacts(self):
        pts = np.array([[0, 0, .020]])
        raw = Surface(pts, np.empty((0, 3), dtype=int), wrist=np.array([0]))
        evidence = Evidence("piece", capture(self.piece), raw, self.piece)
        moved = Surface(self.piece.points + [0, 0, -.010], self.piece.faces)
        reason, details = validate(moved, MeshField(self.piece)(pts)*1000, evidence,
                                   [], {}, settings().relations, monotonic()+10)
        self.assertEqual(reason, "fixed depth evidence")
        self.assertGreater(details["reliable_max_mm"], 9)
