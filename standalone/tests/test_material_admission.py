"""Topology must hold for any instance even when the most similar silhouette contradicts it."""
import unittest

import numpy as np
import pyvista as pv

from wrist_reconstruction.coverage.workers import select_material
from wrist_reconstruction.material.admission import construct_material
from wrist_reconstruction.material.evidence import pixel_support, supported_samples
from wrist_reconstruction.material.shell import as_surface
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface


class TopologyAdmissionTests(unittest.TestCase):
    def test_incompatible_candidates_and_duplicates_are_skipped_in_order(self):
        def row():
            return {"scores": {k: {s: {"iou": score} for s in ("left_wrist", "right_wrist")}
                               for k, score in (("cap", 1.), ("copy", 1.), ("shell", .9))},
                    "identical_meshes": {"copy":"cap"}}
        attempted = []
        def build(label):
            attempted.append(label)
            if label == "cap":
                raise ValueError("Mouth is closed")
            return "admitted"
        votes = row()
        self.assertEqual(select_material(votes, build), "admitted")
        self.assertEqual(attempted, ["cap", "shell"])
        self.assertEqual(votes["winner"], "shell")
        votes = row()
        votes["scores"]["shell"] = None
        self.assertIsNone(select_material(votes, build))
        self.assertIsNone(votes["winner"])

    def test_incompatible_rim_pair_cannot_cap_a_declared_opening(self):
        box = as_surface(pv.Box(bounds=(-.014,.014,-.014,.014,.10,.138)).triangulate())
        policy = {k:v for k,v in settings().topology.items() if v is not None}
        view = {"T":np.eye(4), "K":np.array([[200.,0,32],[0,200.,32],[0,0,1.]]),
                "depth":np.zeros((65,65))}
        spec = {"type":"hollow", "openings":[{"region":"mouth", "direction":[0,0,-1],
                "pixels":{"left_wrist":[32,32]}, "rim_edges":{"left_wrist":[[[32,32],[31,32]]]}}]}
        fit = construct_material(box,spec,{"left_wrist":view},policy)
        self.assertTrue(fit.diagnostics["cavity_access"])
        evidence = fit.diagnostics["thickness"]
        self.assertEqual(evidence["openings"][0]["off_outline_pairs"], 1)
        self.assertEqual(evidence["basis"], "image_and_grid_resolution_assumption")

    def test_same_silhouette_different_material_on_the_same_ray(self):
        # A square housing viewed through its front. Its hollow version has a back wall.
        box = as_surface(pv.Box(bounds=(-.014,.014,-.014,.014,.10,.138)).triangulate())
        policy = {k:v for k,v in settings().topology.items() if v is not None}
        view = {"T": np.eye(4), "K": np.array([[200.,0,32],[0,200.,32],[0,0,1.]]),
                "depth": np.full((65,65), .10), "masks":{"part":np.ones((65,65),bool)}}
        views = {"left_wrist":view}
        hollow = {"type":"hollow", "openings":[{"region":"mouth","direction":[0,0,-1],"pixels":{"left_wrist":[32,32]}}]}
        opened = construct_material(box,hollow,views,policy)
        solid = construct_material(box,{"type":"solid"},views,policy)
        def support(mesh):
            masks, counts = pixel_support("part",mesh,views)
            self.assertEqual(sum(v for k,v in counts["left_wrist"].items() if k != "mask_px"),65*65)
            return masks
        self.assertTrue(support(solid.surface)["left_wrist"][32,32])
        masks = support(opened.surface)
        self.assertFalse(masks["left_wrist"][32,32])
        view["depth"][:]=.138-opened.diagnostics["thickness"]["uniform_thickness_mm"]/1000
        self.assertTrue(support(opened.surface)["left_wrist"][32,32])
        self.assertFalse(support(solid.surface)["left_wrist"][32,32])
        raw = Surface(np.zeros((1,3)), np.empty((0,3),int), np.array([[32,32]]), np.array([0]))
        self.assertEqual(len(supported_samples(raw,masks).points),0)
        self.assertEqual(len(raw.points),1)
