"""Partial evidence for one instance must allow other measured instances to complete."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scene_reconstruction.e81 import observations as pipeline
from scene_reconstruction.surfaces import Surface


class MissingObservations(unittest.TestCase):
    def test_empty_mask_remains_missing_but_other_views_and_entities_survive(self):
        l, r = pipeline.SIDES
        views = {s: {"depth":np.ones((2,2)), "image":np.zeros((2,2,3)), "masks":{}} for s in (l,r)}
        valid = {"box": [0, 0, 1, 1]}
        prompts = {"visible":{l:valid,r:valid},"partial":{l:{},r:valid},"absent":{}}
        def segment(predictor, instruction, size):
            if not instruction:
                raise ValueError("Empty mask for box [0 0 1 1]")
            return np.ones(size, dtype=bool)
        predictor = Mock()
        with patch.object(pipeline, "load_segmented_views", return_value=views):
            pipeline._segment_instances(None, {"transforms":{}}, prompts, predictor, segment)
        self.assertEqual(predictor.set_image.call_count, 2)
        self.assertEqual(set(views[l]["masks"]), {"visible"})
        self.assertEqual(set(views[r]["masks"]), {"visible","partial"})

    def test_missing_and_empty_mesh_do_not_break_classification_of_supported_instance(self):
        l, r = pipeline.SIDES
        names = ["single_view", "empty_pcl", "observed"]
        views = {l:{"masks":dict.fromkeys(names)}, r:{"masks":dict.fromkeys(names[1:])}}
        good = Surface(np.eye(3),np.array([[0,1,2]]))
        clouds = {"empty_pcl": Surface.empty(), "observed":good}
        support = {s:{"raw_backed":3} for s in (l,r)}
        with patch.object(pipeline.OcclusionTrialConstraint, "prepare"), \
             patch.object(pipeline, "classify_samples", return_value=(None,None,good,support)) as classify:
            measured, counts = pipeline._partial_surfaces(names, clouds, set(), views, {})
        classify.assert_called_once()
        self.assertEqual(counts["observed"]["mesh_triangles"],1)
        self.assertIs(measured["observed"],good)
        self.assertEqual(len(measured["empty_pcl"].faces),0)
        self.assertIn("triangulable",counts["empty_pcl"]["unresolved"])
        self.assertIn(r, counts["single_view"]["unresolved"])


class ObservationSettings(unittest.TestCase):
    def test_ablation_changes_depth_input_but_preserves_semantic_choices(self):
        from scene_reconstruction.e81.settings import load_settings, use_settings
        names = {"opaque", "clear"}
        original = {"clear"}
        cfg = load_settings(overrides={"observation": {"depth_policy": "raw",
                            "depth_overrides": {"opaque": "masked_priorda"}}})
        with use_settings(cfg):
            self.assertEqual(pipeline.select_depth(original, names), {"opaque"})
            self.assertEqual(original, {"clear"})
            with self.assertRaisesRegex(ValueError, "Unknown depth override"):
                pipeline.select_depth(original, {"clear"})

    def test_completion_tolerance_changes_raw_backed_mesh_only_for_completed_depth(self):
        from scene_reconstruction.e81.settings import load_settings, use_settings
        from scene_reconstruction.rgbd import deproject_pixels
        from scene_reconstruction.silhouette import WristVisibility
        k = np.diag([1000., 1000., 1.])
        raw = np.ones((6, 6))
        mask = np.ones_like(raw, dtype=bool)
        view = {"K": k, "T": np.eye(4), "depth": raw, "masks": {"test": mask}}
        views = dict.fromkeys(pipeline.SIDES, view)
        checks = {s: WristVisibility.prepare(v, 0, 0) for s, v in views.items()}
        xy = np.array([[2,2],[2,3],[3,3]])
        xyz = deproject_pixels(xy, np.full(3, 1.015), k)
        clouds = {"test": Surface(xyz, np.array([[0,1,2]]), xy, np.array([0,0,0]))}
        for tolerance, expected in [(6., 0), (20., 3)]:
            cfg = load_settings(overrides={"observation": {"completion_raw_agreement_mm": tolerance}})
            with self.subTest(tolerance=tolerance), use_settings(cfg):
                meshes, counts = pipeline._partial_surfaces(["test"], clouds, {"test"}, views, checks)
                self.assertEqual(counts["test"]["left_wrist"], expected)
                self.assertEqual(len(meshes["test"].points), expected)
                np.testing.assert_array_equal(meshes["test"].points[:,2], np.ones(expected))
