"""Image boundary conventions and recoverable, uncached visual reader failures."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wrist_reconstruction.assembly.contract import validate
from wrist_reconstruction.hierarchy.identity import region_masks
from wrist_reconstruction.hierarchy.transaction import failure
from wrist_reconstruction.semantics.annotations import response_schema, unpack_response
from wrist_reconstruction.semantics.cache import frozen_request
from wrist_reconstruction.semantics.instances import inputs


class AnnotationPixels(unittest.TestCase):
    def setUp(self):
        self.sizes = {"left_wrist":[32,24], "right_wrist":[40,32], "head":[48,35]}
        self.contours = {s:[[1,1],[w,2],[w,h],[2,h]] for s,(w,h) in self.sizes.items()}
        part = dict(id="panel", shape="box", outlines=self.contours, opening_indices=[])
        self.row = dict(id="item", topology={"type":"solid"}, depth="raw", families=[],
                        reason="rectangular face", connectivity="continuous", relevance=["target"],
                        representation="compound", visible_regions=[], mask_group=None, paired_ends=None,
                        assembly=dict(parts=[part], joints=[], sealed_cavity_part=None),
                        views={s:dict(visibility="visible",box=[1,1,w,h],positive=[[3,3]],negative=[])
                               for s,(w,h) in self.sizes.items()})

    def unpack(self):
        return unpack_response({"objects":[self.row]}, sizes=self.sizes)["item"]

    def test_native_edges_per_camera_are_copied_and_region_matches_part(self):
        self.row["visible_regions"] = [dict(id="patch",anchor="item",outlines=deepcopy(self.contours))]
        original = deepcopy(self.row)
        with patch("sys.stderr") as log:
            row = self.unpack()
            self.assertTrue(log.write.called)
        self.assertEqual(self.row, original)
        validate(row["assembly"], self.sizes)
        masks = region_masks(row["visible_regions"], self.sizes)["patch"]
        for s,(w,h) in self.sizes.items():
            vertices = row["assembly"]["parts"][0]["outlines"][s]
            self.assertEqual(vertices, [[1,1],[w-1,2],[w-1,h-1],[2,h-1]])
            self.assertTrue(masks[s][h-1,w-1])
            self.assertEqual(row["views"][s]["box"], [1,1,w-1,h-1])

    def test_bad_reply_keeps_capture_and_raw_response_outside_cache(self):
        self.contours["head"][2] = [41,36]
        response = dict(objects=[self.row])
        with TemporaryDirectory() as d, patch.dict(os.environ, {"XDG_CACHE_HOME":d}):
            root = Path(d)
            for s in self.sizes:
                (root/s).mkdir()
                (root/s/"rgb.png").write_bytes(b"fixture")
            with patch("wrist_reconstruction.semantics.cache.inspect.getsource",return_value="test"), \
                 patch("wrist_reconstruction.semantics.cache.request_objects",return_value=response) as read, \
                 patch("sys.stderr"), self.assertRaises(ValueError) as error:
                frozen_request(root,self.sizes,"test","reader",1,guidance="",capture={"task":"example"},
                               scene={"transforms":{}},validate=lambda rows: None,
                               schema=response_schema(hierarchy=True,roles=tuple(self.sizes)))
            read.assert_called_once()
            self.assertFalse(list((root/"wrist_reconstruction").rglob("*.json")))
            failure(root, error.exception)
            report = json.loads((root/"failure.json").read_text())
            self.assertEqual(report["failing_phase"], "visual_annotation")
            self.assertIn("item.assembly.parts[panel].outlines.head[2]", report["reason"])
            self.assertIn("[41, 36]", report["reason"])
            self.assertIn("y=0..34", report["reason"])
            rejected = json.loads((root/report["rejected_observations"]).read_text())
            self.assertEqual(rejected["response"],response)
            self.assertEqual(rejected["capture"],{"task":"example"})

    def test_joint_axes_and_prompt_samples_are_never_clamped(self):
        assembly = self.row["assembly"]
        assembly["parts"].append(dict(deepcopy(assembly["parts"][0]),id="link"))
        axis = {s:[] for s in self.sizes}
        axis["head"] = [[2,3],[48,35]]
        assembly["joints"].append(dict(parent="panel",child="link",type="revolute",axis_pixels=axis))
        self.row["connectivity"] = "articulated"
        self.row["views"]["head"]["positive"] = [[48,35]]
        with patch("sys.stderr"):
            row = self.unpack()
        with self.assertRaisesRegex(ValueError, r"panel->link.*axis_pixels.head\[1\]"):
            validate(row["assembly"],self.sizes)
        with self.assertRaisesRegex(ValueError, r"item.views.head"):
            inputs({"item":{k:row[k] for k in ("families","depth","reason","views")}},self.sizes)
        row["assembly"]["joints"][0]["type"] = "fixed"
        with self.assertRaisesRegex(ValueError, r"axis_pixels.head.*fixed"):
            validate(row["assembly"],self.sizes)

    def test_missing_pairs_and_collapsed_edge_are_reported(self):
        for points, reason in (([[2,2],[3,4]],"at least three"), ([[2,2],[1,1],None],"integer"),
                               ([[47,1],[48,1],[2,4]],"distinct")):
            with self.subTest(points=points), patch("sys.stderr"):
                self.contours["head"] = points
                with self.assertRaisesRegex(ValueError, "outlines.head.*"+reason):
                    validate(self.unpack()["assembly"],self.sizes)
