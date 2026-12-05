"""Guard the image/semantics boundary used by the reproducible reconstruction."""
from unittest import TestCase
from scene_reconstruction.e81.semantics import inputs

SIDES = ("left_wrist", "right_wrist")
SIZES = {s: [30, 20] for s in SIDES}


class Semantics(TestCase):
    def test_unseen_labels_and_single_view_occluder(self):
        roi = {"box":[1, 2, 20, 12], "positive":[[5, 5]]}
        rows = {"novel": {"views":dict.fromkeys(SIDES,roi), "families":["swept_tube","cylinder"],
                          "depth":"masked_priorda"},
                "irregular": {"views":{"left_wrist":roi,"right_wrist":None}, "families":[], "depth":"raw"}}
        prompts, ranks, corrected, missing = inputs(rows, SIZES)
        self.assertEqual(list(prompts["irregular"]), ["left_wrist"])
        self.assertEqual(ranks["irregular"], [])
        self.assertEqual(corrected, ["novel"])
        self.assertEqual(missing, {})

    def test_rejects_metric_answer_and_off_frame_prompts(self):
        good = {"families":["swept_tube", "uniform_swept_tube"], "depth":"raw",
                "views":dict.fromkeys(SIDES, {"box":[0,0,20,19]})}
        for row in ({**good,"chosen":"seed"}, {**good,"diameter_mm":40},
                    {**good,"views":dict.fromkeys(SIDES,{"box":[0,0,30,20]})}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                inputs({"entity":row}, SIZES)
