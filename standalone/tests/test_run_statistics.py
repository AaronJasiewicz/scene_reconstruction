import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from trials.profile_run import statistics, reported_tokens


class RunStatisticsTests(unittest.TestCase):
    def test_only_the_cli_usage_line_counts(self):
        lines = ["usage estimate 100", "tokens used", "30,667", "Reconstructing object"]
        self.assertEqual(list(reported_tokens(lines)), [30667])

    def test_nested_wrap_and_parallel_workers_are_not_added_to_total(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "hierarchy").mkdir()
            (root / "report.json").write_text(json.dumps({
                "times_s": {"semantics": 12, "observations": 2, "fit_and_render": 10, "total": 24},
                "worker_selection": {"fit_seconds": {"scene": 5, "isolated": 4}}}))
            (root / "hierarchy/search.json").write_text(json.dumps({
                "seconds": {"crops": 2, "scene_search_and_diagnostics": 3, "local_wrap_bridges": 1}}))
            result = statistics(root, [24])
            self.assertEqual(sum(r["wall_s"] for r in result["stages"]), 24)
            self.assertEqual(sum(r["cli_reported_tokens"] for r in result["stages"]), 24)
            self.assertEqual(result["stages"][-1]["wall_s"], 5)

    def test_cache_hit_and_unreported_call_are_distinct(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for origin, expected in (("cached_visual_request", 0), ("replayed_semantics", 0), ("visual_request", None)):
                (root / "semantics.json").write_text(json.dumps({"origin": origin}))
                self.assertEqual(statistics(root, [])["cli_reported_tokens"], expected)
