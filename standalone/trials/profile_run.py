"""Profile a normal standalone invocation or summarize a saved run and its own CLI log."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic


def read(root, name):
    path = root / name
    return json.loads(path.read_text()) if path.is_file() else {}


def reported_tokens(lines):
    """The CLI prints a standalone 'tokens used' line followed by the run counter."""
    previous = ""
    for line in lines:
        current = line.strip()
        if previous == "tokens used" and re.fullmatch(r"[\d,]+", current):
            yield int(current.replace(",", ""))
        previous = current


def legacy_milestones(root):
    """Intervals between original artifact write times, independent of the recorded stage timers."""
    names = ("02c_visible_composition.png", "02_candidates.png", "02_parts_candidates.png",
             "hierarchy/03_scene.json", "02d_hierarchical_scores.png", "topology/report.json",
             "hierarchy/04_export.json")
    if any(not (root / name).is_file() for name in names):
        return []
    result = []
    for before, after in zip(names, names[1:]):
        seconds = ((root / after).stat().st_mtime_ns - (root / before).stat().st_mtime_ns) / 1e9
        if seconds < 0:
            return []
        result.append({"from": before, "to": after, "elapsed_s": round(seconds, 3)})
    return result


def statistics(root, counts, command_seconds=None):
    report = read(root, "report.json")
    search = read(root, "hierarchy/search.json")
    semantics = read(root, "semantics.json")
    failure = read(root, "failure.json")
    times = report.get("times_s", {})
    nested = search.get("seconds", {})
    fit = report.get("worker_selection", {})
    origin = semantics.get("origin")
    tokens = sum(counts) if counts else (0 if origin in ("replayed_semantics", "cached_visual_request") else None)
    if "step_seconds" in report:
        durations = report["step_seconds"]
    elif times:
        # Legacy runs recorded several nested stages but no independent export clock.
        durations = {"visual_interpretation_and_validation": times["semantics"],
                     "observation_and_input_handoff": times["observations"]}
        for key in ("crops", "initial_parts", "association_and_local_retries"):
            if key in nested:
                durations[key] = nested[key]
        if "scene_search_and_diagnostics" in nested:
            durations["scene_completion_and_diagnostics"] = nested["scene_search_and_diagnostics"]
        durations["remaining_fit_material_render_export_and_audit"] = round(times["total"] - sum(durations.values()), 3)
    else:
        durations = {}
    result = {
        "status": failure.get("status", report.get("scene_status")), "semantic_origin": origin,
        "failure": failure.get("reason"), "cli_reported_tokens": tokens,
        "token_scope": "Standalone visual request. The CLI summary supplies one aggregate without input, cached or output counts.",
        "pipeline_wall_s": times.get("total"), "command_wall_s": command_seconds,
        "stages": [{"step": name, "wall_s": value,
                    "cli_reported_tokens": tokens if name == "visual_interpretation_and_validation" else 0}
                   for name, value in durations.items()],
        "nested_wall_s": {"observation": report.get("observations", {}).get("seconds", {}),
                          "visible_and_scene": nested, "exterior_workers": fit.get("fit_seconds", {})},
        "timing_scope": "Stage wall times are disjoint. Nested timers are included in their parents. Exterior workers can run concurrently. Pipeline time excludes interpreter startup.",
        "evaluations": search.get("evaluations", {}), "exterior_processes": fit.get("fit_processes"),
    }
    if times and "step_seconds" not in report:
        result["original_file_intervals"] = legacy_milestones(root)
        result["interval_scope"] = "Approximate elapsed time between file writes. Copying or modifying artifacts can change these times. They overlap the measured stages."
    return result


def save(root, counts, elapsed=None):
    result = statistics(root, counts, elapsed)
    (root / "12_run_statistics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    index = root / "00_REVIEW.md"
    if index.is_file():
        link = "[Stage timings and token usage](12_run_statistics.json)"
        doc = index.read_text()
        if link not in doc:
            index.write_text(doc.rstrip() + "\n\n" + link + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    replay = modes.add_parser("summarize", help="Read counters from the matching captured stdout and stderr")
    replay.add_argument("run", type=Path)
    replay.add_argument("log", type=Path)
    run = modes.add_parser("run", help="Forward the usual reconstruction arguments and save the counters")
    run.add_argument("case", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "summarize":
        if not (args.run / "report.json").is_file() and not (args.run / "failure.json").is_file():
            parser.error("Expected a reconstruction or its diagnostics directory")
        with args.log.open(errors="replace") as stream:
            save(args.run, list(reported_tokens(stream)))
        return
    command = [sys.executable, "-u", "-m", "wrist_reconstruction",
               str(args.case), str(args.output), *args.arguments]
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    start = monotonic()
    failure_root = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as proc:
        def echoed_lines():
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                if line.startswith("Reconstruction failed. See ") and "/failure.json (" in line:
                    failure_root.append(Path(line[len("Reconstruction failed. See "):].split("/failure.json (", 1)[0]))
                yield line
        counts = list(reported_tokens(echoed_lines()))
        code = proc.wait()
    root = failure_root[-1] if failure_root else args.output
    if (root / "report.json").is_file() or (root / "failure.json").is_file():
        save(root, counts, round(monotonic()-start, 3))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
