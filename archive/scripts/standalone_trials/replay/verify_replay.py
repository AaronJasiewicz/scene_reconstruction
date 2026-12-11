"""Compare a finished CPU replay with the archived array, image and material-report fingerprints.

Run after reconstruction. Hashes use decoded pixels or named arrays including dtype and
shape so PNG encoding and ZIP metadata do not affect the comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def array_digest(array):
    """Return a content digest covering an array's dtype, dimensions and C-order data."""
    digest = hashlib.sha256(json.dumps([array.dtype.str, array.shape]).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def fingerprint(path):
    """Read an output file and return canonical fingerprints for its numerical contents."""
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {key: array_digest(archive[key]) for key in sorted(archive.files)}
    if path.suffix == ".png":
        with Image.open(path) as image:
            return array_digest(np.asarray(image.convert("RGB")))
    report = json.loads(path.read_text())
    if "coverage_policy" in report:
        # The reference exterior predates material export. Compare every exterior
        # decision, including failures, using the current name for its fit note.
        report = {key: report[key] for key in ("task", "context", "frame", "objects", "wrist_iou",
                                                "coverage_policy", "observations")}
        report["observations"].pop("seconds", None)
        for row in report["objects"].values():
            row.pop("planning_geometry", None)
            row.pop("depth_evidence", None)  # Later diagnostic, absent from the archived fingerprint.
            if "unresolved" in row:
                row["exterior_fit_note"] = row.pop("unresolved")
    elif "policy" in report and "objects" in report:
        # The reference predates per-pixel attribution. Keep all original topology fields in the hash.
        for row in report["objects"].values():
            row.pop("depth_pixels", None)
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def main():
    """Compare every named reference artifact and report missing or different outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "task_00031/reference.json")
    args = parser.parse_args()
    outputs = json.loads(args.reference.read_text())["outputs"]
    failures = []
    for name, expected in outputs.items():
        path = args.output / name
        if not path.is_file():
            failures.append(f"{name} missing")
            continue
        actual = fingerprint(path)
        if actual != expected:
            details = ""
            if isinstance(expected, dict):
                keys = [k for k in sorted(actual.keys() | expected.keys()) if actual.get(k) != expected.get(k)]
                details = " (" + ", ".join(keys) + ")"
            failures.append(name + details)
    if failures:
        raise SystemExit("Differences from reference\n" + "\n".join(failures))
    print(f"Matched all {len(outputs)} reference artifacts.")


if __name__ == "__main__":
    main()
