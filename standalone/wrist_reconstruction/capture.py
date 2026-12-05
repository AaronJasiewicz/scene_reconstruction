"""Locate the captured scene and its calibrated wrist packets."""
import json
from pathlib import Path


def case_sources(case: Path):
    """Read the scene manifest and locate the captured wrist folders in either supported layout."""
    portable = case / "scene.json"
    if portable.is_file():
        return json.loads(portable.read_text()), case / "cameras"
    scene = json.loads((case / "planning/02_scene/scene.json").read_text())
    return scene, case / "contexts" / scene["context_id"] / "cameras"
