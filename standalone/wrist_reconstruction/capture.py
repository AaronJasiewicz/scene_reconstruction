"""Locate the captured scene and its calibrated RGB-D packets."""
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


WRISTS = ("left_wrist", "right_wrist")
CAMERAS = (*WRISTS, "head")


def camera_roles(transforms):
    """Stable provenance indices 0/1/2. Only a declared metric head joins the fit."""
    return CAMERAS if "head" in transforms else WRISTS


def case_sources(case: Path):
    """Read the scene manifest and locate the captured wrist folders in either supported layout."""
    portable = case / "scene.json"
    if portable.is_file():
        return json.loads(portable.read_text()), case / "cameras"
    scene = json.loads((case / "planning/02_scene/scene.json").read_text())
    return scene, case / "contexts" / scene["context_id"] / "cameras"


@contextmanager
def fitting_capture(case, mode):
    """Isolate a stereo-only experiment at the packet boundary, including subprocess readers."""
    if mode == "measured":
        yield case
        return
    if mode != "stereo_only":
        raise ValueError(f"Unknown fitting depth mode {mode}")
    import cv2
    import numpy as np
    scene,cameras=case_sources(case)
    with TemporaryDirectory(prefix="wrist-stereo-fit-") as directory:
        root=Path(directory)
        (root/"scene.json").write_text(json.dumps(scene))
        for filename in ("topology.json","visibility_controls.npz"):
            source=case/filename
            if source.is_file():
                (root/filename).symlink_to(source.resolve())
        for side in camera_roles(scene.get("transforms", {})):
            source=cameras/side
            dst=root/"cameras"/side
            dst.mkdir(parents=True)
            # Keep the same RGB, optional foreground masks and camera metadata. Every
            # fitter opens this packet, including spawned workers and aperture fitting.
            for path in source.iterdir():
                if path.name!="depth.png":
                    (dst/path.name).symlink_to(path.resolve())
            camera=json.loads((source/"camera.json").read_text())
            empty=np.zeros((camera["height"],camera["width"]),np.uint16)
            if not cv2.imwrite(str(dst/"depth.png"),empty):
                raise OSError("Could not stage stereo-only depth")
        yield root
