"""Portable two-wrist cases and import from the frozen HARBOR_DOCK task layout."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def case_sources(case: Path):
    """Read the scene manifest and locate the captured wrist folders in either supported layout."""
    portable = case / "scene.json"
    if portable.is_file():
        return json.loads(portable.read_text()), case / "cameras"
    scene = json.loads((case / "planning/02_scene/scene.json").read_text())
    return scene, case / "contexts" / scene["context_id"] / "cameras"


def import_harbor(task: Path, prompts: Path, destination: Path):
    """Copy a frozen stereo capture into a new standalone case, preserving calibration and units."""
    if destination.exists():
        raise FileExistsError(f"Input case already exists: {destination}")
    scene, cameras = case_sources(task)
    fields = {key: scene[key] for key in ("task_id", "context_id", "frame", "transforms")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        case = Path(temp) / "case"
        case.mkdir()
        for side in ("left_wrist", "right_wrist"):
            target = case / "cameras" / side
            target.mkdir(parents=True)
            for name in ("rgb.png", "depth.png", "camera.json"):
                shutil.copyfile(cameras / side / name, target / name)
            packet = json.loads((cameras / side / "frame.json").read_text())
            fields_to_keep = ("camera_id", "camera_serial", "coordinate_frame", "image_size",
                              "frame_sequence", "sender_timestamp_s", "host_packet_received_monotonic_ns",
                              "clock_contract", "calibration_id")
            manifest = {key: packet[key] for key in fields_to_keep if key in packet}
            for channel in ("rgb", "depth"):
                manifest[channel] = {**packet[channel], "path": f"cameras/{side}/{channel}.png"}
            manifest["camera_info_ref"] = f"cameras/{side}/camera.json"
            (target / "frame.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (case / "scene.json").write_text(json.dumps(fields, indent=2) + "\n")
        shutil.copyfile(prompts, case / "prompts.json")
        case.rename(destination)
    return destination
