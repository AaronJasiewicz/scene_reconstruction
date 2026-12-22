"""Fetch the three pinned artifacts into the user cache and verify before publishing."""
import hashlib
import os
import shutil
from pathlib import Path
import tempfile
from urllib.request import urlopen


PRIOR_REPO = "Rain729/Prior-Depth-Anything"
WEIGHTS = {
    "mobile_sam.pt": (
        "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/"
        "f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt",
        "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"),
    "depth_anything_v2_vitb.pth": (
        PRIOR_REPO,
        "0d2b7002e62d39d655571c371333340bd88f67ab95050c03591555aa05645328"),
    "prior_depth_anything_vitb_1_1.pth": (
        PRIOR_REPO,
        "bf827963b9e39c1bd3f89d8d93a88979e25483c52c19f33ad13d3ec834a47c42"),
}


def cache_dir():
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "scene_reconstruction/weights"


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Weight checksum mismatch for {path}. Check the source before retrying.")


def main():
    directory = cache_dir()
    directory.mkdir(exist_ok=True, parents=True)
    local = os.environ.get("SCENE_WEIGHTS_DIR")
    for name, (origin, digest) in WEIGHTS.items():
        path = directory / name
        if path.exists():
            verify(path, digest)
        else:
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / name
                if local:
                    source = Path(local).expanduser() / name
                    if not source.is_file():
                        raise SystemExit(f"SCENE_WEIGHTS_DIR is missing {name} in {local}")
                    shutil.copyfile(source, staged)
                else:
                    print(f"Downloading {name} from {origin}", flush=True)
                    try:
                        if origin == PRIOR_REPO:
                            from huggingface_hub import hf_hub_download
                            hf_hub_download(repo_id=origin, filename=name, local_dir=tmp)
                        else:
                            with urlopen(origin, timeout=120) as data, staged.open("wb") as stream:
                                shutil.copyfileobj(data, stream)
                    except OSError as exc:
                        raise SystemExit(f"{name} download failed ({exc}). Check README.md for account verification "
                                         "and retry python -m scene_cli.weights or set SCENE_WEIGHTS_DIR.") from exc
                verify(staged, digest)
                staged.replace(path)
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
