#!/usr/bin/env bash
# CPU build for Linux x86_64. Run from a fresh checkout after installing system packages.
set -euo pipefail
cd "$(dirname "$0")"
python3.10 -m venv .venv
py=.venv/bin/python
"$py" -m pip install --upgrade pip 'setuptools>=68' wheel
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.2.2+cpu' 'torchvision==0.17.2+cpu' 'numpy==1.25.2' --extra-index-url https://pypi.org/simple
"$py" -m pip install --only-binary=:all: --find-links https://data.pyg.org/whl/torch-2.2.0+cpu.html \
    'torch-cluster==1.6.3+pt22cpu' 'scipy==1.10.1' 'scikit-image==0.22.0'
# Upstream find_packages() omits depth_anything_v2/util from the wheel.
# Keep the pinned source inside this environment so both utilities are importable.
"$py" -m pip install -e '.[models,wrap,live]' --src "$PWD/.venv/src" \
    -e 'git+https://github.com/SpatialVision/Prior-Depth-Anything.git@8c029cbca669443fe0bbf8dcefb5f91ad531084d#egg=prior-depth-anything'
"$py" -m pip check
"$py" -c 'from prior_depth_anything import PriorDepthAnything'
printf '\nActivate with source "%s/.venv/bin/activate" and follow the Hugging Face section in README.md. Run python -m scene_cli.weights before reconstruction.\n' "$PWD"
