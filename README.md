# Scene reconstruction

Compare PCL and PyVista on the same two calibrated wrist-camera images. MobileSAM segments each prompted object, the replay deprojects valid depth into metres, and each backend reconstructs a surface in the shared platform frame. The comparison overlay shows how those surfaces project back onto both original images. Runs are offline and work from a standalone clone.

## First run

The repository includes `input/synthetic_tile/`, a generated stereo pair with a flat tile at 600 mm, a 12 mm camera baseline and a seven-pixel horizontal shift. This gives you known geometry to check when changing a backend.

From the repository root, create an environment using Python 3.10 or 3.11 and install the replay and viewer dependencies. Git is required for the pinned MobileSAM source.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[sam,viewer]'
mkdir -p ~/.cache/scene_reconstruction
curl -fL https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt \
  -o ~/.cache/scene_reconstruction/mobile_sam.pt
export SAM_CHECKPOINT="$HOME/.cache/scene_reconstruction/mobile_sam.pt"

scene-reconstruction replay input/synthetic_tile --checkpoint "$SAM_CHECKPOINT" \
  --backend pyvista --spacing-mm 3 --agreement-mm 6 --max-edge-mm 6
scene-reconstruction view output/synthetic_tile/pyvista.npz
```

The replay defaults to CPU, reads `prompts.json` from the input case and writes to `output/<case>/`. Select another result directory with `--output` when comparing settings. The 3D viewer requires a display. The PNG comparison is available without a display.

The [reference overlay](output/reference_synthetic_tile/wrist_comparison.png) and [reference diagnostics](output/reference_synthetic_tile/reconstruction.json) come from running both backends. The reference PCL mesh has 28,800 cross-checked triangles using the example settings.

## Compare both meshers

- **PCL OrganizedFastMesh** triangulates adjacent measured pixels per wrist and applies the maximum edge length. Vertices retain source pixels and wrist identity. A face counts as cross-checked only when all three vertices agree with the other wrist’s mask and optical depth within the chosen tolerance.
- **PyVista** fits an implicit surface to pooled, voxel-averaged depth. It estimates geometry between observations. The fit uses 20 neighbors, rejects samples lacking four points within three grid cells, and retains triangles whose vertices are within two cells of retained samples. Grid spacing controls this method.

To enable PCL, install the PCL development headers (tested with PCL 1.12.1), CMake, a C++17 compiler, Python development headers and pybind11. Build with the Python interpreter used for the replay.

```bash
cmake -S src/scene_reconstruction/reconstruction/pcl -B build/pcl \
  -DPython_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build build/pcl
export PYTHONPATH="$PWD/build/pcl${PYTHONPATH:+:$PYTHONPATH}"
scene-reconstruction replay input/synthetic_tile --checkpoint "$SAM_CHECKPOINT" \
  --backend pcl pyvista --spacing-mm 3 --agreement-mm 6 --max-edge-mm 6
python -m unittest discover -s tests -v
```

Open `output/<case>/wrist_comparison.png` to compare the RGB masks and each projected reconstruction. `reconstruction.json` records valid depth coverage, cross-view depth and silhouette agreement, and triangle counts. Each backend writes a compressed NumPy mesh archive. For PCL archives, the viewer accepts `--wrist left`, `--wrist right` and `--checked-only`. Two wrists can see different surfaces, and transparent objects can produce depth from the background. Image overlap alone cannot establish physical dimensions or grasp clearance.

## Add a real capture

```bash
scene-reconstruction import-harbor /path/to/task_00031 --prompts /path/to/prompts.json
scene-reconstruction replay input/task_00031 --checkpoint "$SAM_CHECKPOINT" \
  --backend pcl pyvista --spacing-mm 3 --agreement-mm 6 --max-edge-mm 6
```

Import copies the frozen wrist data into a new case. The sample layout also works for data prepared without HARBOR_DOCK.

```text
input/<case>/
  scene.json                       case identity, platform frame, camera-to-platform transforms
  prompts.json                     entity → wrist → xyxy box and optional positive/negative xy clicks
  cameras/{left_wrist,right_wrist}/
    rgb.png, depth.png             original color and aligned single-channel uint16 optical depth
    camera.json, frame.json        intrinsics, depth scale, camera identity and optical frame
output/<case>/                     replay diagnostics, annotated image and backend mesh archives
```

Transforms map optical coordinates into `platform_base_link` with translation in metres. The current projection supports rectified color pixels with zero distortion coefficients. The 6 mm settings in the example are experiment parameters. The synthetic input and its reference overlay and diagnostics are versioned. Local captures, build products, weights and generated outputs stay outside Git.

## Extend the experiment

The adapters live in `src/scene_reconstruction/`. `segmentation/` owns MobileSAM, `rgbd.py` owns calibration and cross-wrist math, and `surfaces.py` defines the shared NumPy observations and meshes. Add a mesher under `reconstruction/`, implement `reconstruct(observations, *, spacing, max_edge) -> Surface`, and register it in `reconstruction/__init__.py`. All selected meshers receive the same frozen samples in one replay. Numerical regressions live in `tests/`.

Upstream projects are [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), [PCL OrganizedFastMesh](https://pointclouds.org/documentation/classpcl_1_1_organized_fast_mesh.html) and [PyVista](https://docs.pyvista.org/).
