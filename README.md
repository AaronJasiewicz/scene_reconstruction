# Scene reconstruction

This standalone experiment reconstructs task-relevant objects from two calibrated wrist RGB-D captures and a task instruction. It produces exterior meshes and, for hollow objects, material meshes with modelled openings. Vertices are in metres in the capture’s shared robot frame.

For the independently installable image-to-mesh pipeline, its single parameter profile and the reproducible task_00031 example, see [standalone](standalone/README.md).

## Reconstruction workflow

1. **Identify and annotate.** In one request, Astra associates instances across the original wrist images, supplies segmentation prompts, ranks exterior shapes and chooses solid or hollow for each object. For a hollow object it marks the mouth and any distinguishable outer and inner rim edges. The first valid response is cached for the same capture, camera poses, instruction, model and prompt. Saved annotations support offline replay.
2. **Fit the exterior.** MobileSAM supplies masks. Raw depth or masked PriorDA completion supplies initial surface observations. The numerical fit uses raw-supported depth and both silhouettes to estimate shape, position and scale. The coverage review records how well the exported exterior explains each wrist. [Exterior fitting](src/scene_reconstruction/e81/README.md) · [Two-view coverage and settings](src/scene_reconstruction/two_view_fit/README.md)
3. **Construct the material.** Solids reuse the exterior. For a hollow object, calibrated rays through a rim-edge pair give a metric separation at the fitted mouth. The shell uses that width for the walls and floor as an explicit modelling assumption. When the images supply no usable pair, the report identifies the resolution-based assumption. If the opening fails validation, the occupied exterior remains available and the report sets `cavity_access` to `false`. [Topology method](src/scene_reconstruction/topology/README.md) · [Numerical settings](src/scene_reconstruction/topology/parameters.yaml)

## Inspect the task_00031 reference

The reference uses the original banana-and-beakers capture and reviewed image annotations. The banana retains its solid exterior. The receiving beaker uses a **1.50 mm** resolution-based thickness. One accepted right-wrist edge pair gives a **3.83 mm** rim estimate for the source beaker. Wall and floor thicknesses in both beakers are inferred.

| Inspect in order | What to look for |
| --- | --- |
| [1. Wrist overlays](output/task_00031_rim_edges/openings.png) | Where the opening projects in each original image and which pixels mark the outer and inner rim edges |
| [2. Material cross-sections](output/task_00031_rim_edges/sections.png) | The side walls, floor and opening compared with the fitted exterior |
| [3. Assembled scene](output/task_00031_rim_edges/scene.png) · [Individual meshes](output/task_00031_rim_edges/meshes.png) | The relative poses and shapes from four angles |

The [metric meshes](output/task_00031_rim_edges/selected.npz) and [per-object evidence](output/task_00031_rim_edges/report.json) accompany the images. Exterior coverage is evaluated separately. [Two-view coverage report](output/task_00031_two_view_fit/report.json)

### Replay the material reconstruction offline

From the repository root in a Python 3.10 or 3.11 environment, the following command rebuilds the material scene from the versioned exterior fits, wrist packets and annotations. Choose a new output directory for each replay.

```bash
python -m pip install -e '.[shapes,viewer]'
python -m scene_reconstruction.topology input/task_00031 \
  output/task_00031_two_view_fit output/my_material_replay
```

For a **new capture**, run `python -m scene_reconstruction.two_view_fit` with the case directory, a new output directory, `--instruction`, `--checkpoint` and `--prior-weights` in the E8.1 environment. The run writes the exterior at its root and the material reconstruction in `topology/`. [Capture layout](#add-another-capture) · [Runtime setup](src/scene_reconstruction/e81/README.md#run-a-new-case) · [Two-view commands](src/scene_reconstruction/two_view_fit/README.md#run-and-inspect)

## Earlier experiments

The experiment history covers the original PCL and PyVista comparisons, silhouette fitting, the second-capture sensitivity test and the SPAR3D trial. [Experiment tree](EXPERIMENTS.md) · [Selected silhouette reference](output/task_00031_selected_shapes/selected.npz) · [SPAR3D implementation](src/scene_reconstruction/spar3d_trial/README.md)

## Hard-boundary fitting experiment

E5.1–E5.5 use the saved RGB-D capture, corresponding wrist masks and raw-backed partial geometry. The optimizer adjusts intact primitives within the two calibrated silhouettes expanded by a specified number of pixels. The experiment tree compares the resulting meshes with the archived reference. [3D comparison](output/archive/task_00031_hard_hull/meshes.png) · [Wrist overlays](output/archive/task_00031_hard_hull/wrists.png) · [Results by stage](EXPERIMENTS.md#e51e55--hard-boundary-fitting)

From the repository root with the viewer dependencies installed, reproduce the 4 px, depth-occlusion fit in an empty directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scene_reconstruction.hard_hull \
  input/task_00031 output/archive/task_00031_priorda_masked/masks.npz \
  output/task_00031_e5_observation_first/observed.npz output/my_hard_fit \
  --stage 5.4 --band-px 4 --tube banana --frustum left_beaker --frustum right_beaker
scene-reconstruction view output/my_hard_fit/meshes.npz
```

Stages 5.2–5.4 take one family per entity. Stage 5.1 produces only the expanded silhouette hulls. Stage 5.5 selects families automatically. Each fit writes admitted meshes to `meshes.npz` and records candidate parameters, terminal solver messages, wrist validation and rejected attempts in `report.json`.

## E6 ranked shape fitting

Astra supplies an ordered list of two or three plausible exterior representations per instance. Each entry is one of `swept_tube`, `uniform_swept_tube`, `tapered_cylinder` or `cylinder`. The replay verifies the shortlist and computes the dimensions, pose and final validation from the frozen camera observations. [Saved Astra ranking](input/task_00031/shape_hypotheses.json) · [E6 results](EXPERIMENTS.md#e6--stereo-initialization-and-ranked-families)

Install the viewer and shape extras in the replay environment. The recorded trial used scikit-image 0.21.0. From the repository root:

```bash
python -m pip install -e '.[viewer,shapes]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scene_reconstruction.ranked_shapes \
  input/task_00031 output/archive/task_00031_priorda_masked/masks.npz \
  output/task_00031_e5_observation_first/observed.npz input/task_00031/shape_hypotheses.json \
  output/my_ranked_fit
scene-reconstruction view output/my_ranked_fit/selected.npz
```

For a new case, an authenticated Codex CLI can generate a missing shortlist at the supplied path with `--ask-astra`. It receives both RGB images and the instance boxes. Existing shortlists replay offline. `seeds.npz` contains the observation-based seed of each selected family. `selected.npz` contains admitted fits. `report.json` records correspondences, candidate parameters, held-out depth errors, and the result of each mesh audit. An instance with no admissible candidate is reported explicitly. The meshes represent exterior envelopes, including for open vessels.

<a id="first-run"></a>

## Replay the original mesh backends

The included case, `input/task_00031/`, is the real banana-and-two-beakers capture. Both [left wrist](input/task_00031/cameras/left_wrist/rgb.png) and [right wrist](input/task_00031/cameras/right_wrist/rgb.png) have original RGB and aligned 16-bit depth images, intrinsics and capture metadata. The camera-to-platform transforms and object prompts are frozen with the case.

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

scene-reconstruction replay input/task_00031 --output output/my_trial --checkpoint "$SAM_CHECKPOINT" \
  --backend pyvista --spacing-mm 3 --agreement-mm 6 --max-edge-mm 6
scene-reconstruction view output/my_trial/pyvista.npz
```

The replay defaults to CPU, reads `prompts.json` from the input case and writes to `output/<case>/`. Select another result directory with `--output` when comparing settings. The 3D viewer requires a display. The PNG comparison is available without a display.

The versioned [reference overlay](output/task_00031/wrist_comparison.png), [3D preview](output/task_00031/scene.png), [diagnostics](output/task_00031/reconstruction.json) and both mesh archives come from this capture. At the 6 mm agreement setting, none of the PCL triangles passed the two-wrist depth check. The baseline preserves the disagreement for comparing future methods.

## Compare both meshers

- **PCL OrganizedFastMesh** triangulates adjacent measured pixels per wrist and applies the maximum edge length. Vertices retain source pixels and wrist identity. A face counts as cross-checked only when all three vertices agree with the other wrist’s mask and optical depth within the chosen tolerance.
- **PyVista** fits an implicit surface to pooled, voxel-averaged depth. It estimates geometry between observations. The fit uses 20 neighbors, rejects samples lacking four points within three grid cells, and retains triangles whose vertices are within two cells of retained samples. Grid spacing controls this method.

To enable PCL, install the PCL development headers (tested with PCL 1.12.1), CMake, a C++17 compiler, Python development headers and pybind11. Build with the Python interpreter used for the replay.

```bash
cmake -S src/scene_reconstruction/reconstruction/pcl -B build/pcl \
  -DPython_EXECUTABLE="$(command -v python)" -DCMAKE_BUILD_TYPE=Release
cmake --build build/pcl
export PYTHONPATH="$PWD/build/pcl${PYTHONPATH:+:$PYTHONPATH}"
scene-reconstruction replay input/task_00031 --output output/my_trial --checkpoint "$SAM_CHECKPOINT" \
  --backend pcl pyvista --spacing-mm 3 --agreement-mm 6 --max-edge-mm 6
python -m unittest discover -s tests -v
```

Open `output/<case>/wrist_comparison.png` to compare the RGB masks and each projected reconstruction. `reconstruction.json` records valid depth coverage, cross-view depth and silhouette agreement, and triangle counts. Each backend writes a compressed NumPy mesh archive. For PCL archives, the viewer accepts `--wrist left`, `--wrist right` and `--checked-only`. Two wrists can see different surfaces, and transparent objects can produce depth from the background. Image overlap alone cannot establish physical dimensions or grasp clearance.

## Add another capture

```bash
scene-reconstruction import-harbor /path/to/another_task --prompts /path/to/prompts.json
scene-reconstruction replay input/another_task --checkpoint "$SAM_CHECKPOINT" \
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

Transforms map optical coordinates into `platform_base_link` with translation in metres. The current projection supports rectified color pixels with zero distortion coefficients. The 6 mm settings in the example are experiment parameters. The real input and its reference outputs for task_00031 are versioned. Other local cases, builds, weights and experiment outputs are ignored by default.

## Extend the experiment

The adapters live in `src/scene_reconstruction/`. `segmentation/` owns MobileSAM, `rgbd.py` owns calibration and cross-wrist math, and `surfaces.py` defines the shared NumPy observations and meshes. Add a mesher under `reconstruction/`, implement `reconstruct(observations, *, spacing, max_edge) -> Surface`, and register it in `reconstruction/__init__.py`. All selected meshers receive the same frozen samples in one replay. Numerical regressions live in `tests/`.

Upstream projects are [MobileSAM](https://github.com/ChaoningZhang/MobileSAM), [PCL OrganizedFastMesh](https://pointclouds.org/documentation/classpcl_1_1_organized_fast_mesh.html) and [PyVista](https://docs.pyvista.org/).

## Optional depth correction

Use DFNet on selected entities before deprojection. Each wrist supplies one full RGB image and aligned optical depth in metres. The released TransCG model runs once per selected wrist, independently of the number of entities. Corrected entities use predicted depth throughout their masks, including pixels that originally returned background depth. Other entities use raw measurements. Cross-wrist checks always compare against the opposite wrist’s original sensor depth.

Install the optional dependencies and cache the official architecture and updated checkpoint once. The architecture and weights are distributed by [TransCG](https://github.com/Galaxies99/TransCG) under its upstream terms.

```bash
python -m pip install -e '.[dfnet]'
dfnet_dir="$HOME/.cache/scene_reconstruction/dfnet"
mkdir -p "$dfnet_dir"
git clone https://github.com/Galaxies99/TransCG.git "$dfnet_dir/TransCG"
git -C "$dfnet_dir/TransCG" checkout 135f9e0ad20592cb40b288c152aff5eda033a765
curl -fL 'https://drive.usercontent.google.com/download?id=1oZi9zdOg0WYuTHM10xlyq5FRlfoKDKzU&export=download&confirm=t' -o "$dfnet_dir/checkpoint.tar"
echo "7d706a0b3ecf94e086e46abc9e640858790bb680f8994ad6c564f7e9c4ad83fe  $dfnet_dir/checkpoint.tar" | sha256sum -c -
```

With the MobileSAM checkpoint and PCL extension configured as above, run from the repository root.

```bash
export PYTHONPATH="$HOME/.cache/scene_reconstruction/dfnet:${PYTHONPATH:-}"
scene-reconstruction replay input/task_00031 --checkpoint "$SAM_CHECKPOINT" \
  --depth-correction dfnet --correct-entities left_beaker right_beaker \
  --backend pcl --max-edge-mm 6 --agreement-mm 6
```

Use `--depth-correction interpolate` for the same nearest-neighbour prefill without the network. Omitting `--correct-entities` applies the selected method to all prompted entities. Raw, DFNet and interpolation runs have separate default output directories. Reconstruction reports retain the raw depth counts and record the number of usable estimates for each corrected entity.

Both correction modes follow the released 320 × 240 input configuration and 0.3–1.0 m working range. They return depth on the source RGB pixel grid for use with the frozen intrinsics. Out-of-range predictions produce holes. Evaluate wall position against an independent measurement before using these estimates for manipulation.

### Prior Depth Anything comparison

Use a separate Python environment for the [upstream PriorDA implementation](https://github.com/SpatialVision/Prior-Depth-Anything/tree/8c029cbca669443fe0bbf8dcefb5f91ad531084d). Its PyTorch and torch-cluster versions must match. The CPU replay uses PyTorch 2.2.2, torchvision 0.17.2 and the PyG torch-cluster 1.6.3 CPU wheel for PyTorch 2.2. Keep the MobileSAM and PCL replay dependencies accessible in that environment. For a CPU environment, install the compatible binaries before installing PriorDA.

```bash
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-cluster==1.6.3 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
python -m pip install git+https://github.com/SpatialVision/Prior-Depth-Anything.git@8c029cbca669443fe0bbf8dcefb5f91ad531084d
```

```bash
scene-reconstruction replay input/task_00031 --checkpoint "$SAM_CHECKPOINT" \
  --depth-correction priorda --correct-entities left_beaker right_beaker \
  --backend pcl --agreement-mm 6 --max-edge-mm 6
```

The adapter uses the full v1.1 ViT-B model with upstream double-global alignment on both devices. Specify `--prior-weights DIRECTORY` for offline loading of `depth_anything_v2_vitb.pth` and `prior_depth_anything_vitb_1_1.pth` from [the authors' model release](https://huggingface.co/Rain729/Prior-Depth-Anything). Each wrist receives its original RGB and positive metric depth. Add `--exclude-target-priors` to test whether withholding all returns inside the selected masks improves the inferred object surfaces. This writes a separate `_priorda_masked` result. Both runs validate projections against the opposite raw wrist depth.

### Cross-wrist visibility of an existing cloud

Run the filter on the saved PCL vertices from the unfiltered masked PriorDA replay. It tests each source vertex against the opposite wrist in the original optical frame. The result retains the original coordinates, pixel indices and depth-agreement flags. Only triangles incident on rejected vertices are removed.

```bash
scene-reconstruction filter-cloud input/task_00031 output/task_00031_priorda_masked \
  --checkpoint "$SAM_CHECKPOINT"
scene-reconstruction view output/task_00031_priorda_masked_visibility/pcl.npz
```

New replays save their instance masks in one compressed `masks.npz`. The first filter run on an older archive reproduces MobileSAM with the saved prompts and verifies mask counts and source-vertex pixel membership. Subsequent runs reuse these masks from the source or comparison directory. Use `--masks PATH` to select an existing mask archive.

A **free-space conflict** requires two observations across the whole registration tolerance disk. The projection must clear both the target silhouette and any possible occluder mask, and every raw depth return in the disk must lie farther than the candidate by the axial tolerance. A nearer surface, missing return, mask hole, image boundary or absent opposite observation protects the sample. Other segmented instances supply possible occluder masks. An entity's wrist prompt can also provide `occlusion_mask`, a nonzero-foreground PNG relative to that frozen camera's directory. Transparent unsegmented surfaces can still return background depth.

**Numerical controls.** The portable case stores the 88 observed and cross-projected RGB corners per wrist from the independent `2026-11-25/both_wrists_02` checkerboard pair under the capture's pinned hand-eye and arm mounts. The pixel radius is the ceiling of the largest Euclidean corner residual per destination. Two hand-selected bare-table polygons in the task RGB images specify a common visible surface. After excluding the buffered object masks, both views project their original metric depth samples into this surface in the other wrist. The axial tolerance is the ceiling, in millimetres, of the largest absolute optical-Z discrepancy for that direction. The report includes the sample counts and medians so a large maximum stays visible. These are empirical bounds for this experiment. The board and task have different arm poses.

For another capture, supply `--controls FILE`. The NumPy archive carries `task_id`, `context_id` and, under each wrist name, `capture_key` (serial, sequence and calibration ID), paired `observed_xy` and `projected_xy` arrays, and an integer `surface_polygon_xy`. The projection directions use the destination wrist as the key. For a fresh reconstruction, `replay --visibility-controls FILE` applies the same visibility rule to the final depth samples before meshing. The explicit `replay --silhouette-margin-px N` option is a sensitivity experiment using `--agreement-mm` for its depth margin.

The comparison directory contains the filtered `pcl.npz`, a two-wrist before/after overlay and `visibility.json` with counts and mask overlap. In `visibility.npz` each entity's arrays align with its **original** PCL vertex order. They store the reason code, exterior silhouette distance in pixels, and the minimum measured optical Z in the disk minus the candidate Z in millimetres. A positive gap places the point in front of every measured return. NaN denotes unavailable evidence. Retained points can still have uncertain depth.

For each changed entity, the report also projects that mesh in isolation and counts removed pixels inside and outside each observed mask. The two-view verdict compares the exact intersection-over-union fractions in both directions. Opposing changes are recorded as `mixed`. A mixed result stays experimental pending an independent depth or physical measurement.

### Refit PyVista inside the original instance masks

For a strict silhouette comparison, reproject each saved XYZ into both original wrist masks and keep it only if its nearest pixel belongs to the same object in both. Refit PyVista from the retained points at the source replay's grid spacing. The export also removes any fitted triangle whose projection crosses a mask boundary or hole. This operates on the 3D geometry before rendering.

```bash
scene-reconstruction filter-cloud input/task_00031 output/task_00031_priorda_masked \
  --strict-mask --masks output/task_00031_priorda_masked/masks.npz
scene-reconstruction view output/task_00031_priorda_masked_strict_refit/pyvista.npz
```

The output includes the original XYZ and wrist pixels of the surviving samples in `pcl.npz`, the fitted `pyvista.npz`, and a wrist comparison with the original masks outlined in white. In `refit.json`, compare the covered and exterior pixel counts before and after fitting for each eye. The zero-pixel margin can cut away valid surfaces hidden in one view or displaced by registration error. Interior depth can remain wrong even when both silhouettes agree.

### Compare the four wrist projections and refit with occlusion

```bash
scene-reconstruction filter-cloud input/task_00031 output/task_00031_priorda_masked \
  --opposite-mask --masks output/task_00031_priorda_masked/masks.npz
scene-reconstruction view output/task_00031_priorda_masked_opposite_refit/pyvista.npz
```

The four `left_to_left.png`, `left_to_right.png`, `right_to_left.png` and `right_to_right.png` images split the original PCL by source wrist. Each shows the same projected points before and after applying the destination's original, undilated **same-object** mask. The closest projected point supplies the displayed color where points share a pixel. The counts in `refit.json` include every original vertex.

Every input point already belongs to its source mask. For the 3D refit, an opposite-mask hit retains the point. Outside that mask, a nearer raw depth return or a nearer surface from another instance's **destination-native** cloud can hide it. Explicit occlusion masks, another segmented object with unresolved depth order, and out-of-view or unsegmented views also preserve the point. The depth-order tolerance comes from the source replay's `depth_agreement_mm`. A farther return counts as a free-space conflict. An uncovered pixel with missing or indistinguishable depth gives only a mask disagreement. Both are excluded from the fit and counted separately. A missed foreground segmentation can therefore still remove real geometry.

A one-wrist patch can project behind an unrelated foreground object by chance. Where that source has two-view matches, a hidden patch is included if it connects back to the visible target via the original PCL triangles or via touching pixels in the opposite projection (8-connected, no mask dilation). Explicitly marked and off-screen areas are kept. A wholly unobservable source layer has no attachment test. Detached candidates are counted in `detached_withheld_by_source` and remain in the original PCL.

Inferred PyVista vertices must project inside the target mask of at least one wrist. At an exterior pixel of a projected triangle, the same occlusion test uses its nearest vertex depth to conservatively test the whole face. The `outside_px` totals include those permitted hidden projections. The wrist comparison shows both the full refit projection and the visible fit after occlusion handling. The full projection and the per-ray evidence remain available for checking the depth and calibration assumptions.

### Pose-conditioned Depth Anything 3

The CPU trials use DA3 source revision `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`. The Small checkpoint is `depth-anything/DA3-SMALL` at `e08cab65ca0ec38e7826075418411ab90cab4da3`. To repeat the Large comparison, substitute the `da3-large-1.1` checkpoint directory and output folder `output/task_00031_da3_large_1_1` in the command below. Its checkpoint is `depth-anything/DA3-LARGE-1.1` at `0e109ae307c5982f319a67cf6f9f99ccdc0ec97c`. Each checkpoint directory supplies `config.json` and `model.safetensors`. With the DA3 source and replay dependencies on the Python path, run

```bash
python -m scene_reconstruction.da3_trial input/task_00031 output/task_00031_priorda_masked/masks.npz \
  ~/.cache/scene_reconstruction/da3-small output/task_00031_da3_small
```

Both RGB images enter one forward pass with the frozen wrist poses and intrinsics. The known distance between camera origins sets one shared metric scale. The model predicts all three objects, including the banana, which used raw depth in the masked PriorDA control. The original masks select samples after inference. The report compares cross-wrist distances and raw depth outside the object masks before any silhouette filtering. Earlier experimental results are under `output/archive/`.

For task_00031, visual review selected **DA3-Small with single-pixel free-space rejection** as the DA3 measured-surface baseline. It preserves the original PCL faces except those incident on a vertex contradicted by the opposite wrist’s free-space check. The [selected mesh](output/archive/task_00031_da3_small_surface/single_pixel_pcl.npz), [wrist overlays](output/archive/task_00031_da3_small_surface/wrist_comparison.png) and [comparison metrics](output/archive/task_00031_da3_small_surface/comparison.json) capture this experiment. To reproduce it after the Small replay above, use a fresh output directory.

```bash
python -m scene_reconstruction.pcl_surface_trial input/task_00031 output/task_00031_da3_small \
  output/task_00031_priorda_masked/masks.npz input/task_00031/visibility_controls.npz output/replay_surface
```

### Proposed experiment — silhouette-constrained volumetric fitting

Start from Astra object identification, the two MobileSAM wrist masks and the filtered `priorda_masked` cloud. The current trial uses a manually chosen shape family per object. The [archived EMS comparison](output/archive/task_00031_e0_ems/baseline_vs_ems_scene.png) shows the alternative tested on the same capture.

Candidate representations include one primitive for a beaker’s exterior, overlapping primitives or a bent/tapered primitive for a banana, and composite primitives for a tool. These are hypotheses for comparison. A beaker’s rim, cavity and wall thickness require separate evidence.

For shape parameters θ, test the objective `λp Ecloud + λL Eleft + λR Eright + λg Eregularization`. The cloud term weights reliable surface samples, the two image terms measure silhouette disagreement in each calibrated wrist, and regularization favors simple, continuous geometry. The visual hull bounds the possible volume under the two silhouettes. Thickness supplied by the fitted shape remains an inference.

Extract a mesh with Marching Cubes if fitting an implicit field. Compare optional Taubin smoothing and a separate CGAL collision envelope. Reproject into both wrists and validate metric dimensions before using inferred local thickness, opposing finger contacts or collision volume for grasp planning.

#### Two-wrist visual hull and primitive fitting trial

The `silhouette_primitives` trial intersects the calibrated MobileSAM mask cones on a 2 mm grid. A robust least-squares fit uses that hull, the filtered PriorDA cloud and both projected outlines. Select a circular frustum for an exterior envelope or a chain of tapered capsules for a curved object. The default E0 run intersects the fit with the hull and increases the inward margin in quarter-voxel increments until the CGAL wrap fits inside both masks. For E1, add `--fit-only` and choose a fresh output directory. Its final mesh is `fit.npz` (the second column of E0). E0 and E1 use a hull-surface residual multiplier of 0.35. For E2a and E2b, add `--hull-surface-weight 0.10` or `--hull-surface-weight 0` to the E1 fit-only run. At zero the solver omits the hull-surface residual entirely. The hull still selects depth samples and initializes the frusta. The multiplier scales distances to the hull surface inside the robust loss. The depth and both silhouette terms and the tube regularization keep their E1 settings. The separate `--direct-wrap` control wraps the primitive once. The report gives the margin, fitted parameters, volumes and per-wrist silhouette overlap for each object. The frusta include solid end caps. Their inferred volumes describe exterior shape and cannot estimate vessel capacity.

```bash
python -m scene_reconstruction.silhouette_primitives input/task_00031 \
  output/archive/task_00031_priorda_masked/masks.npz output/archive/task_00031_priorda_masked_opposite_refit/pcl.npz \
  output/task_00031_silhouette_primitives --frustum left_beaker --frustum right_beaker --tube banana
```

For E3, use the same shape flags and filtered PCL with `--registration-controls input/task_00031/visibility_controls.npz` and a fresh output directory. For shape fitting, the default band is the largest corner deviation from that wrist’s median XY reprojection displacement, rounded up to whole pixels. The fitter logs the median and uses the scatter as an outline tolerance. The board and object captures have different poses, so that displacement is not applied to the camera transforms or image coordinates. To reproduce the original wide trial use `--registration-band absolute`. The separate free-space filter uses the full absolute error. The fit measures both exterior and missing-contour discrepancies against the original masks. For pixel error `d` and band `r`, its adjusted residual is `d²/(2r)` through the band and `d − r/2` beyond it. A zero band uses the original residual.

The nominal hull supplies initialization and the 0.35 surface term. The expanded masks admit observed points and bound the clipped mesh. `fit.npz` is the fitted shape and `bounded_fit.npz` is the E3 final mesh. The report measures overlap against the original masks and counts projections beyond the band separately. For a matched strict clip use `--bounded-only` without registration controls. CGAL wrapping can be applied later to the saved bounded mesh. [Strict, narrow and wide comparison](output/archive/task_00031_silhouette_primitives_e3_scatter/band_comparison_scene.png)

For the fixed-pixel E3 trial, use `--exterior-band-px 8` or `10` in the same command. The exterior residual is `max(0, -S(u,v) - band_px)` using a bilinearly sampled signed Euclidean distance image. Nominal depth admission, sampled observations, contour coverage and hull-surface weight follow E1. The fit is intersected once with the allowed volume on its own lattice. The raster audit reports remaining violations. Add `--freeze-strict-fit` to apply the same clip to the original strict parameters alone.

For E4, add `--occlusion-depth-mm 6` to the 10 px run. Use the axial tolerance measured or selected for the capture (6 mm in this capture’s upstream refit). Each wrist may exempt a projection inside another segmented or explicitly marked foreground region with valid raw depth closer than the candidate by that margin. The other wrist independently constrains the same point. The fitting and clipping stages use the same depth order. The report records hidden and unexplained pixels beyond the band and the largest unexplained overrun, using the frontmost triangle depth lower bound per raster pixel. [Matched wrist and mesh comparisons](EXPERIMENTS.md)

For the three-state E4 comparison, use the same fitting command with `--exterior-band-px 8 --occlusion-depth-mm 6 --occlusion-mode MODE`. Use a fresh output directory per mode. `none` provides the matched E3 control. `mask` computes the exterior distance on the union of target and possible occluders. `depth` suppresses that residual only behind a reliable occluder. `smooth` uses a cubic smoothstep from full penalty at one axial tolerance behind the occluder to zero at two tolerances. The clip admits the fully exempt region. Coverage still uses the original target contour. The fitter and clip omit exterior evidence from off-camera rays. Depth admission and initialization still use the nominal two-view hull.

Each candidate occluder keeps raw returns with at least five of nine same-instance neighborhood pixels agreeing with the central depth within the axial tolerance. The depth modes sample that central reading and its reliability flag on the nearest image ray. This measures local consistency; a transparent surface can still produce consistent background readings. All four modes report visible IoU using the same hard-depth audit. For task_00031 use the clipped banana and the unclipped beakers as in the archived recipe. [Comparison and results](EXPERIMENTS.md)

### E5 observation-first trial

Run the geometry trial from the original wrist-tagged PCL, before opposite-view filtering. The replay identifies corrected entities from the archive. For those entities, a model depth receives raw support only where a stable raw return agrees within 6 mm; use the raw XYZ there. Other predictions require both original masks and can carry at most one quarter of the measured group's total pre-loss squared weight. A locally consistent return can still see through a transparent wall.

```bash
python -m scene_reconstruction.observation_first input/task_00031 \
  output/archive/task_00031_priorda_masked/masks.npz output/archive/task_00031_priorda_masked/pcl.npz \
  input/task_00031/visibility_controls.npz output/my_e5_trial \
  --tube banana --frustum left_beaker --frustum right_beaker --strict-clip banana
```

The trial writes the raw-backed partial triangles to `observed.npz` before fitting. A robust fit uses metric depth residuals, initial-station regularization and tube smoothness. Where weak predictions exist, a second initialization uses the partial cloud. Both hypotheses use identical depth weights. Selection compares the weaker wrist's visible overlap subject to raw-depth and free-space checks. Occlusion alone supplies zero fitting weight. `hypothesis.npz` preserves the inferred solid and `selected.npz` includes any requested original-silhouette clip on the 2 mm grid. These are candidate envelopes; the per-object report identifies missing support and incomplete fits. [E3–E5 comparison and evidence](EXPERIMENTS.md#e5--observation-first-fitting-and-provenance)

### E7 scene relationships and reconstruction checks

Replay a stage with the frozen wrist observations below. E7.1 accepts a maximum exterior area fraction and a maximum excursion separately in each camera. The `--percent` argument is in percentage points. E7.2 adds confidence-weighted translation, axial orientation, length and radius priors. E7.3 adds measured support-plane and rim contact terms. E7.4 extends unmatched skeleton ends from corroborated wrist depth. E7.5 revalidates initial and fitted shapes and selects among them using observations and scene relationships. [Experiment results and limitations](EXPERIMENTS.md#e7--mesh-acceptance-seed-priors-and-support-relationships)

```bash
case_dir=input/task_00031
masks=output/archive/task_00031_priorda_masked/masks.npz
evidence=output/task_00031_relational_fit/observed.npz
OPENBLAS_NUM_THREADS=1 python -m scene_reconstruction.relational_fit "$case_dir" "$masks" "$evidence" \
  output/replay_e73 --stage 3 --percent 0.1 --max-px 2 --relations "$case_dir/support_hypotheses.json"
```

Use a fresh output directory per stage. Stages 1 and 2 only require the four positional inputs and `--stage`. Stage 3 onward reads a saved relationship list. For a new case with ranked shape families, adding `--ask-astra --relations NEW_PATH` makes one request with both RGB images and saves the hypotheses for reuse. Run stage 4 with the same options as stage 3. For stage 5, pass `--previous output/replay_e74/report.json --baseline output/replay_e73/report.json` to include the pre-extension fits. Each stage saves its selected meshes, corresponding seeds and numerical report. The comparison images can be regenerated with `python output/task_00031_relational_fit/compare.py` from the repository root with the viewer dependencies installed.

### E8 straight-axis cross-sections

The offline `profile_trial` command measures local external radii from calibrated side-wall rays and raw depth. Each straight object gets up to 35 image cuts per wrist and seven metric radius stations. The `--seed` option chooses which E6 seed to use in the mixed reference. All other entities start from their selected fits. Curved meshes pass through unchanged. [Experiment results](EXPERIMENTS.md#e8--stereo-axes-and-local-radius-profiles)

```bash
OPENBLAS_NUM_THREADS=1 python -m scene_reconstruction.profile_trial input/task_00031 \
  output/archive/task_00031_priorda_masked/masks.npz \
  output/task_00031_relational_fit/observed.npz output/task_00031_ranked_shapes \
  output/replay_e8 --seed left_beaker
```

Choose a new output directory. Each stage produces a common-frame mesh archive. The wrist overlays compare with the original masks, and the report records per-wrist tangent evidence, estimated axes, missing stations, fit residuals and the independent E7 admission result. The frozen experiment also includes a graph of the radius measurements. [Wrist overlays](output/archive/task_00031_straight_profiles/wrists.png) · [Cross-sections](output/archive/task_00031_straight_profiles/radii.png)
