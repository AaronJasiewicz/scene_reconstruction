# Calibrated RGB-D object reconstruction

The default command captures the left wrist, right wrist and fixed head. It reconstructs individual objects as triangle meshes in metres in the shared robot frame. Start with the printed `00_REVIEW.md` for images and `scene.json` for the object inventory and material links.

[Install](#installation) · [Weights](#hugging-face-setup-and-weight-verification) · [Offline example](#replay-the-bundled-capture) · [Capture](#capture-and-reconstruct) · [Replay](#reuse-a-capture) · [Calibration](#calibration-and-kinematics) · [Workflow](#semantic-decisions-and-reproducibility) · [Scoring](#how-to-read-the-candidate-scores) · [Visuals](#numbered-reconstruction-outputs) · [Settings](#parameters-and-provenance)

| Goal | Command after setup | External requirements |
|---|---|---|
| Rebuild the example | [`wrist-reconstruct` with its supplied decisions](#replay-the-bundled-capture) | Three verified model files. No hardware, Codex or new visual interpretation. |
| Check local acquisition support | `scene-reconstruct --capture-only --check` | RealMan SDK and rig file. Leaves hardware untouched. |
| Save three calibrated packets | `scene-reconstruct --capture-only` | Running rig services and a display for preview, or add `--no-preview`. |
| Capture and reconstruct | `scene-reconstruct` | Running rig, weights and a signed-in Codex CLI for fresh interpretation. |
| Process a saved three-view case | `scene-reconstruct --case "$CASE_DIR"` | Weights and Codex. Supply matching `--semantics` for offline replay. |
| Audit a hierarchical result | `wrist-audit "$RUN" --case "$CASE_DIR" --inspection` | Local result and original input. No model call. |

The default three-camera path uses v3 handoffs. `--assembly-repair` enables the [Stage 02.05 comparison](docs/stage_02_05/README.md) and v4 handoffs. The separate [terminal recovery](docs/terminal_recovery.md) is enabled by default on either path and only runs when construction leaves missing or withheld material or the reader fails before producing an inventory.

## Installation

The standalone directory contains the acquisition client, the calibrated RM65-B geometry, the reader instructions, the numerical pipeline and the native PCL extension. You can copy this directory alone. Neither HARBOR_DOCK nor XRTeleop needs to be installed. The robot still needs its existing camera publishers, head service and arm controllers for live capture.

The CPU installer targets Ubuntu 22.04 on x86-64 with Python 3.10. For an existing checkout, skip the clone and change to the directory containing `install.sh`. On other Linux distributions, supply equivalent headers and libraries.

```bash
sudo apt update
sudo apt install git build-essential cmake python3.10-dev python3.10-venv python3-tk libpcl-dev pybind11-dev
git clone https://github.com/AaronJasiewicz/scene_reconstruction.git
cd scene_reconstruction/standalone
./install.sh
source .venv/bin/activate
```

The installation is editable. In a new terminal, run `source /path/to/scene_reconstruction/standalone/.venv/bin/activate` once, then call `scene-reconstruct` from any directory. Alternatively invoke `/path/to/scene_reconstruction/standalone/.venv/bin/scene-reconstruct` directly. No shell aliases are required. Commands below that refer to `examples/`, `tests/` or `trials/` assume the current directory is `standalone/`.

[install.sh](install.sh) creates a virtual environment, builds the C++17 PCL extension and installs the RealMan SDK, PyTorch, torchvision, torch-cluster, MobileSAM, Prior Depth Anything, scientific Python packages, PyVista, VTK and CGAL. [pyproject.toml](pyproject.toml) pins MobileSAM. The installer pins Prior Depth Anything and installs its source in `.venv/src/`. Keep that directory in place. The ordinary upstream wheel omits two imported utilities. Installing the project with pip alone can miss those modules. The installer selects the CPU PyTorch and matching torch-cluster wheels before installing the `models`, `wrap` and `live` extras. It finishes with `python -m pip check` and a Prior Depth Anything import test. Network access to PyPI, the PyTorch and PyG wheel hosts and GitHub is needed for a new installation. Model and SDK terms apply separately.

| External dependency | When needed | Setup check |
|---|---|---|
| Hugging Face Hub 0.26.5 | Obtain the two Prior Depth Anything checkpoints. The installer includes the Python client. | [Verify the Hub account and weights](#hugging-face-setup-and-weight-verification) |
| GitHub | Install pinned model code and download the MobileSAM checkpoint | The weight command verifies the downloaded file |
| Codex CLI | Fresh semantic interpretation from the RGB images | `codex login status` |
| RealMan SDK and robot services | Live capture only | `scene-reconstruct --capture-only --check` checks the local SDK and rig without contacting the robot |

### Hugging Face setup and weight verification

Complete this once per workstation after activating `.venv`. The [Prior Depth Anything repository](https://huggingface.co/Rain729/Prior-Depth-Anything) hosts the two depth models. You can try the public download without signing in. For authenticated downloads, verify the account separately.

1. Sign in to Hugging Face and create a [read token](https://huggingface.co/settings/tokens). Keep the token local. Enter it only at the interactive login prompt. Git credential storage is optional.
2. Run the following in the activated environment. The second command should print your Hugging Face username. The [pinned Hub client](https://huggingface.co/docs/huggingface_hub/v0.26.5/en/guides/cli) provides these commands through `huggingface-cli`. The commands below also work if the executable is missing from PATH. They are equivalent to `huggingface-cli login` and `huggingface-cli whoami`.

```bash
python -m huggingface_hub.commands.huggingface_cli login
python -m huggingface_hub.commands.huggingface_cli whoami
```

3. Run the [weight installer](scene_cli/weights.py). It uses the Hub client for both depth files and downloads MobileSAM from the pinned GitHub revision. Budget about 822 MB for the final three files plus staging space.

```bash
python -m scene_cli.weights
```

Expect three `Verified` lines. Each file must match its SHA-256 digest. The cache is `${XDG_CACHE_HOME:-$HOME/.cache}/scene_reconstruction/weights`. A successful `whoami` confirms the account only. The weight step separately confirms the files. If the Hub returns HTTP 429, wait before rerunning step 3. Already verified files are reused.

If you already have `mobile_sam.pt`, `depth_anything_v2_vitb.pth` and `prior_depth_anything_vitb_1_1.pth` together, skip the Hub login and download. Import and verify the local copies in the activated environment.

```bash
SCENE_WEIGHTS_DIR=/path/to/checkpoints python -m scene_cli.weights
```

For custom locations at runtime use `SAM_CHECKPOINT` and `PRIOR_WEIGHTS` or `--checkpoint` and `--prior-weights`. The robot and reconstruction commands never need a Hub token once the files are installed.

## Replay the bundled capture

For the default installer cache, set these paths for the lower-level commands.

```bash
export PRIOR_WEIGHTS="${XDG_CACHE_HOME:-$HOME/.cache}/scene_reconstruction/weights"
export SAM_CHECKPOINT="$PRIOR_WEIGHTS/mobile_sam.pt"
```

Run from this directory in the model environment described below. Set `SAM_CHECKPOINT` to the MobileSAM checkpoint and `PRIOR_WEIGHTS` to the directory containing both PriorDA weight files. The bundled capture includes original images, aligned 16-bit depth, camera metadata, transforms, visibility controls, reviewed semantic choices and rim annotations. The numerical pipeline regenerates all masks, point samples and meshes.

```bash
case_dir=examples/task_00031
wrist-reconstruct "$case_dir" output/reference \
  --semantics "$case_dir/semantics.json" \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

Choose a fresh output directory. A successful run writes the three material PLYs, `output/reference/scene.json` and `output/reference/00_REVIEW.md`. Check the shell sections in `07_sections.png` and the exported scene and objects in `09_exported_scene.png` and `10_exported_meshes.png`. This example uses the lower-level two-view path. Hierarchical receipts, the head view, Stage 02.05 and terminal recovery require a different run. The saved semantics freeze the input interpretation. The [archived fingerprint check](../archive/scripts/standalone_trials/README.md) applies to the earlier reference revision.

## Codex setup

A fresh interpretation needs a signed-in Codex CLI with image input and access to the configured model (`gpt-6-astra` by default). Install the [Codex CLI](https://github.com/openai/codex#quickstart) separately. With npm available, run

```bash
npm install -g @openai/codex
codex login
codex login status
```

Hugging Face and Codex use separate accounts. The Python installer does not install Codex. Confirm your account can use the requested model. Use `--model NAME` for another compatible reader. This changes the semantic experiment. A capture-only run or a replay with matching saved proposals requires no Codex account. For an offline smoke test of the numerical engine, [replay the bundled capture](#replay-the-bundled-capture).

The three-camera profile prefers the installed Codex CLI's bundled model list when it contains the requested image model. This avoids an online catalog refresh during startup. The visual request itself still requires a connection. Older clients and unlisted models use normal discovery. Set `semantics.model_catalog` to `cli` in `scene_cli/three_camera.yaml` for normal discovery on every request. No global Codex settings change.

If interrupted after capture, use `scene-reconstruct --case /absolute/path/to/the/saved/input` with the printed input directory. The command keeps the original camera packets and reuses a matching validated visual response when available.

## Capture and reconstruct

Start the RGB-D publishers on the robot and close any other camera viewer. Keep the robot and cameras still. Run these commands in the activated environment.

```bash
scene-reconstruct --check
scene-reconstruct
```

The check imports the numerical libraries, validates the rig, looks for nonempty checkpoint files and checks Codex login status. It does not open the camera connections, send a model request or verify model access. Use `python -m scene_cli.weights` to verify file contents. Use `scene-reconstruct --capture-only --check` to check local acquisition support before installing checkpoints or signing in.

1. `scene-reconstruct` opens a resizable window showing the left wrist, right wrist and head. Arrange the objects while watching the three live views. The preview stays local and keeps only the latest images in memory.
2. When all cameras are ready, move your hands out of view. Click **Capture** or press **Enter** in the window. The preview closes, the pose is checked and a fresh set of RGB-D packets is acquired. Keep the scene still until the terminal prints the saved input path. Reconstruction starts automatically.
3. To leave before capture, click **Cancel**, press **Esc** or **Q**, or close the window. Cancellation saves no input and starts no inference.

The desktop preview needs Tk (`python3-tk` on Ubuntu). For a displayless terminal or an unattended capture, use `scene-reconstruct --no-preview`. A missing display otherwise stops before acquisition. `--capture-only` opens the same preview by default. Offline checks, `--case` and `--packets` skip it.

A fresh visual request sends the three RGB images and instruction to the configured Codex reader. Depth processing, fitting, rendering and verification run locally. The command sends no motion commands and leaves the calibration unchanged.

The default request covers individual movable objects in the middle of the work area, including partially obscured items. It excludes the table, background, robot and calibration equipment. Replace the request for a different scene.

```bash
scene-reconstruct --instruction 'Reconstruct the tools and containers on the tray. Preserve handles and openings.'
```

## Where to look

The command prints the absolute input and result paths. In this editable checkout the default workspace is `standalone/`. Use `--workspace DIRECTORY` to select another parent. A regular wheel installation defaults to the calling directory.

| Path under the workspace | Contents |
|---|---|
| `inputs/scene_<UTC>/` | Portable input with three original RGB and depth PNG pairs, camera metadata, optical transforms, pose readings and calibration identity |
| `output/scene_<UTC>/00_REVIEW.md` | Visuals in processing order |
| `output/scene_<UTC>/09_exported_scene.png` | Assembled final material |
| `output/scene_<UTC>/10_exported_meshes.png` | Individual exported objects |
| `output/scene_<UTC>/11_scene_wrist_check.png` | Final projections into all three original views |
| `output/scene_<UTC>/scene.json` | Material status and links to `objects/` records and `meshes/` PLYs |
| `output/scene_<UTC>/report.json` | Candidate grades, stage timings and path to the effective YAML profile in `output/profiles/` |
| `output/scene_<UTC>/hierarchy/04_export.json` | Per-owner verification and pairwise checks on the primary meshes |
| `output/scene_<UTC>/recovery/scene.json` | Optional inspection manifest that also references established meshes from the run root |

The CLI returns 0 for an admitted scene and 2 for an inspection result. A missing mesh no longer suppresses its peers. Invalid arguments can also exit 2 before an output exists. Capture, environment and input integrity errors can exit 1. A completed capture survives inference failure.

### When construction cannot finish

The standard search and grading finish first, including Stage 02.05 when requested. Open `00_REVIEW.md`. The primary results and scores stay in their original files. When an identified owner has no exportable mesh, a single terminal recovery agent can add inspection geometry in a separate directory. A low score or an existing inspection mesh never requests a repair.

| Optional result | Meaning |
|---|---|
| `recovery/request.json` | Blocked IDs, original observations and causes |
| `recovery/observations.json` | One additional visual reply, when available |
| `recovery/scene.json` | Combined mesh paths from the run root, PLY hashes, assumptions, thresholds, trials, timing and all-camera reprojection |
| `12_inspection_scene.png` | Original meshes together with inferred repairs |
| `13_inspection_meshes.png` | Individual meshes in four views |
| `14_inspection_reprojection.png` | Visible material projected into the original cameras |

`scene-reconstruct` enables recovery by default. Use `--no-recovery-agent` to compare the primary path alone. The optional `--assembly-repair` controls the earlier Stage 02.05 independently. A fresh run may send the original camera images for one additional constrained visual read using the configured model and timeout. Explicit `--semantics` replays stay offline and use deterministic constructors with existing evidence. The [recovery contract](docs/terminal_recovery.md) explains the bounds and cases where an inspection mesh remains unavailable.

### If the visual reader rejects a point

A malformed proposal is retained under `withheld_observations` when independent records can proceed. Look under `diagnostics/` for an interrupted handoff and its last receipt. A rejected whole response can be replayed offline with the exact original camera packets. Both current and older `rejected_observations.json` files carry the capture ID, instruction, sizes and raw reply.

```bash
scene-reconstruct --case "$CASE_DIR" --semantics "$REJECTED_OBSERVATIONS" --assembly-repair
```

All points use native image coordinates `[x,y]` measured from the top left. For example, a 640 × 480 image has x in 0–639 and y in 0–479. The reader adapts an exclusive right or bottom edge equal to the full width or height on box maxima and polygon outlines only. Each such conversion is printed. The pipeline rejects farther outliers and collapsed polygons. Clicks, axis landmarks and rim samples receive no such conversion. A partially cropped part still needs a visible contour with at least three distinct points. A hidden part has an empty contour in that view.

## Reuse a capture

```bash
scene-reconstruct --capture-only                 # Preview, then save
scene-reconstruct --capture-only --no-preview    # Save immediately
scene-reconstruct --case "$CASE_DIR"
scene-reconstruct --case "$CASE_DIR" --semantics "$PREVIOUS_RUN/hierarchy/proposals.json"
```

Set `CASE_DIR` to the printed input directory and `PREVIOUS_RUN` to its original result directory. Use the same captured scene for both. To compare the optional repair with identical observations, run

```bash
scene-reconstruct --case "$CASE_DIR" --semantics "$PREVIOUS_RUN/hierarchy/proposals.json" --assembly-repair
```

Set `RUN` to the new output directory printed by the command. Use the standard audit for an admitted result or add `--inspection` to review a partial result.

```bash
wrist-audit "$RUN" --case "$CASE_DIR" --inspection
```

The inspection audit retains the original admission decision. Each replay writes a fresh result. With matching proposals the replay also skips Codex. The lower-level `wrist-reconstruct` command still supports two-camera inputs and custom experiment profiles. See [the workflow below](#reconstruct-a-new-capture) and [two-wrist archive](../archive/outputs/standalone_two_view/README.md).

## Calibration and kinematics

The default [rig snapshot](scene_cli/realman.json) is `realman_7c0963386960de888e57`. It includes the registered base transforms, raw-joint correction convention, modified DH chain, wrist hand–eye matrices, head optical pose, per-device intrinsics and acquisition settings. The file is independent of robot installation paths. A later calibration change in HARBOR_DOCK does not silently change this copy. Pass `--rig /path/to/rig.json` to select another snapshot for a new acquisition. Use a new calibration ID after changing geometry.

| Device | Endpoint on the calibrated rig | Required reading |
|---|---|---|
| Left / right arm | 169.254.128.18 / .19, TCP 8080 | RealMan SDK, Base work frame, zero-offset Arm_Tip, lift on left |
| Left wrist | 169.254.128.20, TCP 9992 | RCAM v1, serial 151222072435 |
| Right wrist | 169.254.128.20, TCP 9993 | RCAM v1, serial 153122070611 |
| Head | 169.254.128.20, TCP 9991 | RCAM v1, serial 408322073810 |
| Head feedback | 169.254.128.20, TCP 8000 | Measured pitch 299 ± 1 and yaw 500 ± 1 servo counts |

The calibration recorded a pitch/yaw target of 301/500. At capture time the measured angles determine whether the fixed head transform applies. Each axis must stay within one count of its registered reading for three stable samples before and after capture. The target must stay unchanged during acquisition. The live profile also uses the six-count settling tolerance from HARBOR_DOCK’s head command script between target and feedback (`capture.head_settled_tolerance_counts`). For example, commanded yaw 497 with steady feedback 499 qualifies. Measured yaw 498 falls outside the calibration band. Both readings are recorded in `state.json`.

The [receiver](scene_cli/receiver.py) checks advancing packets, sender and receipt skew, serials and stream metadata. All three profiles specify 640 × 480 at 60 fps, preset 3, rectified color and 16-bit depth aligned to color. Each device retains its own focal lengths, principal point and depth scale. Pairing is software-based. [Acquisition](scene_cli/realman_capture.py) compares arm state, reference frames, lift and head feedback around the capture and freezes the exact rig in `rig.json`. It never commands motion or changes settings.

[Pose computation](scene_cli/rig.py) maps column vectors from each color optical frame (X right, Y down, Z forward) into `platform_base_link` in metres. For a wrist it computes

```text
T_platform_from_camera = T_platform_from_nominal_sdk_base
                       @ Rz(j1_model_add_deg)
                       @ T_sdk_base_from_tool
                       @ T_tool_from_camera
```

The left J1 addition is +1.45° and the right is +5.30°. Each appears once in its own local base, before the uncorrected arm chain. Feed raw feedback. Already-corrected joints would double the adjustment. Live reads use the controller's native Arm_Tip pose in metres and XYZ Euler radians, as in hand–eye calibration. For joint-only recordings the same chain uses the bundled six-link model and raw joint angles in degrees. Its modified DH product uses `Tx(a) Rx(alpha) Rz(q + theta_offset) Tz(d)` per link. The reference frame travels with the lift. The registration height was 300 mm. No full-body URDF, motion planner, collision model or floor transform is required to place cameras in this frame.

The head uses the fixed December 21 optical transform. A three-camera run assumes that mount has stayed fixed. Re-register after moving or servicing the head or changing the wrist or J1 calibration. Matching servo counts alone cannot verify optical alignment.

**How to interpret registration errors.** A checkerboard comparison measures the distance between two estimates of the same board centre. It cannot establish the physical separation of the grippers. The following historical measurements used different capture poses.

| Evidence | What was measured |
|---|---|
| December 16 held-out wrist comparison, raw J1 approximately −19.45° and +12.70° | 2.74 mm centre RMS over ten held-out board placements with the above J1 corrections |
| December 21 head registration, raw J1 approximately −19.83° and +14.30° | 26.99 mm wrist-to-wrist centre RMS. The head cross-validation error of 1.42 mm is relative to the wrist midpoint. |

Neither result measures the current scene's calibration error. Validate a changed rig with new shared board placements. In an object run, projected silhouette agreement measures a combination of registration, segmentation, occlusion and geometry errors.

### Import raw sensor packets

```bash
scene-reconstruct --packets /path/to/recording --capture-only
scene-reconstruct --packets /path/to/recording
```

Provide `state.json` following [the raw feedback example](examples/realman/state.json) and `cameras/{left_wrist,right_wrist,head}/` with `camera.json`, `rgb.png` and `depth.png` per camera. Use each sender's actual metadata in the format of `cameras.streams` in the rig. When present, `frame.json` supplies identity, sequence and sender time. Without timestamps, the recorder must ensure synchronization. The first command converts the recording and prints its case directory. The second runs the full pipeline. If both arm records include `state.pose`, the native poses take precedence. Omit both poses for joint-only FK. For a previously calibrated input, `--case` keeps its own transforms.

## Semantic decisions and reproducibility

The hierarchy reads the [Visual reader rules](wrist_reconstruction/hierarchy/WORKFLOW.md#visual-reader) directly. These govern owner identity, material, openings, representation, interfaces and per-camera visibility. A physically connected owner may have a compound representation. The [handoff schema](wrist_reconstruction/hierarchy/handoff.schema.json) and the [scene schema](wrist_reconstruction/scene.schema.json) describe the records. The reader sees RGB views and a task. Numerical workers estimate metric dimensions and score the resulting geometry. Inspect `hierarchy/proposals.json` before attributing a missing part to the fit.

The [three-camera command profile](scene_cli/three_camera.yaml) applies medium reasoning, a 420-second reader timeout and Stage 03 CGAL wrapping over [parameters.yaml](wrist_reconstruction/parameters.yaml). Matching requests may reuse the semantic cache. For a controlled comparison, keep the same input and saved proposals and run `wrist-audit "$PREVIOUS_RUN" --case "$CASE_DIR"`. Run `python -m unittest discover -s tests` for offline regression tests.

### What runs in each stage

The [workflow instructions](wrist_reconstruction/hierarchy/WORKFLOW.md) and the [versioned handoffs](#hierarchical-search-for-an-unfamiliar-scene) carry the decisions forward. Each owner represents one physical object. A single owner may have multiple geometric parts or movable joints.

| Stage | Decision and evidence | What stays fixed |
|---|---|---|
| 00 · Inventory | One visual interpretation across the available RGB views identifies owners, material design, representation, prompts, openings and any interfaces. | Capture, camera transforms, IDs and declared attributes |
| 01 · Visible regions | MobileSAM supplies whole-object masks. Numerical workers fit visible regions using calibrated projections and available depth. One camera region may correspond to several regions in another view. | Original masks remain available independently of local crops. |
| 02 · Object assembly | Workers compare ownership and composition, or construct the named parts and declared joints. A second local segmentation round is available for unresolved regions. | One owner per assigned patch. Each new round has a separate record. |
| 02.05 · Optional repair | For an eligible obstructed opening, compare changes to the responsible part with the assembled incumbent. | One bounded pass, no new visual call and no return to segmentation. |
| 03 · Completion | Choose completion per eligible owner, compare whole-mask and part-based geometry, test eligible CGAL alternatives and resolve competing material. | Observed and inferred geometry remain distinguishable. Protected topology must survive. |
| 04 · Export | Read back PLYs, reproject all objects together, check admission and pairwise overlap, then publish the primary manifest. | A failed owner retains its record. Its peers can still export. |
| Optional recovery | Attempt missing material once for the run. | Separate inspection outputs preserve the primary scores, meshes and planning decision. |

The six part strategies, six ownership strategies and up to thirteen completion strategies are numerical candidates. The four-job concurrency cap limits simultaneous work. These budgets do not multiply Codex calls. A cached or explicitly frozen interpretation avoids a new initial reader request. Only explicit `--semantics` also guarantees offline terminal recovery.

## Reconstruct a new capture

Supply a case with the same `scene.json` and `cameras/{left_wrist,right_wrist}/` packet format as the example, including color-aligned depth and rectified color intrinsics. Both wrists and the optional head share the left wrist’s working margins of 3 pixels for registration and 9 mm for depth. These settings affect reconstruction and leave camera calibration and depth presets unchanged. Each transform maps camera optical coordinates into the capture frame. Mount and hand–eye corrections are already embodied in those supplied transforms.

```bash
wrist-reconstruct path/to/case output/new_scene \
  --instruction 'Identify and reconstruct the objects needed for this task' \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

With a fresh instruction the semantic step uses a signed-in Codex CLI and passes all active images in one request. It chooses the corresponding instances, prompts, ranked families, per-object depth source, solid/hollow topology and visible landmarks. The response is cached by image content, capture, transforms, prompt and model. A replay uses the capture-bound `semantics.json` and any associated `topology.json`. New model responses can differ; frozen decisions and the same numerical environment support reproducible comparison.

### Three cameras

For an optional separate checkerboard registration in HARBOR_DOCK, run `robot_calibrate compare --include-head` in the capture environment. Press **S** or **Enter** for each shared checkerboard placement. Keep the rig stationary, replace the board with objects and press **O**. Press **Q** to finish. Use the resulting `scene_NNN` folder as the case directory. The capture tool supplies data only. Standalone reconstruction has no dependency on the robot service or teleoperation repository.

```bash
wrist-reconstruct "$CASE_DIR" output/new_three_view_scene \
  --with-head --hierarchical --stage03-wrap \
  --instruction 'Reconstruct the movable objects for grasping and pouring. Preserve usable openings. Exclude the table and background.' \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

A metric `transforms.head` activates the third packet automatically. `--with-head` requires it. Each camera contributes its own rectified RGB, aligned 16-bit depth, intrinsics, depth scale, serial and optical-to-platform transform. Use a single static scene. Capture-specific `visibility_margins.json` files remain measurement records. To use one instead of the shared defaults, pass `--visibility-margins CASE/visibility_margins.json`. This takes precedence over `--config`. Frozen profiles keep their original settings. A head pose derived from a stationary checkerboard applies only at that mount and pose. Re-register after movement or mount adjustment. A single placement can estimate the transform but cannot independently validate it.

The camera order is left wrist, right wrist, head (source indices 0, 1, 2). The reader records visibility per object per camera. MobileSAM and depth processing use each localized view. A missing mask carries no evidence of empty space. Cross-projection tests use every other localized camera. E6 fits and audits every camera with a localized mask. Straight seeds use all projected extents. Swept and sparse seeds try every usable camera pair and choose the proposal with the highest mean visible mask IoU across all localized views. Worst-view IoU breaks ties, followed by camera order. Joint fitting uses every silhouette, including views without a usable medial branch. A third view can contribute to endpoint triangulation and straight-axis estimation. Two-view tip annotations still refer to the wrists. Three-view annotations append the head pixel for each end. Named parts can triangulate all three rays. Metric samples, part association, candidate grading, opening evidence, scene completion and final PLY checks use all applicable cameras. The historical filenames `01_cross_wrist.png` and `11_scene_wrist_check.png` include the head for three-camera runs.

A residual compound with an observed opening needs a connected exterior before shelling. If both the fitted patch surface and the retained envelope fail material construction, the hierarchy refits the configured analytic body families to all localized masks, raw-supported samples and mouth observations. It tests each configured scale with the ordinary shell constructor and orders valid material by the existing composition loss. The first minimum wins. Named parts and joints stay on their original route. The report records the failed exteriors, each trial, its grades and `material_recovery.simplified_exterior`. This body approximation can miss fine protrusions even when the opening passes. Mesh export alone does not establish physical clearance or pouring accuracy.

For a hierarchical numerical replay pass `--semantics <run>/hierarchy/proposals.json` in place of the instruction. To verify the original packets, transforms, handoffs and rendered material, run `python -m wrist_reconstruction.hierarchy.audit <run> --case "$CASE_DIR"`. A partial export keeps its primary files. Interrupted runs retain diagnostics when available. The low-level command uses its own base defaults. Add `--config scene_cli/three_camera.yaml` to use the same medium reasoning, reader timeout, model discovery and wrapping defaults as `scene-reconstruct`.

### Hierarchical search for an unfamiliar scene

Add `--hierarchical` to the new-capture command above. The initial reader request includes all active RGB images and the task. It can identify separate physical anchors inside a shared foreground mask, and leave the other visible patches unassigned. The numerical search works in native camera coordinates and the common metric frame. The default profile tests six visible geometries per patch, six ownership/composition proposals per candidate object and up to thirteen completion policies per eligible owner. The cap of four concurrent numerical jobs is independent of those budgets. Hollow and articulated candidates also use the existing material constructors.

| Handoff in `hierarchy/` | Consumed information |
|---|---|
| `00_input.json` | Physical inventory, original proposal, immutable object attributes, capture and calibration identities, settings and model fingerprints. |
| `01_parts_rN.json` | Crop bounds and mask origin, per-worker reward terms, retained geometry references or an unsupported outcome. The paired `parts_rN.npz` stores visible cells and candidate envelopes once. |
| `02_objects_rN.json` | Candidate assignments and rewards, one exclusive owner for every patch, and the decision to continue or retry specific local masks. The round number in each geometry ID identifies the segmentation used. |
| `02_05_repair.json` (opt-in) | One decision per owner. The paired exterior and material advance together. Inspect `hierarchy/repair/state.json` for measurements and `02_05_assembly_repair.png` for compared projections. |
| `03_scene.json` | Per-owner candidates in `decision.by_owner`, their scores and selected methods, and distinct visible and inferred cell layers in `cells.npz`. Admitted shell and articulated templates are named explicitly. |
| `04_export.json` | One result per physical owner, including its material reference, grasp-planning eligibility and any failed admission checks. `pair_checks` records pairwise contact or overlap of exported meshes. The wrist check grades the actual exported meshes with shared depth ordering. |

To audit a saved run, use `wrist-audit path/to/run --case path/to/capture`. The audit checks the frozen configuration, recomputes part, object and scene rewards, verifies retained geometry fingerprints, and replays the exclusive part assignment, local repair decision and exact tie rules. To replay it, pass its `hierarchy/proposals.json` to `--semantics`, its saved profile to `--config`, and the same model weights. Supply a fresh output directory. `wrist-audit first_run --compare second_run` checks the handoffs, scores, ownership, wrist verification and individual mesh hashes. Timing is excluded. `python -m wrist_reconstruction.hierarchy.audit` is the equivalent module entry point.

The hierarchy validates expanded identities before caching the visual reply. Its default audit admits a scene for planning only when every owner has a verified material mesh that satisfies its declared topology, representation and connectivity. Exit 2 keeps the checked primary results. Missing owners are eligible for a separate, bounded inspection pass. Its meshes cannot promote a primary failure to planning. Use `wrist-audit path/to/run --inspection` to inspect either set of diagnostic handoffs once an export receipt exists.

A missing object mask skips silhouette scoring in that wrist. Its raw range image still contributes negative evidence on in-frame rays with coherent sensor depth. Material in front of the nearest credible return conflicts with measured free space. A separately identified surface can exclude material at the same depth. A closer occluder can hide the target. Missing returns and off-camera points carry no depth vote. These tests reuse the existing neighbourhood support and registration margins. They add no depth-completion inference.

### How the three cameras contribute to completion

The initial MobileSAM masks belong to physical owners. The hierarchy freezes those masks in `masks.npz`. Local part masks and one optional crop refinement can never overwrite them. For each owner with at least two localized cameras, calibrated viewing rays define an independent metric hypothesis. Its strict and registered cell sets are stored in `hierarchy/cells.npz` and indexed by camera and digest in `03_scene.json` under `decision.whole_evidence`. A missing interval is recorded in `whole_failures`. A camera without a silhouette still supplies measured free-space and foreign-material checks. Explicit parts, joints, single-family fits and hollow designs keep their own constructors.

The automatic subdivision projects shared 3D samples into each camera's watershed regions. Every region votes for the strongest supported counterpart in each other view. Several regions can vote for the same region. Connected sets of correspondences produce one crop per participating camera, with the contributing region indices recorded in `01_parts_r1.json`. An unmatched piece stays in its source view. If there are no shared samples, the previous calibrated centroid matcher provides a bounded fallback. Ambiguous overlaps can still merge subdivisions. Named outlines take precedence.

For residual geometry, Stage 03 compares the eight part-based strategies with five alternatives from the frozen masks. `whole_mask` uses strict silhouette support, `whole_band` includes the camera registration band, and `whole_join` and `whole_occlusion_join` try supported continuity for solid rigid bodies, with the latter admitting compatible occlusion evidence. The join candidates use the existing metric path cost. `whole_body` offers the largest face-connected strict component separately, so joining a detached speck has to earn its improvement against all original masks. The complete support stays in the candidate bank. They can fill enclosed voids in a declared solid while leaving open tunnels and reserved peer cells alone. Camera-facing samples and inferred material have distinct provenance. Neither layer establishes ground-truth dimensions.

Each owner is graded against the same frozen peers in its original cameras. One connected body ranks first when continuity is required. Then the highest weighted reward wins, with YAML order resolving ties. The structure cost averages fragmentation and the fraction of the object's strictly supported volume left empty. The hidden-volume cost measures the inferred fraction outside that support. With no independent support the grader uses fragmentation and the entire inferred fraction. `hierarchy.scene_reward` controls the weights. The mixed scene resolves contested cells once before any remaining connectivity repair. Export checks the actual PLYs together in each camera and tests for pairwise intersections or containment. A contact flag requires interpretation because surface contact can be intentional.

The three-camera CLI enables the 6× CGAL trial. For continuous solids with a connected mesh, including fitted single solids, one complete wrap competes against the incumbent. Named part interfaces, hollow objects and articulated designs retain their topology. The scale is `hierarchy.wrap_bridge.alpha_pitches` times the scene voxel pitch. The grader compares silhouettes, depth, surface area, evidence for inferred volume, peer interference and opening access. The original mesh wins a tie. A wrap cannot replace protected hollow or articulated geometry. The receipt and both alternatives' scores are in `wrap_bridges.surfaces`. The existing local bridge search handles disconnected fragments and eligible fixed interfaces. Numerical failures keep their incumbent. No completion strategy can call the visual reader or trigger another search round.

With the lower-level `wrist-reconstruct` command, add `--stage03-wrap` to `--hierarchical` to enable these alternatives. The installer already includes CGAL. The [trial archive](../archive/outputs/standalone_compound_trials/README.md) contains the depth comparisons, scale sweeps and earlier grading policies.

### How to read the candidate scores

A row in `02_parts_candidates.png` is one 3D assembly projected into all available cameras. The asterisk identifies the chosen assembly. The columns show visible mask intersection over union (IoU), with 1 indicating exact overlap. You cannot select the left view from one row and the head view from another and still have a single physical mesh.

For [named assemblies](docs/stage_02/README.md), read `report.json` under `objects.<id>.assembly_trials`. Each scored label has a `rank`. The [selector](wrist_reconstruction/assembly/workflow.py) compares these fields in order, preferring the smaller value at the first difference.

1. Presence of an opening conflict. A clear opening wins.
2. Connected material group count when continuity is required. Other assemblies use zero for this field.
3. Number of unresolved joins.
4. Combined evidence loss across the cameras and observed parts. An exact tie retains the first candidate.

The [whole-object loss](wrist_reconstruction/assembly/evidence.py) averages per-camera costs. Missing and excess pixels and weighted conflicts with measured free space or other material are normalized by observed mask area. The grader adds weighted local depth disagreement and any structure cost. The [local part loss](wrist_reconstruction/assembly/part_bank.py) averages `1 − worst available IoU` over parts with witnesses. With the default `hierarchy.object_reward.mask = 1` the two losses have equal weight. If no parts have local evidence, only the whole-object loss contributes. Look at `depth_order`, `part_wrist_iou` and `part_candidates` to reproduce the decision.

A December 23 coffee-pot comparison illustrates the difference. Both candidates had a clear opening, one connected group and zero unresolved joins.

| Assembly label | Left IoU ↑ | Right IoU ↑ | Head IoU ↑ | Combined loss ↓ |
|---|---:|---:|---:|---:|
| **`assembly/scale_1`** | 0.791 | 0.856 | 0.832 | **0.401965** |
| `assembly/material_1` | 0.813 | 0.831 | 0.824 | 0.402729 |

The second assembly explains more of the left image. The first fits the other two views better and wins narrowly on combined loss. The difference provides no physical accuracy guarantee. The separate `02d_hierarchical_scores.png` displays rewards for numerical strategies, where a larger reward wins within a comparable group. Inspect `11_scene_wrist_check.png` for the final exported geometry after completion and scene occlusion.

## Scene contract and stage ownership

| Order | Owner | Reads → writes |
|---|---|---|
| 1 | Semantic reader | Frozen RGB views and task → `semantics.json`. One physical ID, task roles, shape shortlist and design per object. Each camera supplies localized native-image prompts with visibility, or explicitly records occlusion or out-of-view. |
| 2 | Observation | Frozen prompts and RGB-D → instance masks and wrist-tagged metric samples. A missing return removes that measurement. Every surviving raw-supported sample remains available even when no neighboring triangle survives. |
| 3 | Candidate workers | Shared masks and samples → independent family seeds, fitted shapes and reviewed shapes. A shape prior supplies continuity through an observation gap. Optimization keeps each candidate in its proposed family. Stereo can seed a shape with sparse depth when corresponding mask centerlines triangulate. |
| 4 | Grader and material builder | Candidates and the original full scene → ranked candidates, then the first material satisfying its design per object. Optional selected physical-contact refinement runs on that material. Final material overlap is recorded separately. |
| 5 | Export | Material archive → individual PLYs in the capture frame, `objects/*.json`, and `scene.json`. Each identified ID receives a row. Publish valid peers and record missing material. A separate inspection branch can recover missing owners once. |

**Model the geometry needed for the action.** Use `solid` for occupied exterior geometry, including obstacles where an opening has no operational relevance. Use `open_hollow` when the action depends on an opening. Record its task use and at least one native-image interior pixel for each declared entrance. `sealed_hollow` needs all three pieces of evidence: a task consequence of the cavity, the construction that implies an interior, and a visible closure cue localized to the object in a named wrist. These are three required predicates, not a learned probability. The cavity remains a semantic inference. Historical annotations retain their documented origin. A legacy hollow with an empty opening list needs an explicit sealed decision to replay.

The [scene and entity schema](wrist_reconstruction/scene.schema.json) defines the manifest and its linked object records. A localized wrist entry is `[visibility, mask pixels, pixels with positive raw depth]`; an absent view stores one visibility value. A positive return may hit the background through a transparent wall. The annotation pointer resolves the original box, clicks, design evidence and family shortlist. `report.json` owns grades and numerical diagnostics. The scene stores each capture-time optical-to-platform transform once. All exported geometry uses metres in that frame. An occupancy reservation is tracked separately when no admissible material exists. A complete inventory establishes material availability; use the visibility, depth evidence and fit verdict when evaluating contact geometry.

### Numbered reconstruction outputs

Open `00_REVIEW.md` in the run folder. Optional stages only appear when generated. Use its order when reviewing a run. Compare the exterior in 04–05 with the sections in 07 and final material in 09–10 when checking a hollow object.

| Stage | Visual |
|---|---|
| 01 | `01_cross_wrist.png` overlays the observed points and original masks. |
| 02 | `02_candidates.png` grades whole-object families, `02_parts_candidates.png` grades the projected union of an assembly, `02_compound_depth.png` shows native wrist depth evidence, and `02_coverage.png` shows single-fit coverage when requested. |
| 02.05 | `02_05_assembly_repair.png` compares an eligible blocked opening with the proposed local correction when one was evaluated. |
| 02a–02d | `02a_part_crops.png` shows the calibrated source region in white and local segmentation in green. `02b_object_associations.png` and `02c_visible_composition.png` show ownership and visible-only material. `02d_hierarchical_scores.png` includes a separate completion row for each residual owner. |
| 03a | `03a_local_wrap_bridges.png` compares the incumbent, CGAL envelope, local additions when relevant and selected geometry. |
| 03–05 | `03_exterior_wrist_fit.png`, `04_exterior_scene.png` and `05_exterior_meshes.png` show the selected exterior before shelling. |
| 06–08 | `06_openings.png`, `07_sections.png` and `08_contacts.png` show the applicable opening, material and contact checks. |
| 09–10 | `09_exported_scene.png` and `10_exported_meshes.png` show exported material together and individually. The short names `scene.png` and `meshes.png` point here. |
| 11 | `11_scene_wrist_check.png` shows the exported meshes reprojected together in the original cameras. Recovery visuals 12–14 are separate inspection outputs. |

### Compound and articulated geometry

[Stage 02 named-part search](docs/stage_02/README.md) runs automatically for declared assemblies. The numerical fit shares the grader’s occlusion evidence and keeps alternatives until their material has been built and scored. Inspect `report.json` under `objects.<id>.assembly_trials.part_candidates` for the individual outcomes. The optional Stage 02.05 operates on an already assembled candidate.

For a named part with an opening, the geometric fit checks the reader's approximate outward direction against the calibrated rays through the annotated pixels. If at least two cameras mark the opening and every marked ray sees the reverse side, it tests the opposite sign. The proposal stays unchanged. See `assembly_trials.opening_orientation` in `report.json` for the directions and ray dot products. If the exterior misses the rim at every configured scale, the bounded rim fit can supply a candidate. Its final geometry must pass cap localization, including when the solver reaches its iteration limit.

The assembled check uses the first triangle hit along each camera ray. `topology/report.json` records `assembled_gap_px` for each marked view. A fully obscured mouth fails that candidate. An opening that remains visible but has a marker obstructed beyond the configured tolerance can be retained for inspection in hierarchical mode. An unobstructed candidate ranks ahead of it. Check `admission_issues` for `opening_landmark_obstructed` and `unsupported_joint` before using a mesh. Inspection results are excluded from planning.

Before fitting, the scene reader gives each independently movable item its own ID and chooses its material design and connectivity. A vase can be both `open_hollow` and `continuous`. Flowers placed in it have their own IDs. A `continuous` instance can be fitted from several fixed pieces. An `articulated` instance needs named links and at least one revolute or prismatic joint. The existing per-object reason records the visible or functional cue. New semantic records use `wrist_observations_v2`. Archived v1 records replay with their original decisions.

The ordinary shape shortlist, fitted sweeps and shelling still serve simple objects. For a fixed compound, the reader can request `"assembly": {"mode": "residual_compound"}` or name parts and their interfaces when a mechanism or a part-specific cavity needs localization.

1. **Establish the evidence.** Project the target and neighboring instance masks with the frozen camera calibration. The per-wrist lateral band comes from the capture's registration controls. Optical depth, focal length, local raw-depth agreement and the axial margin determine the metric tests. A foreground label hides a proposed point only when a reliable nearer return establishes depth order. A farther return can contradict a point in free space. A missing return in a labeled foreground region can preserve a locally measured point from the other wrist. It supplies no independent evidence for extending that point behind the foreground.
2. **Fit the rigid compound.** Intersect the calibrated viewing bounds and include supported metric samples. At increasing grid resolutions, compare ellipsoids, cylinders, boxes and local implicit patches derived from the observations. Unexplained or excess regions propose additions, subtractions, refits, removals and merges. Nearby image bins shortlist alternatives. Finalists are evaluated in parallel by intersecting the mesh with original-resolution camera rays in the localized views. The score combines missing mask area, exterior area beyond registration uncertainty, measured free-space/foreign-surface conflicts, raw-depth disagreement and a complexity penalty. An accepted edit preserves previously supported raw rays and mask coverage within registration uncertainty. The profile's `composition` section names the search budgets and dimensionless weights. The log records the selected field operations, metric parameters, grid origin and pitch.
3. **Enforce the chosen connectivity during selection.** For a continuous assembly, fit the declared fixed interfaces and test candidate positions and sections for intervening axial members. Compare compatible candidates first by physically connected material groups, then unresolved fixed interfaces, then wrist evidence score. For a residual compound, offer local additions within the registration band that link existing regions of that instance. Check candidate changes against both original views, supported raw depth and free space. For an explicitly fixed link, an overlap with another instance that lacks usable depth can remain an inferred join when those same 3D points reproject within the opposite wrist’s target band. The trial log records that pixel count separately. Movable joints retain independent link poses. Each opening belongs to exactly one part.
4. **Export and inspect.** The object record carries the expected connectivity, its validation result and, for continuous objects, the number of connected material groups. Two touching or overlapping closed parts can form one material group with independent triangle indices. Interrupted evidence can leave unresolved interfaces and a partial mesh. Every independently identified item has its own record. `02_compound_depth.png` overlays the fitted material, depth-ordered occlusion and contradicted rays on both original wrists. `09_exported_scene.png` and `10_exported_meshes.png` show the material read back from disk. Each compound object links to two compact evidence codes per exported vertex in `compound_evidence.npz`. Rows follow the PLY vertex order. The archive's `wrists` and `bits` entries define the column order and bit flags. A compatible raw return labels the sampled ray. Hidden faces and the space between separated observations remain shape estimates.

For an offline comparison restricted to selected targets, a saved wrist annotation may refer to a capture-local foreground PNG via `occlusion_mask`. The observation stage stores the verified mask with the wrist packet in `masks.npz` for later fitting and review. A normal multi-object scene uses the other segmented instances directly.

A material depth pixel must lie inside the original instance mask and have stable raw depth consistent with the first visible surface of the accepted mesh along its calibrated camera ray. Through an opening this surface can be an interior wall or floor. Explicitly occluded pixels, missing depth and incompatible returns supply no material-depth constraint. The complete silhouette still contributes to exterior scoring. The per-wrist support masks in `topology/material_support.npz` index the original images. `topology/report.json` records the counts and the source of the wall thickness. Contact refinement consumes only these supported raw samples. A mismatch can indicate registration error, model error or a sensor return through a surface.

The reference uses raw banana depth and masked PriorDA for both beakers. Its left beaker uses a 1.50 mm thickness inferred from resolution. The right uses a 3.83 mm estimate from annotated rim edges. Both assume uniform wall and floor thickness. All three archived exteriors carry a failed two-view coverage verdict. The output preserves those verdicts alongside the exported meshes.

## Optional physical-contact skill

Select [explain-physical-contact](wrist_reconstruction/skills/geometry/explain-physical-contact/SKILL.md) when a task depends on a physically grounded contact. A stationary part bridging two supports can justify checking two distinct sites. Silhouettes crossing in an image, by themselves, leave the pair unselected. The ordinary semantic request and nominal reconstruction require no contact decisions.

Run the selected tool against a saved nominal result using a [capture-bound decision](examples/task_00031/contacts.json). It reuses the masks, metric samples, fitted geometry and material shells. Each newly generated fit report includes compact controls for the other shape families already admitted during fitting. Older nominal runs support the saved winning family.

```bash
case_dir=examples/task_00031
wrist-refine-contact "$case_dir" output/reference "$case_dir/contacts.json" output/contact_material
```

For a fresh instruction, add `--infer-contacts` to let Astra apply the skill in the existing two-wrist request. It returns one scene-level list containing only physically justified pairs. An empty list skips the numerical tool. The resulting `semantics.json` can replay this decision. Alternatively, supplying `--relations "$case_dir/contacts.json"` to `wrist-reconstruct` selects the same skill before publishing the material. Historical embedded relations in a semantic replay do not activate it. A reviewed decision binds the physical observation and its task consequence to the capture. Older decision files that supply only a task reason need the physical basis and observation before use.

Inspect the nominal `wrists.png`, then `contacts.png` and `scene.png` in the selected material directory (under `topology/` for the integrated command). Its `report.json` records the target sites (`xyz_m`), nearest subject sites (`subject_xyz_m`) and their gaps. The skill uses the effective numerical profile's `relations` section. A retained outcome preserves the nominal material with its unexplained gap.

## Local depth confidence

The [depth evidence check](wrist_reconstruction/exterior/depth_evidence.py) projects each measured training cell into every camera with a mask for that owner. A view contributes one vote when the projected location has stable masked raw depth and the difference from predicted optical depth is within `observation.cross_wrist_agreement_mm`. At least two cameras must agree. In a three-camera run, the head can corroborate either wrist. A single missing reading does not invalidate agreement between the other two. The label expresses evidence available to this rig and does not establish a sensor error. Shape proposals and initialization use their original inputs.

`fit.uncorroborated_depth_weight` sets the contribution of the remaining raw cells from 0 to 1. Corroborated cells carry weight 1. Exterior and uncovered-contour silhouette costs remain active in localized views. The default `fit.depth_normalization: weight_sum` divides the robust weighted loss by total weight. Equal positive weights cancel. With `sample_count`, each cell contributes its weighted loss divided by the original sample count, so a uniformly weak observation has less influence on the shape. S0 uses 1, S1 uses 0.5 and S2 uses 0.1 with `weight_sum`. To test the effect of confidence on total depth influence, use the same weights with `sample_count`.

`fit.corroborated_surface_bound_mm` accepts a separately calibrated point-to-surface tolerance. When supplied, the solver constrains sampled corroborated training cells, checks the entire corroborated training set, and audits the selected exterior and any accepted contact correction against its triangles. The default is null. The stereo-agreement threshold classifies evidence and is not a calibrated bound on physical surface position.

`fit.completion_prior_weight` independently enables a soft PriorDA surface cost. Only voxels with completed depth that pass the multi-view mask and free-space checks enter this cost. Measured voxels, including holdouts, are excluded. The default of zero preserves the reference observation path. Use the same setting through observation and fitting. The per-object `depth_evidence` in the fit report records corroborated, total and completion-prior cell counts.

### Range-dependent raw depth support

Use `--depth-uncertainty profile.json` to test distance-dependent support with the original equal fit weights. The measured profile for these two wrist serials is [opaque_table_profile.json](examples/depth_uncertainty/opaque_table_profile.json). To fit it again from the marked opaque planar regions in archived RGB-D packets, run the following command from the standalone directory.

```bash
python examples/calibrate_depth_planes.py examples/depth_uncertainty/opaque_planes.json profile.json \
  --root "$CALIBRATION_TASKS" --tile-px 8 --k 3
```

The calibration fits an inverse-depth plane to alternating image tiles and measures residuals on the other tiles. Five training captures give each wrist its own range-squared noise coefficient. Three separate captures test the band. The profile also reports signed cross-wrist differences on overlapping, marked table pixels using the recorded camera transforms. These differences include registration, incidence angle and depth errors. They cannot identify which wrist contributes the bias.

In the experimental reconstruction the raw-depth gate for a completion is `k × σ(raw Z)`. Neighbor votes use the two raw variances in quadrature. This treats neighboring errors as independent for the vote. The fitted curve describes axial scatter on opaque planes. It supplies neither a distribution for PriorDA predictions nor a way to identify background returns through transparent material. Out-of-calibration ranges use the configured fixed raw gate. Omitting the option selects the original reconstruction. The active profile is saved with each experiment. Material attribution uses the per-wrist depth gate within its measured range and `observation.material_depth_agreement_mm` elsewhere. The fallback is an engineering tolerance. Silhouette and rim tests use their own settings.

### Parallel selection against the original masks

The default pool shares segmentation and point acquisition. Candidate workers fit with full-scene occlusion and with the target isolated. Both compete against the **same full-scene observation**. The calibrated support policy participates when supplied with `--depth-uncertainty`. Configure sources, contexts and concurrency in `worker_pool`. `--single-fit` selects the older single-fitting path.

In hierarchical runs the exterior stage compares two sources of geometry. One uses cross-sections of the winning visible part envelopes. The other fits the shortlisted families from the original mask axes and depth. Both are graded against the same original camera observations. The visible-cell mesh is shown as an observation reference. A material-compatible predecessor is saved in `hierarchy/exterior_incumbents.npz` and remains selected until another candidate improves its primary reward. Ties within a source use worse-wrist overlap, common held-out depth, then configured order. Identical meshes share a projection. Named assemblies also compare retained-part, observation-based and mixed-part fits.

The exterior reward uses mean per-camera mask IoU times the fraction of visible pixels clear of measured free-space conflict. It subtracts `hierarchy.exterior_boundary_weight` times the mean unsupported outline fraction. The same outline cost contributes to whole-material assembly grading. Each localized view measures the lengths and separation of visible boundaries in focal-length-normalized image coordinates. Excess separation increases the cost continuously beyond the camera's sampling uncertainty. When paired registration controls are present, their measured error also contributes to uncertainty. The report records which source applied. Image borders and boundaries introduced by a measured occluder contribute no outline cost. The score uses each object's observed perimeter as its length scale. Its inputs are silhouettes and camera measurements, so changing a primitive's name or subdividing its triangles leaves the score unchanged when the projection is identical. The term cannot distinguish meshes whose silhouettes match in all localized views. Depth, topology and connectivity keep their existing roles.

Set `hierarchy.exterior_boundary_weight: 0` for the retained-geometry control. The dimensionless weight of one is an experimental choice. Setting `hierarchy.compare_retained_exterior: false` selects the preceding exterior search. Per-wrist overlap on these images measures consistency with the reconstruction inputs. Independent observations are needed to establish physical accuracy.

In the task_00031 topology-required replay, both materials passed the one-opening shell check. The right wrist supplied zero raw-depth pixels consistent with the accepted material for either beaker. The inferred walls and cavity dimensions therefore lack independent right-wrist depth validation. The requested banana-to-rim support relation remained unresolved. Silhouette overlap and a connected cavity measure image agreement and mesh topology. Physical dimensions and contact require independent evidence.

## December 10 reference and comparison protocol

This historical two-wrist experiment used frozen semantic annotations on a separate December 10 capture. The input and run directory are local to the recording workstation. The bundled example below is a different recording. The numerical fit keeps measured points when incident triangles disappear, retains seeds before optimization, and compares scene-aware and isolated-object candidates against both original silhouettes. Material admission distinguishes solid, open hollow and evidenced sealed hollow. The exporter reads back each PLY and reconciles the material IDs with the semantic inventory.

| Object | Selected candidate | Left / right mask IoU |
|---|---|---|
| Banana | Isolated-object reviewed sweep | 0.907 / 0.917 |
| Large beaker | Full-scene cylinder seed with one opening | 0.927 / 0.939 |
| Small beaker | Isolated-object tapered fit with one opening | 0.976 / 0.949 |

All three material meshes were byte-identical across two replays. The strict exterior coverage verdict remained unmet for all three. New-capture comparisons use fresh wrist RGB-D packets, contemporaneous arm poses, the same numerical profile and an image-level instruction. Use the per-wrist silhouette scores and the material sections to compare runs. A new pose of familiar objects tests placement sensitivity. New object shapes also test the supported family library.

## Current results and limitations

The December 10 two-wrist comparison exported all three objects in each familiar scene and seven connected objects in the compound scene. See the [two-view archive index](../archive/outputs/standalone_two_view/README.md) and [trial index](../archive/outputs/standalone_compound_trials/README.md) for historical context. The private capture directories are excluded from the checkout.

In a December 23 three-camera replay with ten declared objects, seven passed the primary material checks, two retained partial material, and one needed a separate inspection mesh. Seven connected solids competed against full CGAL wraps. The incumbents won all seven comparisons. This example illustrates why a visible mesh, a connected mesh and an admitted object are separate claims. Results depend on the captured scene and visual decisions.

Use [the ordered diagnostics](#numbered-reconstruction-outputs) to check views, openings and inferred regions. Review the [limitations](MESH_COMPLETENESS_AUDIT.md) before treating a reconstruction as task geometry. A good projection alone cannot establish physical wall thickness, a hidden contact or a reliable grasp.

## Run statistics

From the standalone directory, `python trials/profile_run.py run CASE OUTPUT [usual reconstruction options]` runs the same workflow and saves `12_run_statistics.json` alongside the ordered review, including in retained failure diagnostics. The report attributes the CLI token count to the visual request and records wall time for the numerical stages. Nested timers include overlapping exterior workers. To summarize a past run, use `python trials/profile_run.py summarize RUN_OR_DIAGNOSTICS MATCHING_CLI_LOG` with that invocation's combined stdout and stderr.

## Parameters and provenance

[parameters.yaml](wrist_reconstruction/parameters.yaml) contains the observation, candidate-selection, optimizer, axis, silhouette, endpoint-review, shell and runtime settings. Use `wrist-reconstruct --config experiment.yaml` to override individual fields. The high-level `scene-reconstruct` command loads [three_camera.yaml](scene_cli/three_camera.yaml) on top of the defaults and has no `--config` option. For example, `coverage: {refit_order: []}` reviews the initial exterior with zero refit attempts. Each run links to its effective profile under the output's sibling `profiles/` directory. Camera calibration, instance annotations and per-capture visibility measurements stay with the input capture. Model architecture constants, arithmetic safeguards, unit conversions and display styling remain in their corresponding implementations.

The extraction copies active code from scene_reconstruction revision `3e2c2ee3c83e4bcbdfeee02fa949f699564d736b`. The two-view workflow supplies the stage order. E8.1 and its ranked-shape, stereo-centerline and straight-profile routines supply fitting. The original observation, depth, segmentation and PCL routines supply the metric samples. The topology routines supply rim measurement, aperture localization, shelling and fallback behaviour. The changes here consolidate entry points and profiles, redirect imports, rename the native binding, and remove alternative mesher dispatch and unused experiment branches. Former literals for axis validation, curve sampling, regularization and shell working-grid padding/batch size retain their source values in the profile. The package has its own semantic cache and native build. External model weights are shared separately.

## Environment and troubleshooting

The CPU installer selects Python 3.10, PyTorch 2.2.2+cpu, torchvision 0.17.2+cpu, torch-cluster 1.6.3+pt22cpu, NumPy 1.25.2, SciPy 1.10.1 and scikit-image 0.22.0. PyVista 0.44.2 and VTK 9.3.1 provide mesh operations and rendering. The default three-camera workflow includes CGAL 6.0.1.post202410241521 for wrapping and robotic-arm 1.1.6 for live acquisition. CPU execution uses the double-global PriorDA alignment by default.

| Symptom | Action |
|---|---|
| Command unavailable | Activate the checkout's environment and check `command -v scene-reconstruct`. Use `python -m pip check` in that environment. |
| Missing `_wrist_pcl` or CMake errors | Install the development packages above and rerun `./install.sh` from the standalone directory. |
| Missing `prior_depth_anything.depth_anything_v2.util` | Use the current `./install.sh` to install the complete pinned source. Test with `python -c 'from prior_depth_anything import PriorDepthAnything'`. |
| Checkpoints missing or incomplete | Run `python -m scene_cli.weights`. Check custom weight paths and any Hub login separately. |
| Preview cannot open | Install Tk and use a desktop session or explicitly choose `--no-preview`. |
| Camera packet or fixed-head mismatch | Check live publishers, device serials, measured pose and selected rig. The offline check cannot establish physical alignment. |
| Reader timeout after capture | Reuse the printed input with `--case`. Check `codex login status` and model access. A saved proposal allows offline replay. |
| Inspection result | Read `00_REVIEW.md`, the primary owner records and `hierarchy/04_export.json` when present. Check `recovery/scene.json` separately. |
| No result folder at the expected path | Use the printed workspace and look for a sibling `.failed-*` directory with diagnostics. Capture and argument errors can occur before a result exists. |

For a local regression check, run `python -m unittest discover -s tests` from this directory, followed by the [bundled replay](#replay-the-bundled-capture). The replay exercises checkpoint loading and native mesh construction with actual images. For comparisons across installations, retain the saved profile, semantic proposal, calibration and `python -m pip freeze` output. Library, solver and font differences can change geometry or pixels. The historical Linux parity run used PCL 1.12, NumPy 1.24.4, SciPy 1.8.0, OpenCV 4.11.0, Pillow 9.0.1 and DejaVu Sans.

[MobileSAM source and checkpoint](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights) · [PriorDA source](https://github.com/SpatialVision/Prior-Depth-Anything/tree/8c029cbca669443fe0bbf8dcefb5f91ad531084d) · [PriorDA weights](https://huggingface.co/Rain729/Prior-Depth-Anything)
