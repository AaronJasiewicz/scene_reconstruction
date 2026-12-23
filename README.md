# Scene reconstruction

Turn calibrated RGB-D views into object meshes in metres in a shared robot frame. The default command previews two wrist cameras and a fixed head camera, captures a stationary scene and reconstructs the movable objects near the centre of the work area. It sends no robot motion commands.

The active project lives in [standalone/](standalone/README.md). It includes a RealMan rig snapshot, camera receiver, numerical pipeline and a small two-wrist recording. You can run it without HARBOR_DOCK or XRTeleop.

## Install

Start on Ubuntu 22.04 x86-64 with Python 3.10. The supplied installer builds for CPU.

```bash
sudo apt update
sudo apt install git build-essential cmake python3.10-dev python3.10-venv python3-tk libpcl-dev pybind11-dev
git clone https://github.com/AaronJasiewicz/scene_reconstruction.git
cd scene_reconstruction/standalone
./install.sh
source .venv/bin/activate
python -m scene_cli.weights
```

The last command downloads and verifies three model files. For authenticated downloads, follow [Hugging Face login and weight verification](standalone/README.md#hugging-face-setup-and-weight-verification). The [installation guide](standalone/README.md#installation) lists the native libraries, model dependencies and optional services. Activate the environment again in each new terminal.

## Choose a first run

**Use the example without a robot or Codex account.** From `standalone/`, after the weights are installed, run the [bundled banana and beakers example](standalone/README.md#replay-the-bundled-capture). This exercises segmentation, depth completion, fitting, hollow construction and mesh export with recorded decisions.

```bash
export PRIOR_WEIGHTS="${XDG_CACHE_HOME:-$HOME/.cache}/scene_reconstruction/weights"
export SAM_CHECKPOINT="$PRIOR_WEIGHTS/mobile_sam.pt"
wrist-reconstruct examples/task_00031 output/reference \
  --semantics examples/task_00031/semantics.json \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

**Capture a new scene.** Install and sign in to the [Codex CLI](standalone/README.md#codex-setup) separately. Start the publishers and check the [rig, endpoints and measured head pose](standalone/README.md#calibration-and-kinematics). The supplied calibration is specific to the recorded robot and camera mounts. A fresh interpretation sends RGB images to the configured model.

```bash
codex login
scene-reconstruct --check
scene-reconstruct
```

The check runs locally. In the preview, arrange the objects and remove your hands. Press **Enter** to acquire fresh frames or **Esc** to cancel. For acquisition alone use `scene-reconstruct --capture-only`. The [replay instructions](standalone/README.md#reuse-a-capture) explain how to reuse saved inputs and decisions.

## How a three-camera run works

1. **Identify objects.** The [visual reader](standalone/wrist_reconstruction/hierarchy/WORKFLOW.md#visual-reader) records ownership, material, openings, parts, joints and visibility across cameras.
2. **Fit visible material.** MobileSAM and depth processing supply measurements. Workers compare part hypotheses while retaining the full object masks. Several regions in one camera may correspond to one region in another.
3. **Complete each object.** Numerical ranking compares candidates across views. Eligible connected solids also compete against a CGAL 6× wrap. The optional `--assembly-repair` adds one local comparison before completion.
4. **Verify the scene.** The exporter checks the saved meshes together for projection, topology and overlap. A separate recovery pass can create inspection geometry for missing owners without replacing the original selections.

Open `00_REVIEW.md` in the printed output directory for the ordered images. Read `scene.json` for per-object status and mesh links. A partial result can include usable files alongside blocked objects. Inspection geometry remains separate from planning results. See [outputs and exit codes](standalone/README.md#where-to-look).

## Reference

| Question | Guide |
|---|---|
| Which settings and calibration were used? | [Rig](standalone/scene_cli/realman.json) · [Numerical defaults](standalone/wrist_reconstruction/parameters.yaml) · [Three-camera overrides](standalone/scene_cli/three_camera.yaml) |
| Why did a candidate win? | [Reading the scores](standalone/README.md#how-to-read-the-candidate-scores) · [Part search](standalone/docs/stage_02/README.md) |
| What happens when a part or object fails? | [Stage 02.05](standalone/docs/stage_02_05/README.md) · [Terminal recovery](standalone/docs/terminal_recovery.md) · [Limitations](standalone/MESH_COMPLETENESS_AUDIT.md) |
| How do I reproduce and verify a result? | [Stage handoffs](standalone/README.md#hierarchical-search-for-an-unfamiliar-scene) · [Regression tests](standalone/tests) |
| Where are the earlier experiments? | [Archive](archive/README.md) |

Live inputs, generated runs and model caches stay local. The repository includes the small example and selected historical experiments.
