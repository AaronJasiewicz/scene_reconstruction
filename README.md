# Scene reconstruction

The [standalone pipeline](standalone/README.md) reconstructs metric object meshes from two calibrated wrist RGB-D packets and a task instruction. Its final scene is `topology/selected.npz` inside the run directory. The root-level `selected.npz` contains the intermediate exterior fit.

| Start here | Contents |
|---|---|
| [Standalone workflow](standalone/README.md) | Install, replay the frozen capture, or run a new scene |
| [Reconstruction parameters](standalone/wrist_reconstruction/parameters.yaml) | Geometry, selection, coverage and shell settings |
| [Reference scene](archive/outputs/task_00031_rim_edges/scene.png) · [Cross-sections](archive/outputs/task_00031_rim_edges/sections.png) | Verified task_00031 material meshes, with open beaker cavities |
| [Experiment archive](archive/README.md) | Earlier strategies, scripts and saved results |
