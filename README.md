# Scene reconstruction

The [standalone pipeline](standalone/README.md) reconstructs metric object meshes from two calibrated wrist RGB-D packets and a task instruction. Open `00_REVIEW.md` in a run directory for numbered visual diagnostics. `scene.json` indexes the exported per-object material PLYs.

| Start here | Contents |
|---|---|
| [Standalone workflow](standalone/README.md) | Install, replay the frozen capture, or run a new scene |
| [Reconstruction parameters](standalone/wrist_reconstruction/parameters.yaml) | Geometry, selection, coverage and shell settings |
| [Simple-object reference](standalone/output/banana_beakers_20261210_scene_contract/00_REVIEW.md) | December 10 scene-contract replay, including the exported material scene and both projection diagnostics |
| [Compound-object reference](standalone/output/scene_20261210T072411Z_bridge_ownership/00_REVIEW.md) | Latest hierarchical replay with per-owner material admission |
| [Workflow limitations](standalone/MESH_COMPLETENESS_AUDIT.md) | What each stage establishes, where evidence is lost and priorities for simplifying the workflow |
| [Experiment archive](archive/README.md) | Earlier strategies, scripts and saved results |
