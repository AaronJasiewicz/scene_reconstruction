# Scene reconstruction

Run `scene-reconstruct` to preview both wrists and the fixed head. Arrange the objects, then press **Enter** to capture the stationary scene and reconstruct its movable objects in metres. Press **Esc** to cancel. Use `--no-preview` for unattended acquisition. The [standalone quick start](standalone/README.md) covers setup, camera requirements, offline replay and outputs.

The [installation guide](standalone/README.md#installation) runs directly from this repository. It includes the [calibrated RealMan model](standalone/scene_cli/realman.json), camera receiver and arm state reader. Follow the [Hugging Face setup and weight verification](standalone/README.md#hugging-face-setup-and-weight-verification) once before reconstruction. HARBOR_DOCK and XRTeleop are optional for historical experiments.

| Directory | Purpose |
|---|---|
| [standalone/scene_cli](standalone/scene_cli) | Terminal command, three-camera profile and optional live RealMan adapter |
| [standalone/wrist_reconstruction](standalone/wrist_reconstruction) | Camera packets, semantic interpretation, fitting, topology, verification and export |
| [standalone/native](standalone/native) | Native PCL extension |
| [standalone/tests](standalone/tests) | Offline regression tests |
| [Reconstruction parameters](standalone/wrist_reconstruction/parameters.yaml) | Geometry, selection, coverage and shell settings |
| [Simple-object reference](archive/outputs/standalone_two_view/banana_beakers_20261210_scene_contract/00_REVIEW.md) | December 10 material and projection diagnostics on the recording workstation |
| [Compound-object reference](archive/outputs/standalone_two_view/scene_20261210T072411Z_owner_continuity/00_REVIEW.md) | Hierarchical replay with per-owner material admission |
| [archive](archive/README.md) | Historical experiments and comparisons, outside the active run path |

See the [numerical reference](standalone/README.md#scene-contract-and-stage-ownership), [workflow](standalone/wrist_reconstruction/hierarchy/WORKFLOW.md) and [mesh limitations](standalone/MESH_COMPLETENESS_AUDIT.md). Local captures and output folders are ignored by Git.
