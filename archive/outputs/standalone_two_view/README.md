# Earlier two-wrist results

These directories contain local experiments. The [foreground comparison](foreground_fresh_7Uo1JKTI/00_INDEX.md) includes the retained failure diagnostics. The frozen inputs remain in the standalone workspace.

## December 10 reference and comparison protocol

The [scene-contract replay](banana_beakers_20261210_scene_contract/00_REVIEW.md) read the [December 10 capture](../standalone_pre_scene_contract/banana_20261210T045452Z/input/) with frozen semantic annotations. The numerical fit keeps measured points when incident triangles disappear, retains seeds before optimization, and compares scene-aware and isolated-object candidates against both original silhouettes. Material admission distinguishes solid, open hollow and evidenced sealed hollow. The exporter reads back each PLY and reconciles the material IDs with the semantic inventory.

| Object | Selected candidate | Left / right mask IoU |
|---|---|---|
| Banana | Isolated-object reviewed sweep | 0.907 / 0.917 |
| Large beaker | Full-scene cylinder seed with one opening | 0.927 / 0.939 |
| Small beaker | Isolated-object tapered fit with one opening | 0.976 / 0.949 |

All three material meshes were byte-identical across two replays. The strict exterior coverage verdict remained unmet for all three. New-capture comparisons use fresh wrist RGB-D packets, contemporaneous arm poses, the same numerical profile and an image-level instruction. Use the per-wrist silhouette scores and the material sections to compare runs. A new pose of familiar objects tests placement sensitivity. New object shapes also test the supported family library.

## Current results and limitations

Open `00_REVIEW.md` in a run directory for numbered visual diagnostics. On the [compound capture](scene_20261210T072411Z_owner_continuity/00_REVIEW.md), all seven physical owners exported connected material. The [per-owner comparison](scene_20261210T072411Z_owner_continuity/13_owner_comparison.md) reports opening access, connectivity and wrist agreement. The [workflow limitations](../../../standalone/MESH_COMPLETENESS_AUDIT.md), [agent workflow](../../../standalone/wrist_reconstruction/hierarchy/WORKFLOW.md) and [handoff schema](../../../standalone/wrist_reconstruction/hierarchy/handoff.schema.json) describe how these decisions reach the published PLYs.

| Comparison | Input | Result |
|---|---|---|
| Repeat capture of familiar objects | [Wrists](../../../standalone/inputs/scene_20261210T071341Z/capture.jpg) | [3/3 exported](scene_20261210T071341Z/00_REVIEW.md) |
| Changed pose and occlusion | [Wrists](../../../standalone/inputs/scene_20261210T071607Z/capture.jpg) | [Foreground rerun](scene_20261210T071607Z_foreground_fresh_7Uo1JKTI/00_REVIEW.md) |
| Unfamiliar compound objects | [Wrists](../../../standalone/inputs/scene_20261210T072411Z/capture.jpg) | [Current material and wrist checks](scene_20261210T072411Z_owner_continuity/00_REVIEW.md) |

The [chronological trial archive](../standalone_compound_trials/README.md) contains the preceding attempts on the compound capture. The familiar-object pose comparisons remain available for regression checks.
