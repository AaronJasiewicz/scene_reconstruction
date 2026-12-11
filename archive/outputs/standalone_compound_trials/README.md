# Standalone compound reconstruction trials

All entries use the December 10 vase, botanical stems and ladle capture. The archived runs vary the interpretation, workflow or fitting options. Compare like-for-like inputs and semantic records before attributing a change to a worker. The [capture](../../../standalone/inputs/scene_20261210T072411Z/capture.jpg), [current hierarchical result](../../../standalone/output/scene_20261210T072411Z_bridge_ownership/00_REVIEW.md) and [current workflow limitations](../../../standalone/MESH_COMPLETENESS_AUDIT.md) are the active references.

| Order | Saved run or comparison | What it tested |
|---:|---|---|
| 1 | [First unfamiliar scene](scene_20261210T072411Z/00_REVIEW.md) | Whole-object shortlist on the new shapes. One of three identified owners exported material. |
| 2 | [Named compound parts](scene_20261210T072411Z_compound/00_REVIEW.md) | Separate primitives and fixed joints for visible pieces. |
| 3 | [Connectivity](scene_20261210T072411Z_connectivity/00_REVIEW.md) | Physical owner and connectivity declarations. |
| 4 | [Hierarchy](scene_20261210T072411Z_hierarchical/00_REVIEW.md) | Part, ownership and scene worker handoffs. |
| 5 | [Material contract](scene_20261210T072411Z_material_contract/00_REVIEW.md) | Material completeness and planning admission by owner. |
| 6 | [Alpha sweep](scene_20261210T072411Z_alpha_wrap_trial/00_REVIEW.md) | Full wraps of observed material at four scales. |
| 7 | [Measured-depth branch](scene_20261210T072411Z_depth_on/00_REVIEW.md) | Reconstruction with sensor depth available to the fitter. |
| 8 | [6× and 8×, with and without fitting depth](scene_20261210T072411Z_grasp_wrap_depth/00_REVIEW.md) | Side-by-side surfaces, both wrists and measured conflicts. The [stereo-only failure diagnostics](scene_20261210T072411Z_depth_off.failed-_ei3pn5u/diagnostics/00_REVIEW.md) were recovered from the original experiment directory and verified against the handoff hash in the comparison. |
| 9 | [Integrated 6× wrap](scene_20261210T072411Z_stage03_wrap6/00_REVIEW.md) | Local bridge proposals inside the scene workflow. |
| 10 | [Fresh attempt diagnostics](scene_20261210T072411Z_stage03_wrap6_fresh.failed-n0pwg7p_/diagnostics/00_REVIEW.md) | Fresh interpretation and the missing-material handoff. |
| 11 | [Repair replay](scene_20261210T072411Z_stage03_wrap6_fresh_repair/00_REVIEW.md) | Bounded local repair with the captured interpretation. |
| 12 | [Bridge-quality scoring](scene_20261210T072411Z_bridge_quality/00_REVIEW.md) | Reward comparison before exclusive ownership of added material. |

Reports, PLYs, images and handoff files remain together under their original names. The local `profiles/` directory holds the effective settings referenced by these reports. [Historical comparison scripts](../../scripts/standalone_trials/alpha_wrap/README.md)
