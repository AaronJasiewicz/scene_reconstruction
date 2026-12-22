# Physical ownership, continuity and reconstruction evidence

This contract applies to the standalone hierarchical reconstruction. The semantic reader establishes the physical inventory first, then the material design and geometry of each owner. One item can require many primitives. Several items can share a segmentation mask. The exported scene contains one object record and one material mesh per identified owner. [Agent workflow](wrist_reconstruction/hierarchy/WORKFLOW.md) · [Handoff schema](wrist_reconstruction/hierarchy/handoff.schema.json)

| Responsibility | What the next stage receives | What remains uncertain |
|---|---|---|
| Identify owners and attributes | The frozen physical IDs, fixed or movable connections, representation, solid or hollow design, and observed openings. An independently identified item has its own anchor. | Two images may admit different semantic interpretations. Replaying a frozen proposal controls this source of variation. |
| Fit visible parts | For each scored hypothesis, its native wrist observations, visible metric cells, enclosing cells, score and round. An assembly reads the alternatives selected by its own owner. | A fragment can end at an occluder. Its last observed point locates an interface only approximately. |
| Assemble a named object | The fixed tree and selected part geometry determine candidate seats. Each scale and pose offers a material mesh; fixed-link paths carry wrist evidence, relative length and sampled overlap with available neighboring material. Articulated joints preserve their relative motion. | Continuity can establish a plausible connection without measuring its exact route, diameter, or strength. Estimated neighbor surfaces can also be misplaced. |
| Complete the scene | Each residual rigid owner keeps its own observed cells. Competing connections offer inferred cells. The optional CGAL worker compares routes at remaining local gaps. Connectedness takes precedence over the image reward; wrist fit, modeled penetration, opening obstruction and inferred volume distinguish equally connected alternatives. | A newly inferred surface can worsen one wrist projection. A sampled penetration cost estimates intersection at the available resolution. |
| Verify export | The audit reads the PLYs, counts material groups, checks assigned parts and openings, verifies bank references and reprojects the final material into both wrists. | Computational admission does not measure grip retention, strength, or physical clearance. Invalid inputs, degenerate metric seeds and exhausted construction budgets can still produce inspection diagnostics. |

## Comparing a change

Run `python trials/compare_owners.py REFERENCE CURRENT` on two reconstructions of the same capture. It compares all owner IDs, material design, aperture count, connected material groups, final per-wrist silhouette IoU, measured conflict pixels and PLY bytes. A dash denotes an unavailable measurement. Worker counts and wall times are in each run’s statistics.

- [Compound capture comparison](../archive/outputs/standalone_two_view/scene_20261210T072411Z_owner_continuity/13_owner_comparison.md) and [exported material from four views](../archive/outputs/standalone_two_view/scene_20261210T072411Z_owner_continuity/10_exported_meshes.png).
- [Simple-shape control](../archive/outputs/standalone_two_view/banana_beakers_owner_control/13_owner_comparison.md) and [exported material](../archive/outputs/standalone_two_view/banana_beakers_owner_control/10_exported_meshes.png). This control exercises the original single-shape entry point.
- [Earlier compound run](../archive/outputs/standalone_compound_trials/scene_20261210T072411Z_bridge_quality/00_REVIEW.md) and [historical audit](../archive/MESH_COMPLETENESS_AUDIT_20261210.md).

Numerical parameters continue to set sampling resolution, search budgets, primitive fitting and weights. Geometry that cannot be constructed, a malformed semantic contract and an attempt to transfer cells already assigned to a different owner are different from a poorly scoring, constructible bridge. The latter remains available with its score and inference provenance.
