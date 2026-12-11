# Wrapping visible wrist geometry

This isolated trial uses the original CGAL Alpha_wrap_3 triangle wrapper on each frozen physical owner's visible cell mesh. Scene-inferred cells, fitted shell walls and inferred joint bridges are excluded from the input. The reconstruction's source hash and lattice pitch are recorded in `04_metrics.json`. Set alpha and offset in pitch units in `parameters.yaml`. The shipped four alpha values are experimental search settings.

Run from `archive/scripts/standalone_trials/` with the standalone package and CGAL Python bindings installed.

```bash
python -m alpha_wrap.run path/to/capture path/to/hierarchical_run output/new_wrap_trial
```

| Order | Output | Interpretation |
|---|---|---|
| 1 | `01_left_wrist.png` | Original left mask in white, projected surface in cyan and newly contradicted measured rays in red. |
| 2 | `02_right_wrist.png` | The same comparisons in the right wrist. |
| 3 | `03_meshes.png` | Each row starts with visible geometry, followed by wraps at increasing alpha. |
| 4 | `04_metrics.json` | Connected components, native-mask IoU, exterior pixels, measured conflicts and new conflicting pixels relative to the visible surface. For declared fixed joints, both closest observed endpoint cells must lie within the same wrapped component. Where the source run localized an opening, the signed distance from its center to the first inward axial hit is in millimetres. Positive means recessed, negative means in front of the opening plane. A single opening-axis ray cannot establish a full cavity. |

## Paired depth and grasp-surface comparison

Use one frozen semantic record, numerical profile, and capture for both normal hierarchical invocations. Supply `--fit-depth measured` to the first and `--fit-depth stereo_only` to the second. The latter uses both original RGB images and camera poses, withholds raw depth from every constructor, including cropped regions, and disables PriorDA. The final verification uses the original sensor depth in both branches. A coherently wrong projection remains possible. The comparison also measures the full projected mask before any occlusion credit and reports which foreground explanations receive independent depth agreement from the opposite wrist.

```bash
python -m alpha_wrap.depth_comparison path/to/capture path/to/measured-run path/to/stereo-run output/new_comparison
```

If a required part lacks metric material, pass the failed attempt’s `diagnostics` directory as that branch. The comparison verifies its physical IDs, original camera inputs, generated masks, profile and completed handoffs. It fits the four [configured combinations](depth_parameters.yaml) after the numerical runs. Both scales use the measured branch’s pitch, including when the stereo-only lattice changes. A failed or timed-out CGAL process affects only that owner and scale. Source meshes, smooth meshes and face-center evidence are kept separately. The [ordered experiment results](../../../outputs/standalone_compound_trials/scene_20261210T072411Z_grasp_wrap_depth/00_REVIEW.md) include native masks, predictions, independently checked foreground, measured conflicts, and opposite 3D views.

### Stage 03 local bridge experiment

The hierarchical command accepts `--stage03-wrap`. It reuses the native wrapper on the observed cells for one disconnected rigid object or fixed link, then evaluates a local connector against the incumbent material and both original wrists. The full smooth envelopes in the comparison above remain available for visual inspection. The integrated worker exports only accepted additions through the normal material path. The [capture comparison](../../../outputs/standalone_compound_trials/scene_20261210T072411Z_stage03_wrap6/03a_local_wrap_bridges.png) shows the incumbent, full proposal, local candidate and resulting material.

Generate a [close-up of accepted bridges](../../../outputs/standalone_compound_trials/scene_20261210T072411Z_stage03_wrap6/03b_accepted_bridge_detail.png) from the two exported runs. The comparison verifies the capture, masks, part and object decisions before projecting the changed cells into the wrist images.

```bash
python -m alpha_wrap.stage03_comparison path/to/capture path/to/wrap_off_run path/to/wrap_on_run path/to/wrap_on_run/03b_accepted_bridge_detail.png
```

### Use in grasp planning

1. Reconstruct and verify the material, including declared apertures, fixed or mobile joints and separate owners.
2. Build the wrap per physical owner as an optional exterior approach surface. For articulated objects, a downstream planner should wrap each rigid link separately before generating moving grasps.
3. Propose approach directions and opposing pad patches on the smooth surface. The trial labels face centers with direct image evidence, conflicts, or inferred/unsupported regions. A direct witness needs nearby original material and visible two-wrist silhouette support or a corroborated depth return. Hidden pixels supply zero positive contact votes.
4. Before issuing a grasp, verify both pad footprints, gap, approach sweep, protected openings and nearby bodies against the admitted material and scene. The standalone experiment exports proposals for this future consumer. It sends no robot commands.

The mesh archives use metres in the capture frame. Alpha wrapping can bridge separate samples and close an opening. A smooth bridge supplies a candidate pose for checking. Physical attachment and load-bearing strength require additional evidence. [CGAL Alpha Wrapping](https://doc.cgal.org/latest/Alpha_wrap_3/index.html)
