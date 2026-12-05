# E8.1 reconstruction from wrist RGB-D

This standalone entry takes the two original color and aligned metric depth images, their calibration into one coordinate frame, and a task instruction. It calls the original E5 observation filter, E6 fit and E8.1 axis tests. The semantic model can nominate unfamiliar objects by their visible structure. All dimensions, poses and vertices come from the numerical reconstruction.

## Run a new case

Use the repository’s two-wrist [capture layout](../../../../METHODS.md#first-run), MobileSAM checkpoint, PCL Python extension, Prior Depth Anything v1.1 environment and shape dependencies. Supply the original calibration controls in the case, or pass measured uncertainty for the current rig with `--visibility-margins FILE`. The latter takes a JSON mapping for each wrist with `margin_px` and `depth_margin_mm`. The [PCL setup](../../../../METHODS.md#compare-both-meshers) and [depth model setup](../../../../METHODS.md#prior-depth-anything-comparison) are shared with the original implementation.

```bash
python -m scene_reconstruction.e81 CASE NEW_OUTPUT \
  --instruction "Describe the objects or manipulation task here" \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

The default mode sends both RGB images, their pixel sizes and the instruction to the configured Astra model through the authenticated Codex CLI. It requests corresponding instances, MobileSAM pixel prompts, a ranked exterior-shape shortlist, and whether the material calls for masked depth completion. A HARBOR task directory can also be passed directly. Only its frozen wrist packets, transforms and scene identifiers enter the computation. The visual prompt asks for separated foreground points across each visible extent, plus background points on neighboring instances where needed. Each fresh model call can produce different semantic decisions. Replay the saved decision on the same capture with `--semantics NEW_OUTPUT/semantics.json` in place of the instruction. The capture identity is checked before numerical replay.

## What runs, and who decides

| Stage | Owner | How the output is constructed |
| --- | --- | --- |
| Identify instances | One Astra request in fresh mode | Both original RGB images and the instruction enter the same request. Astra associates physical instances across views, supplies boxes and foreground/background pixels, chooses raw or masked depth per instance, and ranks 2–3 supported exterior families. An empty shortlist records an unsupported exterior. Dimensions and poses come later. [Image decision](semantics.py) |
| Build observed surfaces | MobileSAM, optional PriorDA, PCL and E5 | Encode each image once and segment the prompted instances. PriorDA predicts depth once per wrist that needs completion, with the union of the selected instance masks withheld from the depth prior. Deproject with the frozen intrinsics and camera-to-platform transforms. Triangulate organized observations separately per wrist. E5 checks source pixels, depth consistency and opposite-wrist free space. For retained triangles, it substitutes the **original raw depth** at each source pixel. Weak completion-only samples contribute no points to the E6 loss. [Observation path](observations.py) |
| Construct and fit candidates | E6 numerical code | Curved families use matched stereo medial paths and apparent widths. Straight families try platform vertical and three principal depth axes. Each shortlisted family is optimized with SciPy SLSQP using depth, both original silhouettes and shape-specific regularization. The expanded silhouettes and depth-confirmed occlusions bound the search. PyVista extracts the fitted envelope’s zero surface on a metric grid. [Seeds and objective](../ranked_shapes.py) |
| Choose family, then seed or fit | Two deterministic comparisons | Start with the first admitted family in Astra’s order. A later family replaces it if both visible wrist IoUs are at least as good and median held-out surface error is strictly lower. **Within that family**, use the seed if its worse-wrist IoU and held-out median error both equal or improve upon the fit, with one strict improvement. Otherwise use the fit. This second rule automates the historical operator choice and was developed on task_00031. Only families with an admitted fit enter it. [Family comparison](../ranked_shapes.py) · [Seed comparison](selection.py) |
| Test the straight axis and export | E8.1 numerical code | Robustly fit lines to the visible side-wall midpoints in both images. Intersect the back-projected planes to propose a stereo axis. Estimate a taper from one wrist and predict the opposite wrist’s tangent radii, then reverse the roles. Switch axes only for a strictly smaller mean of the two median errors. Keep the incoming length and endpoint radii. With insufficient evidence keep the reference axis. Curved shapes pass through directly. [Wall and radius measurements](../straight_profile.py) · [Final selection](fitting.py) |

A fresh run has one semantic model invocation. Its shortlist and depth choice influence the numerical result. MobileSAM and PriorDA are inference models with fixed weights. No agent chooses a metric target, reviews the overlay, retries a fit or accepts a final mesh. The up-to-three fitting attempts below are numerical iterations. A saved-semantics replay and a historical-decisions replay each use zero agent calls.

## Raw and completed depth

Astra makes a visual judgment for each instance. An opaque, textured object typically gets `raw`. Each candidate point then starts at the **sensor's measured optical depth**. Transparent or reflective objects can get `masked_priorda`. PriorDA receives the RGB image and the scene depth with the selected objects masked out. It predicts a new optical-depth image for the wrist. Only the selected objects use those predictions for their initial triangulation.

In both paths E5 keeps measured evidence for the fit. A completed point must agree with a locally supported raw reading at the same source pixel. The retained vertex takes its **raw** depth. A stable sensor return on the table behind a transparent wall can therefore disagree with the predicted wall, and the point can disappear. The disagreement alone cannot tell which surface is correct.

## Running a controlled parameter test

[parameters.yaml](parameters.yaml) is the default profile. Each section groups knobs that affect a different decision. Numeric fields include their units. The implementation still defines the algorithms, geometry equations, image/calibration contracts and third-party model internals.

| Section | What to vary |
| --- | --- |
| `observation` | Depth policy, optional overrides keyed by instance ID from `semantics.json`, local raw neighborhood and votes, completed-versus-raw agreement, triangle edges, registration margins and held-out split |
| `fit` | E6 search and loss weights, silhouette and occlusion limits, optimizer retries, mesh resolution, and independent probe, continuous surface and raster admission gates |
| `curved` and `axis` | Stereo centerline matching, radius evidence, observable side walls and minimum improvement for switching a straight axis |
| `selection` | Held-out error percentile, seed wrist metric, evidence improvement margins and whether a seed must pass admission |
| `semantics` and `runtime` | Visual model, shortlist and click guidance, timeout, device and numerical runtime |

Use a short override YAML to change one variable. For example, as `depth-trial.yaml`:

```yaml
observation:
  completion_raw_agreement_mm: 30.0
```

```bash
python -m scene_reconstruction.e81 CASE NEW_OUTPUT \
  --semantics ORIGINAL_OUTPUT/semantics.json --config depth-trial.yaml \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

Use the original capture's visibility controls, or pass the same `--visibility-margins FILE` to both runs. For `task_00030`, that file can be extracted from its original report with `jq '.observations.visibility_margins' ORIGINAL_OUTPUT/report.json > margins.json`. To try the sensor depth just for the receiving beaker, use `observation.depth_overrides: {left_beaker: raw}` instead. Use the actual saved instance name on a different capture. `semantics.json` preserves Astra's original decision and `report.json` lists the instances that actually used completion.

A saved semantic shortlist must satisfy the enabled families and family counts for the trial. To compare numerical settings alone, keep those semantic settings fixed.

An override is merged with the shipped defaults. Explicit CLI options take precedence. For a series based on an already modified profile, copy its resolved YAML and change one field. The report's `settings` path is relative to that run and points to the complete resolved YAML shared by sibling runs in `e81_settings/`. Pass that YAML to `--config` for an exact settings replay, including any explicitly supplied visibility margins. Capture-derived margins still come from the original controls. An overlay inherits settings anew on each invocation.

The E6 raster pixel count and maximum continuous surface excursion are separate gates. Adjusting either alone can still leave the candidate inadmissible. To compare only seed choice, set `selection.seed_policy: admitted_only` while keeping the rest fixed. Use the [PCL build from this checkout](../../../../METHODS.md#compare-both-meshers) for alternate native triangulation settings.

## Reading a result

For every reconstruction test, show the visuals with the result in run order. Start with the reference, then show each variant in the order tested. Label the capture, changed setting and wrist. Use the same crop and scale for comparisons. Show the input, the intermediate affected by the change, and the final exported mesh or its absence. Caption each result with what changed and what the images establish. For an exact replay, link the verified reference view and identify it as reused.

`semantics.json` records image decisions. `masks.npz` stores the per-view masks and `observed.npz` stores raw-backed triangles and source pixels. `selected.npz` contains output exterior meshes in metres. `wrists.png` projects them onto the captured images. Inspect a mesh with `scene-reconstruction view NEW_OUTPUT/selected.npz`.

In `report.json`, **held-out median/P90** measure absolute point-to-envelope residuals in millimetres. The baseline ranks by the median. An experiment can use another percentile for selection while retaining the median and P90 as diagnostics. **Visible IoU** in the fitter excludes depth-confirmed hidden mesh pixels. **Wrist IoU** in the overlay compares the visible label of each mesh in the joint rendering with the original MobileSAM mask. Overlap is intersection divided by union. Both views also contribute evidence during fitting, so these scores measure consistency with the observations. Physical dimensions, hidden sides and contact accuracy require independent validation.

An E6-admitted fit can subsequently be replaced with its seed. Inspect `selection.provisional_boundary` and, whenever the axis switches, `final_axis_audit.mesh_within_e6_boundary`. A failed final audit is reported and the mesh is still exported. Consequently the CLI mesh count includes provisional exteriors. The cyan receiving beaker in task_00031 illustrates this distinction.

## Reproduce the historical decision inputs

The controlled replay uses the original case’s recorded image prompts and family ranks and the recorded choice of which surfaces needed depth completion. It regenerates the masks, measured surfaces, seeds, fits and final meshes from the RGB-D pair.

```bash
python -m scene_reconstruction.e81 inputs/task_00031 outputs/e81_replay \
  --instruction "Remove the banana from the left beaker and pour from the right beaker into the left." \
  --case-decisions --masked-depth left_beaker --masked-depth right_beaker \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

The reference CPU entry point loads PyTorch before the geometry libraries. The runtime and observation sections of the profile specify the thread counts, deterministic kernels and PriorDA jitter seed. On the tested PyTorch 2.2.2 CPU stack a change in numerical-library initialization moved two depth predictions across the 6 mm boundary. E6 splits the resulting occupied cells using a seeded permutation, so one missing cell can change many training/validation assignments. Use the module entry point for comparable runs. Replay guarantees across other dependency versions and devices have not been established.

The historical mesh archive enters only the independent comparison after this command finishes. With the original local experiment archives present, compare masks, raw-backed surfaces, and final metric vertices and faces using `E81_REPLAY=outputs/e81_replay python -m unittest discover -s scripts/tests -p test_e81_selection.py`. For this capture the receiving beaker seed fits both the weaker wrist and held-out depth better than the fitted candidate, yet exceeds the right-wrist E6 boundary. Its reported exterior remains provisional. A new visual decision on the same images tests sensitivity to segmentation and shape hypotheses separately from numerical reproducibility.

Objects with a concavity, handle, articulated part or other feature outside these families can retain measured surface evidence. A complete exterior needs a supported hypothesis and sufficient two-view evidence. An exterior fit alone establishes neither a hollow interior nor a physically verified grasp.
