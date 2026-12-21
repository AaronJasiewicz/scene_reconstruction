# Calibrated RGB-D object reconstruction

Reconstruct task-relevant objects in metres in a shared frame from calibrated wrist RGB-D captures and an optional calibrated head camera. Start at the run's `scene.json`. Its entity table links each identified object to its observation record and final material mesh. This package runs independently of HARBOR_DOCK.

## December 10 reference and comparison protocol

The [scene-contract replay](output/banana_beakers_20261210_scene_contract/00_REVIEW.md) read the [December 10 capture](../archive/outputs/standalone_pre_scene_contract/banana_20261210T045452Z/input/) with frozen semantic annotations. The numerical fit keeps measured points when incident triangles disappear, retains seeds before optimization, and compares scene-aware and isolated-object candidates against both original silhouettes. Material admission distinguishes solid, open hollow and evidenced sealed hollow. The exporter reads back each PLY and reconciles the material IDs with the semantic inventory.

| Object | Selected candidate | Left / right mask IoU |
|---|---|---|
| Banana | Isolated-object reviewed sweep | 0.907 / 0.917 |
| Large beaker | Full-scene cylinder seed with one opening | 0.927 / 0.939 |
| Small beaker | Isolated-object tapered fit with one opening | 0.976 / 0.949 |

All three material meshes were byte-identical across two replays. The strict exterior coverage verdict remained unmet for all three. New-capture comparisons use fresh wrist RGB-D packets, contemporaneous arm poses, the same numerical profile and an image-level instruction. Use the per-wrist silhouette scores and the material sections to compare runs. A new pose of familiar objects tests placement sensitivity. New object shapes also test the supported family library.

## Current results and limitations

Open `00_REVIEW.md` in a run directory for numbered visual diagnostics. On the [compound capture](output/scene_20261210T072411Z_owner_continuity/00_REVIEW.md), all seven physical owners exported connected material. The [per-owner comparison](output/scene_20261210T072411Z_owner_continuity/13_owner_comparison.md) reports opening access, connectivity and wrist agreement. The [workflow limitations](MESH_COMPLETENESS_AUDIT.md), [agent workflow](wrist_reconstruction/hierarchy/WORKFLOW.md) and [handoff schema](wrist_reconstruction/hierarchy/handoff.schema.json) describe how these decisions reach the published PLYs.

| Comparison | Input | Result |
|---|---|---|
| Repeat capture of familiar objects | [Wrists](inputs/scene_20261210T071341Z/capture.jpg) | [3/3 exported](output/scene_20261210T071341Z/00_REVIEW.md) |
| Changed pose and occlusion | [Wrists](inputs/scene_20261210T071607Z/capture.jpg) | [3/3 exported](output/scene_20261210T071607Z/00_REVIEW.md) |
| Unfamiliar compound objects | [Wrists](inputs/scene_20261210T072411Z/capture.jpg) | [Current material and wrist checks](output/scene_20261210T072411Z_owner_continuity/00_REVIEW.md) |

The [chronological trial archive](../archive/outputs/standalone_compound_trials/README.md) contains the preceding attempts on the compound capture. The familiar-object pose comparisons remain available for regression checks.

## Replay the bundled capture

Run from this directory in the model environment described below. Set `SAM_CHECKPOINT` to the MobileSAM checkpoint and `PRIOR_WEIGHTS` to the directory containing both PriorDA weight files. The bundled capture includes original images, aligned 16-bit depth, camera metadata, transforms, visibility controls, reviewed semantic choices and rim annotations. The numerical pipeline regenerates all masks, point samples and meshes.

```bash
case_dir=examples/task_00031
wrist-reconstruct "$case_dir" output/reference \
  --semantics "$case_dir/semantics.json" \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

Choose a fresh output directory. The saved semantics freeze the input interpretation. The [archived fingerprint check](../archive/scripts/standalone_trials/README.md) applies to the earlier reference revision.

## Reconstruct a new capture

Supply a case with the same `scene.json` and `cameras/{left_wrist,right_wrist}/` packet format as the example, including color-aligned depth and rectified color intrinsics. Both wrists and the optional head share the left wrist’s working margins of 3 pixels for registration and 9 mm for depth. These settings affect reconstruction and leave camera calibration and depth presets unchanged. Each transform maps camera optical coordinates into the capture frame. Mount and hand–eye corrections are already embodied in those supplied transforms.

```bash
wrist-reconstruct path/to/case output/new_scene \
  --instruction 'Identify and reconstruct the objects needed for this task' \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

With a fresh instruction the semantic step uses a signed-in Codex CLI and passes all active images in one request. It chooses the corresponding instances, prompts, ranked families, per-object depth source, solid/hollow topology and visible landmarks. The response is cached by image content, capture, transforms, prompt and model. A replay uses the capture-bound `semantics.json` and any associated `topology.json`. New model responses can differ; frozen decisions and the same numerical environment support reproducible comparison.

### Three cameras

For a fixed rig, run `robot_calibrate compare --include-head` in the capture environment. Press **S** or **Enter** for each shared checkerboard placement. Keep the rig stationary, replace the board with objects and press **O**. Press **Q** to finish. Use the resulting `scene_NNN` folder as the case directory. The capture tool supplies data only. Standalone reconstruction has no dependency on the robot service or teleoperation repository.

```bash
wrist-reconstruct "$CASE_DIR" output/new_three_view_scene \
  --with-head --hierarchical --stage03-wrap \
  --instruction 'Reconstruct the movable objects for grasping and pouring. Preserve usable openings. Exclude the table and background.' \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

A metric `transforms.head` activates the third packet automatically. `--with-head` requires it. Each camera contributes its own rectified RGB, aligned 16-bit depth, intrinsics, depth scale, serial and optical-to-platform transform. Use a single static scene. Capture-specific `visibility_margins.json` files remain measurement records. To use one instead of the shared defaults, pass `--visibility-margins CASE/visibility_margins.json`. This takes precedence over `--config`. Frozen profiles keep their original settings. A head pose derived from a stationary checkerboard applies only at that mount and pose. Re-register after movement or mount adjustment. A single placement can estimate the transform but cannot independently validate it.

The camera order is left wrist, right wrist, head (source indices 0, 1, 2). The reader records visibility per object per camera. MobileSAM and depth processing use each localized view. A missing mask carries no evidence of empty space. Cross-projection tests use every other localized camera. E6 fits and audits every camera with a localized mask. Straight seeds use all projected extents. Swept and sparse seeds try every usable camera pair and choose the proposal with the highest mean visible mask IoU across all localized views. Worst-view IoU breaks ties, followed by camera order. Joint fitting uses every silhouette, including views without a usable medial branch. A third view can contribute to endpoint triangulation and straight-axis estimation. Two-view tip annotations still refer to the wrists. Three-view annotations append the head pixel for each end. Named parts can triangulate all three rays. Metric samples, part association, candidate grading, opening evidence, scene completion and final PLY checks use all applicable cameras. The historical filenames `01_cross_wrist.png` and `11_scene_wrist_check.png` include the head for three-camera runs.

A residual compound with an observed opening needs a connected exterior before shelling. If both the fitted patch surface and the retained envelope fail material construction, the hierarchy refits the configured analytic body families to all localized masks, raw-supported samples and mouth observations. It tests each configured scale with the ordinary shell constructor and orders valid material by the existing composition loss. The first minimum wins. Named parts and joints stay on their original route. The report records the failed exteriors, each trial, its grades and `material_recovery.simplified_exterior`. This body approximation can miss fine protrusions even when the opening passes. Mesh export alone does not establish physical clearance or pouring accuracy.

For a reproducible numerical replay pass `--semantics <run>/semantics.json` in place of the instruction. To verify the original packets, transforms, handoffs and rendered material, run `python -m wrist_reconstruction.hierarchy.audit <run> --case "$CASE_DIR"`. Failed runs keep diagnostics for inspection and cannot supply a complete scene. The reader inherits the CLI reasoning setting by default. A YAML profile with `semantics: {reasoning_effort: medium}` and `--semantic-timeout 420` was used for the three-camera trial.

### Hierarchical search for an unfamiliar scene

Add `--hierarchical` to the new-capture command above. The reader receives all active RGB images and the task once. It can identify separate physical anchors inside a shared foreground mask, and leave the other visible patches unassigned. The numerical search works in native camera coordinates and the common metric frame. The default profile tests six visible geometries per patch, six ownership/composition proposals per candidate object and eight hidden-geometry policies per scene. The cap of four concurrent numerical jobs is independent of those budgets. Hollow and articulated candidates also use the existing material constructors.

| Handoff in `hierarchy/` | Consumed information |
|---|---|
| `00_input.json` | Physical inventory, original proposal, immutable object attributes, capture and calibration identities, settings and model fingerprints. |
| `01_parts_rN.json` | Crop bounds and mask origin, per-worker reward terms, retained geometry references or an unsupported outcome. The paired `parts_rN.npz` stores visible cells and candidate envelopes once. |
| `02_objects_rN.json` | Candidate assignments and rewards, one exclusive owner for every patch, and the decision to continue or retry specific local masks. The round number in each geometry ID identifies the segmentation used. |
| `03_scene.json` | Scene candidates, visibility and physical costs, selected completion and a reference to the visible and inferred cell layers. Admitted shell and articulated templates are named explicitly. |
| `04_export.json` | One result per physical owner, including its material reference, grasp-planning eligibility and any failed admission checks. The wrist check grades the actual exported meshes with shared depth ordering. |

To audit a saved run, use `wrist-audit path/to/run --case path/to/capture`. Version 3 checks the frozen configuration, recomputes part, object and scene rewards, verifies retained geometry fingerprints, and replays the exclusive part assignment, local repair decision and exact tie rules. To replay it, pass its `hierarchy/proposals.json` to `--semantics`, its saved profile to `--config`, and the same model weights. Supply a fresh output directory. `wrist-audit first_run --compare second_run` checks the handoffs, scores, ownership, wrist verification and individual mesh hashes. Timing is excluded. `python -m wrist_reconstruction.hierarchy.audit` is the equivalent module entry point.

The hierarchy validates expanded identities before caching the visual reply. Its default audit admits a scene for planning only when every owner has a verified material mesh that satisfies its declared topology, representation and connectivity. Exit 2 saves a mesh for every owner and marks failed material checks as inspection-only. Exit 1 preserves peer meshes and completed stages in a separate `.failed-…` attempt if a mesh is missing or an input fails. Use `wrist-audit path/to/run --inspection` to inspect either set of diagnostic handoffs once an export receipt exists.

A missing object mask skips silhouette scoring in that wrist. Its raw range image still contributes negative evidence on in-frame rays with coherent sensor depth. Material in front of the nearest credible return conflicts with measured free space. A separately identified surface can exclude material at the same depth. A closer occluder can hide the target. Missing returns and off-camera points carry no depth vote. These tests reuse the existing neighbourhood support and registration margins. They add no depth-completion inference.

Install the `wrap` extra and add `--stage03-wrap` to `--hierarchical` to enable local CGAL bridging. The [current ownership replay](output/scene_20261210T072411Z_bridge_ownership/00_REVIEW.md) grades the incumbent and distinct connector proposals against wrist support, connectivity, material ownership and opening access. The [trial archive](../archive/outputs/standalone_compound_trials/README.md) contains the depth comparisons, scale sweeps and earlier grading policies.

## Scene contract and stage ownership

| Order | Owner | Reads → writes |
|---|---|---|
| 1 | Semantic reader | Frozen wrist RGB and task → `semantics.json`. One physical ID, task roles, shape shortlist and design per object. Each wrist supplies localized native-image prompts with visibility, or explicitly records occlusion or out-of-view. |
| 2 | Observation | Frozen prompts and RGB-D → instance masks and wrist-tagged metric samples. A missing return removes that measurement. Every surviving raw-supported sample remains available even when no neighboring triangle survives. |
| 3 | Candidate workers | Shared masks and samples → independent family seeds, fitted shapes and reviewed shapes. A shape prior supplies continuity through an observation gap. Optimization keeps each candidate in its proposed family. Stereo can seed a shape with sparse depth when corresponding mask centerlines triangulate. |
| 4 | Grader and material builder | Candidates and the original full scene → ranked candidates, then the first material satisfying its design per object. Optional selected physical-contact refinement runs on that material. Final material overlap is recorded separately. |
| 5 | Export | Material archive → individual PLYs in the capture frame, `objects/*.json`, and `scene.json`. Each identified ID receives a row. In the hierarchy, a missing mesh or empty inventory fails publication. Partial link geometry with a mesh remains available for inspection at exit 2. |

**Model the geometry needed for the action.** Use `solid` for occupied exterior geometry, including obstacles where an opening has no operational relevance. Use `open_hollow` when the action depends on an opening. Record its task use and at least one native-image interior pixel for each declared entrance. `sealed_hollow` needs all three pieces of evidence: a task consequence of the cavity, the construction that implies an interior, and a visible closure cue localized to the object in a named wrist. These are three required predicates, not a learned probability. The cavity remains a semantic inference. Historical annotations retain their documented origin. A legacy hollow with an empty opening list needs an explicit sealed decision to replay.

The [scene and entity schema](wrist_reconstruction/scene.schema.json) defines the manifest and its linked object records. A localized wrist entry is `[visibility, mask pixels, pixels with positive raw depth]`; an absent view stores one visibility value. A positive return may hit the background through a transparent wall. The annotation pointer resolves the original box, clicks, design evidence and family shortlist. `report.json` owns grades and numerical diagnostics. The scene stores each capture-time optical-to-platform transform once. All exported geometry uses metres in that frame. An occupancy reservation is tracked separately when no admissible material exists. A complete inventory establishes material availability; use the visibility, depth evidence and fit verdict when evaluating contact geometry.

### Numbered reconstruction outputs

Open `00_REVIEW.md` in the run folder. Its links follow the filenames on disk.

| Stage | Visual |
|---|---|
| 01 | `01_cross_wrist.png` overlays the observed points and original masks. |
| 02 | `02_candidates.png` grades whole-object families, `02_parts_candidates.png` grades the projected union of an assembly, `02_compound_depth.png` shows native wrist depth evidence, and `02_coverage.png` shows single-fit coverage when requested. |
| 03–05 | `03_exterior_wrist_fit.png`, `04_exterior_scene.png` and `05_exterior_meshes.png` show the selected exterior before shelling. |
| 06–08 | `06_openings.png`, `07_sections.png` and `08_contacts.png` show the applicable opening, material and contact checks. |
| 09–10 | `09_exported_scene.png` and `10_exported_meshes.png` show exported material together and individually. The short names `scene.png` and `meshes.png` point here. |
| 11 | A run-specific follow-up audit can appear as `11_reconstruction_audit.png`. |

### Compound and articulated geometry

Before fitting, the scene reader gives each independently movable item its own ID and chooses its material design and connectivity. A vase can be both `open_hollow` and `continuous`. Flowers placed in it have their own IDs. A `continuous` instance can be fitted from several fixed pieces. An `articulated` instance needs named links and at least one revolute or prismatic joint. The existing per-object reason records the visible or functional cue. New semantic records use `wrist_observations_v2`. Archived v1 records replay with their original decisions.

The ordinary shape shortlist, fitted sweeps and shelling still serve simple objects. For a fixed compound, the reader can request `"assembly": {"mode": "residual_compound"}` or name parts and their interfaces when a mechanism or a part-specific cavity needs localization.

1. **Establish the evidence.** Project the target and neighboring instance masks with the frozen camera calibration. The per-wrist lateral band comes from the capture's registration controls. Optical depth, focal length, local raw-depth agreement and the axial margin determine the metric tests. A foreground label hides a proposed point only when a reliable nearer return establishes depth order. A farther return can contradict a point in free space. A missing return in a labeled foreground region can preserve a locally measured point from the other wrist. It supplies no independent evidence for extending that point behind the foreground.
2. **Fit the rigid compound.** Intersect the calibrated viewing bounds and include supported metric samples. At increasing grid resolutions, compare ellipsoids, cylinders, boxes and local implicit patches derived from the observations. Unexplained or excess regions propose additions, subtractions, refits, removals and merges. Nearby image bins shortlist alternatives. Finalists are evaluated in parallel by intersecting the mesh with original-resolution camera rays in both wrists. The score combines missing mask area, exterior area beyond registration uncertainty, measured free-space/foreign-surface conflicts, raw-depth disagreement and a complexity penalty. An accepted edit preserves previously supported raw rays and mask coverage within registration uncertainty. The profile's `composition` section names the search budgets and dimensionless weights. The log records the selected field operations, metric parameters, grid origin and pitch.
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

The fit tests each measured training cell against registered raw optical depth in both wrists. A cell is corroborated when it reprojects inside both instance masks, both local neighborhoods pass the existing depth-vote test, and both optical depths agree within `observation.cross_wrist_agreement_mm`. A hidden surface, missing reading, or cross-view mismatch leaves a cell uncorroborated. The label expresses evidence available to this rig and does not establish a sensor error. Shape proposals and initialization use their original inputs.

`fit.uncorroborated_depth_weight` sets the contribution of the remaining raw cells from 0 to 1. Corroborated cells carry weight 1. Both the exterior and uncovered-contour silhouette costs remain active in both views. The default `fit.depth_normalization: weight_sum` divides the robust weighted loss by total weight. Equal positive weights cancel. With `sample_count`, each cell contributes its weighted loss divided by the original sample count, so a uniformly weak observation has less influence on the shape. S0 uses 1, S1 uses 0.5 and S2 uses 0.1 with `weight_sum`. To test the effect of confidence on total depth influence, use the same weights with `sample_count`.

`fit.corroborated_surface_bound_mm` accepts a separately calibrated point-to-surface tolerance. When supplied, the solver constrains sampled corroborated training cells, checks the entire corroborated training set, and audits the selected exterior and any accepted contact correction against its triangles. The default is null. The stereo-agreement threshold classifies evidence and is not a calibrated bound on physical surface position.

`fit.completion_prior_weight` independently enables a soft PriorDA surface cost. Only completion-only voxels supported by both masks and passing the free-space check enter this cost. Measured voxels, including holdouts, are excluded. The default of zero preserves the reference observation path. Use the same setting through observation and fitting. The per-object `depth_evidence` in the fit report records corroborated, total and completion-prior cell counts.

### Range-dependent raw depth support

Use `--depth-uncertainty profile.json` to test distance-dependent support with the original equal fit weights. The measured profile for these two wrist serials is [opaque_table_profile.json](examples/depth_uncertainty/opaque_table_profile.json). To fit it again from the marked opaque planar regions in archived RGB-D packets, run the following command from the standalone directory.

```bash
python examples/calibrate_depth_planes.py examples/depth_uncertainty/opaque_planes.json profile.json \
  --root /home/aaron/HARBOR_DOCK/data/harbor_intake/embodiments/realman/tasks --tile-px 8 --k 3
```

The calibration fits an inverse-depth plane to alternating image tiles and measures residuals on the other tiles. Five training captures give each wrist its own range-squared noise coefficient. Three separate captures test the band. The profile also reports signed cross-wrist differences on overlapping, marked table pixels using the recorded camera transforms. These differences include registration, incidence angle and depth errors. They cannot identify which wrist contributes the bias.

In the experimental reconstruction the raw-depth gate for a completion is `k × σ(raw Z)`. Neighbor votes use the two raw variances in quadrature. This treats neighboring errors as independent for the vote. The fitted curve describes axial scatter on opaque planes. It supplies neither a distribution for PriorDA predictions nor a way to identify background returns through transparent material. Out-of-calibration ranges use the configured fixed raw gate. Omitting the option selects the original reconstruction. The active profile is saved with each experiment. Material attribution uses the per-wrist depth gate within its measured range and `observation.material_depth_agreement_mm` elsewhere. The fallback is an engineering tolerance. Silhouette and rim tests use their own settings.

### Parallel selection against both original masks

The default pool shares segmentation and point acquisition. Candidate workers fit with full-scene occlusion and with the target isolated. Both compete against the **same full-scene observation**. The calibrated support policy participates when supplied with `--depth-uncertainty`. Configure sources, contexts and concurrency in `worker_pool`. `--single-fit` selects the older single-fitting path.

In hierarchical runs the exterior stage compares two sources of geometry. One uses cross-sections of the winning visible part envelopes. The other fits the shortlisted families from the original mask axes and depth. Both are graded against the same original wrists. The visible-cell mesh is shown as an observation reference. A material-compatible predecessor is saved in `hierarchy/exterior_incumbents.npz` and remains selected until another candidate improves its primary reward. Ties within a source use worse-wrist overlap, common held-out depth, then configured order. Identical meshes share a projection. Named assemblies also compare retained-part, observation-based and mixed-part fits.

The exterior reward uses mean wrist mask IoU times the fraction of visible pixels clear of measured free-space conflict. It subtracts `hierarchy.exterior_boundary_weight` times the mean unsupported outline fraction. The same outline cost contributes to whole-material assembly grading. Each wrist measures the lengths and separation of visible boundaries in focal-length-normalized image coordinates. Excess separation increases the cost continuously beyond the camera's sampling uncertainty. When paired registration controls are present, their measured error also contributes to uncertainty. The report records which source applied. Image borders and boundaries introduced by a measured occluder contribute no outline cost. The score uses each object's observed perimeter as its length scale. Its inputs are silhouettes and camera measurements, so changing a primitive's name or subdividing its triangles leaves the score unchanged when the projection is identical. The term cannot distinguish meshes whose silhouettes match in both wrists. Depth, topology and connectivity keep their existing roles.

Set `hierarchy.exterior_boundary_weight: 0` for the retained-geometry control. The dimensionless weight of one is an experimental choice. Setting `hierarchy.compare_retained_exterior: false` selects the preceding exterior search. Per-wrist overlap on these images measures consistency with the reconstruction inputs. Independent observations are needed to establish physical accuracy.

In the task_00031 topology-required replay, both materials passed the one-opening shell check. The right wrist supplied zero raw-depth pixels consistent with the accepted material for either beaker. The inferred walls and cavity dimensions therefore lack independent right-wrist depth validation. The requested banana-to-rim support relation remained unresolved. Silhouette overlap and a connected cavity measure image agreement and mesh topology. Physical dimensions and contact require independent evidence.

## Run statistics

From the standalone directory, `python trials/profile_run.py run CASE OUTPUT [usual reconstruction options]` runs the same workflow and saves `12_run_statistics.json` alongside the ordered review, including in retained failure diagnostics. The report attributes the CLI token count to the visual request and records wall time for the numerical stages. Nested timers include overlapping exterior workers. To summarize a past run, use `python trials/profile_run.py summarize RUN_OR_DIAGNOSTICS MATCHING_CLI_LOG` with that invocation's combined stdout and stderr.

## Parameters and provenance

[parameters.yaml](wrist_reconstruction/parameters.yaml) contains the observation, candidate-selection, optimizer, axis, silhouette, endpoint-review, shell and runtime settings. `--config experiment.yaml` overrides individual fields. For example, `coverage: {refit_order: []}` reviews the initial exterior with zero refit attempts. Each run links to its effective profile under the output's sibling `profiles/` directory. Camera calibration, instance annotations and per-capture visibility measurements stay with the input capture. Model architecture constants, arithmetic safeguards, unit conversions and display styling remain in their corresponding implementations.

The extraction copies active code from scene_reconstruction revision `3e2c2ee3c83e4bcbdfeee02fa949f699564d736b`. The two-view workflow supplies the stage order. E8.1 and its ranked-shape, stereo-centerline and straight-profile routines supply fitting. The original observation, depth, segmentation and PCL routines supply the metric samples. The topology routines supply rim measurement, aperture localization, shelling and fallback behaviour. The changes here consolidate entry points and profiles, redirect imports, rename the native binding, and remove alternative mesher dispatch and unused experiment branches. Former literals for axis validation, curve sampling, regularization and shell working-grid padding/batch size retain their source values in the profile. The package has its own semantic cache and native build. External model weights are shared separately.

## Environment

The Linux CPU parity run used Python 3.10, PCL 1.12, PyTorch 2.2.2+cpu, NumPy 1.24.4, SciPy 1.8.0, OpenCV 4.11.0, scikit-image 0.22.0, PyVista 0.44.2, VTK 9.3.1 and Pillow 9.0.1. Exact PNG comparison also uses DejaVu Sans. Solver, model, font and numerical-library versions can affect exact replay.

Install CMake, a C++17 compiler, Python development headers, PCL surface development headers and pybind11 development headers. In an environment with the model libraries already available, `python -m pip install . --no-deps` builds and installs both the package and its own native module. For a fresh CPU environment install compatible PyTorch and torch-cluster wheels before the optional model dependencies. The upstream PriorDA package pins some library versions differently from the validated workstation, so compare the exported geometry and wrist evidence against a frozen capture when changing environments.

```bash
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-cluster==1.6.3 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
python -m pip install '.[models]'
```

The example requires `mobile_sam.pt`, `depth_anything_v2_vitb.pth` and `prior_depth_anything_vitb_1_1.pth`. Source revisions for both model libraries are pinned in `pyproject.toml`. [MobileSAM checkpoint](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights) · [PriorDA weights](https://huggingface.co/Rain729/Prior-Depth-Anything)
