# Two-wrist object reconstruction

Reconstruct task-relevant objects in metres in a shared frame from a pair of calibrated wrist RGB-D captures. The main outputs are the fitted exterior in `selected.npz` and the solid or hollow material geometry in `topology/selected.npz`. This folder can be copied to another machine and built on its own.

## Replay the reference

Run from this directory in the model environment described below. Set `SAM_CHECKPOINT` to the MobileSAM checkpoint and `PRIOR_WEIGHTS` to the directory containing both PriorDA weight files. The bundled capture includes original images, aligned 16-bit depth, camera metadata, transforms, visibility controls, reviewed semantic choices and rim annotations. The numerical pipeline regenerates all masks, point samples and meshes.

```bash
case_dir=examples/task_00031
wrist-reconstruct "$case_dir" output/reference \
  --semantics "$case_dir/semantics.json" \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
python examples/verify_replay.py output/reference
```

Choose a fresh output directory for each reconstruction. The verifier compares four named-array archives, eight decoded images, the exterior decisions and the complete material report against the archived reference. The reference signatures are used only by the verifier. Time and run-specific paths are excluded.

## Reconstruct a new capture

Supply a case with the same `scene.json` and `cameras/{left_wrist,right_wrist}/` packet format as the example, including color-aligned depth and rectified color intrinsics. Use visibility controls measured for that capture or supply both wrists’ calibrated pixel and depth margins through the profile or `--visibility-margins`. Each transform maps camera optical coordinates into the capture frame. Mount and hand–eye corrections are already embodied in those supplied transforms.

```bash
wrist-reconstruct path/to/case output/new_scene \
  --instruction 'Identify and reconstruct the objects needed for this task' \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

With a fresh instruction the semantic step uses a signed-in Codex CLI and passes both images in one request. It chooses the corresponding instances, prompts, ranked families, per-object depth source, solid/hollow topology and visible landmarks. The response is cached by image content, capture, transforms, prompt and model. A replay uses the capture-bound `semantics.json` and any associated `topology.json`. New model responses can differ; frozen decisions and the same numerical environment support reproducible comparison.

## Construction and visual inspection

| Order | Source folder | Operation and result |
|---|---|---|
| 1 | `semantics/` | Bind annotations to the two cameras. Pixel landmarks and shape rankings are the semantic inputs. |
| 2 | `observation/`, `native/pcl/` | MobileSAM segments each view. For the selected instances PriorDA estimates depth with their mask pixels withheld from the sensor prior. Calibrated deprojection, organized PCL triangles and raw-depth support checks produce `masks.npz` and `observed.npz`. |
| 3 | `exterior/` | Fit the ranked straight or swept families to metric samples and both silhouettes. Compare the seed and fit with held-out evidence. Straight objects also receive the E8.1 stereo-axis comparison. |
| 4 | `coverage/` | Check the projections in both wrists, apply the configured endpoint refits and record the coverage verdict per object. Inspect `coverage.png` for the candidate progression, `wrists.png` for its placement, then `scene.png` and `meshes.png` for the 3D exterior. |
| 5 | `material/`, `render/` | Validate each solid exterior as a closed material boundary. For a hollow instance, localize the declared openings, estimate thickness from supported rim pairs, then verify the shell, cavity and entrances. A sealed hollow has zero entrances. Inspect `topology/openings.png`, `topology/sections.png`, then `topology/scene.png` and `topology/meshes.png` for the finished materials. |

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

Add `--rank-by-mask --depth-uncertainty profile.json` to a reconstruction command. The semantic decision, original MobileSAM masks, PriorDA predictions and organized point clouds are computed once. The `worker_pool` section in `wrist_reconstruction/parameters.yaml` selects raw support policies, shape sources and the parallelism limit. The supplied pool compares:

- The reviewed E8.1 exterior from each raw-support policy.
- Each admitted family's original numerical initialization, including its initial axis or centerline.
- Each admitted family's constrained E6 fit before E8.1 axis and coverage review.

Each raw-support process exports the exact family meshes and controls already computed by its solver. CPU workers then project the candidates in parallel. Identical meshes share a projection. Use `--workers 1` for the same selection in serial order. Shape families come from the captured semantic shortlist. Both wrists use the original undilated object masks and the same observed foreground-depth rule for occlusion. Each view contributes equally to mean intersection-over-union. An exact tie uses the better worst wrist, followed by the configured source and support order and stable family enumeration. The ranking tests each distinct candidate in order until its material satisfies the captured topology. Failed candidates retain their reasons in the report. An occupancy reservation is exported separately in `topology/reservations.npz` when no admissible material can be constructed.

Each object keeps its own winning mesh, raw samples, controls and applicable shape alternatives. The assembled scene reuses the admitted material to attribute raw pixels and evaluate requested contacts. The selected family's coverage and boundary verdicts remain available for review. `coverage.png` shows each distinct candidate's scored footprints with its selection marked. `report.json → worker_selection` records every candidate's two pixel counts, scores, duplicate mappings and the final published material's overlap. These scores measure agreement with the fitting images. Interior volume, wall thickness and physical grasp accuracy need separate evidence.

In the task_00031 topology-required replay, both materials passed the one-opening shell check. The right wrist supplied zero raw-depth pixels consistent with the accepted material for either beaker. The inferred walls and cavity dimensions therefore lack independent right-wrist depth validation. The requested banana-to-rim support relation remained unresolved. Silhouette overlap and a connected cavity measure image agreement and mesh topology. Physical dimensions and contact require independent evidence.

## Parameters and provenance

[parameters.yaml](wrist_reconstruction/parameters.yaml) contains the observation, candidate-selection, optimizer, axis, silhouette, endpoint-review, shell and runtime settings. `--config experiment.yaml` overrides individual fields. For example, `coverage: {refit_order: []}` reviews the initial exterior with zero refit attempts. Each run links to its effective profile under the output's sibling `profiles/` directory. Camera calibration, instance annotations and per-capture visibility measurements stay with the input capture. Model architecture constants, arithmetic safeguards, unit conversions and display styling remain in their corresponding implementations.

The extraction copies active code from scene_reconstruction revision `3e2c2ee3c83e4bcbdfeee02fa949f699564d736b`. The two-view workflow supplies the stage order. E8.1 and its ranked-shape, stereo-centerline and straight-profile routines supply fitting. The original observation, depth, segmentation and PCL routines supply the metric samples. The topology routines supply rim measurement, aperture localization, shelling and fallback behaviour. The changes here consolidate entry points and profiles, redirect imports, rename the native binding, and remove alternative mesher dispatch and unused experiment branches. Former literals for axis validation, curve sampling, regularization and shell working-grid padding/batch size retain their source values in the profile. The package has its own semantic cache and native build. External model weights are shared separately.

## Environment

The Linux CPU parity run used Python 3.10, PCL 1.12, PyTorch 2.2.2+cpu, NumPy 1.24.4, SciPy 1.8.0, OpenCV 4.11.0, scikit-image 0.22.0, PyVista 0.44.2, VTK 9.3.1 and Pillow 9.0.1. Exact PNG comparison also uses DejaVu Sans. Solver, model, font and numerical-library versions can affect exact replay.

Install CMake, a C++17 compiler, Python development headers, PCL surface development headers and pybind11 development headers. In an environment with the model libraries already available, `python -m pip install . --no-deps` builds and installs both the package and its own native module. For a fresh CPU environment install compatible PyTorch and torch-cluster wheels before the optional model dependencies. The upstream PriorDA package pins some library versions differently from the validated workstation, so use the verifier when changing environments.

```bash
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-cluster==1.6.3 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
python -m pip install '.[models]'
```

The example requires `mobile_sam.pt`, `depth_anything_v2_vitb.pth` and `prior_depth_anything_vitb_1_1.pth`. Source revisions for both model libraries are pinned in `pyproject.toml`. [MobileSAM checkpoint](https://github.com/ChaoningZhang/MobileSAM/tree/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights) · [PriorDA weights](https://huggingface.co/Rain729/Prior-Depth-Anything)
