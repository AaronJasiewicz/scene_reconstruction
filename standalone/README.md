# Two-wrist object reconstruction

Reconstruct task-relevant objects in metres in a shared frame from a pair of calibrated wrist RGB-D captures. Start at the run's `scene.json`. Its entity table links each identified object to its observation record and final material mesh. This package runs independently of HARBOR_DOCK.

## December 10 reference and comparison protocol

The [scene-contract replay](output/banana_beakers_20261210_scene_contract/00_REVIEW.md) read the [December 10 capture](../archive/outputs/standalone_pre_scene_contract/banana_20261210T045452Z/input/) with frozen semantic annotations. The numerical fit keeps measured points when incident triangles disappear, retains seeds before optimization, and compares scene-aware and isolated-object candidates against both original silhouettes. Material admission distinguishes solid, open hollow and evidenced sealed hollow. The exporter reads back each PLY and reconciles the material IDs with the semantic inventory.

| Object | Selected candidate | Left / right mask IoU |
|---|---|---|
| Banana | Isolated-object reviewed sweep | 0.907 / 0.917 |
| Large beaker | Full-scene cylinder seed with one opening | 0.927 / 0.939 |
| Small beaker | Isolated-object tapered fit with one opening | 0.976 / 0.949 |

All three material meshes were byte-identical across two replays. The strict exterior coverage verdict remained unmet for all three. New-capture comparisons use fresh wrist RGB-D packets, contemporaneous arm poses, the same numerical profile and an image-level instruction. Use the per-wrist silhouette scores and the material sections to compare runs. A new pose of familiar objects tests placement sensitivity. New object shapes also test the supported family library.

Each run writes `00_REVIEW.md` with the available images in inspection order, the scene manifest and numerical evidence. Earlier runs are listed in the [standalone run archive](../archive/outputs/standalone_pre_scene_contract/README.md).

## December 10 fresh-image trials

All three runs used fresh wrist RGB-D, the same object-neutral instruction and the reference numerical profile. Each semantic request saw only its own pair. The first semantic request for the changed-pose capture timed out at 180 s. Its retry and the different-object trial used a 360 s request window. Runtimes below cover the completed invocation.

| Trial | Captured pair | Ordered outputs | Exported / identified | Runtime |
|---|---|---|---:|---:|
| Repeatability | [RGB-D preview](inputs/scene_20261210T071341Z/capture.jpg) | [Review](output/scene_20261210T071341Z/00_REVIEW.md) | 3 / 3 | 248 s |
| Changed pose and occlusion | [RGB-D preview](inputs/scene_20261210T071607Z/capture.jpg) | [Review](output/scene_20261210T071607Z/00_REVIEW.md) | 3 / 3 | 411 s |
| Different objects | [RGB-D preview](inputs/scene_20261210T072411Z/capture.jpg) | [Review](output/scene_20261210T072411Z/00_REVIEW.md) | 1 / 3 | 300 s |

The familiar scenes each yielded a solid banana and two open cups. Repositioning them reduced the tall cup’s material-mask IoU from 0.949 / 0.930 to 0.817 / 0.856 (left / right wrist). The new scene contained a vase, dried stems and a ladle. The reader identified all three. Its shape shortlist was empty for the ladle and the stems, leaving the numerical workers with zero candidates for either object.

| Different-object inventory | Requested design | Material result | Left / right material IoU |
|---|---|---|---|
| `black_vase` | open_hollow | uniform_shell | 0.961 / 0.967 |
| `wood_handled_ladle` | open_hollow | Empty shape shortlist; no exterior to fit | — |
| `dried_flower_arrangement` | solid | Empty shape shortlist; no exterior to fit | — |

The vase yielded a shell with one opening. Scores measure overlap with the original wrist masks. This trial recorded neither independent physical dimensions nor a grasp. The first generalization gap demonstrated here is the handoff from semantic identification to a fit-ready representation for a compound or branching shape.

The [compound trial on the same captured pair](output/scene_20261210T072411Z_compound/00_REVIEW.md) froze a fresh visual reading and reran the numerical pipeline. It identified the ladle as five parts and split the floral arrangement into several stems. The vase exported as material. The ladle's finished mask IoU was 0.869 / 0.794 with an open scoop; two fixed joins were inferred and two remained unresolved (7.8 and 29.7 mm sampled gaps). The pale flower also exported as partial material. Four further stems failed the two-wrist checks. A cropped item was localized in only one wrist. The run took 67 seconds after semantic annotation. The [graded part candidates](output/scene_20261210T072411Z_compound/02_parts_candidates.png) and [exported 3D views](output/scene_20261210T072411Z_compound/09_exported_scene.png) show the remaining gaps.

## Replay the bundled capture

Run from this directory in the model environment described below. Set `SAM_CHECKPOINT` to the MobileSAM checkpoint and `PRIOR_WEIGHTS` to the directory containing both PriorDA weight files. The bundled capture includes original images, aligned 16-bit depth, camera metadata, transforms, visibility controls, reviewed semantic choices and rim annotations. The numerical pipeline regenerates all masks, point samples and meshes.

```bash
case_dir=examples/task_00031
wrist-reconstruct "$case_dir" output/reference \
  --semantics "$case_dir/semantics.json" \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

Choose a fresh output directory. The saved semantics freeze the input interpretation. The historical verifier compares exact images and archives from an earlier algorithm and is available for that revision.

## Reconstruct a new capture

Supply a case with the same `scene.json` and `cameras/{left_wrist,right_wrist}/` packet format as the example, including color-aligned depth and rectified color intrinsics. Use visibility controls measured for that capture or supply both wrists’ calibrated pixel and depth margins through the profile or `--visibility-margins`. Each transform maps camera optical coordinates into the capture frame. Mount and hand–eye corrections are already embodied in those supplied transforms.

```bash
wrist-reconstruct path/to/case output/new_scene \
  --instruction 'Identify and reconstruct the objects needed for this task' \
  --checkpoint "$SAM_CHECKPOINT" --prior-weights "$PRIOR_WEIGHTS"
```

With a fresh instruction the semantic step uses a signed-in Codex CLI and passes both images in one request. It chooses the corresponding instances, prompts, ranked families, per-object depth source, solid/hollow topology and visible landmarks. The response is cached by image content, capture, transforms, prompt and model. A replay uses the capture-bound `semantics.json` and any associated `topology.json`. New model responses can differ; frozen decisions and the same numerical environment support reproducible comparison.

## Scene contract and stage ownership

| Order | Owner | Reads → writes |
|---|---|---|
| 1 | Semantic reader | Frozen wrist RGB and task → `semantics.json`. One physical ID, task roles, shape shortlist and design per object. Each wrist supplies localized native-image prompts with visibility, or explicitly records occlusion or out-of-view. |
| 2 | Observation | Frozen prompts and RGB-D → instance masks and wrist-tagged metric samples. A missing return removes that measurement. Every surviving raw-supported sample remains available even when no neighboring triangle survives. |
| 3 | Candidate workers | Shared masks and samples → independent family seeds, fitted shapes and reviewed shapes. A shape prior supplies continuity through an observation gap. Optimization keeps each candidate in its proposed family. Stereo can seed a shape with sparse depth when corresponding mask centerlines triangulate. |
| 4 | Grader and material builder | Candidates and the original full scene → ranked candidates, then the first material satisfying its design per object. Optional selected physical-contact refinement runs on that material. Final material overlap is recorded separately. |
| 5 | Export | Material archive → individual PLYs in the capture frame, `objects/*.json`, and `scene.json`. Each identified ID receives a row. A missing mesh, partial link geometry or empty inventory produces a partial export and CLI exit 2. |

**Model the geometry needed for the action.** Use `solid` for occupied exterior geometry, including obstacles where an opening has no operational relevance. Use `open_hollow` when the action depends on an opening. Record its task use and at least one native-image interior pixel for each declared entrance. `sealed_hollow` needs all three pieces of evidence: a task consequence of the cavity, the construction that implies an interior, and a visible closure cue localized to the object in a named wrist. These are three required predicates, not a learned probability. The cavity remains a semantic inference. Historical annotations retain their documented origin. A legacy hollow with an empty opening list needs an explicit sealed decision to replay.

The [scene and entity schema](wrist_reconstruction/scene.schema.json) defines the manifest and its linked object records. A localized wrist entry is `[visibility, mask pixels, pixels with positive raw depth]`; an absent view stores one visibility value. A positive return may hit the background through a transparent wall. The annotation pointer resolves the original box, clicks, design evidence and family shortlist. `report.json` owns grades and numerical diagnostics. The scene stores each capture-time optical-to-platform transform once. All exported geometry uses metres in that frame. An occupancy reservation is tracked separately when no admissible material exists. A complete inventory establishes material availability; use the visibility, depth evidence and fit verdict when evaluating contact geometry.

### Numbered reconstruction outputs

Open `00_REVIEW.md` in the run folder. Its links follow the filenames on disk.

| Stage | Visual |
|---|---|
| 01 | `01_cross_wrist.png` overlays the observed points and original masks. |
| 02 | `02_candidates.png` grades whole-object families, `02_parts_candidates.png` grades the projected union of an assembly, and `02_coverage.png` shows single-fit coverage when requested. |
| 03–05 | `03_exterior_wrist_fit.png`, `04_exterior_scene.png` and `05_exterior_meshes.png` show the selected exterior before shelling. |
| 06–08 | `06_openings.png`, `07_sections.png` and `08_contacts.png` show the applicable opening, material and contact checks. |
| 09–10 | `09_exported_scene.png` and `10_exported_meshes.png` show exported material together and individually. The short names `scene.png` and `meshes.png` point here. |
| 11 | A run-specific follow-up audit can appear as `11_reconstruction_audit.png`. |

### Compound and articulated geometry

A banana can follow one smooth centerline with a radius at each control. Its varying-radius sweep is one exterior family. A ladle can instead have a solid grip, a shaft and a concave bowl. The standalone reader keeps them under the same physical ID, with one original MobileSAM mask per wrist. It describes the visible parts using image-space polygons and names their connections. Metric geometry comes from fitting boxes, cylinders, ellipsoids or capped half-ellipsoids to these observations and available depth. Part polygons select measured pixels inside the original mask. Each fit also uses the parent silhouette and foreground occlusion evidence.

The grader projects the **combined** geometry back into both original masks. Each wrist supplies an uncovered-area and exterior-area check. The ranked candidates share one geometric scale perturbation per trial. Each wrist must cover at least 65% of its mask, with at most 5% of the visible projection outside its calibrated band at the default settings. The grader checks the finished material as well as the exterior. Each opening belongs to exactly one part, so a bowl can be shelled while its handle stays solid. `assembly` in the numerical profile lists the fitting and acceptance settings. The evidence and candidate scores live in `report.json`.

Each admitted object record carries its root pose in the capture frame, component dimensions in metres, half-open face ranges in its material PLY, and the parent-to-child transforms at capture. A fixed tree describes a compound. Revolute and prismatic edges describe articulated geometry. Two ordered stereo landmarks can establish a metric joint axis in the parent frame. The report marks an unlocalized axis explicitly when the images cannot establish it. A single capture establishes neither joint limits nor a collision-free range of motion. The parts retain individual surfaces, including interfaces at attachments. Each fixed edge reports its sampled 3D gap. An inferred connector is tagged and projected separately in both wrists. A rejected connector leaves the observed parts in a `partial_material` PLY. A movable link without a localized axis also yields partial material. The optional contact skill can measure an assembly at its captured pose. This representation follows the Stage 02 distinction between instance, parts and joints and stays inside the standalone module.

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

For each object the grader ranks eligible shapes by mean native-mask IoU across wrists multiplied by the fraction of visible projected pixels without confirmed free-space conflict. It breaks ties by worse-wrist IoU, lower median distance to the raw cells withheld by all participating workers, then configured order. A lack of measured free-space evidence contributes no conflict. Duplicate meshes share their projection. Each distinct candidate is tried for material admission in ranked order. The report retains individual scores, material rejection reasons and the selected candidate. The same images guide fitting and score silhouettes; this is a consistency score, not independent evidence of accuracy. Occluded volume follows the shape family. Reasoning about hidden material beyond the existing contact skill is a future stage.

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
