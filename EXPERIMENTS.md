# Reconstruction experiment tree

All measured comparisons below use the frozen two-wrist banana and beaker capture, its MobileSAM instance masks and the calibrated right-arm mount unless indicated. Each indented branch inherits its parent’s inputs. Links lead to local results, including archived trials. Mask overlap measures agreement with these two images. Independent 3D dimensions and grasp accuracy remain unmeasured. [Capture](input/task_00031/scene.json)

## Current starting point for task_00031

The selected mesh is a capture-specific visual baseline in `platform_base_link`, in metres. Use it for side-by-side comparisons as the generation process changes. The beaker meshes describe exterior envelopes. Grasp clearance and physical dimensions still need independent validation. The banana’s hanging tip falls 52.8 px short in the left image and 32.0 px in the right. [Archived mesh](output/task_00031_selected_shapes/selected.npz) · [3D view](output/task_00031_selected_shapes/scene.png) · [Both wrist projections](output/task_00031_selected_shapes/wrists.png)

1. Start with the frozen RGB-D pair, camera intrinsics and mount-corrected wrist poses. MobileSAM supplies the original per-instance masks. Use raw banana depth and masked Prior Depth Anything for both beakers, withholding target pixels from the depth prior. PCL triangulates each wrist’s observations. The opposite-wrist filter keeps points supported by the other mask or visibility evidence and withholds contradicted samples. [Capture](input/task_00031/scene.json) · [Frozen masks](output/archive/task_00031_priorda_masked/masks.npz) · [Filter report](output/archive/task_00031_priorda_masked_opposite_refit/refit.json) · [Filtered input mesh](output/archive/task_00031_priorda_masked_opposite_refit/pcl.npz)
2. Intersect the two original silhouette cones on a 2 mm grid and select the depth points inside. Fit a seven-station tapered capsule chain for the banana and one circular frustum per beaker. The SciPy objective uses depth, a 0.35 hull-surface multiplier, and exterior and contour-coverage terms from both wrists. The silhouette band is 0 px.
3. Take the **banana** from `bounded_fit.npz`. The strict clip used a 1.5 mm inset on this grid and rasterized within both original masks. Take **both beakers** from `fit.npz` to preserve the fitted walls. The selected archive ends at these two outputs, before any CGAL wrapping. [Historical banana source](output/task_00031_silhouette_primitives_e3/strict_bounded_fit.npz) · [Historical beaker source](output/task_00031_silhouette_primitives_e1_fit_only/fit.npz)

To reproduce the selection from the frozen masks and filtered cloud, run from the repository root with the viewer dependencies installed and choose an empty replay directory. These steps reproduced all three vertex and triangle arrays exactly in the checkpoint environment.

```bash
OPENBLAS_NUM_THREADS=1 python -m scene_reconstruction.silhouette_primitives input/task_00031 \
  output/archive/task_00031_priorda_masked/masks.npz \
  output/archive/task_00031_priorda_masked_opposite_refit/pcl.npz \
  output/replay_selected --tube banana --frustum left_beaker --frustum right_beaker \
  --voxel-mm 2 --hull-surface-weight 0.35 --bounded-only
python - <<'PYTHON'
from pathlib import Path
from scene_reconstruction.surfaces import load_surfaces, save_surfaces

replay = Path("output/replay_selected")
fitted, frame, _ = load_surfaces(replay / "fit.npz")
clipped, _, _ = load_surfaces(replay / "bounded_fit.npz")
fitted["banana"] = clipped["banana"]
save_surfaces(replay / "selected.npz", fitted, frame, "visually_selected")
PYTHON
```

## Tested combinations

- **Depth observations → surface triangles**
  - **Raw RGB-D** → organized PCL triangles and an independent PyVista implicit fit. Also tested a 12 px cross-wrist free-space margin before both meshers. [Raw](output/task_00031/reconstruction.json) · [12 px](output/archive/task_00031_silhouette_12px/reconstruction.json)
  - **Depth completion on the two beakers**, with raw banana depth in every branch
    - Nearest-neighbor interpolation → PCL. DFNet → PCL, tested with the original settings and with the 12 px margin. [Interpolation](output/archive/task_00031_interpolate/reconstruction.json) · [DFNet](output/archive/task_00031_dfnet/reconstruction.json) · [DFNet + margin](output/archive/task_00031_dfnet_silhouette_12px/reconstruction.json)
    - Prior Depth Anything → PCL. Compared all valid depth priors with priors withheld inside the target masks (`priorda_masked`). [All priors](output/archive/task_00031_priorda/reconstruction.json) · [Masked priors](output/archive/task_00031_priorda_masked/reconstruction.json)
      - Masked priors → PCL with a fixed 12 px margin, or with a margin measured from checkerboard and table observations. [Fixed margin](output/archive/task_00031_priorda_masked_silhouette_12px/reconstruction.json) · [Measured margin](output/archive/task_00031_priorda_masked_visibility/visibility.json)
      - Masked priors → keep points inside both silhouettes → PCL and PyVista refit. Also tested an opposite-wrist mask check that admits points with occlusion evidence. The **PCL from this latter run** supplies the manual fitting branch below. [Strict masks](output/archive/task_00031_priorda_masked_strict_refit/refit.json) · [Opposite mask with occlusion](output/archive/task_00031_priorda_masked_opposite_refit/refit.json)
  - **Pose-conditioned Depth Anything 3 on all three objects** → PCL and PyVista. Small was visually preferred to Large 1.1. A separate trial removing the right-arm mount correction was reported worse during review. Its result folder is unavailable in this checkout. [Small](output/task_00031_da3_small/reconstruction.json) · [Large comparison](output/archive/task_00031_da3_large_1_1/comparison.json)
    - Small → PCL with a measured free-space margin → optional Taubin smoothing. A sibling trial used **single-pixel free-space rejection**, the visually preferred surface baseline. [Surface comparison](output/archive/task_00031_da3_small_surface/wrist_comparison.png)
      - Single-pixel PCL → retain triangles within both projected bounding boxes, or within both original SAM silhouettes. The strict silhouette result was preferred for image alignment. [Both constraints](output/archive/task_00031_da3_small_two_view_bounds/comparison.json)
      - CGAL Alpha Wrap was applied independently to the single-pixel PCL and its strict two-silhouette variant, with 4 mm alpha and 0.5 mm offset. [Wrap comparison](output/archive/task_00031_cgal_alpha_wrap/scene_comparison.png)
- **Masked PriorDA branch → object volumes**. Start with its occlusion-filtered PCL above, build a two-view visual hull on a 2 mm grid and select depth samples inside it. The manual models are a tapered capsule chain for the banana and a circular frustum for each beaker exterior. The standalone hull was also rendered for comparison. [Hull and fitting stages](output/task_00031_silhouette_primitives/scene_comparison.png)
  - **E0** → depth + silhouette fit with a 0.35 hull-surface residual multiplier → hard hull intersection → CGAL wrap with inset retries. The **direct-wrap control** wraps the fit once, bypassing intersection. [E0](output/task_00031_silhouette_primitives/comparison.json) · [Direct wrap](output/archive/task_00031_silhouette_primitives_direct_wrap/comparison.json)
    - **EMS substitution, retired** → upstream superquadric fits with local one-to-three-part selection and silhouette refinement → E0 intersection and wrap. The right-wrist banana tip improved, but the final shapes had visible seams and poorer whole-banana overlap. [Archived 3D comparison](output/archive/task_00031_e0_ems/baseline_vs_ems_scene.png)
  - **E1** → stop at the manual fit with weight 0.35. This is the reference for isolating fitter changes. [E1](output/task_00031_silhouette_primitives_e1_fit_only/comparison.json)
    - **E2a** → reduce the weight to 0.10. Hanging-tip gaps in left/right wrist pixels went from 50.0/32.3 to 50.3/32.8. The terminal radius changed from 22.91 to 22.83 mm. [3D comparison](output/task_00031_silhouette_primitives_e2a/e1_vs_e2a_scene.png) · [Measurements](output/task_00031_silhouette_primitives_e2a/comparison.json)
    - **E2b** → omit the hull-surface residual. The hanging-tip gaps were 50.3/32.6 px (left/right) and the terminal radius was 22.83 mm. E1 remains the tip reference on this capture. The nearest original cloud samples projected 0.0/3.0 px from the marked tip. After opposite-view filtering the distances were 55.2/37.0 px, then 58.5/40.0 px after hull admission. The earlier filter accounts for most of the loss of depth support near the tip. [Wrist overlays and point coverage](output/task_00031_silhouette_primitives_e2b/e1_e2a_e2b_wrists.png) · [Matched 3D fits](output/task_00031_silhouette_primitives_e2b/e1_e2a_e2b_scene.png) · [Measurements](output/task_00031_silhouette_primitives_e2b/comparison.json)
    - **E3, absolute band** → keep weight 0.35 and soften both silhouette residuals over the checkerboard band (20 px left, 23 px right). Admit more of the same filtered depth cloud and intersect the fit with the expanded cones. Both runs stop before CGAL. Against a matched strict clip, the hanging-tip gaps fell from 52.8/32.0 to 26.9/9.4 px. The terminal radius grew from 22.91 to 23.94 mm, and original-mask IoU fell for all three objects in both wrists. [Strict and E3 wrist projections](output/task_00031_silhouette_primitives_e3/strict_vs_e3_wrists.png) · [Matched 3D fits](output/task_00031_silhouette_primitives_e3/strict_vs_e3_scene.png) · [Measurements](output/task_00031_silhouette_primitives_e3/comparison.json)
    - **E3, centered scatter (current fitting default)** → same weight, cloud, soft loss and hull clip. Removing the median XY displacement from the board residuals when sizing the band gives 3 px left and 4 px right. With the original poses, clipped-mesh overlap improves over the absolute band for every object in both wrists. Hanging-tip gaps are 31.4/10.8 px, between strict (52.8/32.0) and wide (26.9/9.4). The fitted terminal radius is 24.37 mm. The board scatter measures variation over one board pose. Absolute task-frame accuracy remains unmeasured. [Wrist comparison](output/task_00031_silhouette_primitives_e3_scatter/band_comparison_wrists.png) · [3D comparison](output/task_00031_silhouette_primitives_e3_scatter/band_comparison_scene.png) · [Measurements](output/task_00031_silhouette_primitives_e3_scatter/comparison.json)

    - **E3, fixed exterior hinge** → freeze nominal depth admission and contour coverage, fit with an 8 or 10 px exterior dead band, then clip once on the 2 mm fit lattice. A separate 10 px clip-only control reproduced the original strict fit vertices and faces exactly before clipping. Banana hanging-tip gaps were 50.2/32.3 px for that control, 50.6/33.0 at 8 px, and 50.9/33.0 at 10 px. The 10 px allowance represents approximately 5.1–8.9 mm at the median projected object depths in these images. [Wrist projections](output/task_00031_exterior_band/wrists.png) · [Matched 3D meshes](output/task_00031_exterior_band/meshes.png)
      - **E4, depth-ordered occlusion** → from the 10 px hinge, exempt projected samples behind a measured segmented foreground by more than the upstream 6 mm margin. The left beaker’s envelope increased from 273.5 to 286.2 mL. Under a common visibility audit its left-wrist IoU stayed at 0.912 and right-wrist IoU fell from 0.779 to 0.750. In the right image 945 pixels beyond the band had foreground evidence and 639 remained unexplained (maximum further overrun 18.46 px). The banana tip and right beaker showed no improvement. The selected reference above remains the visual baseline. [Paired metrics](output/task_00031_exterior_band/comparison.json) · [E4 projection audit](output/task_00031_exterior_band/e4_10/comparison.json)

      - **E4.1–E4.3, observed foreground and occlusion** → select the band using the receiving beaker’s mean visible IoU in the two wrists (matched controls at 0, 2, 4 and 8 px). The best tested positive band was 8 px, only 0.0009 ahead of 4 px. All variants use the archived selection of a clipped banana and unclipped beaker exteriors. E4.1 uses the union of the target and other masks for the exterior; E4.2 requires reliable nearer raw depth; E4.3 fades the exterior residual over 6–12 mm behind that surface. Each wrist abstains outside its field of view. Under a common hard-depth visibility audit, receiving-beaker left/right IoU was 0.913/0.715 for the control, 0.909/0.654 for mask union, 0.920/0.713 for hard depth and 0.919/0.715 for smooth depth. The smooth variant shortened the banana’s hanging-tip gaps to 17.1/3.6 px, but the control already reached 16.8/4.1 px. The archived reference remains the visual baseline. [Receiving-beaker projections](output/task_00031_occlusion_constraints/receiving_beaker.png) · [Matched 3D shapes](output/task_00031_occlusion_constraints/meshes.png) · [All object metrics and band sweep](output/task_00031_occlusion_constraints/comparison.json)

## E5 — Observation-first fitting and provenance

This branch starts from the original masked PriorDA point cloud, before opposite-wrist rejection. It computes sensor support, prediction support, independently contradicted free space and hidden or unknown rays before proposing any shape. Candidate generation uses the same families as the archived reference. The silhouettes and raw depth then validate each hypothesis. The banana receives the selected silhouette subtraction; both beakers retain their fitted envelopes. [Observed triangles and wrist projections](output/task_00031_e5_observation_first/evidence_wrists.png) · [Construction and measurements](output/task_00031_e5_observation_first/evidence.json)

| Trial in order | Visual finding on this capture | Added banana end surface (cm²) | Fraction of that area within 6 mm of original banana depth |
| --- | --- | ---: | ---: |
| Archived reference | Preferred overall banana shape | 0 | — |
| E3, 8 px | Distorted extremities | 121.2 | 24.9% |
| E4.1, mask union | Largest artificial expansion at the ends | 155.8 | 14.2% |
| E4.2, hard depth | Reduced expansion; distorted ends persist | 116.5 | 24.9% |
| E4.3, smooth depth | Similar to hard depth | 116.3 | 25.0% |
| E5, observation-first | Smaller end protrusions, thinner banana, poorer beaker outlines | 9.3 | 14.6% |

The area audit counts triangle centroids outside and more than one 2 mm grid cell from the archived banana, weighted by triangle area. An end is the region nearest either terminal station of the archived seven-station centerline. Only 5.1% of E4.1's added end area projected into both original banana masks. Another instance's silhouette covered 41.4% in at least one wrist where the banana mask was absent. The counts use area-weighted triangle centroids. Distance to the original cloud tests proximity to same-object depth. Unobserved back surfaces can be physically real. Each E4 object had an independent fit; other objects contributed their wrist masks and, in depth modes, raw foreground readings. No other fitted mesh entered the banana fit. [Color-coded support](output/task_00031_e5_observation_first/banana_support.png) · [Ordered 3D comparison](output/task_00031_e5_observation_first/meshes.png) · [Audit against original, admitted and sampled depth](output/task_00031_e5_observation_first/banana_provenance.json)

E5 retained 27,951 raw-backed banana samples, 973 receiving-beaker samples and 1,312 source-beaker samples. The receiving beaker's partially predicted initialization improved visible IoU from 0.552/0.591 to 0.716/0.709 (left/right). The archived beaker scored 0.904/0.722 on the common E4 visible-mask audit. E5's banana envelope was 105.9 mL compared with 157.5 mL in the archive. Conservative free-space tests found no conflict on the sampled final surfaces; their calibrated footprints are 20/23 px and axial tolerances 118/83 mm. Geometry and physical grasp accuracy remain unverified. Retain the archived reference for refinement.

## E5.1–E5.5 — Hard-boundary fitting

This series reuses the E5 observation-first partial surfaces. All runs share the frozen wrist transforms and masks. Each source sample is reprojected to verify its recorded pixel and raw optical depth. Samples are averaged per occupied 2 mm cell before a fixed 80/20 split. A common 4 px band was used for the stage comparisons. The tolerance sweep is a sensitivity test on this capture. [Matched 3D meshes](output/task_00031_hard_hull/meshes.png) · [Both original wrist views](output/task_00031_hard_hull/wrists.png) · [2, 4 and 8 px hulls and fits](output/task_00031_hard_hull/bands.png)

| Stage | Construction | Result on task_00031 |
| --- | --- | --- |
| E5.1 | Dilate each original mask by 2, 4 or 8 px in Euclidean image distance and intersect its calibrated viewing cone with the other wrist's cone on a 2 mm grid. | The receiving beaker's allowable volume increases from 374 to 423 to 534 mL. This measures the available space including unobserved regions. |
| E5.2 | Seed the manual station templates from the hull. SLSQP minimizes robust raw-depth residuals and regularizes length, radii and rotation under a separate two-wrist inequality. | At 4 px the receiving beaker shrinks to a 48 mL tapered envelope. Sparse depth alone gives poor coverage. |
| E5.3 | Add soft exterior and contour-coverage residuals against the original masks. | At 4 px all three intact fits pass. At 2 px the receiving-beaker candidate fails the mesh audit and is omitted. Increasing the band to 8 px increases apparent banana volume from 141 to 170 mL. |
| E5.4 | Expand the hard admissible region only behind another mask or a marked occluding region with reliable raw foreground depth. Compare fresh and strict-fit starts. | At 4 px the receiving beaker gains 125 hidden pixels outside its left-wrist band. Visible mask intersection-over-union rises from 0.548/0.634 to 0.653/0.829 (left/right). The banana retains its E5.3 fit. |
| E5.5 | Fit two frustum initializations and 3-, 5- and 7-station tapered capsule chains to every entity. Rank feasible candidates by held-out depth, both visible silhouettes and parameter count. | The selector chose the 7-station banana and 5-station chains for both beakers. The latter develop visible lobes. The raw-depth score improves while the receiving beaker loses silhouette coverage. |

The E5.2–E5.5 fit preserves the seeded centerline proportions and adjusts its rigid pose, overall length and station radii. Earlier fits allowed individual station centers to move. Comparisons across those two series reflect both changes. Occlusion requires at least five agreeing same-region raw depth samples in a 3 × 3 neighborhood within 6 mm and a mesh in back by more than 6 mm at that pixel. The tolerances are experimental. The two wrist measurements and the partial depth split come from a single capture.

During optimization, each station contributes its worst sampled clearance per wrist. A failed mesh audit triggers a denser constrained fit. The independent audit projects all triangles at native resolution and checks all vertices, edge midpoints and triangle centroids against the continuous boundary. An admitted mesh has zero violating pixels in both wrists. Marching cubes extracts the untouched primitive field on a 2 mm grid. Solver convergence is recorded separately from geometric admission. Both admitted E5.4 beaker fits reached the iteration limit. [Common metrics, endpoint gaps and volumes](output/task_00031_hard_hull/comparison.json) · [E5.4 solver and per-wrist audit](output/task_00031_hard_hull/5.4_4/report.json) · [All automatic candidates](output/task_00031_hard_hull/5.5_4/report.json)

The archived receiving beaker has visible overlap of 0.904/0.722 and an exterior envelope of 291 mL. E5.4 gives 0.653/0.829 and 148 mL. The archived reference remains the comparison baseline. These volumes describe the solid exterior approximation. Beaker capacity, rim thickness and physical accuracy require independent measurements.

## E6 — Stereo initialization and ranked families

One Astra image request ranked two plausible exterior representations per object using the frozen left and right RGB images. It selected a variable-radius sweep then a uniform sweep for the banana, and a tapered cylinder then a cylinder for each beaker. All six candidates received the same wrist evidence, 4 px boundary, depth-confirmed occlusion rule, and deterministic raw-depth split as E5.4. [Ranked input](input/task_00031/shape_hypotheses.json) · [Matched 3D meshes](output/task_00031_ranked_shapes/meshes.png) · [Original wrist overlays](output/task_00031_ranked_shapes/wrists.png)

**E6.1, observation-based initialization.** For a sweep, extract the longest endpoint geodesic on the medial axis of the main mask component in each camera. Score possible triangulations by reprojection error, parallax, consistency of apparent metric widths and available foreground-depth evidence. Ordered alignment tests both path directions and allows unmatched ends. Initialize center and radius B-splines at six controls from accepted pairs, using local mask half-widths, camera focal lengths and corroborating measured front depth. The banana yielded 32 matches over 91% / 70% of the left / right paths, with median / 90th-percentile reprojection errors of 0.78 / 1.18 px. These measure agreement between skeleton observations. They do not establish the true centerline. For a straight solid, test gravity and measured-cloud principal axes against both masks' projected extents and raw depth, and estimate axial limits and radii. [Stereo correspondence diagnostic](output/task_00031_ranked_shapes/banana_matches.png)

**E6.2, constrained optimization.** Each family has its own parameters. Sweep centers and radii move jointly under curvature and radius-slope penalties. A cylinder shares one radius along a free straight axis. A frustum has two radii and a taper penalty. The fits use a weak seed-deviation cost, the original contours, metric raw-depth residuals and per-wrist inequalities. Straight candidates can start from a smaller feasible version of the observed seed. The hull supplies only the spatial boundary. Each mesh is extracted on a 2 mm grid and must pass the E5 native triangle audit. All shortlisted candidates are evaluated. Among feasible candidates, semantic preference breaks tradeoffs. A lower-ranked candidate can supersede the current choice by matching or improving both wrist overlaps and lowering median held-out depth error. The input split checks surface prediction on this capture.

| Exterior | Admitted family | Archived visible IoU, L/R | E6 visible IoU, L/R | E6 held-out depth error, median / p90 |
| --- | --- | --- | --- | --- |
| Banana | Variable-radius sweep | .801 / .844 | .866 / .911 | 4.71 / 13.42 mm |
| Receiving beaker | Cylinder, second choice | .904 / .722 | .589 / .730 | 10.40 / 16.39 mm |
| Source beaker | Tapered cylinder | .944 / .770 | .754 / .929 | 8.63 / 18.11 mm |

The two annotated banana endpoints give different results. The hanging-tip gap fell from 52.8 / 32.0 to 15.7 / 0.0 px (left / right); the other tip changed from 10.6 / 10.3 to 0.0 / 12.5 px. Banana exterior volume was 159.0 mL versus 157.5 mL archived. The receiving-beaker seed for the selected cylinder was 306.7 mL and its admitted fit was 120.2 mL. Even the archived 291.1 mL envelope violates the E6 boundary in 153 left pixels and 3,401 right pixels. This identifies a conflict between the archived shape and the allowed space; the capture alone cannot apportion it among mask coverage, calibration, and shape error. The selected meshes converged and had zero violating pixels in both wrists. In visual review, the operator singled out the E6 constrained banana as a good match in overall shape and flagged the cyan receiving beaker as the exception. Use the E6 banana as a visual comparison for subsequent sweep fits and the archived receiving beaker for subsequent vessel fits. EMS primitives and ARAP remain separate comparison branches. [Per-candidate diagnostics](output/task_00031_ranked_shapes/report.json) · [Matched metrics and endpoint gaps](output/task_00031_ranked_shapes/comparison.json)

## E7 — Mesh acceptance, seed priors and support relationships

All comparisons use the frozen E6 shape rankings, captured calibration, original masks, 4 px expanded boundary, 6 mm occlusion test and the same voxel split. The saved partial surfaces match the vertices and faces reproduced from the archived masked PriorDA run and original raw depth for all three objects. Two opposed mesh views and both native wrist projections include the E6 seed and fitted reference. [Matched meshes](output/task_00031_relational_fit/meshes.png) · [Wrist overlays](output/task_00031_relational_fit/wrists.png) · [Common measurements](output/task_00031_relational_fit/comparison.json)

| Experiment | Change | Result on task_00031 |
| --- | --- | --- |
| E7.1 | Compare 0.1%, 0.5% and 1% unexplained exterior area per projected footprint. Require a maximum 2 px excursion beyond the allowed boundary and all vertices in frame. The optimizer retains the E6 spatial inequalities. | 0.1% admits the cyan frustum with one exterior pixel (0.014% in the left wrist). The selected banana and pink beaker reproduce the E6 mesh arrays. At both higher thresholds the cyan fit stays the same, while the banana’s right-wrist overlap falls from .911 to .875. Subsequent trials use 0.1%. |
| E7.2 | Estimate separate seed uncertainties with alternative axes and three deterministic depth resamples. Penalize translation, axial rotation, length and radii relative to those uncertainties. Confidence floors are 6 mm translation, 5° rotation and the larger of 3 mm or 8% per dimension. | Cyan axis uncertainty is 5.0° and pink 60.3°. The cyan axis tilt falls from 11.7° to 5.7° and left/right visible IoU rises from .618/.747 to .685/.843. Median cyan depth residual rises from 8.10 to 9.94 mm. |
| E7.3 | One Astra request proposes supports from RGB. Fit a tabletop to sampled raw depth and penalize signed table and rim gaps during two ordered coordinate sweeps, retaining admitted improvements. | The inferred banana-to-rim gap falls from 24.49 to 24.30 mm. E6 seed and E6 fit measure 0.39 and 28.43 mm respectively with the same contact query. Table estimates disagree by 17.6 mm between wrists, weakening the plane term. |
| E7.4 | Consider unmatched skeleton ends, using local same-view raw depth, silhouette width and opposite-view admissibility. | The right wrist contributes 13 samples spanning 52.9 mm at one end. The fitted far-tip gap improves from 23.3 to 3.2 px on the right. The admitted uniform sweep loses visible overlap in both wrists (.658/.562) and doubles the median surface residual to 11.29 mm. |
| E7.5 | Re-audit seeds, independent and relational fits, and the optional E7.3 incumbent. Exclude a candidate when another admitted candidate matches or improves every observed score and strictly improves at least one. Jointly select among the survivors by improving a finite scene score with support penalties. | Restores the pre-extension banana (.865/.905, 5.04 mm median) and cyan frustum. The pink cylinder reduces median surface residual to 7.86 mm, with less overlap than the E6 pink frustum. |

The area denominator includes the projected object footprint. A pixel behind a depth-confirmed foreground occluder is exempt from the exterior count. The excursion test takes the worse of pixel distance to the allowed region and the sampled continuous exterior displacement. A single exterior pixel can still fail for a very small projected object. The tolerances are experimental.

The two table fits use 1,720 and 1,797 retained samples. Their normals differ by 5.2°. Plane gaps use the lowest exterior point, and a rim gap uses the minimum signed distance from 48 upper-rim samples to the supported shape. Squared gaps penalize separation and overlap at those regions. Pose and contact confidence scales are engineering weights. The E7.5 observation filter compares both visible IoUs and median depth residual. Among the survivors the score combines median depth error in millimetres, worst-view silhouette loss scaled by mean seed radius in millimetres, seed prior cost and support cost. These weights have not been calibrated to physical error. [Saved support hypotheses](input/task_00031/support_hypotheses.json) · [Final selection and per-candidate scores](output/task_00031_relational_fit/s5/report.json)

For the cyan object, the 95 mm upright cylinder seed puts 19.29% of its right-wrist footprint outside the allowed region, with a maximum 14.8 px excursion. The tapered seed also exceeds the boundary (17.62%, 14.3 px). E7.2–E7.5 retain a height near 66–67 mm. The evidence does not distinguish calibration, mask coverage and primitive error at the rim. Reprojection and depth scores share one capture. The depth split supplies validation data during selection, and endpoint initialization also samples the original depth image. Physical dimensions and grasp performance remain unmeasured.

## E8 — Stereo axes and local radius profiles

The reference combines the E6 receiving-beaker cylinder seed with the selected E6 banana and source-beaker fits. The latter two meshes are identical to the corresponding E7.1 meshes at 0.1%. All stages retain the banana's original vertices and triangles. The straight objects use circular cross-sections, with a single centerline and two exterior end caps. E6 used up to 64 surface samples plus projected mask extents to initialize two straight endpoint radii. Its curved family already matched medial paths and measured local image widths. The E6 full-mesh acceptance test was shared. [Matched meshes](output/archive/task_00031_straight_profiles/meshes.png) · [Wrist overlays](output/archive/task_00031_straight_profiles/wrists.png) · [Radius evidence](output/archive/task_00031_straight_profiles/radii.png)

| Experiment | Computation | Result on task_00031 |
| --- | --- | --- |
| E8.0 | Keep the chosen reference meshes. | Cyan axis length 95.0 mm at 0° from vertical, pink 59.9 mm at 2.7°. |
| E8.1 | Scan outermost wall edges across the reference projection, screen side-wall normals, borders and occluder contact, fit robust 2D midpoint lines, and intersect their calibrated planes. Compare the stereo and reference lines by predicting one wrist’s tangent radii from the other on the same rays. | The cyan left wrist contributed 8 paired cuts confined to axial fractions .176–.471. Its stereo proposal differed by 22.1° and raised mean cross-wrist radius error from 1.99 to 7.00 mm. Both objects retained their reference line. The pink scores were close at 1.58 and 1.61 mm. |
| E8.2 | Map each edge ray to its closest point on the 3D axis. Bin by metric axial coordinate into seven stations. Fuse local medians from each wrist and the available side-region depth. The unscreened control uses the reference radius in an empty bin. | Cyan end radii 27.5 and 26.6 mm. Its left/right mask overlap is .861/.699. Pink gives .758/.930. |
| E8.3 | Screen side-wall edges, test cross-wrist radius disagreement using the combined metric equivalent of 4 px per camera, and corroborate ambiguous edges with side-wall depth within 6 mm. Linearly interpolate internal gaps and hold the nearest supported radius at unobserved ends. | Five cyan stations have evidence. Its terminal radii become 31.6 and 31.2 mm by endpoint extension. All seven pink stations have evidence. Only 5/200 and 34/328 training depth samples, respectively, qualify for the final exterior-wall term. |
| E8.4 | Joint least-squares fit to the accepted tangent rays, observed external depth and available projected longitudinal extrema. Squared axis cross-product gives the sign-invariant orientation prior. Squared second radius differences penalize changes of taper. | Cyan stays close to vertical (0.32°), with length 89.8 mm and mask overlap .875/.741. Pink length grows to 67.2 mm, and its right-wrist overlap falls from .929 to .848. |

E8.1–3 retain the reference axial length. They estimate lateral dimensions and axis support; their heights supply no independent length measurement. E8.4 permits changes in length, center, axis, and radii. Its numerical search bounds are ±one reference length for center displacement per coordinate, ±1 per tangent-axis parameter, 0.5–1.5 times reference length, and 0.5 mm to twice the largest incoming radius. These are experimental settings. All fits use the same measured voxel split on a single capture. The E7 area and displacement tests are reported on every new straight mesh independently of the local fit.

The cyan E8.3 shape still projects 19.21% of its right-wrist footprint outside the E7 allowed area, close to its 19.29% reference result. E8.3 pink has 0.82% right exterior area and a maximum displacement of 3.2 px. The pink E8.0 fit passes the earlier 0.1% / 2 px rule. Increased radius support and visible silhouette overlap measure different properties. These trials provide exterior hypotheses for comparison. Wall thickness, open interior, physical dimensions and suitability for grasp planning remain unmeasured. [Numerical report](output/archive/task_00031_straight_profiles/report.json)

## E8.1 on a second capture

We selected task_00030 before running the fit. It has the same manipulation instruction, wrist-camera serials, intrinsics and calibration IDs as task_00031. The left camera origin moved 129 mm and its orientation changed 10.2°. The right moved 48 mm and rotated 21.4°. Both captures used their own frozen camera-to-platform matrices. We ran the same code, model, instruction and engineering settings, with one fresh Astra decision on each image pair. The comparison therefore includes changes from viewpoint, object arrangement and the semantic prompts together.

Task_00030 has no paired visibility controls of its own. For this trial we explicitly reused the **scalar** E5 margins measured on task_00031 (left 20 px / 118 mm, right 23 px / 83 mm). They are transferred assumptions about free-space rejection. The shape-fitting band remained 4 px. The original RGB-D, independent previous annotations, and new outputs are available locally under the HARBOR task directory and `output/task_00030_e81_images/`. To repeat the numerical run, extract `.observations.visibility_margins` from its report as JSON for `--visibility-margins`, and pass its `semantics.json` to `--semantics`.

| Object | task_00031 fresh, overlay IoU L / R | task_00030 fresh, overlay IoU L / R | task_00030 outcome |
| --- | --- | --- | --- |
| Banana | 0.859 / 0.923 | 0.780 / 0.893 | Swept-tube fit passed both boundaries. Its projected footprint covers 4/6 left and 7/7 right banana pixels picked in the earlier task log. The furthest missed left pixel is 13.6 px outside. |
| Receiving beaker | 0.906 / 0.696, provisional | No exported mesh | Tapered and constant-radius fits each tried three times. Their last meshes had 5 and 9 offending left pixels respectively, zero right. Continuous minima on the left were −0.63 and −1.24 px. |
| Source beaker | 0.755 / 0.941 | 0.813 / 0.829, provisional | The admitted tapered fit had zero offending pixels. Its seed improved worst-wrist visible IoU from 0.802 to 0.819 and median held-out residual from 2.41 to 1.48 mm. The rule selected it despite 225/549 offending pixels. Three of five previous right-image rim/base points fell inside its footprint. |

For the receiving beaker, the left depth image contained local support. Of 5,757 locally stable raw samples in its triangulated left cloud, **zero** had completed depth within 6 mm of raw depth. Median absolute disagreement was **27.9 mm**. On the right, 110 of 2,775 stable samples passed, with median disagreement **21.7 mm**. All 110 survived the subsequent free-space test. This locates the loss before cross-view rejection. It does not establish which depth source is physically accurate. E6 ultimately had 40 training and 11 held-out cells.

The historical image picks came from the task log (`j3` for banana and `j4` for beaker landmarks) and were used only after reconstruction. Overlap against the run's own MobileSAM masks measures image consistency. Object dimensions and contact positions have no independent physical ground truth here. Total time was 143.1 s (99.5 s for the visual decision, 15.3 s for observations and 28.3 s for fitting and rendering). Replaying the saved decision took 41.8 s and reproduced every saved mask, observed surface array and final mesh array exactly.

## E8.1 depth agreement on the second capture

We replayed task_00030 from the same two RGB-D frames, saved semantic prompts, model weights and calibration margins. The only changed reconstruction parameter was `observation.completion_raw_agreement_mm`. Local sensor-neighborhood agreement remained 6 mm. The taper audit measures how far the last candidate extended outside the allowed silhouette after accounting for occlusion.

| Completion agreement | Receiving beaker raw-backed samples, left / right | Training / held-out cells | Taper exterior pixels, left / right | Maximum left surface excursion | Receiving beaker exported |
| --- | --- | --- | --- | --- | --- |
| 6 mm, default | 0 / 110 | 40 / 11 | 5 / 0 | 0.635 px | No |
| 30 mm, sensitivity trial | 3,129 / 2,195 | 1,232 / 309 | 3 / 0 | 0.251 px | No |

The visual comparison follows both wrist observations from input mask through retained sensor vertices to exported mesh, with the 6 mm baseline first and the 30 mm trial second. [Ordered visual comparison](output/task_00030_e81_depth_30mm/depth_comparison.png)

The wider agreement threshold admitted more sensor coordinates. The zero-exterior-pixel rule still rejected the taper, and the continuous-surface check also failed. The 30 mm setting quantifies sensitivity on this capture. Physical wall locations remain unmeasured. [Default report](output/task_00030_e81_images/report.json) · [30 mm trial and effective settings reference](output/task_00030_e81_depth_30mm/report.json) · [Run a controlled parameter test](src/scene_reconstruction/e81/README.md#running-a-controlled-parameter-test)

## SPAR3D with the task 30 receiving beaker

This standalone alternative reuses the saved instance masks and the masked PriorDA prediction. The source wrist supplies an RGBA image and 512 colored points sampled from its predicted surface. The other wrist is reserved for evaluation. Points are normalized in the model's canonical camera orientation using the sampled bounding box, and the inverse scale and placement are saved in metres. The geometry stage calls the upstream point-conditioned triplane and isosurface routines. The nominal metric registration inherits uncertainty in the partial cloud’s extent. Projected overlaps and visual inspection can identify disagreement, including possible occlusion. They cannot establish wall thickness or graspability.

On task_00030 the left-wrist prediction supplied 8,673 beaker pixels. The sampled cloud reprojected inside the original mask for 512/512 left image points and 309/512 right image points. These are input consistency measurements. [Ordered inputs and opposite-view projection](output/task_00030_spar3d_inputs/inputs.png)

To reproduce the input, set `CASE` to the original task folder and `PRIOR_WEIGHTS` to the local PriorDA weights directory in the PriorDA environment. Run the second command in an environment with the official SPAR3D checkout and its inference dependencies installed. `SPAR3D_WEIGHTS` is the local folder containing its `config.yaml` and `model.safetensors`. Both commands take a new output directory.

```bash
python -m scene_reconstruction.spar3d_trial prepare "$CASE" output/task_00030_e81_images output/my_spar3d_inputs \
  --instance left_beaker --wrist left_wrist --prior-weights "$PRIOR_WEIGHTS"
python -m scene_reconstruction.spar3d_trial infer output/my_spar3d_inputs "$SPAR3D_WEIGHTS" output/my_spar3d_mesh
```

## SPAR3D on task 31

The first GPU trial used the receiving beaker, the original task 31 RGB-D capture and the recorded E8.1 decision/masks. The left wrist provided all SPAR3D coordinates and RGB. The right wrist evaluated the output. Each row uses the same beaker-only rasterization, including the E8.1 reference, so overlap can differ from earlier scene scores that included banana occlusion.

| Geometry | Conditioning points inside right mask | Left / right mask IoU | Platform XYZ extent (mm) |
| --- | --- | --- | --- |
| Archived E8.1, two wrists | — | 0.778 / 0.669 | 64 × 64 × 95 |
| SPAR3D, masked completion | 316 of 512 | 0.654 / 0.097 | 223 × 95 × 108 |
| SPAR3D, sensor agreement | 67 of 282 | 0.005 / 0.000 | 38 × 23 × 49 |

Masked completion gave 11,414 eligible pixels. Depth values spread along left-camera rays, producing a 181 mm maximum sampled span in canonical coordinates. Source-to-opposite reprojection shows some points well outside the beaker before model inference. The sensor-agreement variant retained mainly lower-edge patches and used all 282 distinct eligible pixels. Local numerical agreement did not ensure coverage of the vessel. On the RTX 5060 Laptop GPU, model load plus mesh inference took 5.29 s and 5.26 s, respectively, and each used 4,748 MiB peak allocated CUDA memory. Input preparation took 8.13 s and 8.05 s. The single-capture trial gives no physical dimensions or grasp validation.

1. [Masked completion and opposite-wrist projection](output/spar3d/task_00031/left_beaker/completed/inputs/inputs.png)
2. [Sensor-agreement points and opposite-wrist projection](output/spar3d/task_00031/left_beaker/sensor_agreement/inputs/inputs.png)
3. [Both mesh reprojections against E8.1, with metric 3D views](output/spar3d/task_00031/left_beaker/comparison/comparison.png)

[Standalone implementation and replay](src/scene_reconstruction/spar3d_trial/README.md)

## Task 31 banana and wrist registration controls

For each SPAR3D mesh, one wrist supplied the RGB, mask and up to 512 distinct XYZRGB samples with seed 0. The opposite wrist was used only for evaluation. Raw uses aligned sensor depth. Masked PriorDA withholds the target plus the two originally flagged beakers. Each IoU compares an isolated mesh projection to the original instance mask, including areas where another object can occlude it.

| Source and depth | Banana mesh IoU, left / right | Receiving-beaker mesh IoU, left / right |
| --- | --- | --- |
| E8.1 two-wrist reference | 0.866 / 0.911 | 0.778 / 0.669 |
| SPAR3D left raw | 0.623 / 0.265 | — |
| SPAR3D right raw | 0.594 / 0.812 | — |
| SPAR3D left masked PriorDA | 0.544 / 0.432 | 0.654 / 0.097 |
| SPAR3D right masked PriorDA | 0.454 / 0.525 | 0.108 / 0.846 |

1. [Dense raw-depth inputs and their two directional reprojections](output/spar3d/task_00031/wrist_diagnostics/raw_depth.png). For the opaque banana, 3,448/10,738 in-frame left-origin points hit the right mask, and 14,776/16,796 right-origin points hit the left. Median height above each camera’s own table was 112.7 and 112.6 mm. For the receiving beaker the medians were 2.1 mm on both wrists, with 74.0% and 83.7% of valid points within ±5 mm of their own table. Many reported beaker depths therefore support the tabletop or base rather than the visible wall.
2. [Tabletop feature pairs](output/spar3d/task_00031/wrist_diagnostics/table_matches.png). Independent table-plane fits differed by 17.6 mm at the scene reference and 5.17° in normal direction. Five tentative texture matches from 17 mutual candidates gave a median 3D discrepancy of 30.9 mm. A diagnostic translation derived only from those marks increased left-to-right banana point inclusion from 32.1% to 86.8% but reduced the reverse direction from 88.0% to 62.3% on common in-frame points. A global translation is insufficient here. This single scene cannot identify the faulty wrist or isolate mounting, extrinsics, depth bias and visibility.
3. [Banana meshes in both images and 3D](output/spar3d/task_00031/banana/comparison/comparison.png) and [receiving-beaker source reversal](output/spar3d/task_00031/left_beaker/directions/comparison.png). The right raw source produced the best single-view banana on worst-wrist IoU. Depth completion on the beaker remained poor in the opposite camera with either source.

[Raw counts, plane fits, matched pixels and translation sensitivity](output/spar3d/task_00031/wrist_diagnostics/raw_depth.json)

## Remaining comparisons

| Branch | Next combination | What it isolates |
| --- | --- | --- |
| Shape selection after E6 | Test E6 on an independent view or measured object | Check end profiles, beaker dimensions and occluded boundaries before promoting a candidate. |
| Learned completion | Test sensitivity to cloud coverage using the saved task 31 results | Separate the effects of conditioning coverage and metric registration on the held-out wrist. |
| Other proposed alternatives | Humanoids-completion or a PyMeshLab surface treatment | Separate exploratory options. No saved trial was found for these in this checkout. |

For subsequent trials, compare each object to its selected reference above and vary one factor per run. Compare the same two annotated banana endpoints, whole-object overlap in each wrist, and matched 3D views. A lower endpoint gap can coexist with worse geometry elsewhere.
