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

## Remaining comparisons

| Branch | Next combination | What it isolates |
| --- | --- | --- |
| Manual fit, E5 | Weight depth residuals by sample reliability | Whether questionable depth steers the centerline or radius. |
| Shape selection, E6 | Compare manual families with evidence-guided family or endpoint selection | EMS tested multi-part superquadrics. Selecting or constraining the terminal taper within the existing curved family is still open. |
| Learned completion | SAM 3D Objects B → C → A, once a usable checkpoint is available | B uses RGB, mask and filtered metric depth for detailed decoding. C reuses stage 1 alone. A supplies the RGB-and-mask baseline. |
| Other proposed alternatives | Stable Point Aware 3D, humanoids-completion, or a PyMeshLab surface treatment | Separate exploratory options. No saved trial was found for these in this checkout. |

For subsequent trials, compare each object to its selected reference above and vary one factor per run. Compare the same two annotated banana endpoints, whole-object overlap in each wrist, and matched 3D views. A lower endpoint gap can coexist with worse geometry elsewhere.
