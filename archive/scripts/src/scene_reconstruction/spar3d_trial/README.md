# SPAR3D wrist reconstruction

This offline experiment reconstructs **one selected instance from one wrist**. The second wrist scores the resulting mesh. It uses the two saved MobileSAM masks, frozen metric calibration and the instance name from a recorded capture. The archived E8.1 mesh is used only for the final comparison.

1. `prepare` withholds the selected instances from the source depth prior and runs masked Prior Depth Anything once. The `completed` variant samples up to 512 distinct predicted surface pixels uniformly with a fixed seed. The `sensor_agreement` variant retains pixels whose measured depth has local support and agrees with the prediction, then uses their measured XYZ. Both checks use the observation settings in [the E8.1 parameters](../e81/parameters.yaml). Sparse clouds use every eligible point once.
   The `raw` control skips PriorDA and samples the original aligned depth directly from the instance mask. It accepts the same seed and wrist selection and does not require the weights argument.
2. Each sample carries its RGB color. The cloud is centered on its sampled bounding box, scaled by the longest side and expressed in the model's canonical camera axes. The inverse mapping is saved in metres and verified against the original calibrated XYZ. This estimates object scale and location from the visible partial surface. A ray hitting the table through a transparent wall can change both.
3. `infer` crops the masked RGB and passes it with the point tokens to the official SPAR3D encoder and isosurface decoder. Low-VRAM mode, supplied points and geometry-only decoding bypass point diffusion, materials and texture baking. The output mesh is stored as a binary PLY in platform metres and as a native scene-reconstruction archive.
4. `compare` rasterizes each isolated mesh against the same original instance masks and displays the metric shapes with shared axes. IoU is intersection area divided by union area. The opposite wrist is held out of the SPAR3D inputs. E8.1 used both wrists. Occlusion, metric dimensions and grasp retention require separate evidence.

## Reproduce the task 31 experiment

Run from the archive directory. Preparation uses the existing E8.1 CPU/PriorDA environment and Matplotlib. Inference uses CUDA PyTorch, torchvision, the SPAR3D checkout and local weights including the cached DINOv2 large encoder. The trial used Stability AI revision `fdc311b16809e6a8adc2f5a3407ebb3db1a95bd1`. Its standard dependencies work with the full install. For the lean install, the [optional import patch](optional-imports.patch) defers the UV, texture and background-removal dependencies. Apply it once to a clean checkout of that revision using `git apply`. The same weights, camera, mesh decoder and tetrahedra grid serve both variants.

For a new replay, choose a fresh output directory. The paths below use this machine’s existing CPU and GPU environments.

```bash
cache="$HOME/.cache/scene_reconstruction"
root="$PWD"
prior_python=/usr/bin/python3
prior_path="$cache/priorda-python310:$cache/prior-depth-anything:$HOME/.cache/harbor-dock/scene-understanding/python310"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
case_dir=inputs/task_00031
reference=outputs/task_00031_e81_images/recorded
trial=outputs/spar3d/replay_31
gpu_python="$cache/spar3d-env/bin/python"
for cloud in completed sensor_agreement; do
  PYTHONPATH="$root/scripts/src:$prior_path" "$prior_python" -m scene_reconstruction.spar3d_trial prepare \
    "$case_dir" "$reference" "$trial/$cloud/inputs" --prior-weights "$cache/prior-depth-anything" \
    --instance left_beaker --wrist left_wrist --cloud "$cloud"
  HF_HUB_OFFLINE=1 PYTHONPATH="$root/scripts/src:$cache/spar3d" "$gpu_python" -m scene_reconstruction.spar3d_trial infer \
    "$trial/$cloud/inputs" "$cache/spar3d-weights" "$trial/$cloud/mesh"
done
PYTHONPATH="$root/scripts/src" "$gpu_python" -m scene_reconstruction.spar3d_trial compare \
  "$trial/completed/inputs" "$trial/comparison" --mesh E8.1 "$reference/selected.npz" \
  --mesh 'SPAR3D completed' "$trial/completed/mesh/selected.npz" \
  --mesh 'SPAR3D sensor agreement' "$trial/sensor_agreement/mesh/selected.npz"
```

The measured GPU time includes local model loading and mesh extraction. Preparation is timed separately. Cached masks and semantic choices precede both timings. [Task 31 measurements and figures](../../../../EXPERIMENTS.md#spar3d-on-task-31)


## Raw-depth and registration controls

Use the same preparation command with `--cloud raw --instance banana` and choose each source wrist in turn. Run `infer` on each input separately. For a capture with saved tabletop regions and paired registration controls, the following offline audit compares every valid per-object raw depth pixel, fits the tabletop separately in each wrist and compares image-matched texture on the bare table. It needs the repository’s shape/viewer dependencies.

```bash
python -m scene_reconstruction.spar3d_trial.audit inputs/task_00031 \
  outputs/task_00031_e81_images/recorded outputs/my_task31_depth_controls
```

The table-texture check rectifies both images onto their independently estimated planes at 0.65 mm per pixel. It matches SIFT descriptors in both directions (ratio 0.8), keeps shared affine and homography RANSAC inliers (3 rectified pixels), deduplicates nearby original pixels and reads the actual raw depth in each image. If at least five distinct matches survive, it tests their median 3D displacement on object points in both directions. The diagnostic only scores points in frame before and after the shift. The saved calibration and meshes always retain their original registration. [Task 31 directional results](../../../../EXPERIMENTS.md#task-31-banana-and-wrist-registration-controls)
