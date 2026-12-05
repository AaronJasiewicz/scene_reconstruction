"""Run pose-conditioned DA3 on two frozen wrists and evaluate its untrimmed surfaces."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_model
from depth_anything_3.cfg import create_object
from depth_anything_3.utils.io.input_processor import InputProcessor

from scene_reconstruction.cases import case_sources
from scene_reconstruction.replay import load_segmented_views, observe, reconstruct_objects
from scene_reconstruction.rgbd import deproject, transform_points
from scene_reconstruction.silhouette import SIDES
from scene_reconstruction.surfaces import save_surfaces
from scene_reconstruction.views import write_overlay


def paired_depth(views, weights):
    """Return optical Z in metres at native RGB pixels, using the known stereo baseline for scale."""
    model = create_object(OmegaConf.create(json.loads((weights/'config.json').read_text())['config']))
    wrapper = torch.nn.Module()
    wrapper.add_module("model", model)
    load_model(wrapper, str(weights/"model.safetensors"), strict=True)
    model.eval()
    cameras = np.stack([views[s]['T'] for s in SIDES])
    intrinsic = np.stack([views[s]['K'] for s in SIDES])
    image, ext, intr = InputProcessor()([views[s]['image'] for s in SIDES], np.linalg.inv(cameras), intrinsic,
                                        process_res=504, process_res_method='upper_bound_resize', sequential=True)
    # Upstream normalizes w2c relative to the first camera and divides by median camera distance.
    rel = ext @ torch.linalg.inv(ext[:1])
    distance = torch.linalg.norm(torch.linalg.inv(rel)[:,:3,3], dim=-1).median().clamp(min=.1)
    rel[:,:3,3] /= distance
    with torch.inference_mode():
        result = model(image[None], rel[None], intr[None], infer_gs=False)
    poses = result.extrinsics[0].float().numpy()
    centers = -np.einsum('nji,nj->ni',poses[:,:3,:3],poses[:,:3,3])
    baseline = np.linalg.norm(cameras[1,:3,3] - cameras[0,:3,3])
    predicted = np.linalg.norm(centers[1]-centers[0])
    if not np.isfinite(predicted) or predicted < 1e-8:
        raise ValueError('DA3 returned a degenerate camera baseline')
    scale = baseline/predicted
    depths = {}
    for i,s in enumerate(SIDES):
        raw = result.depth[0,i].float().numpy().squeeze() * scale
        h,w = views[s]['depth'].shape
        mapping = intr[i].numpy() @ np.linalg.inv(intrinsic[i])
        depth = cv2.warpPerspective(raw,mapping,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
        if depth.shape != (h,w) or not np.isfinite(depth).all() or (depth<=0).any():
            raise ValueError('Invalid DA3 optical depth')
        depths[s] = depth
    return depths, float(scale), float(baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['case','masks','weights','output']:
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    scene, capture = case_sources(args.case)
    prompts = json.loads((args.case/'prompts.json').read_text())
    views = load_segmented_views(capture,scene['transforms'],prompts,saved_masks=args.masks)
    start = perf_counter()
    depths, scale, baseline = paired_depth(views,args.weights)
    elapsed = perf_counter()-start
    background = {}
    for side in SIDES:
        view = views[side]
        valid = (view['depth'] > 0) & ~np.logical_or.reduce(list(view['masks'].values()))
        delta = (depths[side][valid] - view['depth'][valid]) * 1000
        background[side] = {'valid_px': len(delta),
                            'median_predicted_minus_raw_mm': round(float(np.median(delta)), 1) if len(delta) else None,
                            'median_absolute_mm': round(float(np.median(np.abs(delta))), 1) if len(delta) else None}
    samples, details = observe(views,prompts)
    for name,sources in samples.items():
        for side,obs in sources.items():
            v = views[side]
            xy, xyz = deproject(v['masks'][name],depths[side],v['K'])
            obs.xy,obs.optical_xyz,obs.platform_xyz = xy,xyz,transform_points(xyz,v['T'])
    meshes = reconstruct_objects(samples,views,details,['pcl','pyvista'],.003,.006,.006)
    args.output.mkdir(parents=True,exist_ok=True)
    architecture = json.loads((args.weights/'config.json').read_text())['model_name']
    release_file = args.weights/'release.json'
    correction = {'method': architecture, 'entities': list(prompts)}
    if release_file.exists():
        release = json.loads(release_file.read_text())
        correction.update(method=release['id'].split('/')[-1].lower(), revision=release['sha'])
    for backend, surfaces in meshes.items():
        save_surfaces(args.output/(backend+'.npz'),surfaces,scene['frame'],backend,correction)
    overlaps = write_overlay(args.output/'wrist_comparison.png',views,prompts,meshes,outline_masks=True)
    for name in details:
        for side in SIDES:
            details[name][side]['mask_iou'] = {backend: values[name] for backend,values in overlaps[side].items()}
    report = dict(task=scene['task_id'],context=scene['context_id'],frame=scene['frame'],entities=details,
                  sample_spacing_mm=3,depth_agreement_mm=6,max_triangle_edge_mm=6,depth_correction=correction,
                  non_target_raw_depth=background, camera_baseline_m=baseline,metric_scale=scale,load_and_inference_seconds=round(elapsed,2))
    (args.output/'reconstruction.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (args.output/'prompts.json').write_text(json.dumps(prompts,indent=2)+'\n')


if __name__ == '__main__':
    main()
