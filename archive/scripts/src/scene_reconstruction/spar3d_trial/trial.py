"""Prepare and replay a single-view SPAR3D experiment on calibrated wrist RGB-D."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image

from scene_reconstruction.cases import case_sources
from scene_reconstruction.e81.settings import settings
from scene_reconstruction.replay import load_segmented_views
from scene_reconstruction.rgbd import deproject, project, transform_points
from scene_reconstruction.silhouette import SIDES
from scene_reconstruction.silhouette_constraint import reliable_depth
from scene_reconstruction.surfaces import Surface, save_surfaces
from scene_reconstruction.views import write_overlay

# Columns map the canonical axes (toward wrist, image right, image up) to optical XYZ.
OPTICAL_FROM_CANONICAL = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
NATIVE_POINTS = 512


def prepare(args, output):
    """Use one wrist's measured or completed depth and keep the other wrist for scoring."""
    start = monotonic()
    cfg = settings()
    scene, capture = case_sources(args.case)
    reference = json.loads((args.reference / "report.json").read_text())
    if (reference["task"], reference["context"], reference["frame"]) != (
            scene["task_id"], scene["context_id"], scene["frame"]):
        raise ValueError("Reference report belongs to a different capture or coordinate frame")
    corrected = set(reference["observations"]["corrected_entities"])
    corrected.add(args.instance)
    with np.load(args.reference / "masks.npz", allow_pickle=False) as archive:
        prompts = {n: {s: {} for s in SIDES if f"{s}/{n}" in archive} for n in sorted(corrected)}
    if set(prompts[args.instance]) != set(SIDES):
        raise ValueError("This comparison needs corresponding instance masks on both wrists")
    views = load_segmented_views(capture, scene["transforms"], prompts, saved_masks=args.reference / "masks.npz")
    primary = views[args.wrist]
    mask = primary["masks"][args.instance]
    raw = primary["depth"]
    candidate_mask, depth = mask, raw
    predicted_pixels = None
    if args.cloud != "raw":
        import torch
        from scene_reconstruction.prior_depth import load_prior_depth
        if args.prior_weights is None:
            raise ValueError(f"--prior-weights is required for {args.cloud}")
        torch.set_num_threads(cfg.runtime.torch_threads)
        torch.use_deterministic_algorithms(cfg.runtime.deterministic_algorithms)
        torch.manual_seed(cfg.observation.priorda_seed)
        model = load_prior_depth(args.prior_weights, "cpu")
        prior = raw.copy()
        for instance_mask in primary["masks"].values():
            prior[instance_mask] = 0
        predicted = model(primary["image"], prior)
        candidate_mask = mask & np.isfinite(predicted) & (predicted > 0)
        predicted_pixels = int(candidate_mask.sum())
        depth = predicted
        if args.cloud == "sensor_agreement":
            stable = reliable_depth(mask, raw, cfg.observation.local_raw_agreement_mm / 1000)
            candidate_mask &= stable & (
                np.abs(predicted - raw) <= cfg.observation.completion_raw_agreement_mm / 1000)
            depth = raw
    xy, optical = deproject(candidate_mask, depth, primary["K"])
    if len(xy) < 3:
        raise ValueError(f"{args.cloud} supplied only {len(xy)} distinct valid depth pixels")
    chosen = np.random.default_rng(args.seed).choice(
        len(xy), size=min(NATIVE_POINTS, len(xy)), replace=False)
    coords = optical[chosen] @ OPTICAL_FROM_CANONICAL
    center = (coords.max(axis=0) + coords.min(axis=0)) / 2
    scale = np.ptp(coords, axis=0).max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate conditioning cloud")
    x, y = xy[chosen].T
    pc = np.column_stack(((coords-center)/scale, primary["image"][y,x]/255.)).astype(np.float32)
    metric = np.eye(4)
    metric[:3,:3] = OPTICAL_FROM_CANONICAL * scale
    metric[:3,3] = OPTICAL_FROM_CANONICAL @ center
    metric = primary["T"] @ metric
    recovered = transform_points(pc[:,:3], metric)
    if not np.allclose(recovered, transform_points(optical[chosen], primary["T"]), rtol=0, atol=1e-6):
        raise ValueError("Metric conditioning round-trip failed")
    arrays = {"xyzrgb": pc, "platform_from_canonical": metric}
    for side, v in views.items():
        arrays[side+"_rgba"] = np.dstack((v["image"], v["masks"][args.instance].astype(np.uint8)*255))
        arrays[side+"_K"], arrays[side+"_T"] = v["K"], v["T"]
    np.savez_compressed(output/"input.npz", **arrays)
    other = next(s for s in SIDES if s != args.wrist)
    stats = input_figure(views, args.instance, args.wrist, other, recovered, output/"inputs.png", args.cloud)
    report = {"task": scene["task_id"], "frame": scene["frame"], "instance": args.instance,
              "source": args.wrist, "validation": other, "masked_depth_instances": sorted(corrected) if args.cloud != "raw" else [],
              "cloud": args.cloud, "sample_seed": args.seed, "predicted_pixels": predicted_pixels,
              "eligible_pixels": len(xy), "conditioning_points": len(pc), "elapsed_s": round(monotonic()-start, 2),
              "sampled_span_mm": round(scale*1000, 2), "point_projections": stats}
    (output/"input.json").write_text(json.dumps(report,indent=2)+"\n")


def input_figure(views, name, source, other, points, path, cloud):
    """Render the mask, selected samples and their unmodified opposite-wrist projection."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    stats = {}
    for i, side in enumerate((source, source, other)):
        v = views[side]
        mask = v["masks"][name]
        y,x = np.nonzero(mask)
        ax = axes[i]
        ax.imshow(v["image"])
        ax.contour(mask, levels=[.5],colors="white",linewidths=1)
        if i:
            uv,z = project(v,points)
            w,h = mask.shape[::-1]
            inside = np.isfinite(uv).all(1)&(z>0)&(uv>=-.5).all(1)&(uv<[w-.5,h-.5]).all(1)
            pix = np.floor(uv[inside]+.5).astype(int)
            hit = mask[pix[:,1],pix[:,0]]
            for where,color in ((hit,"#16cfdf"),(~hit,"#ef5350")):
                ax.scatter(*uv[inside][where].T,s=3,color=color,linewidths=0)
            stats[side] = {"inside_mask": int(hit.sum()), "in_view": int(inside.sum())}
        span = max(np.ptp(x),np.ptp(y))*.80
        cx,cy = (x.max()+x.min())/2,(y.max()+y.min())/2
        ax.set(xlim=(cx-span,cx+span),ylim=(cy+span,cy-span))
        ax.axis("off")
        label = ("input mask", "conditioning points", "cross-view projection")[i]
        ax.set_title(f"{i+1}   {side.replace('_',' ')} · {label}", fontsize=11)
    fig.suptitle(f"{name.replace('_',' ')}  |  {cloud.replace('_', ' ')} input")
    fig.supxlabel("White: original mask     Cyan: sample inside mask     Red: sample outside mask",fontsize=10)
    fig.savefig(path,dpi=130)
    plt.close(fig)
    return stats


def infer(args, output):
    """Use the official low-VRAM mesh path and report both calibrated silhouette overlaps."""
    for filename in ("config.yaml","model.safetensors"):
        if not (args.weights/filename).is_file():
            raise FileNotFoundError(f"Missing SPAR3D checkpoint {args.weights/filename}")
    import torch
    from spar3d.system import SPAR3D
    from spar3d.utils import create_intrinsic_from_fov_rad, default_cond_c2w, foreground_crop
    if not torch.cuda.is_available():
        raise RuntimeError("The low-VRAM CUDA trial requires a visible GPU")
    meta = json.loads((args.inputs/"input.json").read_text())
    name = meta["instance"]
    with np.load(args.inputs/"input.npz",allow_pickle=False) as a:
        image = foreground_crop(Image.fromarray(a[meta["source"]+"_rgba"]))
        pc = a["xyzrgb"]
        transform = a["platform_from_canonical"]
        views = {}
        for side in SIDES:
            rgba = a[side+"_rgba"]
            views[side] = {"image":rgba[:,:,:3], "masks":{name:rgba[:,:,3]>0},
                           "K":a[side+"_K"], "T":a[side+"_T"],
                           "depth":np.empty(rgba.shape[:2], dtype=np.float32)}
    torch.manual_seed(meta["sample_seed"])
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    model = SPAR3D.from_pretrained(str(args.weights.resolve()),config_name="config.yaml",
                                  weight_name="model.safetensors", low_vram_mode=True).to("cuda").eval()
    # Upstream run_image's camera and preprocessing, ending at its native isosurface
    # extraction. All positions are still in the canonical frame before GLB export.
    # Low-VRAM mode creates modules lazily, after the outer model was put in eval mode.
    model._load_main_modules()
    model.eval()
    size = model.cfg.cond_image_size
    k, normalized = create_intrinsic_from_fov_rad(model.cfg.default_fovy_rad, size, size)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        mask, rgb = model.prepare_image(image)
        batch = {
            "rgb_cond": model.image_processor(rgb, size).unsqueeze(1),
            "mask_cond": model.image_processor(mask, size).unsqueeze(1),
            "pc_cond": torch.from_numpy(pc).unsqueeze(0).to("cuda"),
            "c2w_cond": default_cond_c2w(model.cfg.default_distance).reshape(1,1,4,4).to("cuda"),
            "intrinsic_cond": k.reshape(1,1,3,3).to("cuda"),
            "intrinsic_normed_cond": normalized.reshape(1,1,3,3).to("cuda"),
        }
        codes, _ = model.get_scene_codes(batch)
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        mesh = model.triplane_to_meshes(codes)[0]
    torch.cuda.synchronize()
    inference_s = monotonic() - start
    vertices = mesh.v_pos.float().cpu().numpy()
    faces = mesh.t_pos_idx.cpu().numpy()
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("SPAR3D returned an empty or nonfinite mesh")
    surface = Surface(transform_points(vertices, transform), faces)
    meshes = {name:surface}
    save_surfaces(output/"selected.npz",meshes,meta["frame"],"spar3d")
    import trimesh
    trimesh.Trimesh(vertices=surface.points, faces=faces, process=False).export(output/"mesh.ply")
    ious = write_overlay(output/"wrists.png",views,[name],{"SPAR3D":meshes},outline_masks=True)
    report = {"task":meta["task"], "frame":meta["frame"], "instance":name, "source":meta["source"],
              "cloud":meta.get("cloud", "completed"), "wrist_iou":ious, "vertices":len(vertices),
              "triangles":len(faces), "platform_extents_xyz_mm":np.round(np.ptp(surface.points,axis=0)*1000,1).tolist(),
              "model_load_and_inference_s":round(inference_s,2), "metric_registration":"inverse conditioning normalization",
              "peak_cuda_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20),
              "elapsed_s":round(monotonic()-start,2)}
    (output/"report.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    prepare_cli = modes.add_parser("prepare")
    for arg in ("case","reference","output"):
        prepare_cli.add_argument(arg,type=Path)
    prepare_cli.add_argument("--prior-weights",type=Path)
    prepare_cli.add_argument("--instance",required=True)
    prepare_cli.add_argument("--wrist",choices=SIDES,required=True)
    prepare_cli.add_argument("--cloud", choices=("completed", "sensor_agreement", "raw"), default="completed")
    prepare_cli.add_argument("--seed",type=int,default=0)
    infer_cli = modes.add_parser("infer")
    for arg in ("inputs","weights","output"):
        infer_cli.add_argument(arg,type=Path)
    compare_cli = modes.add_parser("compare")
    compare_cli.add_argument("inputs", type=Path)
    compare_cli.add_argument("output", type=Path)
    compare_cli.add_argument("--mesh", action="append", nargs=2, metavar=("LABEL","ARCHIVE"), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        result = Path(tmp)/"result"
        result.mkdir()
        if args.action == "compare":
            from .compare import compare
            compare(args, result)
        else:
            (prepare if args.action == "prepare" else infer)(args, result)
        result.rename(args.output)


if __name__=="__main__":
    main()
