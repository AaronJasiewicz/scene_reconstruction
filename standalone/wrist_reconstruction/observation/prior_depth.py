"""Apply the released Prior Depth Anything v1.1 ViT-B model to one aligned RGB-D frame."""
import numpy as np
from wrist_reconstruction.settings import settings


def load_prior_depth(weights, device):
    """Load both networks once. A local directory or the upstream model hub supplies weights."""
    import torch
    from prior_depth_anything import PriorDepthAnything

    cfg = settings().observation
    if cfg.priorda_version not in PriorDepthAnything.VERSIONS:
        raise ValueError(f"Unsupported observation.priorda_version: {cfg.priorda_version}")
    if cfg.priorda_alignment == "local_knn" and torch.device(device).type != "cuda":
        raise ValueError("PriorDA local_knn alignment requires CUDA")
    model = PriorDepthAnything(device=device, version=cfg.priorda_version, mde_dir=weights, ckpt_dir=weights).eval()
    # Upstream local KNN unconditionally enters a CUDA context. Use its supported
    # double-global alignment on CPU and GPU for a reproducible comparison.
    model.args.double_global = cfg.priorda_alignment == "double_global"

    @torch.inference_mode()
    def predict(rgb, depth_m):
        """Return estimated optical depth in metres at the input RGB resolution."""
        valid = np.isfinite(depth_m) & (depth_m > 0)
        if valid.sum() < model.args.K:
            raise ValueError("Insufficient measured depth to anchor Prior Depth Anything")
        depth = torch.from_numpy(np.where(valid, depth_m, 0).astype(np.float32))[None, None].to(device)
        image = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].to(device)
        depth_mask = torch.from_numpy(valid)[None, None].to(device)
        result = model(images=image, sparse_depths=depth, sparse_masks=depth_mask)
        if tuple(result.shape) != (1, 1, *depth_m.shape):
            raise ValueError("PriorDA output is not aligned with the input RGB grid")
        prediction = result[0, 0].cpu().numpy()
        usable = np.isfinite(prediction) & (prediction > 0)
        if not usable.any():
            raise ValueError("PriorDA returned no usable depth")
        return np.where(usable, prediction, 0.0)

    return predict
