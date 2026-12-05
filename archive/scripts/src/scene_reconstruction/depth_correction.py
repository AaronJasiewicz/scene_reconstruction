"""Depth correction for aligned wrist RGB-D, before deprojection into the platform frame.

Use TransCG's released DFNet architecture and metric preprocessing. The interpolation
mode exposes its nearest-neighbour input as a control for offline comparisons.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import NearestNDInterpolator


def load_corrector(method, checkpoint, device, prior_weights=None):
    """Return a full-frame RGB/metric-depth predictor, or None for measured depth."""
    if method == "raw":
        return None
    if method == "priorda":
        from .prior_depth import load_prior_depth
        return load_prior_depth(prior_weights, device)
    model = None
    if method == "dfnet":
        import torch
        try:
            from TransCG.models.DFNet import DFNet
        except ImportError as exc:
            raise ImportError("DFNet requires TransCG and einops (see README depth correction)") from exc
        # The official archive includes a NumPy scalar alongside the tensor state.
        with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]):
            weights = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        model = DFNet()
        model.load_state_dict(weights["model_state_dict"])
        model.to(device).eval()
    elif method != "interpolate":
        raise ValueError(f"Unknown depth correction method: {method}")

    def correct(rgb, depth_m):
        """Return predicted optical Z in metres on the original RGB pixel grid."""
        # TransCG's released inference configuration operates at 320 x 240 and 0.3–1 m.
        size = (320, 240)
        depth = cv2.resize(depth_m, size, interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(depth) & (depth >= 0.3) & (depth <= 1.0)
        samples = depth[valid]
        if not samples.size:
            raise ValueError("Depth correction needs metric samples in DFNet's 0.3–1.0 m range")
        # Three standard deviations matches upstream sample_inference.py.
        valid &= np.abs(depth - samples.mean()) <= 3 * samples.std() + 1e-12
        indices = np.column_stack(np.nonzero(valid))
        filled = NearestNDInterpolator(indices, depth[valid])(*np.indices(depth.shape))
        if model is not None:
            low = filled.min() - 0.5 * filled.std() - 1e-6
            high = filled.max() + 0.5 * filled.std() + 1e-6
            normalized = ((filled - low) / (high - low)).astype(np.float32)
            color = cv2.resize(rgb, size, interpolation=cv2.INTER_NEAREST)
            color = (color.astype(np.float32) / 255).transpose(2, 0, 1)
            with torch.inference_mode():
                prediction = model(torch.from_numpy(color[None]).to(device),
                                   torch.from_numpy(normalized[None]).to(device))
            filled = prediction.squeeze().cpu().numpy() * (high - low) + low
        # Unusable predictions stay unobserved on their own rays.
        usable = np.isfinite(filled) & (filled >= 0.3) & (filled <= 1.0)
        filled = np.where(usable, filled, 0.0)
        return cv2.resize(filled, depth_m.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return correct
