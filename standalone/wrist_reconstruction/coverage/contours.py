"""Unsupported visible outline length in calibrated image coordinates."""
import numpy as np
from scipy.spatial import cKDTree


def capture_registration(case, views, scene):
    """Only paired, capture-bound observations supply an additional registration uncertainty."""
    from wrist_reconstruction.observation.visibility import registration_margins
    controls = case / "visibility_controls.npz"
    if not controls.is_file():
        return {}
    with np.load(controls, allow_pickle=False) as archive:
        rows = registration_margins(views, archive, scene["task_id"], scene["context_id"])
    return {side: row["margin_px"] for side, row in rows.items()}


def _edges(mask, focal, hidden=None):
    """Return midpoints and lengths of in-frame pixel interfaces in the normalized camera plane."""
    vertical = mask[:, 1:] != mask[:, :-1]
    horizontal = mask[1:] != mask[:-1]
    if hidden is not None:
        vertical &= ~(hidden[:, 1:] | hidden[:, :-1])
        horizontal &= ~(hidden[1:] | hidden[:-1])
    vy, vx = np.nonzero(vertical)
    hy, hx = np.nonzero(horizontal)
    xy = np.vstack((np.column_stack((vx + .5, vy)), np.column_stack((hx, hy + .5))))
    fx, fy = focal
    lengths = np.r_[np.full(len(vx), 1 / fy), np.full(len(hx), 1 / fx)]
    return xy / focal, lengths


class ObservedContour:
    """Cache the original mask once per wrist. The candidate can come from any mesh constructor."""

    def __init__(self, mask, intrinsics, registration_px=None):
        self.focal = np.diag(intrinsics)[:2]
        points, lengths = _edges(mask, self.focal)
        self.tree = cKDTree(points) if len(points) else None
        self.length = lengths.sum()
        # Capture residuals are already measured on the raster. Its half-pixel diagonal
        # supplies the sampling floor when the measured residual is smaller.
        sampling = .5 * np.linalg.norm(1 / self.focal)
        self.uncertainty = sampling if registration_px is None else max(sampling, registration_px / min(self.focal))

    def unsupported_fraction(self, visible, hidden):
        if self.tree is None:
            return None
        xy, lengths = _edges(visible, self.focal, hidden)
        if not len(xy):
            return 0.
        distances = self.tree.query(xy)[0]
        excess = np.maximum(0., distances - self.uncertainty) / (distances + self.uncertainty)
        unsupported = np.dot(lengths, excess)
        return float(unsupported / (self.length + unsupported))
