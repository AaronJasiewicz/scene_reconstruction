"""Continuous silhouette limits and optional depth-ordered occlusion for primitive fitting."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from .rgbd import project


def signed_pixels(mask):
    """Return signed Euclidean distances at pixel centers, positive on foreground."""
    return distance_transform_edt(mask) - distance_transform_edt(~mask)


def interpolate(image, uv, outside):
    """Sample a scalar image at continuous (x, y) pixels, bilinearly."""
    return map_coordinates(image, uv[:, ::-1].T, order=1, mode="constant", cval=outside)


@dataclass
class SilhouetteConstraint:
    target: np.ndarray
    tolerance_px: float
    focal_px: float
    occluder: np.ndarray | None = None
    foreground_depth: np.ndarray | None = None
    depth_margin_m: float = 0.

    @classmethod
    def from_view(cls, view, name, tolerance_px, depth_margin_m=None):
        """Prepare one target mask and measured foreground surfaces from the same wrist."""
        target = view["masks"][name]
        result = cls(signed_pixels(target), tolerance_px, np.mean(view["K"].diagonal()[:2]))
        if depth_margin_m is None:
            return result
        other = view.get("occlusions", {}).get(name, np.zeros_like(target)).copy()
        for obj, mask in view["masks"].items():
            if obj != name:
                other |= mask
        depth = view["depth"]
        support = other & ~target & np.isfinite(depth) & (depth > 0)
        if support.any():
            result.occluder = signed_pixels(support)
            # Extend depth solely for interpolation at support boundaries. The
            # signed support field independently bounds all occlusion exemptions.
            nearest = distance_transform_edt(~support, return_distances=False, return_indices=True)
            result.foreground_depth = depth[tuple(nearest)]
            result.depth_margin_m = depth_margin_m
        return result

    def fields(self, uv, z):
        """Return target allowance and optional occlusion allowance, in pixels on each ray."""
        outside = -float(max(self.target.shape)) - self.tolerance_px
        band = interpolate(self.target, uv, outside) + self.tolerance_px
        hidden = None
        if self.occluder is not None:
            support = interpolate(self.occluder, uv, outside)
            foreground = interpolate(self.foreground_depth, uv, np.inf)
            gap = (z - foreground - self.depth_margin_m) * self.focal_px / np.maximum(z, 1e-12)
            hidden = np.minimum(support, gap)
        return band, hidden

    def residual(self, uv, z):
        """Return the exterior hinge; only depth-ordered foreground can mask a residual."""
        band, hidden = self.fields(uv, z)
        residual = np.maximum(0., -band)
        if hidden is not None:
            residual[hidden > 0] = 0.
        return residual

    def allowed_field(self, view, xyz):
        """Return a metre-scaled field for intersecting the fitted solid with this camera."""
        uv, z = project(view, xyz)
        band, hidden = self.fields(uv, z)
        allowed = band if hidden is None else np.maximum(band, hidden)
        return np.where(z > 0, allowed * z / self.focal_px, -1.)
