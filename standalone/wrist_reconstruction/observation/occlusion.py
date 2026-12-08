"""Continuous silhouette limits and optional depth-ordered occlusion for primitive fitting."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import project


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


def reliable_depth(mask, depth, tolerance, *, width=None, min_votes=None, uncertainty=None):
    """Select raw centers with enough same-mask neighbors within the metric depth tolerance."""
    cfg = settings().observation
    width = cfg.local_support_window_px if width is None else width
    min_votes = cfg.local_support_min_votes if min_votes is None else min_votes
    valid = mask & np.isfinite(depth) & (depth > 0)
    # Padding with zero avoids wrapping votes at the image edge.
    padded = np.pad(np.where(valid, depth, 0.), width // 2)
    votes = np.zeros(mask.shape, np.uint32)
    h,w = mask.shape
    for y in range(width):
        for x in range(width):
            neighbor = padded[y:y+h, x:x+w]
            gate = tolerance if uncertainty is None else uncertainty.agreement(depth, tolerance, neighbor)
            votes += (neighbor > 0) & (np.abs(neighbor-depth) <= gate)
    return valid & (votes >= min_votes)


@dataclass
class OcclusionTrialConstraint(SilhouetteConstraint):
    """Three-state wrist constraint. The permissive union is used only for the exterior."""
    mode: str = "none"
    permitted: np.ndarray | None = None

    @classmethod
    def prepare(cls, view, name, tolerance_px, depth_margin_m, mode, *, foreground_agreement=None):
        target = view["masks"][name]
        rule = cls(signed_pixels(target), tolerance_px, np.mean(view["K"].diagonal()[:2]),
                   depth_margin_m=depth_margin_m, mode=mode)
        other = [mask for obj,mask in view["masks"].items() if obj != name]
        if name in view.get("occlusions", {}):
            other.append(view["occlusions"][name])
        if mode == "mask":
            rule.permitted = signed_pixels(np.logical_or.reduce([target, *other]))
        elif mode in ("depth", "smooth"):
            depth = view["depth"]
            support = np.zeros_like(target)
            cfg = settings().observation
            agreement = depth_margin_m if foreground_agreement is None else foreground_agreement
            for mask in other:
                support |= reliable_depth(mask & ~target, depth, agreement,
                                          width=cfg.occluder_support_window_px,
                                          min_votes=cfg.occluder_support_min_votes, uncertainty=view.get("depth_uncertainty"))
            if support.any():
                rule.occluder = signed_pixels(support)
                rule.foreground_depth = depth
        return rule

    def _sample(self, uv, z):
        """Sample signed silhouette bilinearly and raw occluder evidence at the nearest pixel."""
        h,w = self.target.shape
        observed = (np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 0)
                    & (uv[:,0] >= -.5) & (uv[:,0] < w-.5)
                    & (uv[:,1] >= -.5) & (uv[:,1] < h-.5))
        band = np.full(len(z), np.inf)
        gap = np.full(len(z), -np.inf)
        support = np.full(len(z), -np.inf)
        coords = np.clip(uv[observed], [0,0], [w-1,h-1])
        sdf = self.target if self.permitted is None else self.permitted
        band[observed] = interpolate(sdf,coords,0.) + self.tolerance_px
        if self.occluder is not None:
            x,y = np.floor(coords+.5).astype(np.intp).T
            support[observed] = self.occluder[y,x]
            # Never substitute a neighboring ray's measured foreground depth.
            ids = np.flatnonzero(observed)[self.occluder[y,x] > 0]
            depth = self.foreground_depth[y,x][self.occluder[y,x] > 0]
            gap[ids] = z[ids] - depth - self.depth_margin_m
        return band, gap, support

    def fields(self, uv, z):
        """Signed allowances in pixel units. Smooth clipping admits fully hidden samples."""
        band, gap, support = self._sample(uv,z)
        if self.occluder is None:
            return band, None
        if self.mode == "smooth":
            gap -= self.depth_margin_m
        return band, np.minimum(support, gap*self.focal_px/np.maximum(z,1e-12))

    def residual(self, uv, z):
        """Keep one residual per probe; an unobserved wrist contributes zero exterior cost."""
        band, gap, _ = self._sample(uv,z)
        exterior = np.maximum(0., -band)
        if self.mode == "smooth":
            t = np.clip(gap / self.depth_margin_m, 0, 1)
            return exterior * (1 - t*t*(3-2*t))
        if self.mode == "depth":
            exterior[gap > 0] = 0.
        return exterior

    def allowed_field(self, view, xyz):
        uv, z = project(view,xyz)
        band, hidden = self.fields(uv,z)
        field = band if hidden is None else np.maximum(band,hidden)
        result = np.full(len(z), np.inf)
        observed = np.isfinite(band)
        result[observed] = field[observed]*z[observed]/self.focal_px
        return result
