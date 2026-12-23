"""Directional support for an observed part, under its owner's frozen ray evidence."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from wrist_reconstruction.observation.occlusion import interpolate


@dataclass
class PartProjection:
    eye: object
    truncated: np.ndarray

    @classmethod
    def prepare(cls, eye):
        # A silhouette ending at the sensor edge or a foreground boundary is
        # a lower bound. Only the ray test below can grant a hidden exemption.
        height, width = eye.mask.shape
        y, x = np.ogrid[:height, :width]
        boundary = (np.minimum(y, height-1-y) <= eye.band) | (np.minimum(x, width-1-x) <= eye.band)
        if eye.other.any():
            boundary |= distance_transform_edt(~eye.other) <= eye.band
        return cls(eye, boundary)

    def censored(self, pixels, directions, support):
        x, y = pixels.T
        edge = pixels[self.truncated[y, x]]
        if not len(edge):
            return np.zeros(len(support), bool)
        return (edge @ directions.T).max(0) >= support - self.eye.band

    def terms(self, uv, z, directions, support, censored):
        """Fixed-size residuals. Keep coverage pressure even if every probe is hidden."""
        eye = self.eye
        height, width = eye.mask.shape
        x, y = np.floor(uv + .5).astype(np.intp).T
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (z > 0)
        ids = np.flatnonzero(inside)
        _, hidden, _, _ = eye.rays(z[ids], y[ids], x[ids])
        visible = ids[~hidden]
        exterior = np.zeros(len(z))
        distances = interpolate(eye.distance, np.clip(uv[visible], [0,0], [width-1,height-1]), 0.)
        exterior[visible] = np.maximum(0., distances-eye.band)

        # The full projection must reach the observed pixels. Its hidden
        # extent supplies no upper bound, and cannot win visible IoU later.
        spans = uv @ directions.T
        mismatch = np.minimum(0., spans.max(0)-support)
        if len(visible):
            excess = np.maximum(0., spans[visible].max(0)-support)
            mismatch += np.where(censored, 0., excess)
        return mismatch, exterior
