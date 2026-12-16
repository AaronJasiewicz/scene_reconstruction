"""Range-dependent optical depth scatter, measured on independent opaque planar references.

The profile applies to raw samples from a particular wrist and stream. A completed
depth is a hypothesis tested against that raw measurement; it has no sensor variance.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np


_active = ContextVar("wrist_depth_scatter", default=None)
STREAM_KEYS = ("serial", "depth_visual_preset", "width", "height", "fx", "fy", "cx", "cy",
               "depth_scale", "raw_depth_intrinsics", "depth_to_color_extrinsics")


@dataclass(frozen=True)
class ObservationUncertainty:
    coefficient: float
    floor_m: float
    range_m: tuple
    k: float

    def depth_sigma(self, z):
        """Return one standard deviation in metres for optical depths in metres."""
        return np.hypot(self.floor_m, self.coefficient * np.square(z))

    def calibrated(self, z):
        """Identify depths supported by the fitted reference observations."""
        return (z >= self.range_m[0]) & (z <= self.range_m[1])

    def agreement(self, raw, fallback, neighbor=None):
        """Return metre gates for a raw observation or the difference of two raw samples.

        The neighborhood gate uses independent-sample variance as an approximation.
        Outside the observed range, retain the explicitly configured fixed gate.
        """
        supported = self.calibrated(raw)
        sigma = self.depth_sigma(raw)
        if neighbor is not None:
            supported &= self.calibrated(neighbor)
            sigma = np.hypot(sigma, self.depth_sigma(neighbor))
        return np.where(supported, self.k * sigma, fallback)


@contextmanager
def use_depth_profile(profile):
    """Scope an optional calibrated profile to one reconstruction."""
    if profile is not None:
        from wrist_reconstruction.capture import camera_roles
        if set(profile["wrists"]) != set(camera_roles(profile["wrists"])) or not np.isfinite(profile["k"]) or profile["k"] <= 0:
            raise ValueError("Provide both wrist fits and a positive finite coverage multiplier")
    token = _active.set(profile)
    try:
        yield
    finally:
        _active.reset(token)


def for_camera(meta):
    """Bind the fit only to the same physical camera, depth preset and optical configuration."""
    profile = _active.get()
    if profile is None or (meta["role"] == "head" and "head" not in profile["wrists"]):
        return None
    fit = profile["wrists"][meta["role"]]
    if any(fit[key] != meta[key] for key in STREAM_KEYS):
        raise ValueError(f"{meta['role']}: depth calibration differs from capture stream")
    a, floor = fit["axial_quadratic_per_m"], fit["quantization_sigma_m"]
    lo, hi = fit["training_range_m"]
    if not np.isfinite([a, floor, lo, hi]).all() or a < 0 or floor <= 0 or not 0 < lo < hi:
        raise ValueError("Invalid depth scatter curve or calibrated range")
    return ObservationUncertainty(a, floor, (lo, hi), profile["k"])
