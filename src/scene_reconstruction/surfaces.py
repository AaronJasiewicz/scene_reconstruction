"""Numerical boundary between RGB-D sensing, mesh backends and viewers."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Observation:
    """One object in one wrist. xy indexes the original image, optical and platform XYZ are metres."""
    wrist: int
    shape: tuple
    xy: np.ndarray
    optical_xyz: np.ndarray
    platform_xyz: np.ndarray
    agrees: np.ndarray

    def organized_xyz(self):
        """Return H × W × 3 optical XYZ, with NaNs at missing or out-of-mask pixels."""
        grid = np.full((*self.shape, 3), np.nan, dtype=np.float32)
        u, v = self.xy.T
        grid[v, u] = self.optical_xyz
        return grid


@dataclass
class Surface:
    """Triangle vertex coordinates in platform metres plus optional measured pixel provenance."""
    points: np.ndarray
    faces: np.ndarray
    pixel_xy: np.ndarray = None
    wrist: np.ndarray = None
    checked: np.ndarray = None

    @classmethod
    def empty(cls):
        """Represent zero triangles with correctly shaped arrays."""
        return cls(np.empty((0, 3)), np.empty((0, 3), dtype=np.int32))

    def select(self, wrist=None, checked_only=False):
        """Restrict measured faces to one wrist or to triangles passing the other wrist's check."""
        if wrist is None and not checked_only:
            return self
        if not len(self.faces):
            return Surface.empty()
        if self.checked is None or self.wrist is None:
            raise ValueError("Wrist and evidence filters require a measured mesh")
        keep = np.ones(len(self.faces), dtype=bool)
        if wrist is not None:
            keep &= self.wrist[self.faces[:, 0]] == wrist
        if checked_only:
            keep &= self.checked
        return Surface(self.points, self.faces[keep])


def save_surfaces(path: Path, meshes: dict, frame: str, backend: str, correction=None, silhouette_margin_px=None, visibility=None, strict_masks=False, *, mask_rule=None):
    """Write a compressed, pickle-free NumPy archive with one indexed mesh per entity."""
    arrays = {"entities": np.asarray(list(meshes)), "frame": np.asarray(frame), "backend": np.asarray(backend)}
    if silhouette_margin_px is not None:
        arrays["silhouette_margin_px"] = np.asarray(silhouette_margin_px)
    if strict_masks:
        mask_rule = "inside_both_wrist_masks"
    if mask_rule is not None:
        arrays["mask_rule"] = np.asarray(mask_rule)
    if visibility:
        arrays["visibility_margins_px_mm"] = np.asarray([[visibility[side]["margin_px"], visibility[side]["depth_margin_mm"]]
                                                        for side in ("left_wrist", "right_wrist")])
    if correction:
        arrays["depth_correction"] = np.asarray(correction["method"])
        arrays["corrected_entities"] = np.asarray(correction["entities"])
    for i, mesh in enumerate(meshes.values()):
        for key, values in vars(mesh).items():
            if values is not None:
                arrays[f"{i}_{key}"] = values
    np.savez_compressed(path, **arrays)


def load_surfaces(path: Path):
    """Read named mesh arrays, destination frame and producing backend."""
    with np.load(path, allow_pickle=False) as archive:
        meshes = {}
        for i, name in enumerate(archive["entities"].tolist()):
            prefix = f"{i}_"
            meshes[name] = Surface(**{k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)})
        return meshes, str(archive["frame"]), str(archive["backend"])
