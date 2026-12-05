"""Implicit PyVista fit to pooled voxel samples. Vertices are inferred in platform metres."""
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from ..surfaces import Surface


def voxel_centers(points, spacing):
    """Average points per occupied metric voxel so dense views do not dominate."""
    keys = np.floor(points / spacing).astype(np.int64)
    _, index, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(index, weights=axis) / counts for axis in points.T])


def reconstruct(observations, *, spacing, max_edge):
    """Fit an implicit surface and retain triangles with nearby measured support."""
    return fit_points(np.vstack([obs.platform_xyz for obs in observations]), spacing)


def fit_points(points, spacing):
    """Fit pooled platform-frame XYZ at the same grid spacing as a full replay."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("PyVista grid spacing must be finite and positive")
    points = voxel_centers(points, spacing)
    if len(points) < 20:
        return Surface.empty()
    tree = cKDTree(points)
    # Isolated depth returns cannot support a local surface normal.
    points = points[tree.query(points, k=4)[0][:, -1] <= 3 * spacing]
    if len(points) < 20:
        return Surface.empty()
    if np.prod(np.ceil(np.ptp(points, axis=0) / spacing) + 5) > 24_000_000:
        raise ValueError("Implicit grid too large. Inspect depth outliers or increase --spacing-mm.")
    raw = pv.PolyData(points).reconstruct_surface(nbr_sz=20, sample_spacing=spacing).triangulate().clean()
    triangles = raw.faces.reshape(-1, 4)[:, 1:]
    supported = cKDTree(points).query(raw.points)[0] <= 2 * spacing
    faces = triangles[np.all(supported[triangles], axis=1)]
    if not len(faces):
        return Surface.empty()
    mesh = pv.PolyData(raw.points, np.column_stack((np.full(len(faces), 3), faces))).clean()
    return Surface(np.asarray(mesh.points), mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int32))
