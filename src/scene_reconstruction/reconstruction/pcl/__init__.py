"""PCL OrganizedFastMesh, run per masked wrist in its optical frame.

The native mesher returns raster indices. They select the original measured XYZ,
source pixels and independent depth-agreement flags for the returned mesh.
"""
import numpy as np

from ...e81.settings import settings
from ...surfaces import Surface


def reconstruct(observations, *, spacing, max_edge):
    """Triangulate organized views, enforce the metric edge bound, and concatenate in platform coordinates."""
    try:
        import _harbor_pcl
    except ImportError as exc:
        raise ImportError("Build the PCL backend and add its build directory to PYTHONPATH (see README.md)") from exc
    cfg = settings().observation
    options = (cfg.pcl_cut, cfg.pcl_pixel_size, np.radians(cfg.pcl_angle_tolerance_deg))
    if not getattr(_harbor_pcl, "supports_mesh_options", False):
        # The historical binary only supports this ABI and its fixed native configuration.
        if (cfg.pcl_cut, cfg.pcl_pixel_size, cfg.pcl_angle_tolerance_deg) != ("adaptive", 1, -1.0):
            raise ValueError("Rebuild the PCL extension from this checkout to select new native meshing options")
        options = ()
    points, pixels, wrists, faces, checked = [], [], [], [], []
    offset = 0
    for obs in observations:
        raster_faces = _harbor_pcl.triangulate(obs.organized_xyz(), max_edge, *options)
        ids = np.full(obs.shape, -1, dtype=np.int32)
        u, v = obs.xy.T
        ids[v, u] = np.arange(len(u))
        tri = ids.ravel()[raster_faces]
        tri = tri[(tri >= 0).all(axis=1)]
        edges = obs.platform_xyz[tri] - obs.platform_xyz[np.roll(tri, 1, axis=1)]
        tri = tri[(np.sum(edges ** 2, axis=2) <= max_edge ** 2).all(axis=1)]
        if not len(tri):
            continue
        used, remap = np.unique(tri, return_inverse=True)
        points.append(obs.platform_xyz[used])
        pixels.append(obs.xy[used].astype(np.int32))
        wrists.append(np.full(len(used), obs.wrist, dtype=np.int8))
        faces.append(remap.reshape(-1, 3).astype(np.int32) + offset)
        checked.append(obs.agrees[tri].all(axis=1))
        offset += len(used)
    if not points:
        return Surface.empty()
    return Surface(*(np.concatenate(items) for items in (points, faces, pixels, wrists, checked)))
