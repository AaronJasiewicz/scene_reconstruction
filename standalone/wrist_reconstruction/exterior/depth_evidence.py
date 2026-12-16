"""Cross-check metric cells against both raw RGB-D observations before fitting."""
import numpy as np
from wrist_reconstruction.observation.occlusion import reliable_depth
from wrist_reconstruction.observation.visibility import projected_pixels
from wrist_reconstruction.settings import settings


def corroborated_cells(points, views, name):
    """Return one boolean per metric cell. Two independent stable masked optical depths must agree."""
    cfg = settings().observation
    supported = np.zeros(len(points), int)
    for view in views.values():
        if name not in view["masks"]:
            continue
        stable = reliable_depth(view["masks"][name], view["depth"], cfg.local_raw_agreement_mm / 1000,
                                uncertainty=view.get("depth_uncertainty"))
        ids, x, y, z = projected_pixels(view, points)
        agrees = np.zeros(len(points), bool)
        agrees[ids] = stable[y, x] & (np.abs(view["depth"][y, x] - z) <= cfg.cross_wrist_agreement_mm / 1000)
        supported += agrees
    return supported >= 2


def weighted_loss(loss, weights, normalization):
    """Average robust per-cell losses by confidence. Zero total confidence contributes zero cost."""
    if weights is None:
        return np.mean(loss)
    if normalization == "sample_count":
        return np.mean(weights * loss)
    if np.all(weights == weights[0]):
        if weights[0] == 0:
            return 0.
        return np.mean(loss)
    return np.average(loss, weights=weights)


def max_surface_error_mm(mesh, points):
    """Measure the largest absolute point-to-triangle distance on the published exterior in mm."""
    import pyvista as pv
    if not len(points):
        return 0.
    faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces))
    surface = pv.PolyData(mesh.points, faces)
    distances = pv.PolyData(points).compute_implicit_distance(surface)["implicit_distance"]
    return float(1000 * np.max(np.abs(distances)))
