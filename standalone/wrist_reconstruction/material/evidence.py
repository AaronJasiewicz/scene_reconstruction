"""Attribute raw optical depth to the first visible surface of an admitted material mesh.

The original instance masks describe silhouettes. The independent support maps describe
which sensor pixels can constrain material geometry from each camera.
"""
import numpy as np
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkGenericCell, vtkStaticCellLocator

from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.observation.occlusion import reliable_depth
from wrist_reconstruction.capture import CAMERAS
from wrist_reconstruction.rgbd import deproject_pixels, transform_points
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface


def first_hits(locator, surface, view, xy, *, face_ids=None):
    """Return first material intersections as optical Z in metres at native pixel centers."""
    camera = view["T"]
    origin = camera[:3, 3]
    far = np.nextafter(np.max((surface.points - origin) @ camera[:3, 2]), np.inf)
    depths = np.full(len(xy), np.inf)
    if face_ids is not None:
        face_ids.fill(-1)
    if far <= 0:
        return depths
    ends = transform_points(deproject_pixels(xy, np.full(len(xy), far), view["K"]), camera)
    t, sub, face = reference(0.), reference(0), reference(0)
    point, uv, cell = [0.] * 3, [0.] * 3, vtkGenericCell()
    # For ownership, include shared edges within one floating-point spacing
    # of the ray extent. Coincident projected edges otherwise leak through.
    tol = float(np.spacing(far)) if face_ids is not None else 0.
    for i, end in enumerate(ends):
        if locator.IntersectWithLine(origin, end, tol, t, point, uv, sub, face, cell):
            depths[i] = float(t) * far
            if face_ids is not None:
                face_ids[i] = int(face)
    return depths


def pixel_support(name, surface, views):
    """Return per-view depth-support masks and exhaustive counts within each original silhouette."""
    poly = as_poly(surface)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()
    cfg = settings().observation
    masks, counts = {}, {}
    for side, view in views.items():
        mask = view.get("masks", {}).get(name)
        if mask is None:
            continue
        raw = view["depth"]
        model = view.get("depth_uncertainty")
        valid = mask & np.isfinite(raw) & (raw > 0)
        stable = reliable_depth(mask, raw, cfg.local_raw_agreement_mm / 1000, uncertainty=model)
        occluded = view.get("occlusions", {}).get(name, np.zeros_like(mask))
        y, x = np.where(stable & ~occluded)
        optical_z = first_hits(locator, surface, view, np.column_stack((x, y)))
        tolerance = cfg.material_depth_agreement_mm / 1000
        measured = raw[y, x]
        if model is not None:
            tolerance = model.agreement(measured, tolerance)
        supported = np.isfinite(optical_z) & (np.abs(measured - optical_z) <= tolerance)
        admitted = np.zeros_like(mask)
        admitted[y[supported], x[supported]] = True
        masks[side] = admitted
        counts[side] = {
            "mask_px": int(mask.sum()), "supported": int(supported.sum()),
            "no_raw": int((mask & ~valid).sum()), "unstable": int((valid & ~stable).sum()),
            "occluded": int((stable & occluded).sum()), "no_material_hit": int(np.isinf(optical_z).sum()),
            "in_front": int((~supported & np.isfinite(optical_z) & (measured < optical_z)).sum()),
            "behind": int((~supported & np.isfinite(optical_z) & (measured >= optical_z)).sum())}
    return masks, counts


def supported_samples(raw, masks):
    """Select raw-backed vertices by original wrist and pixel; preserve indexing of surviving faces."""
    if raw.wrist is None or raw.pixel_xy is None:
        return Surface.empty()
    keep = np.zeros(len(raw.points), bool)
    for i, side in enumerate(CAMERAS):
        if side in masks:
            source = raw.wrist == i
            x, y = raw.pixel_xy[source].T
            keep[source] = masks[side][y, x]
    ids = np.cumsum(keep) - 1
    faces = ids[raw.faces[keep[raw.faces].all(axis=1)]].astype(np.int32)
    return Surface(raw.points[keep], faces, raw.pixel_xy[keep], raw.wrist[keep],
                   None if raw.checked is None else raw.checked[keep])
