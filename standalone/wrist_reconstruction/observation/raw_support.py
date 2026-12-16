"""Select triangles supported by original metric depth and average spatial samples."""
import numpy as np
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import deproject_pixels, project, transform_points
from wrist_reconstruction.observation.visibility import CONFLICT, projected_pixels
from wrist_reconstruction.capture import CAMERAS
from wrist_reconstruction.observation.occlusion import reliable_depth
from wrist_reconstruction.surfaces import Surface


def restrict_surface(mesh, points, keep, max_edge):
    """Retain original PCL triangles for which all three vertices have sensor support."""
    faces = mesh.faces[keep[mesh.faces].all(axis=1)]
    tri = points[faces]
    edges = np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2)
    faces = faces[(edges <= max_edge).all(axis=1)]
    index = np.cumsum(keep, dtype=np.int32) - 1
    return Surface(points[keep], index[faces], mesh.pixel_xy[keep], mesh.wrist[keep])


def classify_samples(mesh, name, corrected, views, checks, visibility, agreement, max_edge, *, local_agreement=None):
    """Return measured surface points, weak predictions and a raw-only partial triangle mesh."""
    if mesh.wrist is None or mesh.pixel_xy is None or set(np.unique(mesh.wrist)) - {CAMERAS.index(s) for s in visibility}:
        raise ValueError(f"{name} requires original wrist and pixel provenance")
    neighborhood_agreement = agreement if local_agreement is None else local_agreement
    provenance_tolerance = settings().observation.raw_provenance_tolerance_mm / 1000
    raw_xyz = mesh.points.astype(float).copy()
    backed = np.zeros(len(raw_xyz), bool)
    predicted = np.zeros_like(backed)
    counts = {}
    for side in visibility:
        index = CAMERAS.index(side)
        view = views[side]
        others = [s for s in visibility if s != side]
        ids = np.flatnonzero(mesh.wrist == index)
        pix = mesh.pixel_xy[ids]
        xy, z = project(view,mesh.points[ids])
        if not np.array_equal(np.floor(xy+.5).astype(int),pix):
            raise ValueError(f"{side}/{name}: capture differs from cloud")
        x,y = pix.T
        if not view["masks"][name][y,x].all():
            raise ValueError(f"{side}/{name}: source mask differs from cloud")
        raw = view["depth"][y,x]
        uncertainty = view.get("depth_uncertainty")
        stable = reliable_depth(view["masks"][name], view["depth"], neighborhood_agreement,
                                uncertainty=uncertainty)[y, x]
        gate = agreement if uncertainty is None else uncertainty.agreement(raw, agreement)
        difference = np.abs(z - raw)
        if not corrected and np.any(difference > provenance_tolerance):
            raise ValueError(f"{side}/{name}: purported raw samples differ from the depth image")
        matches = stable & (difference <= gate) if corrected else stable
        conflict = np.logical_or.reduce([checks[s].classify(mesh.points[ids],name).code == CONFLICT for s in others])
        raw_ids = ids[matches]
        raw_xyz[raw_ids] = transform_points(deproject_pixels(pix[matches], raw[matches], view["K"]),view["T"])
        raw_conflict = np.logical_or.reduce([checks[s].classify(raw_xyz[raw_ids],name).code == CONFLICT for s in others])
        backed[raw_ids[~raw_conflict]] = True
        # Corroboration requires a second positive mask. A missing view is neutral.
        supported = np.zeros(len(ids), bool)
        hidden = np.zeros(len(ids), bool)
        for other in others:
            other_ids, u, v, _ = projected_pixels(views[other], mesh.points[ids])
            supported[other_ids] |= views[other]["masks"][name][v,u]
            other_uv, other_z = project(views[other],raw_xyz[ids])
            _, depth_order = visibility[other].fields(other_uv,other_z)
            if depth_order is not None:
                hidden |= depth_order > 0
        weak = corrected & ~matches & supported & ~conflict
        predicted[ids[weak]] = True
        free = conflict.copy()
        free[matches] = raw_conflict
        withheld = ~backed[ids] & ~weak & ~free
        counts[side] = dict(input=len(ids), raw_backed=int(backed[ids].sum()),
                            weak_prediction=int(weak.sum()), free_space_conflict=int(free.sum()),
                            withheld_occluded=int((withheld & hidden).sum()), withheld_unknown=int((withheld & ~hidden).sum()))
    return raw_xyz[backed],mesh.points[predicted],restrict_surface(mesh,raw_xyz,backed,max_edge),counts


def voxel_centers(points, step):
    """Average occupied metric cells so sampling density cannot give one patch extra weight."""
    if not len(points):
        return points
    cells, inverse = np.unique(np.floor(points/step).astype(np.int64),axis=0,return_inverse=True)
    sums = np.zeros((len(cells),3))
    np.add.at(sums,inverse,points)
    return sums / np.bincount(inverse)[:,None]


def completion_cells(predicted, measured, step):
    """Average soft predictions per voxel, excluding cells with measured training or holdout data."""
    centers = voxel_centers(predicted, step)
    if not len(centers) or not len(measured):
        return centers
    keys = np.floor(np.vstack((centers, measured)) / step).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    return centers[~np.isin(group[:len(centers)], group[len(centers):])]
