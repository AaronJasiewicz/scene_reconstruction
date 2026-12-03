"""Reproject each wrist's original PCL vertices into each image and its per-instance MobileSAM masks."""
from typing import NamedTuple

import cv2
import numpy as np

from .rgbd import project
from .silhouette import SIDES, projected_pixels


class MaskProjection(NamedTuple):
    indices: np.ndarray
    x: np.ndarray
    y: np.ndarray
    depth: np.ndarray
    inside: np.ndarray

    def supported(self, size):
        """Return mask membership in original point order, including out-of-frame points."""
        result = np.zeros(size, bool)
        result[self.indices] = self.inside
        return result


def project_mask(view, points, name):
    """Project XYZ into one calibrated wrist and test the original mask at each in-frame pixel."""
    ids, x, y, z = projected_pixels(view, points)
    mask = view["masks"].get(name)
    inside = np.zeros(len(ids), bool) if mask is None else mask[y, x]
    return MaskProjection(ids, x, y, z, inside)


def source_counts(mesh, projection, has_mask):
    """Count input vertices and destination hits separately for each source wrist, before display occlusion."""
    counts = {}
    for wrist, side in enumerate(SIDES):
        source = mesh.wrist == wrist if len(mesh.points) else np.zeros(0, bool)
        in_view = source[projection.indices]
        counts[side] = {"source": int(source.sum()), "in_frame": int(in_view.sum()),
                        "in_mask": int((in_view & projection.inside).sum()) if has_mask else None}
    return counts


def point_labels(shape, projections, meshes, wrist, mask_only):
    """Render the closest source vertex per destination pixel; test membership before resolving overlap."""
    pixels, depths, labels = [], [], []
    for entity, (name, mesh) in enumerate(meshes.items(), 1):
        p = projections[name]
        if not len(p.indices):
            continue
        use = mesh.wrist[p.indices] == wrist
        if mask_only:
            use &= p.inside
        pixels.append(p.y[use] * shape[1] + p.x[use])
        depths.append(p.depth[use])
        labels.append(np.full(np.count_nonzero(use), entity, np.int32))
    image = np.zeros(shape, np.int32)
    if pixels:
        pixel = np.concatenate(pixels)
        # Sort by pixel and increasing optical Z. Stable entity order breaks equal-depth ties.
        order = np.lexsort((np.concatenate(depths), pixel))
        _, first = np.unique(pixel[order], return_index=True)
        closest = order[first]
        image.flat[pixel[closest]] = np.concatenate(labels)[closest]
    return image


def projected_front_depth(view, mesh):
    """Rasterize the closest face-depth lower bound per pixel for auditing the saved 3D surface."""
    depth = np.full(view["depth"].shape, np.inf)
    uv, z = project(view, mesh.points)
    front = np.isfinite(uv).all(axis=1) & (z > 0)
    faces = mesh.faces[front[mesh.faces].all(axis=1)]
    if len(faces):
        nearest = z[faces].min(axis=1)
        triangles = np.rint(uv[faces]).astype(np.int32)
        for i in np.argsort(nearest)[::-1]:
            cv2.fillConvexPoly(depth, triangles[i], float(nearest[i]))
    return depth
