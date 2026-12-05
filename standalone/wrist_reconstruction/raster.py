"""Rasterize front-facing metric depth into the original calibrated wrist images."""
import cv2
import numpy as np
from wrist_reconstruction.rgbd import project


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
