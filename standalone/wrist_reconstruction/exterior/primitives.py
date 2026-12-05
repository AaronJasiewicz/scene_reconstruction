"""Evaluate primitive distances, surface probes and zero surfaces in platform coordinates."""
import cv2
import numpy as np
import pyvista as pv
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface


def isosurface(field, xyz, shape, step):
    """Extract the zero level of a positive-inside scalar grid in platform metres."""
    grid = pv.ImageData(dimensions=shape, spacing=(step,)*3, origin=xyz[0])
    grid.point_data["field"] = field.reshape(shape).ravel(order="F")
    poly = grid.contour([0.], scalars="field", method="flying_edges").triangulate().clean()
    if not poly.n_cells:
        raise ValueError("Empty isosurface")
    return Surface(np.array(poly.points), np.asarray(poly.faces).reshape(-1,4)[:,1:].astype(np.int32))


def shape_distance(xyz, knots, family):
    """Approximate signed distance to a finite frustum or union of linearly tapered capsules."""
    if family == "frustum" and len(knots) > 2:
        # One continuous exterior with only two end caps across all straight sections.
        offsets = knots[:, :3] - knots[0, :3]
        axis = offsets[-1] / max(np.linalg.norm(offsets[-1]), 1e-12)
        levels = offsets @ axis
        if np.any(np.diff(levels) <= 0) or not np.allclose(offsets, levels[:, None]*axis, atol=settings().axis.collinearity_tolerance_m):
            raise ValueError("Straight profile sections must be ordered on one axis")
        delta = xyz - knots[0, :3]
        height = delta @ axis
        radial = np.linalg.norm(delta - height[:, None]*axis, axis=1) - np.interp(height, levels, knots[:, 3])
        axial = np.maximum(-height, height-levels[-1])
        return np.hypot(np.maximum(radial, 0), np.maximum(axial, 0)) + np.minimum(np.maximum(radial, axial), 0)
    distance = np.full(len(xyz), np.inf)
    for a, b in zip(knots, knots[1:]):
        axis = b[:3] - a[:3]
        length = max(np.linalg.norm(axis), 1e-8)
        axis = axis / length
        delta = xyz - a[:3]
        height = delta @ axis
        along = np.clip(height, 0, length)
        radius = a[3] + (b[3] - a[3]) * along / length
        if family == "frustum":
            radial = np.linalg.norm(delta - height[:, None]*axis, axis=1) - radius
            axial = np.maximum(-height, height - length)
            return np.hypot(np.maximum(radial,0), np.maximum(axial,0)) + np.minimum(np.maximum(radial,axial),0)
        distance = np.minimum(distance, np.linalg.norm(delta - along[:, None]*axis, axis=1) - radius)
    return distance


def probe_sections(knots, family):
    """Return surface samples grouped by station for projecting each convex segment."""
    count = settings().fit.surface_probes_per_station
    if family == "tube":
        i = np.arange(count)
        z = 1 - (2*i + 1)/len(i)
        angle = np.pi*(3-np.sqrt(5))*i
        ring = np.sqrt(1-z*z)
        directions = np.stack((ring*np.cos(angle), ring*np.sin(angle), z),axis=1)
        return knots[:,None,:3] + knots[:,None,3:]*directions
    axis = knots[1,:3] - knots[0,:3]
    axis /= max(np.linalg.norm(axis),1e-9)
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis,helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis,u)
    angle = np.linspace(0,2*np.pi,count,endpoint=False)
    circle = np.cos(angle)[:,None]*u + np.sin(angle)[:,None]*v
    return knots[:,None,:3] + knots[:,None,3:]*circle


def uncovered_contour(contour, projected, missing_distance=np.inf):
    """Approximate the distance of target contour pixels outside the union of projected segments."""
    distance = np.full(len(contour),np.inf)
    for a,b in zip(projected,projected[1:]):
        points = np.concatenate((a,b))
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < 3:
            continue
        indices = cv2.convexHull(points.astype(np.float32), returnPoints=False).ravel()
        polygon = points[indices]
        edges = np.roll(polygon,-1,axis=0)-polygon
        normals = np.column_stack((edges[:,1],-edges[:,0]))/np.maximum(np.linalg.norm(edges,axis=1)[:,None],1e-12)
        distance = np.minimum(distance,(contour@normals.T - (polygon*normals).sum(axis=1)).max(axis=1))
    return np.maximum(0,np.where(np.isfinite(distance), distance, missing_distance))
