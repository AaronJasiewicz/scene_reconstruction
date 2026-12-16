"""Finite object-sized search domain and cached calibrated projections for residual fitting."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from wrist_reconstruction.rgbd import project, deproject, transform_points
from wrist_reconstruction.surfaces import Surface


def search_bounds(eyes, cloud):
    planes = []
    for eye in eyes.values():
        y, x = np.where(eye.mask)
        p = eye.view["K"] @ np.linalg.inv(eye.view["T"])[:3]
        pad = eye.band + .5
        planes.extend(((x.min()-pad)*p[2]-p[0], p[0]-(x.max()+pad)*p[2],
                       (y.min()-pad)*p[2]-p[1], p[1]-(y.max()+pad)*p[2], -p[2]))
    planes = np.asarray(planes)
    limits = []
    for axis in np.vstack((np.eye(3), -np.eye(3))):
        fit = linprog(axis, A_ub=planes[:, :3], b_ub=-planes[:, 3],
                      bounds=[(None, None)]*3, method="highs")
        if not fit.success:
            break
        limits.append(fit.fun)
    points = []
    for eye in eyes.values():
        _, camera = deproject(eye.corroborated, eye.view["depth"], eye.view["K"])
        if len(camera):
            points.append(transform_points(camera, eye.view["T"]))
    # Capture-bound samples may extend a clipped silhouette cone into a depth-
    # ordered occlusion. Require support in a wrist and compatible order elsewhere.
    if cloud is not None and len(cloud.points):
        pts = cloud.points[np.isfinite(cloud.points).all(axis=1)]
        supported = np.zeros(len(pts), bool)
        valid = np.ones(len(pts), bool)
        for eye in eyes.values():
            from wrist_reconstruction.observation.visibility import projected_pixels
            idx, x, y, z = projected_pixels(eye.view, pts)
            inside, hidden, foreign, free = eye.rays(z, y, x)
            supported[idx] |= inside & eye.stable_target[y, x] & (
                np.abs(z-eye.view["depth"][y, x]) <= eye.z_band[y, x])
            valid[idx] &= ((eye.distance[y,x] <= eye.band) | hidden) & ~foreign & ~free
        if (supported & valid).any():
            points.append(pts[supported & valid])
    if len(limits) == 6:
        points.append(np.array([limits[:3], -np.asarray(limits[3:])]))
    if not points:
        raise ValueError("No bounded metric interval from this object's calibrated observations")
    pts = np.concatenate(points)
    return pts.min(axis=0), pts.max(axis=0)


@dataclass
class Grid:
    shape: tuple
    origin: np.ndarray
    pitch: float
    xyz: np.ndarray
    evidence: np.ndarray
    strict_evidence: np.ndarray
    raw_extension: np.ndarray
    single_raw: np.ndarray
    observed: np.ndarray
    hidden: np.ndarray

    @classmethod
    def build(cls, eyes, cloud, resolution, bounds, *, lattice_pitch=None):
        lo, hi = bounds
        size = np.max(hi-lo)
        if not np.isfinite(size) or size <= 0:
            raise ValueError("Degenerate metric search interval")
        center = ((lo+hi)/2)[None]
        pixel = max(project(e.view, center)[1][0] / min(e.view["K"][0,0], e.view["K"][1,1])
                    for e in eyes.values())
        pitch = max(size/resolution, pixel)
        # Pad the grid for isosurface extraction, including planar/small bounds.
        origin = lo-pitch
        shape = tuple(np.ceil((hi-lo)/pitch).astype(int)+3)
        if lattice_pitch is not None:
            pitch = lattice_pitch
            origin = (np.floor(lo/pitch)-1)*pitch
            shape = tuple(np.ceil((hi-origin)/pitch).astype(int)+2)
        xyz = origin + np.indices(shape).reshape(3, -1).T * pitch
        count = np.zeros(len(xyz), int)
        in_view = np.zeros(len(xyz), int)
        allowed = np.ones(len(xyz), bool)
        strict = np.ones(len(xyz), bool)
        observed = np.zeros(len(xyz), bool)
        single_raw = np.zeros(len(xyz), bool)
        weak_foreground = np.zeros(len(xyz), bool)
        hidden_somewhere = np.zeros(len(xyz), bool)
        for eye in eyes.values():
            from wrist_reconstruction.observation.visibility import projected_pixels
            idx, x, y, z = projected_pixels(eye.view, xyz)
            inside, hidden, foreign, free = eye.rays(z, y, x)
            in_view[idx] += 1
            confirmed_empty = (eye.corroborated[y,x] &
                               (z + eye.z_band[y,x] + pitch / 2 < eye.view["depth"][y,x]))
            compatible = ~foreign & ~free & ~confirmed_empty
            unknown = eye.other[y,x] & ~eye.foreground[y,x]
            weak_foreground[idx] |= unknown
            single_raw[idx] |= eye.stable_target[y,x] & (np.abs(z-eye.view["depth"][y,x]) <= eye.z_band[y,x]+pitch/2)
            allowed[idx] &= ((eye.distance[y, x] <= eye.band) | hidden | unknown) & compatible
            strict[idx] &= (inside | hidden | unknown) & compatible
            if len(eyes) == 1:
                # A single RGB-D view anchors only a partial near-surface band.
                measured = eye.stable_target[y,x] & (np.abs(z-eye.view["depth"][y,x]) <= eye.z_band[y,x]+pitch/2)
                allowed[idx] &= measured
                strict[idx] &= measured
            count[idx] += inside
            hidden_somewhere[idx] |= hidden
            observed[idx] |= (eye.corroborated[y, x] &
                              (np.abs(eye.view["depth"][y,x]-z) <= eye.z_band[y,x] + pitch / 2))
        # A candidate needs at least one original silhouette. Unknown space is not
        # positive evidence. Only a declared join can propose a doubly hidden span.
        # A first-view silhouette through a second-view occluder is an entire
        # ray segment. Seed that interval only at a measured source surface.
        # Explicit physical continuations are evaluated separately, and may
        # cross a depth-ordered occluder without fabricating a second sighting.
        singly_seen = (count < 2) & (hidden_somewhere | weak_foreground | (in_view < len(eyes)))
        supported = (count > 0) & (~singly_seen | single_raw)
        return cls(shape, origin, pitch, xyz, supported & allowed, supported & strict & ~weak_foreground,
                   supported & strict, single_raw, observed, hidden_somewhere)

    def mesh(self, filled):
        from skimage.measure import marching_cubes
        occupancy = np.pad(filled.reshape(self.shape).astype(np.float32), 1)
        if not filled.any():
            return Surface.empty()
        points, faces, _, _ = marching_cubes(occupancy, .5, allow_degenerate=False)
        surface = Surface((points-1)*self.pitch + self.origin, faces[:, ::-1].copy())
        from wrist_reconstruction.material.shell import as_poly, as_surface, manifold
        if manifold(as_poly(surface)):
            return surface
        # A binary marching-cubes saddle can share a nonmanifold edge. Resolve
        # that cell ambiguity by interpolating on a conforming tetrahedral grid.
        import pyvista as pv
        image = pv.ImageData(dimensions=occupancy.shape, spacing=(self.pitch,)*3,
                             origin=self.origin-self.pitch)
        image.point_data["occupancy"] = occupancy.ravel(order="F")
        return as_surface(image.triangulate().contour([.5],scalars="occupancy").triangulate().clean())
