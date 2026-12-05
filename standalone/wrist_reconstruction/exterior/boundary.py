"""Evaluate candidate boundaries and split measured cells into fitting and held-out samples."""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from wrist_reconstruction.settings import settings
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.observation.raw_support import voxel_centers
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.observation.occlusion import OcclusionTrialConstraint, signed_pixels


def audit_passes(row):
    """Apply the configured native-mesh clearance, raster and field-of-view gates for one wrist."""
    cfg = settings().fit
    return (row["surface_clear"] and row["violating_pixels"] <= cfg.max_outside_pixels
            and row["off_camera_vertices"] <= cfg.max_off_camera_vertices)


class Boundary:
    """One allowed silhouette cone with an optional measured, depth-ordered extension."""
    def __init__(self, view, name, band, depth_mm, occlusion, *, foreground_agreement=None):
        self.view = view
        self.original = view["masks"][name]
        self.mask = distance_transform_edt(~self.original) <= band
        self.sdf = signed_pixels(self.mask)
        self.original_sdf = signed_pixels(self.original)
        self.focal = np.mean(view["K"].diagonal()[:2])
        self.depth_mm = depth_mm
        self.audit = OcclusionTrialConstraint.prepare(view, name, 0., depth_mm/1000, "depth",
                                                      foreground_agreement=foreground_agreement)
        self.occ = self.audit.occluder if occlusion else None
        if self.occ is not None:
            nearest = distance_transform_edt(self.occ <= 0, return_distances=False, return_indices=True)
            self.front = self.audit.foreground_depth[tuple(nearest)]

    def margin(self, points):
        """Continuous signed pixel clearance used by SLSQP; negative values violate the boundary."""
        uv,z = project(self.view, points)
        h,w = self.mask.shape
        xy = np.nan_to_num(uv, nan=-w)
        coords = np.clip(xy,[0,0],[w-1,h-1])[:,::-1].T
        field = map_coordinates(self.sdf, coords, order=1)
        if self.occ is not None:
            occ = map_coordinates(self.occ,coords,order=1)
            foreground = map_coordinates(self.front,coords,order=1)
            gap = (z-foreground-self.depth_mm/1000)*self.focal/np.maximum(z,1e-9)
            field = np.maximum(field,np.minimum(occ,gap))
        frame = np.minimum(np.min(xy,axis=1)+.5, np.min([w-.5,h-.5]-xy,axis=1))
        return np.where(z>0,np.minimum(field,frame),-float(max(h,w)))

    def validate(self, mesh, *, exterior=False):
        """Test all triangles in the frozen image, including interiors and disjoint mask holes."""
        uv,z = project(self.view,mesh.points)
        h,w = self.mask.shape
        off = (z<=0) | ~np.isfinite(uv).all(axis=1) | (uv<-.5).any(axis=1) | (uv>=[w-.5,h-.5]).any(axis=1)
        front = projected_front_depth(self.view,mesh)
        footprint = np.isfinite(front)
        hidden = np.zeros_like(footprint)
        if self.audit.occluder is not None:
            hidden = (self.audit.occluder>0) & footprint & (front>self.audit.foreground_depth+self.depth_mm/1000)
        outside = footprint & ~self.mask
        bad = outside & ~hidden if self.occ is not None else outside
        visible = footprint & ~hidden
        tri = mesh.points[mesh.faces]
        surface_samples = np.vstack((mesh.points, tri.mean(axis=1),
                                     ((tri + np.roll(tri, 1, axis=1))*.5).reshape(-1,3)))
        minimum = float(self.margin(surface_samples).min())
        result = dict(violating_pixels=int(bad.sum()), off_camera_vertices=int(off.sum()),
                    surface_min_px=round(minimum,5),surface_clear=bool(minimum>=-settings().fit.max_surface_exterior_px),
                    hidden_outside_band_px=int((outside & hidden).sum()),
                    visible_iou=round(float((visible & self.original).sum()/(visible | self.original).sum()),
                                      settings().fit.iou_decimals))
        if exterior:
            allowed = self.mask | hidden if self.occ is not None else self.mask
            raster_max = float(distance_transform_edt(~allowed)[bad].max()) if bad.any() else 0.
            result.update(footprint_px=int(footprint.sum()), max_exterior_px=max(raster_max, -minimum, 0.))
        return result


def measured_split(cloud, views, name):
    """Verify source pixels and optical depth, then split occupied cells deterministically."""
    cfg = settings().observation
    if cloud.wrist is None or cloud.pixel_xy is None:
        raise ValueError("Use a wrist-tagged partial surface from observation-first fitting")
    for index, side in enumerate(SIDES):
        view = views[side]
        selected = cloud.wrist == index
        uv, z = project(view, cloud.points[selected])
        xy = cloud.pixel_xy[selected]
        x, y = xy.T
        if (not np.array_equal(np.floor(uv + .5), xy) or
                not np.allclose(z, view["depth"][y, x], atol=cfg.raw_provenance_tolerance_mm / 1000, rtol=0)):
            raise ValueError(f"{name}: source pixels or depth differ from the frozen observations")
    cells = voxel_centers(cloud.points, cfg.cell_size_mm / 1000)
    split = np.random.default_rng(cfg.split_seed).permutation(len(cells))
    heldout = np.arange(0, len(cells), cfg.holdout_every)
    return cells[np.delete(split, heldout)], cells[split[heldout]]
