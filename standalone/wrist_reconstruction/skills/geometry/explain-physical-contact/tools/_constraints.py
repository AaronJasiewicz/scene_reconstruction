"""Numerical support, contact and image constraints shared by all geometric families."""
import numpy as np
from scipy.spatial import cKDTree

from wrist_reconstruction.coverage.metrics import visible_footprint
from wrist_reconstruction.exterior.boundary import Boundary, audit_passes
from wrist_reconstruction.material.rim import boundary_segments
from wrist_reconstruction.capture import CAMERAS
from wrist_reconstruction.rgbd import check_other_wrist, deproject_pixels, transform_points
from wrist_reconstruction.settings import settings


def region_points(spec, material, exterior, openings, wall_mm, cfg):
    """Sample actual material faces on a whole surface or the lip of a named opening.

    Inputs: requested target region, material, exterior, localized apertures, wall width in mm and profile.
    Returns: eligible scene-frame target face samples in metres.
    """
    faces = material.points[material.faces].astype(float)
    cross = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
    length = np.linalg.norm(cross,axis=1)
    good = length > 0
    if spec["type"] == "supported_by":
        good &= cross @ np.asarray(cfg.up_axis) >= cfg.support_normal_min_z * length
    triangles = faces[good]
    if not len(triangles):
        raise ValueError("Target region has no eligible material faces")
    # Sample large triangles as well as detailed meshes at the regional search resolution.
    edges = np.linalg.norm(triangles-np.roll(triangles,1,axis=1),axis=2).max(axis=1)
    divisions = np.clip(np.ceil(edges/(cfg.contact_sample_mm/1000)), 1, cfg.max_face_subdivisions).astype(int)
    samples = [triangles[divisions==1].mean(axis=1)]
    for n in np.unique(divisions[divisions>1]):
        group = triangles[divisions==n]
        i,j = np.tril_indices(n)
        u,v = (j+1/3)/n, (i-j+1/3)/n
        barycentric=np.column_stack((1-u-v,u,v))
        samples.append((barycentric @ group).reshape(-1,3))
    points=np.vstack(samples)
    if spec["region"] != "surface":
        mouths = [o for o in openings if o.region == spec["region"]]
        if len(mouths) != 1:
            raise ValueError("Target opening is absent or ambiguous")
        mouth = mouths[0]
        start, edge, _ = boundary_segments(exterior,mouth)
        distance = cKDTree(np.vstack((start,start+edge/2,start+edge))).query(points)[0]
        points = points[((distance <= (wall_mm+cfg.contact_sample_mm)/1000) &
                      (np.abs((points-mouth.center)@mouth.normal) <= cfg.contact_tolerance_mm/1000))]
    if not len(points):
        raise ValueError("Target region has no eligible material faces")
    _, ids = np.unique(np.floor(points/(cfg.contact_sample_mm/1000)),axis=0,return_index=True)
    return points[np.sort(ids)]


def witnesses(points, distances, count, separation):
    """Choose closest remaining sites while keeping their physical locations distinct.

    Inputs: target samples, signed distances, requested site count and minimum spacing in metres.
    Returns: indices of distinct finite sites, closest first.
    """
    chosen = []
    eligible = np.isfinite(distances)
    for _ in range(count):
        ids = np.flatnonzero(eligible)
        if not len(ids):
            break
        k = ids[np.argmin(np.abs(distances[ids]))]
        chosen.append(k)
        eligible[k] = False
        eligible &= np.linalg.norm(points-points[k],axis=1) > max(0.,np.nextafter(separation,0.))
    return np.asarray(chosen,dtype=int)


def support_faces(field, points, spec, cfg):
    """A load-bearing witness must meet a downward-facing surface of the subject.

    Inputs: subject distance function, target sites in metres, relation and gravity profile.
    Returns: distances in metres, with unsuitable support orientations marked infinite.
    """
    d = field(points)
    if spec["type"] == "supported_by":
        step = cfg.contact_sample_mm/1000
        dz = np.asarray(cfg.up_axis)*step
        grad_z = (field(points+dz)-field(points-dz))/(2*step)
        d = np.where(grad_z <= -cfg.support_normal_min_z, d, np.inf)
    return d


class Evidence:
    """Keep immutable raw samples and the native visibility masks for a single subject."""
    def __init__(self, name, views, raw, original):
        """Bind fixed evidence for one material.

        Inputs: instance ID, calibrated segmented views, raw tagged samples and nominal mesh.
        Returns: a record of corroborated samples and nominal projections.
        """
        self.bounds = []
        self.original = []
        self.xyz = raw.points
        self.reliable = np.zeros(len(raw.points),bool)
        cfg = settings()
        self.roles = [s for s in CAMERAS if s in views and name in views[s]["masks"]]
        if len(self.roles) < 2:
            raise ValueError("Two segmented views are required to refine a shape")
        for side in self.roles:
            view = views[side]
            other = raw.wrist != CAMERAS.index(side)
            supported, _ = check_other_wrist(raw.points[other],view,view["masks"][name],
                                                        cfg.observation.cross_wrist_agreement_mm/1000)
            self.reliable[other] |= supported
            b = Boundary(view,name,cfg.fit.silhouette_band_px,cfg.fit.occluder_gap_mm,
                         cfg.fit.allow_depth_occlusion,foreground_agreement=cfg.observation.occluder_support_agreement_mm/1000)
            self.bounds.append(b)
            self.original.append(visible_footprint(b,original))

    def ray_limits(self, cfg, candidate=None):
        """Keep measured front-depth changes bounded along both calibrated lines of sight.

        Inputs: profile and optional rejected mesh for choosing critical pixels.
        Returns: near/far scene XYZ guards in metres.
        """
        near, far = [], []
        for b,(visible,depth) in zip(self.bounds,self.original):
            y,x = np.nonzero(visible & b.original)
            if not len(x):
                continue
            priority = np.abs(b.original_sdf[y,x])
            if candidate is not None:
                mask,z = visible_footprint(b,candidate)
                priority = np.where(mask[y,x],-np.abs(z[y,x]-depth[y,x]),0.)
            # Keep one critical pixel per image tile before applying the solve sample cap.
            width = max(1.,np.sqrt(len(x)/cfg.evidence_samples))
            tile = np.floor(np.c_[x,y]/width).astype(int)
            order = np.argsort(priority,kind="stable")
            _, first = np.unique(tile[order],axis=0,return_index=True)
            ranked=np.sort(first)
            ids=order[ranked[np.linspace(0,len(ranked)-1,min(len(ranked),cfg.evidence_samples),dtype=int)]]
            xy = np.c_[x[ids],y[ids]]
            for sign,bag in ((-1,near),(1,far)):
                z = depth[y[ids],x[ids]]+sign*cfg.visible_change_mm/1000
                bag.append(transform_points(deproject_pixels(xy,z,b.view["K"]),b.view["T"]))
        return tuple(np.vstack(bag) if bag else np.empty((0,3)) for bag in (near,far))

    def image_audit(self, mesh, cfg):
        """Check the complete silhouette, and visible front-depth change wherever both fits cover it.

        Inputs: candidate material and relation profile.
        Returns: per-wrist hull verdict, silhouette change and visible depth change in mm.
        """
        result = []
        for side,b,(old_mask,old_depth) in zip(self.roles,self.bounds,self.original):
            audit = b.validate(mesh)
            mask, depth = visible_footprint(b,mesh)
            shared = old_mask & mask & b.original
            change = 1000*np.max(np.abs(depth[shared]-old_depth[shared]),initial=0.)
            old_iou = (b.original & old_mask).sum() / (b.original | old_mask).sum()
            new_iou = (b.original & mask).sum() / (b.original | mask).sum()
            result.append(dict(wrist=side,hull=audit_passes(audit),iou_loss=float(old_iou-new_iou),
                               visible_change_mm=float(change),exterior_px=audit["violating_pixels"]))
        return result
