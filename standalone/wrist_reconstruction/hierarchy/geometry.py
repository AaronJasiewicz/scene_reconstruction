"""One metric lattice for independent crops, disjoint ownership and hidden-cell provenance."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from wrist_reconstruction.assembly.volume import Grid
from wrist_reconstruction.observation.visibility import projected_pixels
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.surfaces import Surface


class Lattice:
    def __init__(self, intervals, eyes, budget, *, reserve=()):
        lower,upper = np.stack([x[0] for x in intervals]),np.stack([x[1] for x in intervals])
        centres=(lower+upper)/2
        pixel=max(np.max(project(v,centres)[1])/min(v["K"][0,0],v["K"][1,1]) for v in eyes.values())
        self.pitch=float(max((upper-lower).max()/budget,pixel))
        if not np.isfinite(self.pitch) or self.pitch<=0:
            raise ValueError("The observations do not establish a finite metric lattice")
        if reserve:
            lower=np.vstack((lower,[lo for lo,_ in reserve]))
            upper=np.vstack((upper,[hi for _,hi in reserve]))
        self.base=np.floor(lower.min(axis=0)/self.pitch).astype(np.int64)-3
        self.shape=tuple((np.ceil(upper.max(axis=0)/self.pitch).astype(np.int64)-self.base+4).tolist())

    def keys(self, xyz, *, require_all=False):
        u=np.rint(xyz/self.pitch).astype(np.int64)-self.base
        valid=np.all((u>=0)&(u<np.asarray(self.shape)),axis=1)
        if require_all and not valid.all():
            raise ValueError("Candidate extends beyond the frozen metric lattice")
        return np.unique(np.ravel_multi_index(u[valid].T,self.shape))

    def indices(self, keys):
        return np.column_stack(np.unravel_index(keys,self.shape))

    def xyz(self, keys):
        return (self.indices(keys)+self.base)*self.pitch

    def mesh(self, keys):
        if not len(keys):
            return Surface.empty()
        indices=self.indices(keys)
        lo=indices.min(axis=0)-1
        shape=tuple(indices.max(axis=0)-lo+2)
        filled=np.zeros(shape,bool)
        filled[tuple((indices-lo).T)]=True
        # Grid.mesh needs only these three metric fields and the occupancy.
        from types import SimpleNamespace
        grid=SimpleNamespace(shape=shape,origin=(lo+self.base)*self.pitch,pitch=self.pitch)
        return Grid.mesh(grid,filled.ravel())


def inside_material(xyz, polys):
    import pyvista as pv
    inside=np.zeros(len(xyz),bool)
    for poly in polys:
        low,high=np.asarray(poly.bounds).reshape(3,2).T
        subset=np.flatnonzero(~inside & ((xyz>=low)&(xyz<=high)).all(axis=1))
        if len(subset):
            inside[subset]=pv.PolyData(xyz[subset]).select_enclosed_points(
                poly,tolerance=0.,check_surface=False)["SelectedPoints"].astype(bool)
    return inside


def footprint(view, xyz, pitch):
    """Project occupied cells into native pixels; footprint scales with range and intrinsics."""
    shape=view["depth"].shape
    out=np.full(shape,np.inf,np.float32)
    ids,x,y,z=projected_pixels(view,xyz)
    if not len(ids):
        return out
    np.minimum.at(out,(y,x),z.astype(np.float32))
    # Pixel centres within the projected half-cell diagonal can hit the cell.
    radius=int(np.ceil(pitch*np.sqrt(3)/2*max(view["K"][0,0],view["K"][1,1])/np.median(z)))
    radius=min(radius,max(shape))
    return ndimage.minimum_filter(out, size=2*radius+1,mode="constant",cval=np.inf)


def camera_front_cells(eyes, xyz, pitch):
    seen=np.zeros(len(xyz),bool)
    for eye in eyes.values():
        idx,x,y,z=projected_pixels(eye.view,xyz)
        front=footprint(eye.view,xyz,pitch)
        # Work only on rays attributed to the part. Back cells wait until scene fitting.
        near=z<=front[y,x]+pitch*np.sqrt(3)
        seen[idx] |= eye.mask[y,x] & near
    return seen


def hidden_allowed(eyes, xyz, fronts, pitch):
    """Every in-frame view must put this cell behind supported material or a measured occluder."""
    allowed=np.ones(len(xyz),bool)
    witnessed=np.zeros(len(xyz),bool)
    for side,eye in eyes.items():
        idx,x,y,z=projected_pixels(eye.view,xyz)
        target,hidden,foreign,free=eye.rays(z,y,x)
        behind_target=((eye.distance[y,x]<=eye.band) & np.isfinite(fronts[side][y,x]) &
                       (z+pitch/2>=fronts[side][y,x]))
        raw_free=eye.corroborated[y,x] & (z+pitch/2 < eye.view["depth"][y,x]-eye.z_band[y,x])
        allowed[idx] &= (hidden | behind_target) & ~foreign & ~free & ~raw_free
        witnessed[idx] |= hidden | behind_target
    return allowed & witnessed


def union(sets):
    arrays=[a for a in sets if len(a)]
    return np.unique(np.concatenate(arrays)) if arrays else np.empty(0,np.int64)


def surface_subset(surface, mask):
    f=surface.faces[mask]
    if not len(f):
        return Surface.empty()
    vertices=np.unique(f)
    return Surface(surface.points[vertices],np.searchsorted(vertices,f))
