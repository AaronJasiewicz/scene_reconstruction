"""Local metric connectors inside a CGAL envelope, with explicit wrist and opening exclusions."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from wrist_reconstruction.material.shell import as_poly, inside_grid
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface
from .geometry import union
from .joins import supported_joins, wrist_supported
from .sightlines import conflicts


def cells_in(surface, lattice, limits=None):
    """Scan only the mesh AABB on the frozen lattice, clipped to the candidate region."""
    if not len(surface.faces):
        return np.empty(0, np.int64)
    lo = np.maximum(0, np.floor(surface.points.min(0) / lattice.pitch).astype(int) - lattice.base)
    hi = np.minimum(np.array(lattice.shape)-1, np.ceil(surface.points.max(0) / lattice.pitch).astype(int) - lattice.base)
    if limits is not None:
        lo, hi = np.maximum(lo, limits[0]), np.minimum(hi, limits[1])
    size = hi-lo+1
    if np.any(size <= 0):
        return np.empty(0, np.int64)
    if np.prod(size, dtype=np.int64) > settings().topology.max_grid_cells:
        raise ValueError("Wrap region exceeds the configured material-grid budget")
    flags = inside_grid(as_poly(surface), (lo+lattice.base)*lattice.pitch, tuple(size), lattice.pitch)
    coords = np.array(np.nonzero(flags))+lo[:,None]
    return np.ravel_multi_index(coords, lattice.shape)


def bounds(keys, lattice):
    coords = lattice.indices(keys)
    return coords.min(0), coords.max(0)


def mesh_part(surface, face_range):
    start, stop = face_range
    faces = surface.faces[start:stop]
    indices = np.unique(faces)
    return Surface(surface.points[indices], np.searchsorted(indices, faces))


def access_prism(exterior, mouth, region, pitch, *, own):
    """Keep the repaired owner's access clear. For neighbors protect only the actual entrance."""
    faces = exterior.faces[mouth.triangles]
    vertices = np.unique(faces)
    cap = Surface(exterior.points[vertices], np.searchsorted(vertices, faces))
    normal = np.asarray(mouth.normal)/np.linalg.norm(mouth.normal)
    if own:
        reach = np.max(region @ normal) - np.min(cap.points @ normal) + pitch
    else:
        cap = Surface(cap.points-normal*pitch/2, cap.faces)
        reach = pitch
    if reach <= 0:
        return Surface.empty()
    from wrist_reconstruction.material.shell import as_surface
    return as_surface(as_poly(cap).extrude(normal*reach, capping=True).triangulate().clean())


def reserved_cells(owner, region, layers):
    """The frozen scene bank gives each material cell exactly one object owner."""
    existing = []
    for key, values in layers.items():
        name, _, field = key.rpartition("/")
        if name != owner and field in ("visible", "inferred"):
            existing.append(values)
    return np.intersect1d(region, union(existing))


def foreign_interpolation_cells(surface, lattice, limits, resolution):
    """Mark vertices of interpolation cubes containing sampled foreign material.

    Changing a lattice value can move the triangulated surface anywhere within
    its eight incident cubes. This bound guides the clearance-seeking route.
    The direct route still competes on its actual added mesh.
    """
    if not len(surface.faces):
        return np.empty(0,np.int64)
    pitch=lattice.pitch
    lo=np.maximum(limits[0]-1,np.floor(surface.points.min(0)/pitch).astype(int)-lattice.base)
    hi=np.minimum(limits[1]+1,np.ceil(surface.points.max(0)/pitch).astype(int)-lattice.base)
    dims=hi-lo
    if np.any(dims<=0):
        return np.empty(0,np.int64)
    n=max(1,int(np.ceil(pitch/resolution)))
    shape=tuple(dims*n)
    if np.prod(shape,dtype=object)>settings().topology.max_grid_cells:
        raise ValueError("Foreign material sampling exceeds the configured grid budget")
    step=pitch/n
    samples=inside_grid(as_poly(surface),(lo+lattice.base)*pitch+step/2,shape,step)
    cubes=samples.reshape(dims[0],n,dims[1],n,dims[2],n).any(axis=(1,3,5))
    vertices=np.zeros(tuple(dims+1),bool)
    for corner in np.ndindex(2,2,2):
        section=tuple(slice(k,k+dim) for k,dim in zip(corner,dims))
        vertices[section] |= cubes
    xyz=np.argwhere(vertices)+lo
    within=((xyz>=limits[0]) & (xyz<=limits[1])).all(axis=1)
    return np.ravel_multi_index(xyz[within].T,lattice.shape)


def blocked_cells(owner, incident, lattice, region, selected, prepared, reserved, resolution):
    """Protect other owners, link boundaries, known cavities and the full localized entrances."""
    limits = bounds(region, lattice)
    extent = lattice.xyz(region)
    forbidden = [reserved]
    for name in selected:
        fit = prepared.get(name)
        if fit is None:
            continue
        exterior = selected[name]
        for mouth in fit.apertures:
            prism = access_prism(exterior, mouth, extent, lattice.pitch, own=name==owner)
            forbidden.append(cells_in(prism, lattice, limits))
        if name != owner:
            forbidden.append(foreign_interpolation_cells(fit.surface,lattice,limits,resolution))
            continue
        assembly = fit.diagnostics.get("assembly")
        if assembly:
            for part in assembly["parts"]:
                material = mesh_part(fit.surface, part["material_faces"])
                if part["id"] not in incident:
                    forbidden.append(cells_in(material, lattice, limits))
                elif part["topology"] != "solid":
                    outer = cells_in(mesh_part(exterior, part["exterior_faces"]), lattice, limits)
                    forbidden.append(np.setdiff1d(outer,cells_in(material,lattice,limits)))
            for joint in assembly["joints"]:
                if "attachment" in joint:
                    forbidden.append(cells_in(mesh_part(fit.surface,joint["attachment"]["material_faces"]),lattice,limits))
    return np.intersect1d(region, union(forbidden))


def local_connector(occupied, permitted, domain, lattice, *, costs=None):
    """Thicken the minimum connecting paths up to the local wrap width and the size of the gap."""
    spine = supported_joins(occupied, permitted, lattice,costs=costs)
    if not len(spine):
        return spine
    coords = lattice.indices(domain)
    origin = coords.min(0)-1
    grid = np.zeros(tuple(coords.max(0)-origin+2), bool)
    grid[tuple((coords-origin).T)] = True
    local = lattice.indices(spine)
    inside_width = ndimage.distance_transform_edt(grid)[tuple((local-origin).T)]
    distance_to_existing = cKDTree(lattice.indices(occupied)).query(local)[0]
    distance, nearest = cKDTree(local).query(lattice.indices(permitted))
    width = np.minimum(inside_width, distance_to_existing)
    return permitted[distance <= width[nearest]]


def possible_joins(occupied, domain, lattice):
    """Count original six-connected islands a domain could connect before selecting a specific path."""
    if not len(occupied) or not len(domain):
        return 0
    all_indices = lattice.indices(np.union1d(occupied,domain))
    origin = all_indices.min(0)
    old = lattice.indices(occupied)-origin
    shape = all_indices.max(0)-origin+1
    if np.prod(shape,dtype=np.int64)>settings().topology.max_grid_cells:
        raise ValueError("Connectivity region exceeds the configured material-grid budget")
    cells = np.zeros(tuple(shape),bool)
    cells[tuple(old.T)] = True
    _,count = ndimage.label(cells)
    cells[tuple((all_indices-origin).T)] = True
    joined,_ = ndimage.label(cells)
    return int(count-len(np.unique(joined[tuple(old.T)])))


def bridge_cells(owner, occupied, domain, lattice, eyes, sightlines, blocked):
    """Construct within the wrap and use finite wrist penalties along the path."""
    from .owner_completion import evidence_cost
    free = np.setdiff1d(domain, np.union1d(occupied,blocked))
    allowed = free
    cost = evidence_cost(owner,lattice.xyz(allowed),eyes,sightlines,lattice.pitch)
    bridge = local_connector(occupied,allowed,domain,lattice,costs=cost) if len(allowed) else np.empty(0,np.int64)
    stats = dict(wrap_cells=len(domain),unoccupied_cells=len(free),wrist_permitted_cells=len(allowed),
                 joins_inside_wrap=possible_joins(occupied,domain,lattice),
                 joins_clear_of_other_geometry=possible_joins(occupied,free,lattice),
                 joins_permitted_by_wrists=possible_joins(occupied,allowed,lattice))
    return bridge,stats


def unchanged_faces(before, after, added_cells, lattice):
    """Compare oriented PLY triangles outside the one-cell marching-cubes interpolation support."""
    from collections import Counter
    centres=cKDTree(lattice.xyz(added_cells))
    def remote(surface):
        points=surface.points.astype(np.float32)
        distance=centres.query(points,p=np.inf)[0]
        near=distance <= lattice.pitch + np.max(np.abs(np.spacing(points)),axis=1)
        triangles=points[surface.faces[~near[surface.faces].any(axis=1)]]
        counts=Counter()
        for a,b,c in triangles:
            # Cyclic indexing may change on re-meshing. Reversed faces have different normals.
            vertices=(a.tobytes(),b.tobytes(),c.tobytes())
            counts[min(vertices,vertices[1:]+vertices[:1],vertices[2:]+vertices[:2])]+=1
        return counts
    original,revised=remote(before),remote(after)
    return sum((original&revised).values()),sum((original-revised).values())+sum((revised-original).values())
