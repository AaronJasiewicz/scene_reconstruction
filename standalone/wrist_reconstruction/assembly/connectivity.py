"""Candidates and checks for a semantic commitment to one continuous material body."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.rgbd import project, deproject_pixels, transform_points
from wrist_reconstruction.observation.visibility import projected_pixels
from .evidence import preserves_support
from .fitting import basis, template
from wrist_reconstruction.surfaces import Surface


def material_groups(material):
    """Count connected occupied bodies across individually closed material parts and bridges."""
    polys = [as_poly(piece) for piece in material]
    graph = np.eye(len(polys),dtype=bool)
    for i, p in enumerate(polys):
        for j,q in enumerate(polys[:i]):
            a,b = np.asarray(p.bounds).reshape(3,2),np.asarray(q.bounds).reshape(3,2)
            if np.any(np.maximum(a[:,0],b[:,0]) > np.minimum(a[:,1],b[:,1])):
                continue
            if (p.collision(q,contact_mode=1)[1] or
                p.select_enclosed_points(q,tolerance=0.,check_surface=False)["SelectedPoints"].any() or
                q.select_enclosed_points(p,tolerance=0.,check_surface=False)["SelectedPoints"].any()):
                graph[i,j]=graph[j,i]=True
    return int(connected_components(graph,directed=False,return_labels=False))


def assembly_groups(surface, assembly):
    """Treat the admitted closed parts and inferred joins as occupied material."""
    ranges = [part["material_faces"] for part in assembly["parts"]]
    ranges.extend(edge["attachment"]["material_faces"] for edge in assembly["joints"] if "attachment" in edge)
    pieces = []
    for start, stop in ranges:
        faces = surface.faces[start:stop]
        vertices = np.unique(faces)
        pieces.append(Surface(surface.points[vertices], np.searchsorted(vertices, faces)))
    return material_groups(pieces)


def inferred_behind_mask(surface, eye, pixels, others):
    """Check the same 3D points in another view when foreground depth order is missing."""
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
    from wrist_reconstruction.material.evidence import first_hits
    ys, xs = np.nonzero(pixels)
    xy = np.column_stack((xs, ys))
    locator = vtkStaticCellLocator()
    locator.SetDataSet(as_poly(surface))
    locator.BuildLocator()
    z = first_hits(locator, surface, eye.view, xy)
    if not np.isfinite(z).all():
        return False
    points = transform_points(deproject_pixels(xy, z, eye.view["K"]), eye.view["T"])
    supported = np.zeros(len(points), bool)
    for other in others:
        ids, x, y, depth = projected_pixels(other.view, points)
        _, _, foreign, free = other.rays(depth, y, x)
        supported[ids] |= (other.distance[y, x] <= other.band) & ~foreign & ~free
    return bool(supported.all())


def consistent_change(eyes, before, after, *, fixed_candidate=None, inferred=None):
    """Keep measured support. A fixed link may explain an unmeasured foreground overlap."""
    _, old, old_maps = before
    _, new, new_maps = after
    if not preserves_support(eyes, old, new, old_maps, new_maps):
        return False
    for side, eye in eyes.items():
        if (new_maps[side]["conflict"] & ~old_maps[side]["conflict"]).any():
            return False
        outside = (new[side] & ~old[side]) & (eye.distance > eye.band)
        if not outside.any():
            continue
        if fixed_candidate is None or (outside & ~new_maps[side]["unordered"]).any():
            return False
        others = [other for other_side, other in eyes.items() if other_side != side]
        if not inferred_behind_mask(fixed_candidate, eye, outside, others):
            return False
        if inferred is not None:
            inferred[side] = int(outside.sum())
    return True


def close_resolved_gaps(grid, filled, eyes):
    """Offer material only where an uncertainty-scale closing reaches two existing regions."""
    volume = filled.reshape(grid.shape)
    labels,count = ndimage.label(volume)
    if count < 2:
        return None
    centre = grid.xyz[filled].mean(axis=0)[None]
    band = min(eye.band * project(eye.view,centre)[1][0] / max(eye.view["K"][0,0],eye.view["K"][1,1])
               for eye in eyes.values())
    radius = min(int(np.floor(band/grid.pitch)),max(grid.shape))
    if radius < 1:
        return None
    # Euclidean closing with exterior padding. Limit inferred cells to the existing
    # instance's two-wrist admissible volume, even beside overlapping foreign masks.
    padded=np.pad(volume,radius+1)
    dilated=ndimage.distance_transform_edt(~padded) <= radius
    closed=ndimage.distance_transform_edt(dilated) > radius
    sl=slice(radius+1,-radius-1)
    addition = closed[sl,sl,sl] & ~volume & grid.evidence.reshape(grid.shape)
    patches, _ = ndimage.label(addition)
    result=volume.copy()
    for i,box in enumerate(ndimage.find_objects(patches),1):
        region=tuple(slice(max(0,s.start-1),min(dim,s.stop+1)) for s,dim in zip(box,grid.shape))
        patch=patches[region]==i
        neighbors=labels[region][ndimage.binary_dilation(patch)]
        if len(np.unique(neighbors[neighbors>0]))>=2:
            result[region] |= patch
    return (result.ravel(),radius) if result.sum()>filled.sum() else None


def axial_reseats(parts, fits, joints, views, name, segments):
    """Offer end-to-end fits for a fixed two-neighbor axial member. Other parts stay anchored."""
    by_id={p["id"]:i for i,p in enumerate(parts)}
    neighbors=[[] for _ in parts]
    for edge in joints:
        if edge["type"]=="fixed":
            i,j=by_id[edge["parent"]],by_id[edge["child"]]
            neighbors[i].append(j)
            neighbors[j].append(i)
    for i,pair in enumerate(neighbors):
        if len(pair)!=2 or any(parts[k]["shape"]!="cylinder" for k in (i,*pair)):
            continue
        old=fits[i][1][:3,3]
        ends=[]
        for k in pair:
            _,pose,dims=fits[k]
            axis=pose[:3,2]
            direction=1 if (old-pose[:3,3])@axis>=0 else -1
            near=pose[:3,3]+direction*axis*dims[2]
            # Extend inside the adjoining cap by one projected image sample.
            pitch=min(project(v,near[None])[1][0]/max(v["K"][0,0],v["K"][1,1]) for v in views.values())
            ends.append(near-direction*axis*min(pitch,dims[2]))
        delta=ends[1]-ends[0]
        length=np.linalg.norm(delta)
        if length<=np.finfo(float).eps:
            continue
        pose=np.eye(4)
        pose[:3,3]=np.mean(ends,axis=0)
        pose[:3,:3]=basis(delta)
        # The transverse width belongs to this part's own visible outline.
        widths=[]
        for side,view in views.items():
            outline=parts[i]["outlines"][side]
            if not outline or name not in view["masks"]:
                continue
            region=np.zeros(view["depth"].shape,np.uint8)
            cv2.fillPoly(region,[np.asarray(outline,np.int32)],1)
            ys,xs=np.where(region.astype(bool)&view["masks"][name])
            uv,z=project(view,np.array(ends))
            d=np.diff(uv,axis=0)[0]
            if len(xs) and np.linalg.norm(d)>0:
                perp=np.array([-d[1],d[0]])/np.linalg.norm(d)
                focal=np.linalg.norm(view["K"][:2,:2].T@perp)
                widths.append((np.ptp(xs*perp[0]+ys*perp[1])+1)*np.mean(z)/(2*focal))
        if not widths:
            continue
        unit = template("cylinder", segments)
        # Occluded views can inflate a projected width. Also try this member's
        # measured section and a core bounded by both adjacent sections.
        narrowest_view = min(widths)
        core = min(np.min(fits[k][2][:2]) for k in (i, *pair))
        sections = {
            "silhouette_width": np.full(2, np.median(widths)),
            "observed_section": np.minimum(fits[i][2][:2], narrowest_view),
            "shared_core": np.full(2, min(core, narrowest_view)),
        }
        for variant, section in sections.items():
            dimensions = np.r_[section, length/2]
            mesh = Surface((unit.points*dimensions) @ pose[:3,:3].T + pose[:3,3], unit.faces)
            revised = list(fits)
            revised[i] = mesh, pose, dimensions
            yield f"{parts[i]['id']}/{variant}", revised
