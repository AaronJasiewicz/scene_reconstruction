"""Look for a smooth fixed connection between two fitted surfaces in their observed corridor."""
import numpy as np
from scipy.spatial.distance import cdist
from wrist_reconstruction.observation.visibility import projected_pixels
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.surfaces import Surface
from .evidence import grade_surface
from .fitting import basis


def observations(xyz, eyes):
    supported = np.zeros(len(xyz), int)
    ordered = np.zeros(len(xyz), int)
    conflict = np.zeros(len(xyz), bool)
    outside = np.zeros(len(xyz))
    for eye in eyes.values():
        idx, x, y, z = projected_pixels(eye.view, xyz)
        covered, behind, foreign, free = eye.rays(z, y, x)
        within = eye.distance[y,x] <= eye.band
        supported[idx] += covered
        possible_occluder = eye.other[y,x] & ~eye.foreground[y,x]
        ordered[idx] += within | behind | possible_occluder
        conflict[idx] |= foreign | free
        outside[idx] += np.where(behind | possible_occluder, 0., np.maximum(0., eye.distance[y,x]-eye.band))
    return supported, ordered, conflict, outside


def path_mesh(points, radius, sides):
    step = np.gradient(points, axis=0)
    tangent = step / np.linalg.norm(step, axis=1)[:,None]
    normal = basis(tangent[0])[:,0]
    angle = np.arange(sides)*2*np.pi/sides
    rings = []
    radii = np.broadcast_to(radius,(len(points),))
    for p,t,r in zip(points,tangent,radii):
        normal = normal-(normal@t)*t
        if np.linalg.norm(normal) <= np.finfo(float).eps:
            normal = basis(t)[:,0]
        normal /= np.linalg.norm(normal)
        rings.append(p + r*(np.cos(angle)[:,None]*normal + np.sin(angle)[:,None]*np.cross(t,normal)))
    i = np.arange((len(rings)-1)*sides)
    j = i-i%sides+(i+1)%sides
    k = np.arange(1,sides-1)
    last = (len(rings)-1)*sides
    faces = np.vstack((np.c_[i,j,j+sides],np.c_[i,j+sides,i+sides],
                       np.c_[k*0,k+1,k],np.c_[k*0+last,k+last,k+1+last]))
    return Surface(np.vstack(rings), faces)


def bounded_path(start, end, radius, eyes, cfg, neighbors=()):
    direction = end-start
    length = np.linalg.norm(direction)
    center = ((start+end)/2)[None]
    uncertainty = max(max(.5,e.band)*project(e.view,center)[1][0]/min(e.view["K"][0,0],e.view["K"][1,1])
                      for e in eyes.values())
    step = max(uncertainty, radius, length/cfg.path_slices)
    n = max(2, int(np.ceil(length/step))+1)
    span = length/2
    rings = min(cfg.path_rings, max(1,int(np.ceil(span/step))))
    offsets = np.arange(-rings,rings+1)*span/rings
    ab = np.stack(np.meshgrid(offsets,offsets),-1).reshape(-1,2)
    ab = ab[np.linalg.norm(ab,axis=1) <= span]
    zero = np.argmin(np.linalg.norm(ab,axis=1))
    straight = np.linspace(start,end,n)
    nodes = straight[:,None] + (ab @ basis(direction)[:,:2].T)[None]
    positive, allowed, conflict, beyond = observations(nodes.reshape(-1,3),eyes)
    # Both ordered eyes may hide a fixed link, but give its presence no observation credit.
    costs = (beyond/max(1.,np.mean([e.band for e in eyes.values()])) +
             (len(eyes)-positive)/len(eyes)).reshape(n,-1)
    costs += ((len(eyes)-allowed)/len(eyes) + cfg.conflict_weight*conflict).reshape(n,-1)
    if neighbors:
        from wrist_reconstruction.hierarchy.geometry import inside_material
        costs += cfg.conflict_weight*inside_material(nodes.reshape(-1,3),neighbors).reshape(n,-1)
    travel = np.hypot(length/(n-1),cdist(ab,ab)) / step
    previous = np.full(len(ab),np.inf)
    previous[zero] = costs[0,zero]
    back = []
    for row in costs[1:]:
        options = previous[:,None]+travel
        parent = np.argmin(options,axis=0)
        back.append(parent)
        previous = options[parent,np.arange(len(ab))] + row
    if not np.isfinite(previous[zero]):
        return None
    ids = [zero]
    for parents in reversed(back):
        ids.append(parents[ids[-1]])
    return nodes[np.arange(n),ids[::-1]]


def choose_bridge(start,end,radius,straight,eyes,cfg,sides, *, record=None, neighbors=()):
    """Score each finite fixed-link hypothesis against the original wrist rays."""
    center = ((start+end)/2)[None]
    metres_per_pixel = {s:project(e.view,center)[1][0]/max(e.view["K"][0,0],e.view["K"][1,1])
                        for s,e in eyes.items()}
    registration = max(max(.5,e.band)*metres_per_pixel[s] for s,e in eyes.items())
    step = max(registration,radius,np.linalg.norm(end-start)/cfg.path_slices)
    samples = max(2,int(np.ceil(np.linalg.norm(end-start)/step))+1)
    straight_points=np.linspace(start,end,samples)
    paths = [(straight,straight_points,None)]
    route = bounded_path(start,end,radius,eyes,cfg,neighbors)
    if route is not None and len(route)>2:
        paths.append((path_mesh(route,radius,sides),route,None))
    for _,path,_ in tuple(paths):
        limited = np.full(len(path),radius)
        for eye in eyes.values():
            idx,x,y,z = projected_pixels(eye.view,path)
            covered,hidden,_,_=eye.rays(z,y,x)
            measured = covered & ~hidden
            available = (eye.interior[y,x]+eye.band)*z/max(eye.view["K"][0,0],eye.view["K"][1,1])
            limited[idx[measured]] = np.minimum(limited[idx[measured]],available[measured])
        # Do not shrink a connector below resolution or beyond the registration
        # uncertainty in the incident part's width just to improve its score.
        if (limited<radius).any() and np.min(limited)>=max(max(metres_per_pixel.values()),radius-registration):
            paths.append((path_mesh(path,limited,sides),path,limited))
    best = None
    for mesh,path,radii in paths:
        scores,_ = grade_surface(eyes,mesh)
        costs = []
        for g in scores.values():
            # A foreign silhouette without a depth order offers a possible occluder.
            # Those pixels give no support. Verified free space and foreign material still cost.
            unexplained = g["visible_exterior_px"]
            area = max(1,g["visible_px"]+g["hidden_px"])
            costs.append((unexplained + cfg.conflict_weight*(g["free_space_px"]+g["foreign_surface_px"]))/area)
        length = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
        value = float(np.mean(costs) + cfg.complexity_weight*(length/np.linalg.norm(end-start)-1))
        overlap = 0.
        if neighbors:
            from wrist_reconstruction.hierarchy.geometry import inside_material
            # Include the path interior and the rendered tube surface in the ownership estimate.
            probes = np.vstack((path, mesh.points, mesh.points[mesh.faces].mean(axis=1)))
            overlap = float(np.mean(inside_material(probes, neighbors)))
            value += cfg.conflict_weight*overlap
        if record is not None:
            record.append(dict(loss=value,foreign_material_sample_fraction=overlap,path_m=path.tolist(),radius_m=radius if radii is None else radii.tolist(),
                               wrists={s:{k:g[k] for k in ("intersection_px","hidden_px","unordered_foreign_px",
                                       "visible_exterior_px","free_space_px","foreign_surface_px")} for s,g in scores.items()}))
        if best is None or value < best[0]:
            best = (value,mesh,path,scores,radii)
    return best
