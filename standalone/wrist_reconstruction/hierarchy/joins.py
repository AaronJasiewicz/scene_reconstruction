"""Shortest six-neighbour paths joining observed islands inside admissible material cells."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def wrist_supported(points, eyes, pitch):
    """Test registered silhouettes and depth order for potential connector cells."""
    from wrist_reconstruction.observation.visibility import projected_pixels
    allowed = np.ones(len(points),bool)
    witnesses = np.zeros(len(points),int)
    raw_hit = np.zeros(len(points),bool)
    for e in eyes.values():
        i,u,v,depth = projected_pixels(e.view,points)
        target,hidden,foreign,free = e.rays(depth,v,u)
        consistent = np.abs(e.view["depth"][v,u]-depth) <= e.z_band[v,u]+pitch/2
        front_free = e.corroborated[v,u] & (e.view["depth"][v,u] > depth+e.z_band[v,u]+pitch/2)
        inside = e.distance[v,u]<=e.band
        allowed[i] &= (inside|hidden) & ~foreign & ~free & ~front_free
        witnesses[i] += inside | hidden
        raw_hit[i] |= target & e.stable_target[v,u] & consistent
    # A monocular silhouette cannot seed an arbitrary-depth bridge. Two ordered
    # occluders can hide the path only for an already declared continuous body.
    allowed &= (witnesses>=2) | (raw_hit & (witnesses>0))
    return allowed


def registered_corridor(visible, eyes, lattice, others, polys, checks, owner):
    """Bound a repair by the fragments' metric extent and the two native uncertainty bands."""
    from .geometry import inside_material, union
    from .sightlines import conflicts
    if not len(visible) or not eyes:
        return np.empty(0,np.int64)
    coords = lattice.indices(visible)
    xyz = lattice.xyz(visible)
    margin_m = max(np.max((xyz-e.view["T"][:3,3]) @ e.view["T"][:3,2]) * e.band /
                   min(e.view["K"][0,0], e.view["K"][1,1]) for e in eyes.values())
    pad = max(1, int(np.ceil(margin_m/lattice.pitch)))
    lo = np.maximum(0, coords.min(0)-pad)
    hi = np.minimum(np.asarray(lattice.shape)-1, coords.max(0)+pad)
    y,z = np.mgrid[lo[1]:hi[1]+1,lo[2]:hi[2]+1].reshape(2,-1)
    result = []
    for x0 in range(lo[0],hi[0]+1):
        ids = np.ravel_multi_index((np.full_like(y,x0),y,z),lattice.shape)
        points = lattice.xyz(ids)
        allowed = wrist_supported(points, eyes, lattice.pitch)
        result.append(ids[allowed])
    possible = np.setdiff1d(union(result),np.union1d(others,visible))
    xyz = lattice.xyz(possible)
    blocked = conflicts(checks or {},eyes,owner,xyz,lattice.pitch)
    blocked |= inside_material(xyz,polys)
    return possible[~blocked]


def supported_joins(visible, permitted, lattice, *, costs=None):
    """Grow one minimum spanning forest from all visible components. Unknown gaps stay empty."""
    if not len(visible) or not len(permitted):
        return np.empty(0,np.int64)
    keys = np.union1d(visible, permitted)
    ijk = lattice.indices(keys)
    local = ijk - ijk.min(axis=0)
    grid = np.zeros(tuple(local.max(axis=0)+1), bool)
    observed = np.isin(keys, visible)
    grid[tuple(local[observed].T)] = True
    labels, count = ndimage.label(grid)
    if count < 2:
        return np.empty(0,np.int64)
    component = labels[tuple(local.T)]
    left, right = [], []
    for axis in range(3):
        ii = np.flatnonzero(ijk[:,axis]+1 < lattice.shape[axis])
        stride = int(np.prod(lattice.shape[axis+1:], dtype=np.int64))
        neighbors = keys[ii]+stride
        jj = np.searchsorted(keys,neighbors)
        hit = (jj<len(keys)) & (keys[np.minimum(jj,len(keys)-1)]==neighbors)
        left.append(ii[hit])
        right.append(jj[hit])
    a,b = np.concatenate(left), np.concatenate(right)
    weights = np.ones(len(keys))
    if costs is not None:
        weights[np.searchsorted(keys,permitted)] = costs
    edge_cost = (weights[a]+weights[b])/2
    graph = coo_matrix((edge_cost,(a,b)),shape=(len(keys),len(keys))).tocsr()
    dist, pred, source = dijkstra(graph, directed=False, indices=np.flatnonzero(observed),
                                   min_only=True, return_predecessors=True)
    borders = np.flatnonzero(np.isfinite(dist[a]) & np.isfinite(dist[b]) &
                             (component[source[a].clip(min=0)] != component[source[b].clip(min=0)]))
    edges = borders[np.lexsort((b[borders],a[borders],dist[a[borders]]+edge_cost[borders]+dist[b[borders]]))]
    leader = list(range(count+1))
    def root(k):
        while leader[k] != k:
            leader[k] = leader[leader[k]]
            k = leader[k]
        return k
    added = set()
    for edge in edges:
        i,j = a[edge],b[edge]
        u,v = root(component[source[i]]),root(component[source[j]])
        if u == v:
            continue
        leader[u] = v
        for node in (i,j):
            while not observed[node] and node not in added:
                added.add(node)
                node = pred[node]
    return keys[sorted(added)]
