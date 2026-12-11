"""Validate the material of every visible rigid component without inventing hidden joins."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from wrist_reconstruction.material.admission import MaterialFit, construct_material
from wrist_reconstruction.surfaces import Surface


def shell_groups(mesh):
    """Count face-connected material skins. A shared point alone cannot join two solids."""
    from wrist_reconstruction.material.openings import connected_faces
    return len(connected_faces(mesh.faces)) if len(mesh.faces) else 0


def compound_material(mesh, spec, views, policy):
    faces = mesh.faces
    edges = np.vstack((faces[:, :2], faces[:, 1:], faces[:, [2,0]]))
    graph = coo_matrix((np.ones(len(edges),bool),edges.T),shape=(len(mesh.points),)*2)
    count, group = connected_components(graph,directed=False)
    if count == 1 or spec["type"] != "solid":
        return construct_material(mesh,spec,views,policy), int(count)
    # A missing visible interval may disconnect observed material. Check every
    # closed piece by the same admission rule; preserve their original indices.
    for index in range(count):
        verts = np.flatnonzero(group == index)
        local = faces[group[faces[:,0]] == index]
        indexed = np.searchsorted(verts,local)
        construct_material(Surface(mesh.points[verts], indexed),spec,views,policy)
    return MaterialFit(mesh,[],{"geometry":"occupied_exterior","cavity_access":False}), int(count)
