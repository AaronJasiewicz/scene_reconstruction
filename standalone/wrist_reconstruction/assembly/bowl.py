"""Construct an open half-ellipsoid material from its fitted exterior and an observed rim."""
import numpy as np
from wrist_reconstruction.material.admission import MaterialFit
from wrist_reconstruction.material.openings import localize
from wrist_reconstruction.material.rim import shell_thickness
from wrist_reconstruction.material.shell import HollowMeshGenerator
from wrist_reconstruction.surfaces import Surface


def open_bowl(exterior, pose, axes, opening, views, policy):
    normal = pose[:3, 2]
    if normal @ opening["direction"] <= 0:
        raise ValueError("Fitted bowl rim faces away from the declared opening")
    observed = dict(opening, direction=normal.tolist())
    _, outer = HollowMeshGenerator.oriented_exterior(exterior)
    mouth = localize(outer, observed, views, policy)
    width, evidence = shell_thickness(outer, [mouth], [observed], views, policy)
    inner_axes = axes - width / 1000
    if np.min(inner_axes) <= 0:
        raise ValueError("Measured or assumed wall exceeds the bowl's fitted extent")
    mid, rotation = pose[:3, 3], pose[:3, :3]
    local = (outer.points - mid) @ rotation
    # The chosen patch must be the primitive's planar rim, never a side facet.
    cap = np.all(np.isclose(local[outer.faces, 2], 0, atol=np.finfo(float).eps*32, rtol=0), axis=1)
    if set(np.flatnonzero(cap)) != set(mouth.triangles):
        raise ValueError("Observed mouth does not identify the fitted bowl rim")
    skin = outer.faces[~cap]
    edges = np.vstack((skin[:, [0,1]], skin[:, [1,2]], skin[:, [2,0]]))
    _, first, counts = np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    a,b = edges[first[counts==1]].T
    offset = len(local)
    inner = (local * (inner_axes / axes)) @ rotation.T + mid
    faces = np.vstack((skin, skin[:,::-1]+offset, np.column_stack((b,a,a+offset)),
                       np.column_stack((b,a+offset,b+offset))))
    material = Surface(np.vstack((outer.points,inner)),faces)
    poly,material = HollowMeshGenerator.oriented_exterior(material)
    if not poly.volume > 0:
        raise ValueError("Constructed bowl wall has no positive material volume")
    evidence["wall_and_floor"] = "equal_semiaxis_inset"
    info = dict(geometry="open_bowl_shell", cavity_access=True, through_openings=1,
                thickness=evidence, material_watertight=True, openings=[dict(region=mouth.region,
                direction=normal.tolist(),center_m=mouth.center.tolist(),pixels=mouth.pixels,anchor_gap_px=mouth.errors)])
    return MaterialFit(material,[mouth],info)
