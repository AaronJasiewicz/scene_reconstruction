"""Bounded recovery within a declared single family, using only retained metric observations."""
import numpy as np
from wrist_reconstruction.assembly.evidence import grade_surface, loss
from wrist_reconstruction.exterior.shapes import mesh_from_stations
from wrist_reconstruction.material.admission import construct_material
from wrist_reconstruction.settings import settings
from .geometry import union


def recover_single(name, owner, topology, fit, work, policy, *, candidates=None):
    cells=union([c.envelope for c in fit.choices.values() if c is not None])
    if not len(cells) or work.lattice is None:
        return None, {"result":"no_metric_seed"}
    xyz=work.lattice.xyz(cells)
    origin=np.median(xyz,axis=0)
    if np.linalg.matrix_rank(xyz-origin)<2:
        return None, {"result":"insufficient_cross_section"}
    axis=np.linalg.svd(xyz-origin,full_matrices=False)[2][0]
    axis*=np.sign(axis[np.argmax(np.abs(axis))])
    pos=(xyz-origin)@axis
    config=settings()
    lo,hi=np.percentile(pos,config.fit.seed_axial_percentiles)
    if hi-lo<=work.lattice.pitch:
        return None, {"result":"no_resolved_axis"}
    sections=np.array_split(np.argsort(pos,kind="stable"),min(len(pos),config.axis.profile_sections))
    centres=np.stack([np.median(xyz[i],axis=0) for i in sections])
    radii=[]
    for c,idx in zip(centres,sections):
        delta=xyz[idx]-c
        radial=delta-np.outer(delta@axis,axis)
        radii.append(np.percentile(np.linalg.norm(radial,axis=1),config.assembly.depth_inlier_percentile))
    if min(radii)<=0:
        return None, {"result":"no_resolved_radius"}
    best=None
    grades={}
    eyes=work.eyes[name]
    for family in owner["families"]:
        tube=family in ("swept_tube","uniform_swept_tube")
        r=np.array(radii)
        if family in ("uniform_swept_tube","cylinder"):
            r[:]=np.median(r)
        stations=(np.column_stack((centres,r)) if tube else
                  np.column_stack((origin+np.outer([lo,hi],axis),r[[0,-1]])))
        try:
            exterior=mesh_from_stations(stations,tube,step=work.lattice.pitch)
            material=construct_material(exterior,topology,work.views,policy)
            scores,_=grade_surface(eyes,material.surface)
            from .sightlines import conflicts
            contradiction=conflicts(work.sightlines,eyes,name,material.surface.points,0.)
            maskless_conflict=float(np.mean(contradiction)) if len(contradiction) else 0.
            cost=loss(scores,config.composition)+config.composition.conflict_weight*maskless_conflict
            grades[family]={"loss":cost,"wrists":scores,"maskless_conflict_fraction":maskless_conflict}
            if candidates is not None:
                candidates[family]=material.surface
            if best is None or cost<best[0]:
                best=(cost,family,exterior,material)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            grades[family]={"reason":str(exc)}
    note={"basis":"retained_metric_sections","families":grades}
    if best is None:
        return None,note
    note["family"]=best[1]
    return (best[2],best[3]),note
