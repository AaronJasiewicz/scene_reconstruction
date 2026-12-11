"""Independent single-family starts from the winning visible-part handoff."""
import numpy as np
from wrist_reconstruction.assembly.evidence import grade_surface, loss
from wrist_reconstruction.exterior.shapes import mesh_from_stations
from wrist_reconstruction.material.admission import construct_material
from wrist_reconstruction.settings import settings
from .geometry import union
from . import NUMERICAL_ERRORS, failure_note


def section_controls(fit, work, families):
    """Estimate family controls from the selected part envelopes, once per physical owner."""
    cells=union([c.envelope for c in fit.choices.values() if c is not None])
    if not len(cells) or work.lattice is None:
        raise ValueError("no_metric_seed")
    xyz=work.lattice.xyz(cells)
    origin=np.median(xyz,axis=0)
    if np.linalg.matrix_rank(xyz-origin)<2:
        raise ValueError("insufficient_cross_section")
    axis=np.linalg.svd(xyz-origin,full_matrices=False)[2][0]
    axis*=np.sign(axis[np.argmax(np.abs(axis))])
    pos=(xyz-origin)@axis
    config=settings()
    lo,hi=np.percentile(pos,config.fit.seed_axial_percentiles)
    if hi-lo<=work.lattice.pitch:
        raise ValueError("no_resolved_axis")
    sections=np.array_split(np.argsort(pos,kind="stable"),min(len(pos),config.axis.profile_sections))
    centres=np.stack([np.median(xyz[i],axis=0) for i in sections])
    radii=[]
    for c,idx in zip(centres,sections):
        delta=xyz[idx]-c
        radial=delta-np.outer(delta@axis,axis)
        radii.append(np.percentile(np.linalg.norm(radial,axis=1),config.assembly.depth_inlier_percentile))
    if min(radii)<=0:
        raise ValueError("no_resolved_radius")
    for family in families:
        tube=family in ("swept_tube","uniform_swept_tube")
        r=np.array(radii)
        if family in ("uniform_swept_tube","cylinder"):
            r[:]=np.median(r)
        stations=(np.column_stack((centres,r)) if tube else
                  np.column_stack((origin+np.outer([lo,hi],axis),r[[0,-1]])))
        yield family, stations, tube


def section_meshes(families, fit, work, failures):
    """One bounded attempt per family. Preserve peer hypotheses on a construction failure."""
    try:
        for family, stations, tube in section_controls(fit, work, families):
            try:
                mesh = mesh_from_stations(stations, tube, step=work.lattice.pitch)
            except NUMERICAL_ERRORS as exc:
                failures[family] = failure_note(exc)
            else:
                yield family, stations, mesh
    except NUMERICAL_ERRORS as exc:
        failures["input"] = str(exc)


def exterior_starts(work, ranks, landmarks):
    """Offer the exact visible reference and compatible family meshes from its winning part envelopes."""
    meshes, records, failures = {}, {}, {}
    for name, families in ranks.items():
        fit = work.selected.get(name)
        if not families or fit is None or work.lattice is None or len(work.eyes[name]) != 2:
            continue
        errors = {}
        if len(fit.cells):
            try:
                reference = work.lattice.mesh(fit.cells)
            except NUMERICAL_ERRORS as exc:
                errors["visible_reference"] = failure_note(exc)
            else:
                meshes.setdefault("reference/visible", {})[name] = reference
        for family, controls, mesh in section_meshes(families, fit, work, errors):
            label = f"retained/sections/{family}"
            ends = None
            if family.endswith("swept_tube") and name in landmarks:
                from wrist_reconstruction.observation.visibility import SIDES
                from wrist_reconstruction.rgbd import project
                from wrist_reconstruction.semantics.landmarks import align_ends
                projected = [project(work.views[s], controls[[0, -1], :3])[0] for s in SIDES]
                ends = align_ends(landmarks[name], projected).tolist()
            meshes.setdefault(label, {})[name] = mesh
            records.setdefault(label, {})[name] = dict(family=family, source="retained_sections",
                xyz_radius_m=controls.tolist(), paired_ends=ends, maximum_guard_error_mm=None)
        if errors:
            failures[name] = errors
    return meshes, records, failures


def recover_single(name, owner, topology, fit, work, policy, *, candidates=None):
    failures = {}
    grades = {}
    best = None
    config = settings()
    for family, stations, exterior in section_meshes(owner["families"], fit, work, failures):
        eyes = work.eyes[name]
        try:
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
        except NUMERICAL_ERRORS as exc:
            failures[family] = failure_note(exc)
    if "input" in failures:
        return None, {"result":failures["input"]}
    grades.update({family: {"reason": reason} for family, reason in failures.items()})
    note={"basis":"retained_metric_sections","families":grades}
    if best is None:
        return None,note
    note["family"]=best[1]
    return (best[2],best[3]),note
