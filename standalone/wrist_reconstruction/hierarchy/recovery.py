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
        if not families or fit is None or work.lattice is None or len(work.eyes[name]) < 2:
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
                from wrist_reconstruction.capture import CAMERAS
                from wrist_reconstruction.rgbd import project
                from wrist_reconstruction.semantics.landmarks import align_ends
                measured = dict(zip(CAMERAS, landmarks[name]))
                roles = [s for s in work.views if s in work.eyes[name]]
                joint = [s for s in roles if s in measured]
                if len(joint) >= 2:
                    projected = [project(work.views[s], controls[[0, -1], :3])[0] for s in joint]
                    aligned = align_ends(np.array([measured[s] for s in joint]), projected)
                    by_camera = dict(zip(joint, aligned.tolist()))
                    ends = [by_camera.get(s, []) for s in roles]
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


def recover_open_body(name, spec, eyes, views, cloud, policy, candidates):
    """Retry only an unpartitioned cavity whose patch and retained exteriors failed.

    Use the same primitive library, silhouette fit, opening test and final material
    loss as the assembly workers. Never replace a named attachment or a joint.
    """
    import cv2
    from wrist_reconstruction.assembly.contract import SHAPES
    from wrist_reconstruction.assembly.fitting import fit_part
    from wrist_reconstruction.observation.occlusion import OcclusionTrialConstraint
    from wrist_reconstruction.surfaces import Surface

    cfg = settings()
    report = {"basis": "residual_body_from_masks", "trials": {}}
    if not spec.get("openings") or len(eyes) < 2:
        return None, report
    # fit_part intersects these contours with the actual masks before fitting.
    outlines = {s: [] for s in views}
    constraints = {}
    for side, eye in eyes.items():
        pixels = np.column_stack(np.where(eye.mask)[::-1]).astype(np.int32)
        outlines[side] = cv2.convexHull(pixels)[:, 0].tolist()
        constraints[side] = OcclusionTrialConstraint.prepare(
            views[side], name, cfg.fit.silhouette_band_px, cfg.fit.occluder_gap_mm / 1000, "depth",
            foreground_agreement=cfg.observation.occluder_support_agreement_mm / 1000)
    best = None
    for family in cfg.composition.families:
        if family not in SHAPES:
            continue
        try:
            body, pose, _ = fit_part(name, dict(shape=family, outlines=outlines),
                                     views, cloud, spec["openings"], constraints, fit_rims=True)
        except NUMERICAL_ERRORS as exc:
            report["trials"][family] = {"reason": failure_note(exc)}
            continue
        center = pose[:3, 3]
        for factor in cfg.assembly.candidate_scales:
            key = f"{family}/scale_{factor:g}"
            ext = Surface((body.points-center)*factor+center, body.faces)
            try:
                material = construct_material(ext, spec, views, policy)
                scores, _ = grade_surface(eyes, material.surface)
                cost = float(loss(scores, cfg.composition))
            except NUMERICAL_ERRORS as exc:
                report["trials"][key] = {"reason": failure_note(exc)}
                continue
            candidates[key] = material.surface
            report["trials"][key] = {"loss": cost, "views": scores}
            if best is None or cost < best[0]:
                best = (cost, key, ext, material)
    if best is None:
        return None, report
    report.update(winner=best[1], simplified_exterior=True)
    return (best[2], best[3]), report
