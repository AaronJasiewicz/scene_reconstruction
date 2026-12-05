"""Small bounded parameter solves followed by independent full-mesh admission."""
from time import monotonic
import numpy as np
from scipy.optimize import Bounds, minimize

from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._geometry import MeshField, intersecting_material
from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._constraints import support_faces, witnesses
from wrist_reconstruction.settings import settings


def check_time(deadline):
    """Check the cooperative scene budget.

    Inputs: monotonic deadline in seconds.
    Returns: None; raises TimeoutError at the deadline.
    """
    if monotonic() >= deadline:
        raise TimeoutError("Scene refinement search budget exhausted")


def subset(x, limit):
    """Sample an ordered array deterministically.

    Inputs: array and maximum sample count.
    Returns: evenly spaced rows in their original order.
    """
    return x[np.linspace(0,len(x)-1,min(len(x),limit),dtype=int)]


def contact_readout(field, regions, cfg):
    """Report witness positions and metric gaps on the real target material.

    Inputs: signed-distance field, separated target regions and metric tolerances.
    Returns: per-region site pairs and gaps in mm, plus target anchors in metres.
    """
    rows, anchors = [], []
    for spec,points,separation in regions:
        d = support_faces(field,points,spec,cfg)
        ids = witnesses(points,d,spec["sites"],separation)
        gaps = np.abs(d[ids])*1000
        rows.append(dict(target=spec["target"], region=spec["region"], gaps_mm=gaps.tolist(),
                         xyz_m=points[ids].tolist(), met=len(ids)==spec["sites"] and bool(np.all(gaps<=cfg.contact_tolerance_mm))))
        if isinstance(field, MeshField):
            rows[-1]["subject_xyz_m"] = field.closest_points(points[ids]).tolist()
        anchors.extend(points[ids])
    return rows, np.asarray(anchors).reshape(-1,3)


def propose(shape, regions, evidence, reference, cfg, deadline, failed=None, contact_priority=1.):
    """Solve for the minimum smooth change with contact, positive radius and depth inequalities.

    Inputs: shape, target regions, wrist evidence, nominal distance field, profile and deadline.
    Returns: one parameter step for independent mesh validation.
    """
    zero = np.zeros(shape.size)
    field = lambda pts: shape.distance(pts,zero)
    rows, anchors = contact_readout(field,regions,cfg)
    if any(len(r["gaps_mm"]) != spec["sites"] for r,(spec,_,_) in zip(rows,regions)):
        raise ValueError("Too few separated material sites with compatible surface normals")
    # Include other nearby faces so moving toward one witness cannot freely cross its neighbors.
    support = np.concatenate([pts for _,pts,_ in regions])
    near = subset(support[np.argsort(np.abs(field(support)),kind="stable")],cfg.evidence_samples)
    ids = np.concatenate([subset(np.flatnonzero(evidence.reliable),cfg.evidence_samples),
                          subset(np.flatnonzero(~evidence.reliable),cfg.evidence_samples)])
    reliable = evidence.reliable[ids]
    if failed is not None:
        change=np.abs(MeshField(failed)(evidence.xyz)-reference(evidence.xyz))
        ids=np.unique(np.r_[ids,np.argsort(change,kind="stable")[-cfg.evidence_samples:]])
        reliable=evidence.reliable[ids]
    before_ray,after_ray=evidence.ray_limits(cfg)
    if failed is not None:
        critical=evidence.ray_limits(cfg,failed)
        before_ray=np.vstack((before_ray,critical[0]))
        after_ray=np.vstack((after_ray,critical[1]))
    before_ray=before_ray[reference(before_ray)>0]
    after_ray=after_ray[reference(after_ray)<0]
    points = np.vstack((anchors,near,evidence.xyz[ids],before_ray,after_ray))
    n,m = len(anchors),len(near)
    initial = reference(evidence.xyz[ids])*1000
    near_fraction,far_fraction=cfg.contact_search_band
    low = np.r_[np.full(n,cfg.contact_tolerance_mm*near_fraction), np.zeros(m),
                np.where(reliable,-cfg.reliable_error_mm, initial-cfg.weak_change_mm)]
    high = np.r_[np.full(n,cfg.contact_tolerance_mm*far_fraction),np.full(m,np.inf),
                 np.where(reliable,cfg.reliable_error_mm, initial+cfg.weak_change_mm)]
    depth_end=len(low)
    low=np.r_[low,np.zeros(len(before_ray)),np.full(len(after_ray),-np.inf)]
    high=np.r_[high,np.full(len(before_ray),np.inf),np.zeros(len(after_ray))]
    # Rotate about the instance center. Bounds on native size parameters keep all profiles positive.
    extent = np.full(shape.size,cfg.max_move_mm)
    extent[3:6] = cfg.max_rotation_deg
    lower = -extent
    if not shape.rigid:
        radius0 = shape.controls[:,3].min()*1000
        lower[6+shape.nc:] = np.maximum(lower[6+shape.nc:],settings().fit.min_radius_mm-radius0)
        if not shape.tube:
            lower[6] = max(lower[6],-1000*np.linalg.norm(shape.controls[-1,:3]-shape.controls[0,:3])+settings().fit.min_radius_mm)
    native_probes=shape.probes(zero)
    probe_ids=subset(np.arange(len(native_probes)),cfg.evidence_samples)
    # Include the weakest silhouette margin in each contiguous group of material probes.
    # Retain this correspondence during Jacobian evaluation.
    groups=np.array_split(np.arange(len(native_probes)),min(len(native_probes),cfg.evidence_samples))
    def boundary_ids(parameters):
        """Select active silhouette probes.

        Inputs: current shape parameters.
        Returns: indices of probes with the weakest margins in both views.
        """
        probes=shape.probes(parameters)
        ids=[probe_ids]
        for boundary in evidence.bounds:
            clearance=boundary.margin(probes)
            ids.append([g[np.argmin(clearance[g])] for g in groups])
        return np.unique(np.concatenate(ids))
    active_probes=boundary_ids(zero)
    def evaluate(parameters):
        """Evaluate the local constraints.

        Inputs: shape parameters.
        Returns: distances in mm followed by silhouette margins in pixels.
        """
        check_time(deadline)
        distances=shape.distance(points,parameters)*1000
        probes=shape.probes(parameters)[active_probes]
        margins=np.concatenate([b.margin(probes) for b in evidence.bounds])
        return np.r_[distances,margins]
    distance_low,distance_high=low,high
    # Share a finite-difference Jacobian between objective and constraints.
    x = zero
    best = None
    smallest_violation = np.inf
    for _ in range(cfg.linearizations):
        check_time(deadline)
        active_probes=boundary_ids(x)
        d = evaluate(x)
        extra=len(d)-len(distance_low)
        low=np.r_[distance_low,np.zeros(extra)]
        high=np.r_[distance_high,np.full(extra,np.inf)]
        step = cfg.jacobian_step
        jac = np.stack([(evaluate(x+delta)-d)/step for delta in np.eye(shape.size)*step],axis=1)
        finite = np.isfinite(high)
        floor = np.isfinite(low)
        def loss(u):
            """Score a linearized parameter change.

            Inputs: local parameter increment.
            Returns: scalar motion, smoothness and observation cost.
            """
            params=x+u
            cost=cfg.motion_weight*(params@params)
            if shape.tube and not shape.rigid:
                for group in (params[6:6+shape.nc].reshape(-1,3),params[6+shape.nc:]):
                    curvature=np.diff(group,n=2,axis=0)
                    cost+=cfg.smoothness_weight*np.sum(curvature**2)
            hull=d[len(points):]+jac[len(points):]@u
            # The allowed boundary includes a pixel band. Reward agreement with the original silhouette.
            weak_exterior=np.maximum(0.,settings().fit.silhouette_band_px-hull)
            cost+=cfg.silhouette_weight*np.mean(weak_exterior**2)
            depth=d[n+m:depth_end]+jac[n+m:depth_end]@u
            return cost+cfg.depth_weight*np.mean(depth**2) if len(depth) else cost
        A=np.vstack((jac[floor],-jac[finite]))
        b=np.r_[d[floor]-low[floor],high[finite]-d[finite]]
        opt=minimize(loss,np.zeros_like(x),method="SLSQP",bounds=Bounds(lower-x,extent-x),
                     constraints=[dict(type="ineq",fun=lambda u:A@u+b,jac=lambda u:A)],
                     options=dict(maxiter=cfg.max_iterations,ftol=cfg.solver_ftol))
        # A local half-space approximation can be inconsistent at a silhouette corner.
        # Minimize its violations in the proposal only. Final admission still checks every limit.
        if not opt.success:
            priority = np.r_[np.where(np.flatnonzero(floor) < n, contact_priority, 1.),
                             np.where(np.flatnonzero(finite) < n, contact_priority, 1.)]
            def violation(delta):
                """Score an inconsistent linearized proposal.

                Inputs: local parameter increment.
                Returns: least-violation cost and its gradient.
                """
                residual = np.minimum(A @ delta + b, 0)
                params = x + delta
                w = cfg.proposal_damping
                return (priority*residual) @ residual + w*(params@params), 2*((priority*residual)@A+w*params)
            relax = minimize(violation, opt.x, jac=True, method="L-BFGS-B", bounds=Bounds(lower-x,extent-x),
                             options=dict(maxiter=cfg.max_iterations,ftol=cfg.solver_ftol))
            delta = relax.x
        else:
            delta = opt.x
        x=x+delta
        actual=evaluate(x)
        violation=max(np.max(low-actual),np.max(actual-high))
        if violation < smallest_violation:
            best,smallest_violation=x.copy(),violation
        if np.all(actual >= low-cfg.linearization_error_mm) and np.all(actual <= high+cfg.linearization_error_mm):
            return x
    return best


def validate(candidate, original_field, evidence, regions, others, cfg, deadline):
    """Admit only final mesh geometry satisfying all observed, spatial and contact constraints.

    Inputs: candidate mesh, nominal distances in mm, fixed evidence, sites, other material and deadline.
    Returns: first failed check or None, with measured diagnostics.
    """
    check_time(deadline)
    field=MeshField(candidate)
    rows,_=contact_readout(field,regions,cfg)
    distances=field(evidence.xyz)*1000
    reliable=evidence.reliable
    hard=np.max(np.abs(distances[reliable]),initial=0.)
    weak=np.max(np.abs(distances[~reliable]-original_field[~reliable]),initial=0.)
    result=dict(contacts=rows, reliable_max_mm=float(hard) if reliable.any() else None, weak_change_max_mm=float(weak))
    if not all(r["met"] for r in rows):
        return "contact gap or insufficient sites", result
    if hard>cfg.reliable_error_mm or weak>cfg.weak_change_mm:
        return "fixed depth evidence",result
    check_time(deadline)
    images=evidence.image_audit(candidate,cfg)
    result["wrists"]=images
    if not all(r["hull"] and r["iou_loss"]<=cfg.max_iou_loss and r["visible_change_mm"]<=cfg.visible_change_mm for r in images):
        return "two-view silhouette or visible depth",result
    for name,other in others.items():
        check_time(deadline)
        if intersecting_material(candidate,other):
            return f"material intersection with {name}",result
    return None,result
