"""One bounded proposal from a fixed, contacting leaf. The caller grades full material."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from wrist_reconstruction.rgbd import project, transform_points
from .fitting import template


def contacts(leaf, parent):
    """Intersection of actual material boundaries, excluding virtual opening faces."""
    from vtkmodules.vtkFiltersModeling import vtkCollisionDetectionFilter
    from vtkmodules.vtkCommonTransforms import vtkTransform
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from wrist_reconstruction.material.shell import as_poly
    f = vtkCollisionDetectionFilter()
    for i, mesh in enumerate((leaf, parent)):
        f.SetInputData(i, as_poly(mesh))
        f.SetTransform(i, vtkTransform())
    f.SetCollisionModeToAllContacts()
    f.Update()
    if not f.GetNumberOfContacts():
        raise ValueError("No direct material interface")
    return np.unique(vtk_to_numpy(f.GetContactsOutput().GetPoints().GetData()).astype(float), axis=0)


def observations(eyes, outlines, rays, cfg):
    """Freeze the measurement set. One native pixel is the fallback sampling interval."""
    angle = np.arange(cfg.directions) * (2*np.pi / cfg.directions)
    directions = np.column_stack((np.cos(angle), np.sin(angle)))
    masks, data = {}, {}
    for role, eye in eyes.items():
        poly = outlines.get(role)
        if not poly:
            continue
        region = cv2.fillPoly(np.zeros(eye.mask.shape, np.uint8), [np.asarray(poly, np.int32)], 1)
        region = region.astype(bool) & eye.mask
        if not region.any():
            continue
        masks[role] = region
        view = eye.view
        pixels = np.argwhere(region)[:, ::-1]
        support = (cv2.convexHull(pixels.astype('f'))[:, 0] @ directions.T).max(0)
        y, x = np.where(region & eye.corroborated)
        ids = np.linspace(0, len(x)-1, min(len(x), cfg.depth_samples), dtype=int)
        y, x = y[ids], x[ids]
        xy1 = np.column_stack((x, y, np.ones(len(x))))
        camera = (xy1 @ np.linalg.inv(view['K']).T) * view['depth'][y, x, None]
        data[role] = dict(K=view['K'], T=view['T'], support=support, band=eye.band or 1.,
                          rays=rays.get(role, []), xyz=transform_points(camera, view['T']),
                          sigma=eye.z_band[y, x])
    return masks, data, directions


def propose(job, strategy, limit):
    """Fit observable parameters only. Count finite difference probes against the same budget."""
    data, directions = job['data'], job['directions']
    pose, size, contact = job['pose'], job['size'], job['contact']
    unit = template(job['shape'], job['segments']).points
    rotation, center = pose[:3, :3], pose[:3, 3]
    point = contact.mean(0)
    local = (contact-center) @ rotation
    anchor = np.sign(local.max(0)+local.min(0))
    if strategy == 'interface_pose':
        _, span, axes = np.linalg.svd(contact-point, full_matrices=False)
        if not len(span) or span[0] == 0:
            return dict(status='inapplicable', calls=0, reason='no_contact_line')
        axis = axes[0]
        def params(x):
            turn = Rotation.from_rotvec(x[0]*axis).as_matrix()
            return turn @ rotation, point + turn @ (center-point), size
        n = 1
    elif strategy == 'anchored_extent' and job['shape'] == 'box':
        # Keep the contact-side planes fixed. The opposite planes may never cut
        # through the original footprint of contact on the attaching face.
        required = (size - (local*anchor).min(0))/2
        # A silhouette edge on a box varies only with its two transverse
        # planes. Freeze axes tangent to the obstruction and keep each free
        # plane within one registration band, measured at the part's range.
        responsive = np.zeros(3, bool)
        budget = np.full(3, np.inf)
        original = (unit*size) @ rotation.T + center
        for view in data.values():
            uv, z = project(view, original)
            hull = ConvexHull(uv)
            for xy, depth in view['rays']:
                plane = np.argmax(hull.equations[:, :2] @ xy + hull.equations[:, 2])
                a, b = unit[hull.simplices[plane]]
                responsive |= (a == b) & (a != anchor)
            cam = (original-view['T'][:3, 3]) @ view['T'][:3, :3]
            axes = view['T'][:3, :3].T @ rotation
            duv = (view['K'][:2] @ axes - uv[:, :, None]*axes[2])/cam[:, 2, None, None]
            sensitivity = np.linalg.norm(duv, axis=1).max(0)
            budget = np.minimum(budget, view['band']/np.maximum(sensitivity, np.finfo(float).eps))
        required = np.maximum(required, size-budget/2)
        eligible = responsive & (required < size) & (anchor != 0)
        def params(x):
            new = size.copy()
            new[eligible] *= np.exp(x)
            deltas = ((unit-anchor)*(new-size)) @ rotation.T
            scale = 1.
            for view in data.values():
                uv, z = project(view, original)
                shift = deltas @ view['T'][:3, :3] @ view['K'].T
                shift_px = np.linalg.norm(shift[:, :2]-uv*shift[:, 2:], axis=1)
                scale = max(scale, np.max((shift_px/view['band']-shift[:, 2])/z))
            new = size + (new-size)/scale
            return rotation, center + rotation @ (anchor*(size-new)), new
        n = int(eligible.sum())
    else:
        return dict(status='inapplicable', calls=0, reason='no_anchoring_rule')
    if not n:
        return dict(status='inapplicable', calls=0, reason='no_free_extent')

    def residual(x, independent=False):
        rot, mid, sizes = params(x)
        xyz = (unit*sizes) @ rot.T + mid
        errors, depth_errors, marker_errors = [], [], []
        for view in data.values():
            uv, z = project(view, xyz)
            if np.any(z <= 0):
                raise ValueError("Behind camera")
            band = view['band']
            errors.extend(((uv @ directions.T).max(0) - view['support']) / band)
            if len(view['xyz']) and job['shape'] == 'box':
                q = np.abs((view['xyz']-mid) @ rot) - sizes
                sdf = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
                depth_errors.extend(sdf / view['sigma'])
            if not independent and view['rays']:
                edges = ConvexHull(uv).equations
                for xy, depth in view['rays']:
                    inside = -(edges[:, :2] @ xy + edges[:, 2]).max()
                    marker_errors.append(max(0., inside-min(band, job['tolerance']))/band if z.min() < depth else 0.)
        def scaled(values, weight):
            v = np.asarray(values)
            return v*np.sqrt(weight/(max(len(values), 1)*(1+np.hypot(1., v))))
        return np.concatenate([scaled(errors, 1.), scaled(depth_errors, job['depth_weight']),
                               scaled(marker_errors, 1.)])

    class Exhausted(Exception):
        pass
    calls = 0
    best = None

    def evaluate(x, independent=False):
        nonlocal calls, best
        if calls >= limit:
            raise Exhausted()
        calls += 1
        r = residual(x, independent)
        cost = float(r@r)
        if not independent and np.isfinite(cost) and (best is None or cost < best[0]):
            best = (cost, x.copy())
        return r

    rank = 0
    try:
        dx = np.sqrt(np.finfo(float).eps)
        initial = evaluate(np.zeros(n), True)
        jac = np.column_stack([(evaluate(v, True)-initial)/dx for v in np.eye(n)*dx])
        rank = int(np.linalg.matrix_rank(jac))
        if rank != n:
            return dict(status='inapplicable', calls=calls, reason='rank_deficient', rank=rank)
        lower = np.full(n, -np.inf)
        if strategy == 'anchored_extent':
            lower = np.log(np.maximum(required[eligible]/size[eligible], np.finfo(float).tiny))
        upper = np.log1p(budget[eligible]/(2*size[eligible])) if strategy == 'anchored_extent' else np.inf
        least_squares(evaluate, np.zeros(n), bounds=(lower, upper), max_nfev=limit)
    except Exhausted:
        if best is None:
            return dict(status='resource_limit', reason='objective_budget', calls=calls)
    rot, mid, sizes = params(best[1])
    target = pose.copy()
    target[:3, :3], target[:3, 3] = rot, mid
    return dict(status='proposed', calls=calls, rank=rank, pose=target, size=sizes)


def _worker(channel, job, strategy, limit):
    try:
        channel.send(propose(job, strategy, limit))
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError, MemoryError) as exc:
        channel.send(dict(status='numerical_failure', calls=limit, reason=type(exc).__name__))
    finally:
        channel.close()


def bounded(job, strategy, policy):
    """Only compact numerical inputs enter the solver. Timeout invalidates this owner's batch."""
    import multiprocessing
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(False)
    process = context.Process(target=_worker, args=(writer, job, strategy, policy.max_objective_calls))
    with reader, writer:
        process.start()
        writer.close()
        try:
            process.join(policy.worker_timeout_s)
            if process.is_alive():
                process.kill()
                process.join()
                return dict(status='timed_out', calls=0, reason='worker_deadline')
            if process.exitcode == 0 and reader.poll():
                return reader.recv()
        except EOFError:
            pass
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    return dict(status='worker_crash', calls=0, reason='lost_worker')
