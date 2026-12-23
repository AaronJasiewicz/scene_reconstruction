"""Fit metric part primitives to the original parent masks and their localized image regions."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from wrist_reconstruction.rgbd import project
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface
from wrist_reconstruction.capture import CAMERAS


def triangulate(views, xy):
    projections = []
    roles = [s for s in CAMERAS if s in xy]
    for side in roles:
        view = views[side]
        projections.append(view["K"] @ np.linalg.inv(view["T"])[:3])
    if len(roles) == 2:
        point = cv2.triangulatePoints(*projections, *(np.array(xy[s], float).reshape(2, 1) for s in roles)).ravel()
    elif len(roles) > 2:
        # Stack the two homogeneous projection equations for each observed pixel.
        rows = [xy[s][j]*p[2]-p[j] for s,p in zip(roles, projections) for j in (0,1)]
        point = np.linalg.svd(rows, full_matrices=False)[2][-1]
    else:
        raise ValueError("Triangulation requires at least two localized cameras")
    if abs(point[3]) <= np.finfo(float).eps:
        raise ValueError("Stereo rays do not determine a finite point")
    xyz = point[:3] / point[3]
    if any(project(views[s], xyz[None])[1][0] <= 0 for s in roles):
        raise ValueError("Stereo point behind a wrist")
    return xyz


def template(shape, count):
    if shape == "box":
        vertices = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)], float)
    else:
        theta = 2*np.pi*np.arange(count)/count
        if shape == "cylinder":
            levels = [(1., -1.), (1., 1.)]
        else:
            angles = np.linspace(-np.pi/2, 0 if shape == "bowl" else np.pi/2, count//2+1)
            levels = [(np.cos(a), np.sin(a)) for a in angles]
        rings = [np.column_stack((rad*np.cos(theta), rad*np.sin(theta), np.full(count, z)))
                 if rad > np.finfo(float).eps else np.array([[0.,0.,z]]) for rad,z in levels]
        vertices = np.vstack(rings)
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    a,b,c = vertices[faces].transpose(1,0,2)
    flip = np.einsum("ij,ij->i", np.cross(b-a,c-a), hull.equations[:,:3]) < 0
    faces[flip] = faces[flip,::-1]
    return Surface(vertices, faces)


def joined(meshes):
    faces, points, offset = [], [], 0
    for mesh in meshes:
        faces.append(mesh.faces + offset)
        points.append(mesh.points)
        offset += len(mesh.points)
    return Surface(np.vstack(points), np.vstack(faces))


def basis(axis):
    z = axis / np.linalg.norm(axis)
    ref = np.eye(3)[np.argmin(np.abs(z))]
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def fit_part(name, part, views, cloud, openings, constraints, *, aperture_review=None, seed=None,
             fit_rims=False, alternatives=None, sealed=False):
    """Return the existing exterior incumbent and optionally retain independent assembly starts."""
    from .projection import PartProjection
    from .aperture_fit import planar_rims, projected_errors, wall_guide_m
    cfg = settings().assembly
    outline, projected_center, valid_points = {}, {}, []
    censored = {}
    directions = np.column_stack((np.cos(2*np.pi*np.arange(cfg.directions)/cfg.directions),
                                  np.sin(2*np.pi*np.arange(cfg.directions)/cfg.directions)))
    plane_normals = []
    selected = np.zeros(len(cloud.points), bool)
    for side in views:
        i = CAMERAS.index(side)
        polygon = part["outlines"][side]
        if not polygon or name not in views[side]["masks"]:
            continue
        view = views[side]
        region = np.zeros(view["depth"].shape, np.uint8)
        cv2.fillPoly(region,[np.array(polygon, np.int32)],1)
        if seed is not None and side in seed["masks"]:
            region = seed["masks"][side].astype(np.uint8)
        region &= view["masks"][name].astype(np.uint8)
        y,x = np.nonzero(region)
        if not len(x):
            continue
        pixels = np.column_stack((x,y))
        hull = cv2.convexHull(pixels.astype(np.float32))[:,0,:]
        outline[side] = (hull @ directions.T).max(0)
        if isinstance(constraints[side], PartProjection):
            censored[side] = constraints[side].censored(pixels, directions, outline[side])
        projected_center[side] = (pixels.min(0) + pixels.max(0))/2
        # The observed long axis defines a plane through each camera centre.
        axis_uv = np.linalg.eigh(np.cov(pixels.T))[1][:,-1] if len(pixels)>1 else np.array([1.,0.])
        ux,uy = projected_center[side]
        line = np.cross([ux,uy,1.],[ux+axis_uv[0],uy+axis_uv[1],1.])
        normal = view["T"][:3,:3] @ (view["K"].T @ line)
        plane_normals.append(normal / np.linalg.norm(normal))
        if cloud.pixel_xy is not None:
            use = cloud.wrist == i
            u,v = cloud.pixel_xy[use].T
            selected[use] = region[v,u].astype(bool)
    if not outline:
        raise ValueError("Part outlines have no pixels in the original instance masks")
    cloud_xyz = cloud.points[selected]
    if seed is not None:
        # Retained front cells are a metric hypothesis from the selected worker.
        # They supply surface samples even where the registered depth cloud is empty.
        cloud_xyz = seed["visible"]
    if len(cloud_xyz):
        center = np.median(cloud_xyz, axis=0)
        spread = np.linalg.norm(cloud_xyz-center,axis=1)
        valid_points = cloud_xyz[spread <= np.percentile(spread, cfg.depth_inlier_percentile)]
    stereo = None
    if len(outline) >= 2:
        try:
            stereo = triangulate(views,projected_center)
        except ValueError:
            pass
    if not len(valid_points):
        if stereo is None:
            raise ValueError("A part observed by one wrist requires metric depth")
        center = stereo
    spans = [np.max(outline[s]+np.roll(outline[s], cfg.directions//2)) *
             project(views[s], center[None])[1][0] / views[s]["K"][0,0] for s in outline]
    scale = max(spans)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid metric part scale")
    if len(valid_points) > cfg.depth_samples:
        valid_points = valid_points[np.linspace(0,len(valid_points)-1,cfg.depth_samples,dtype=int)]
    data = np.asarray(valid_points).reshape(-1,3)
    depth_center = center
    if stereo is not None:
        center = stereo
    pca = np.eye(3)
    if len(data) >= 3:
        pca = np.linalg.svd(data-center,full_matrices=False)[2][::-1].T.copy()
        pca[:,0] *= np.linalg.det(pca)
    shape = part["shape"]
    axes = [(pca,depth_center)]
    if seed is not None and len(seed["envelope"]) >= 3:
        envelope = seed["envelope"]
        middle = np.mean(envelope,axis=0)
        frame = np.linalg.eigh(np.cov((envelope-middle).T))[1]
        frame[:,0] *= np.linalg.det(frame)
        axes.insert(0,(frame,middle))
    if stereo is not None:
        axis = (np.cross(*plane_normals) if len(plane_normals) == 2 else
                np.linalg.svd(plane_normals)[2][-1])
        if np.linalg.norm(axis) > np.finfo(float).eps:
            axes.append((basis(axis),stereo))
    if openings:
        axes.insert(0,(basis(np.array(openings[0]["direction"],float)),center))
    unit = template(shape,cfg.radial_segments)
    floor = settings().fit.min_radius_mm/1000
    upper = max(scale*cfg.extent_multiplier, floor*2)
    metres_per_pixel = scale / max(max(outline[s]+np.roll(outline[s],cfg.directions//2)) for s in outline)

    def geometry(x,frame):
        sizes = np.exp(x[6:])
        rotation = Rotation.from_rotvec(x[3:6]).as_matrix() @ frame
        return center+x[:3]*scale, rotation, sizes

    def residual(x,frame):
        mid,rotation,sizes = geometry(x,frame)
        pts = (unit.points*sizes) @ rotation.T + mid
        errors = []
        for side, support in outline.items():
            uv,z = project(views[side],pts)
            # Finite residuals for bounds that temporarily put a trial behind a wrist.
            if np.any(z <= 0) or not np.isfinite(uv).all():
                errors.extend(np.full(cfg.directions+len(z), settings().fit.invalid_projection_cost))
                continue
            if side in censored:
                outline_error, exterior = constraints[side].terms(uv, z, directions, support, censored[side])
            else:
                outline_error = (uv @ directions.T).max(0)-support
                exterior = constraints[side].residual(uv,z)
            errors.extend(outline_error)
            errors.extend(exterior*cfg.exterior_weight*np.sqrt(cfg.directions/len(z)))
        if len(data):
            local = ((data-mid) @ rotation)/sizes
            if shape == "box":
                distance = np.max(np.abs(local),axis=1)-1
            elif shape == "cylinder":
                distance = np.maximum(np.linalg.norm(local[:,:2],axis=1),np.abs(local[:,2]))-1
            else:
                distance = np.linalg.norm(local,axis=1)-1
                if shape=="bowl":
                    distance=np.maximum(distance,local[:,2])
            errors.extend(distance * sizes.min()/metres_per_pixel * cfg.depth_weight)
        if openings:
            # Positive aperture normal from the semantic cue, then checked against the observed mouth.
            errors.extend((rotation[:,2]-axes[0][0][:,2])*cfg.aperture_direction_weight)
        return errors

    def as_fit(mid, rotation, sizes):
        surface = Surface((unit.points*sizes)@rotation.T+mid, unit.faces)
        transform = np.eye(4)
        transform[:3,:3], transform[:3,3] = rotation, mid
        return surface, transform, sizes

    lo = np.r_[np.full(3,-cfg.extent_multiplier), np.full(3,-np.pi), np.full(3,np.log(floor))]
    hi = np.r_[np.full(3,cfg.extent_multiplier), np.full(3,np.pi), np.full(3,np.log(upper))]

    def solve(label, x0, frame, objective):
        try:
            fit = least_squares(objective, x0, args=(frame,), bounds=(lo,hi), loss="soft_l1",
                                f_scale=cfg.robust_loss_px, max_nfev=cfg.max_evaluations)
            if not np.isfinite(fit.cost) or not np.isfinite(fit.x).all():
                raise ValueError("Nonfinite part estimate")
            params = geometry(fit.x, frame)
            if alternatives is not None:
                alternatives[label] = as_fit(*params)
            return (fit.cost, *params)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
            if aperture_review is not None:
                aperture_review.setdefault("failed_starts", {})[label] = str(exc)
            return None

    if aperture_review is not None and censored:
        aperture_review["censored_directions"] = {s:int(v.sum()) for s,v in censored.items()}
    best = None
    for index,(frame,initial_center) in enumerate(axes):
        sizes = np.ptp((data-center)@frame,axis=0)/2 if len(data)>1 else np.full(3,scale/2)
        x0=np.r_[np.clip((initial_center-center)/scale,lo[:3],hi[:3]),np.zeros(3),np.log(np.clip(sizes,floor,upper))]
        result = solve(f"start_{index}", x0, frame, residual)
        if result is not None and (best is None or result[0] < best[0]):
            best = result
        if index == 0 and alternatives is not None and (openings or sealed):
            # Independent joint hypothesis. Use annotations before selecting an
            # exterior. A shell must leave space for an interior sample.
            rims = planar_rims(shape, unit, frame, openings)
            wall = wall_guide_m(openings, center, views, settings().topology)
            if aperture_review is not None:
                aperture_review["wall_guide_mm"] = wall*1000

            def joint_errors(x, orientation):
                c, r, span = geometry(x, orientation)
                pts = (unit.points*span) @ r.T + c
                lip = projected_errors(pts, rims, views, settings().fit.invalid_projection_cost)
                clearance = np.maximum(0., wall + metres_per_pixel - span) / metres_per_pixel
                return np.r_[residual(x, orientation), lip, clearance]

            solve("topology", x0, frame, joint_errors)
    if best is None:
        if alternatives:
            return next(iter(alternatives.values()))
        raise ValueError("No finite part estimate from the available starts")
    _,mid,rotation,sizes=best
    from .aperture_fit import admitted_scale
    if openings and (fit_rims or admitted_scale(shape, unit, mid, rotation, sizes, openings, views,
                                               settings().topology, cfg.candidate_scales) is None):
        # A partial shell can put the opening at the wrong height. Refit the
        # whole body using the measured rim pixels before validating the shell.
        from scipy.optimize import minimize
        rims = planar_rims(shape, unit, rotation, openings)
        if rims:
            def rim_errors(x, anchors=False):
                c, r, span = geometry(x, rotation)
                pts = (unit.points*span) @ r.T + c
                return np.asarray(projected_errors(pts, rims, views, settings().fit.invalid_projection_cost,
                                                   signed_anchors_only=anchors))

            def cost(x):
                terms = np.r_[residual(x, rotation), rim_errors(x)] / cfg.robust_loss_px
                return float(np.sum(np.sqrt(1 + terms*terms) - 1))

            x0 = np.r_[(mid-center)/scale, np.zeros(3), np.log(sizes)]
            fit = minimize(cost, x0, method="SLSQP", bounds=list(zip(lo, hi)),
                           constraints=[dict(type="ineq", fun=lambda x: -rim_errors(x, True))],
                           options={"maxiter": cfg.max_evaluations})
            if np.isfinite(fit.x).all() and np.isfinite(fit.fun):
                trial = geometry(fit.x, rotation)
                if alternatives is not None:
                    alternatives["constrained_rim"] = as_fit(*trial)
                if admitted_scale(shape, unit, *trial, openings, views, settings().topology,
                                  cfg.candidate_scales) is not None:
                    mid, rotation, sizes = trial
                    if aperture_review is not None:
                        aperture_review.update(method="constrained_rim_fit", outcome="relocalized",
                                               optimizer_converged=bool(fit.success))
    if openings:
        from .aperture_fit import refit_orientation
        parameters = np.r_[(mid-center)/scale, np.zeros(3), np.log(sizes)]
        original_rotation = rotation

        def exterior_errors(rotvec):
            trial = parameters.copy()
            trial[3:6] = rotvec
            return residual(trial, original_rotation)

        rotation = refit_orientation(shape, unit, mid, rotation, sizes, openings, views,
                                     exterior_errors, aperture_review)
    return as_fit(mid, rotation, sizes)
