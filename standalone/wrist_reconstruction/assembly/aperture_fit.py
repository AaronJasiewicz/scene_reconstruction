"""Use observed entrance and lip pixels when an exterior-only part fit hides its opening."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from wrist_reconstruction.settings import settings
from wrist_reconstruction.material.openings import localize
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.surfaces import Surface


def wall_guide_m(openings, center, views, policy):
    """Freeze a transverse estimate for optimization. Final walls use the fitted rim plane."""
    from wrist_reconstruction.material.rim import pixel_scale_mm
    widths = []
    for opening in openings:
        per_camera = []
        for side, pairs in opening.get("rim_edges", {}).items():
            if not pairs or side not in views:
                continue
            view = views[side]
            depth = project(view, center[None])[1][0]
            if depth <= 0:
                continue
            delta = np.diff(np.asarray(pairs, float), axis=1)[:, 0]
            spans = depth * np.linalg.norm(delta / view["K"].diagonal()[:2], axis=1)
            if (spans > 0).any():
                per_camera.append(np.median(spans[spans > 0]))
        if per_camera:
            widths.append(np.median(per_camera))
    if widths:
        return float(np.median(widths))
    prior = policy.get("wall_prior_mm")
    resolution = max(pixel_scale_mm(views, center), policy["minimum_wall_cells"] * policy["voxel_mm"])
    return (prior if prior is not None else resolution) / 1000


def oriented_openings(openings, views, history):
    """Check a coarse outward direction against the calibrated rays through an observed mouth."""
    result = []
    for index, mouth in enumerate(openings):
        direction = np.asarray(mouth["direction"], dtype=float)
        facing = {}
        for role, pixel in mouth["pixels"].items():
            view = views[role]
            ray = view["T"][:3, :3] @ np.linalg.solve(view["K"], [*pixel, 1.])
            facing[role] = float(-ray @ direction / np.linalg.norm(ray))
        if len(facing) >= 2 and all(value < 0 for value in facing.values()):
            # A front-facing cap must see its observers. Reverse a unanimously
            # back-facing axis prior, then require the ordinary full cap checks.
            mouth = dict(mouth, direction=(-direction).tolist())
            history.setdefault("opening_orientation", {})[str(index)] = dict(
                original=direction.tolist(), camera_dots=facing, proposed=mouth["direction"])
        result.append(mouth)
    return result


def assembly_gaps(exterior, apertures, views):
    """Measure distance to the nearest visible mouth pixel after assembling all links."""
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
    from wrist_reconstruction.material.evidence import first_hits
    from wrist_reconstruction.material.shell import as_poly
    from wrist_reconstruction.raster import projected_front_depth

    locator = vtkStaticCellLocator()
    locator.SetDataSet(as_poly(exterior))
    locator.BuildLocator()
    for mouth, stats in apertures:
        patch = Surface(exterior.points, exterior.faces[mouth.triangles])
        gaps = stats["assembled_gap_px"] = {}
        for role, pixel in mouth.pixels.items():
            view = views[role]
            # The raster gives a fast footprint. A triangle's nearest vertex
            # cannot decide which of two overlapping links is closer on a ray.
            y, x = np.where(np.isfinite(projected_front_depth(view, patch)))
            xy = np.column_stack((x, y))
            faces = np.empty(len(xy), dtype=np.int64)
            first_hits(locator, exterior, view, xy, face_ids=faces)
            visible = np.isin(faces, mouth.triangles)
            if not visible.any():
                raise ValueError(f"{mouth.region}: assembled opening fully obscured in {role}")
            gaps[role] = float(np.min(np.linalg.norm(xy[visible] - pixel, axis=1)))


def planar_rims(shape, unit, rotation, openings):
    """Order native template rim vertices counterclockwise about the outward face normal."""
    normals = {"bowl": [[0, 0, 1]], "cylinder": [[0, 0, 1], [0, 0, -1]],
               "box": np.vstack((np.eye(3), -np.eye(3)))}.get(shape)
    if normals is None:
        return []
    normals = np.asarray(normals, dtype=float)
    rims = []
    for opening in openings:
        normal = normals[np.argmax((normals @ rotation.T) @ opening["direction"])]
        span = unit.points @ normal
        ids = np.flatnonzero(np.isclose(span, span.max(), rtol=0, atol=8*np.finfo(float).eps))
        # A rounded end or a lone vertex cannot serve as a planar entrance.
        if len(ids) < 3 or not opening["pixels"]:
            return []
        delta = unit.points[ids] - unit.points[ids].mean(axis=0)
        x = delta[np.argmax(np.linalg.norm(delta, axis=1))]
        x = x / np.linalg.norm(x)
        angle = np.arctan2(delta @ np.cross(normal, x), delta @ x)
        rims.append((ids[np.argsort(angle)], opening))
    return rims


def projected_errors(points, rims, views, invalid_cost, *, signed_anchors_only=False):
    """One signed containment error per mouth anchor and one distance per observed outer lip."""
    errors = []
    for ids, opening in rims:
        for side, anchor in opening["pixels"].items():
            edges = opening.get("rim_edges", {}).get(side, [])
            uv, z = project(views[side], points[ids])
            if not np.isfinite(uv).all() or np.any(z <= 0):
                errors.extend([invalid_cost] * (1 if signed_anchors_only else 1 + len(edges)))
                continue
            step = np.roll(uv, -1, axis=0) - uv
            length = np.maximum(np.linalg.norm(step, axis=1), np.finfo(float).eps)
            delta = np.asarray(anchor) - uv
            # A visible, front-facing rim winds clockwise in optical pixel coordinates.
            signed = (step[:, 0]*delta[:, 1] - step[:, 1]*delta[:, 0]) / length
            if signed_anchors_only:
                errors.append(signed.max())
                continue
            errors.append(max(0., signed.max()))
            for outer, _ in edges:
                delta = np.asarray(outer) - uv
                t = np.clip(np.sum(delta*step, axis=1)/length**2, 0., 1.)
                errors.append(np.min(np.linalg.norm(delta-t[:, None]*step, axis=1)))
    return errors


def admitted_scale(shape, unit, mid, rotation, sizes, openings, views, policy, scales):
    for factor in scales:
        surface = Surface((unit.points*(sizes*factor)) @ rotation.T + mid, unit.faces)
        try:
            for opening in openings:
                if shape == "bowl":
                    if rotation[:, 2] @ opening["direction"] <= 0:
                        raise ValueError("Rim faces away from the declared opening")
                    opening = dict(opening, direction=rotation[:, 2])
                localize(surface, opening, views, policy)
        except ValueError:
            continue
        return float(factor)
    return None


def refit_orientation(shape, unit, mid, orientation, sizes, openings, views, exterior_errors, review):
    """Correct only the attitude of an opening-bearing part whose scale variants all fail."""
    cfg = settings()
    policy, scales = dict(cfg.topology), cfg.assembly.candidate_scales
    rims = planar_rims(shape, unit, orientation, openings)
    if not rims or admitted_scale(shape, unit, mid, orientation, sizes, openings, views, policy, scales) is not None:
        return orientation

    local = unit.points * sizes
    def points(turn):
        return local @ (Rotation.from_rotvec(turn).as_matrix() @ orientation).T + mid

    def objective(turn):
        pixels = projected_errors(points(turn), rims, views, cfg.fit.invalid_projection_cost)
        errors = np.asarray([*exterior_errors(turn), *pixels]) / cfg.assembly.robust_loss_px
        return float(np.sum(np.sqrt(1 + errors**2) - 1) * cfg.assembly.robust_loss_px**2)

    def visible_anchors(turn):
        signed = projected_errors(points(turn), rims, views, cfg.fit.invalid_projection_cost, signed_anchors_only=True)
        return -np.asarray(signed)

    starts = [np.zeros(3)]
    for ids, mouth in rims:
        rays = np.array([views[s]["T"][:3, 3] - mid for s in mouth["pixels"]])
        lengths = np.linalg.norm(rays, axis=1)
        if np.any(lengths == 0):
            continue
        facing = np.sum(rays / lengths[:, None], axis=0)
        if np.linalg.norm(facing) <= np.finfo(float).eps:
            continue
        vertices = unit.points[ids]
        normal = np.cross(vertices[1]-vertices[0], vertices[2]-vertices[1])
        turn, _ = Rotation.align_vectors([facing / np.linalg.norm(facing)], [orientation @ (normal / np.linalg.norm(normal))])
        starts.append(turn.as_rotvec())

    best = None
    for start in starts:
        fit = minimize(objective, start, method="SLSQP",
                       constraints=[dict(type="ineq", fun=visible_anchors)],
                       options={"maxiter": cfg.assembly.max_evaluations})
        if not np.isfinite(fit.x).all() or not np.isfinite(fit.fun):
            continue
        rot = Rotation.from_rotvec(fit.x).as_matrix() @ orientation
        scale = admitted_scale(shape, unit, mid, rot, sizes, openings, views, policy, scales)
        if scale is not None and (best is None or fit.fun < best[0]):
            best = (fit.fun, rot, scale, float(np.rad2deg(Rotation.from_rotvec(fit.x).magnitude())))
    if review is not None:
        review.update(method="rigid_part_orientation", starts=len(starts), original_scales=list(scales),
                      outcome="relocalized" if best else "no_admissible_refit")
        if best:
            review.update(validated_scale=best[2], change_deg=best[3])
    return best[1] if best else orientation
