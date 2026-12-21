"""Fit shortlisted shape families to calibrated silhouettes and metric observations."""
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, minimize
from wrist_reconstruction.exterior.boundary import audit_passes
from wrist_reconstruction.exterior.depth_evidence import weighted_loss
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.capture import CAMERAS
from wrist_reconstruction.exterior.primitives import isosurface, probe_sections, shape_distance, uncovered_contour
from wrist_reconstruction.exterior.centerline import spline_basis


def straight_seed(views, boundaries, train, *, alternatives=False):
    """Estimate straight axial endpoints and terminal radii using depth and all localized masks' projected extents."""
    cfg = settings().fit
    center = np.median(train, axis=0)
    axes = []
    if cfg.seed_try_vertical_axis:
        axes.append(np.array([0., 0., 1.]))
    if cfg.seed_try_depth_pca_axes:
        axes.extend(np.linalg.svd(train - center, full_matrices=False)[2])
    seeds = []
    for axis in axes:
        axis = axis if axis[np.argmax(np.abs(axis))] >= 0 else -axis
        u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        z = (train - center) @ axis
        lo, hi = np.percentile(z, cfg.seed_axial_percentiles)
        span = max(hi - lo, cfg.seed_min_span_mm / 1000)
        extent = max(np.linalg.norm(np.ptp(train, axis=0)), cfg.seed_min_extent_mm / 1000)
        directions, targets = [], []
        for view, boundary in zip(views, boundaries):
            ends, _ = project(view, np.stack((center, center + (cfg.seed_axis_probe_mm / 1000) * axis)))
            direct = ends[1] - ends[0]
            if np.linalg.norm(direct) < cfg.seed_axis_projection_floor_px:
                # An end-on view still measures both silhouette dimensions.
                direct = np.array([1., 0.])
            else:
                direct /= np.linalg.norm(direct)
            basis = np.column_stack((direct, [-direct[1], direct[0]]))
            directions.append(basis)
            y, x = np.nonzero(boundary.original)
            image = np.column_stack((x, y)) @ basis
            targets.append(np.r_[image.min(axis=0), image.max(axis=0)])

        def geometry(p):
            mid = center + u * p[0] + v * p[1] + axis * p[2]
            return np.column_stack((np.stack((mid - axis*p[3]/2, mid + axis*p[3]/2)), p[4:6]))

        def residual(p):
            knots = geometry(p)
            probes = probe_sections(knots, "frustum").reshape(-1, 3)
            terms = []
            for view, basis, target in zip(views, directions, targets):
                uv, depth = project(view, probes)
                if not np.isfinite(uv).all():
                    return np.full(4 * len(views) + len(sample), cfg.seed_invalid_projection_residual_mm)
                image = uv @ basis
                terms.extend((np.r_[image.min(0), image.max(0)] - target) *
                             np.median(depth) / view["K"][0, 0] * 1000)
            # Sparse observed surface still distinguishes front/back offsets with similar silhouettes.
            terms.extend(shape_distance(sample, knots, "frustum") * 1000 / np.sqrt(len(sample)))
            return np.asarray(terms)

        sample = train[np.linspace(0, len(train)-1, min(cfg.seed_max_depth_samples, len(train)), dtype=int)]
        radius = extent * cfg.seed_initial_radius_extent_ratio
        minimum = cfg.seed_min_dimension_mm / 1000
        maximum = extent * cfg.seed_max_dimension_extent_ratio
        dimensions = np.clip([span, radius, radius], minimum, maximum)
        p0 = [0., 0., (lo+hi)/2, *dimensions]
        result = least_squares(residual, p0, bounds=([-extent]*3 + [minimum]*3, [extent]*3 + [maximum]*3),
                               loss=cfg.seed_loss, f_scale=cfg.seed_loss_scale_mm, max_nfev=cfg.seed_max_evaluations)
        seeds.append((result.cost, geometry(result.x)))
    if not seeds:
        raise ValueError("No observable straight axis")
    return seeds if alternatives else min(seeds, key=lambda item: item[0])[1]


def envelope_distance(points, stations, tube):
    """Return the implicit field in metres for a straight frustum or union of swept linear-radius balls."""
    if not tube:
        return shape_distance(points, stations, "frustum")
    best = np.full(len(points), np.inf)
    for a, b in zip(stations, stations[1:]):
        direction = b[:3] - a[:3]
        length = np.linalg.norm(direction)
        dr = b[3] - a[3]
        if abs(dr) >= length or length < 1e-9:
            ball = b if dr > 0 else a
            dist = np.linalg.norm(points - ball[:3], axis=1) - ball[3]
        else:
            offset = points - a[:3]
            axial = offset @ (direction / length)
            radial_sq = np.maximum(0., np.einsum("ij,ij->i", offset, offset) - axial**2)
            slope = dr / length
            t = np.clip(axial + slope*np.sqrt(radial_sq / (1-slope**2)), 0, length)
            dist = np.sqrt(radial_sq + (axial-t)**2) - a[3] - slope*t
        best = np.minimum(best, dist)
    return best


def mesh_from_stations(stations, tube, step=None):
    """Sample only the fitted metric envelope on the common comparison grid."""
    cfg = settings().fit
    if step is None:
        step = cfg.mesh_spacing_mm / 1000
    padding = cfg.mesh_padding_cells * step
    low = (stations[:, :3] - stations[:, 3:]).min(0) - padding
    high = (stations[:, :3] + stations[:, 3:]).max(0) + padding
    axes = [np.arange(lo, hi+step, step) for lo, hi in zip(low, high)]
    shape = tuple(len(a) for a in axes)
    if np.prod(shape) > cfg.mesh_max_cells:
        raise ValueError("Fitted envelope exceeds grid budget")
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return isosurface(-envelope_distance(xyz, stations, tube), xyz, shape, step)


def regularizer(stations, tube):
    """Metric smoothness in mm. Tubes penalize tangent and radius changes; frusta penalize steep taper."""
    cfg = settings().fit
    centers, radii = stations[:, :3]*1000, stations[:, 3]*1000
    lengths = np.maximum(np.linalg.norm(np.diff(centers, axis=0), axis=1), settings().fit.regularizer_segment_floor_m)
    if tube:
        tangents = np.diff(centers, axis=0) / lengths[:, None]
        turning = np.sum(np.linalg.norm(np.diff(tangents, axis=0), axis=1)**2) * (len(lengths)-1)
        slope = np.diff(radii) / lengths
        return cfg.tube_turn_weight * turning + cfg.tube_radius_slope_weight * np.mean(slope*slope)
    return cfg.straight_taper_weight * ((radii[1] - radii[0]) / lengths[0])**2


def fit_shape(family, seed, boundaries, train, heldout, *, admission=None, penalty=None, initial=None, coverage_margin=None,
              corroborated=None, prior=None):
    """Optimize centers and radii, then require native triangle agreement before admitting a candidate."""
    tube = family in ("swept_tube", "uniform_swept_tube")
    uniform = family in ("uniform_swept_tube", "cylinder")
    cfg = settings().fit
    count = len(seed)
    unit = max(float(np.linalg.norm(np.ptp(seed[:, :3], axis=0))), cfg.min_parameter_scale_mm / 1000)
    origin = seed[:, :3].mean(0)
    base = (seed[:, :3] - origin) / unit
    r0 = np.array([np.median(seed[:, 3])]) if uniform else seed[:, 3]
    parameters = np.r_[base.ravel(), r0/unit]
    min_radius = (cfg.min_radius_mm / 1000) / unit
    radius_bounds = (min_radius, cfg.max_radius_scale_ratio)
    shift = cfg.center_shift_scale_ratio
    bounds = [(p-shift, p+shift) for p in base.ravel()] + [radius_bounds] * len(r0)
    parameters[-len(r0):] = np.clip(parameters[-len(r0):], *radius_bounds)

    def control(x):
        return np.column_stack((origin + unit*x[:3*count].reshape(count, 3),
                                np.broadcast_to(unit*x[3*count:], (count,))))

    def basis(n):
        return spline_basis(np.linspace(0, 1, n), count) if tube else np.eye(2)

    coarse, fine = basis(cfg.objective_stations), basis(cfg.mesh_stations)
    ids = np.linspace(0, len(train)-1, min(len(train), cfg.max_training_samples), dtype=int)
    points = train[ids]
    weights = None
    if cfg.uncorroborated_depth_weight != 1 or cfg.corroborated_surface_bound_mm is not None:
        if corroborated is None or corroborated.shape != (len(train),):
            raise ValueError("Local confidence requires a corroboration flag for each training cell")
        weights = np.where(corroborated[ids], 1., cfg.uncorroborated_depth_weight)
    guards = points[corroborated[ids]] if cfg.corroborated_surface_bound_mm is not None else []
    if prior is not None and len(prior):
        prior = prior[np.linspace(0, len(prior)-1, min(len(prior), cfg.max_training_samples), dtype=int)]
    outlines = []
    for boundary in boundaries:
        loops, _ = cv2.findContours(boundary.original.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        xy = np.concatenate(loops).reshape(-1, 2)
        outlines.append(xy[np.linspace(0, len(xy)-1, min(len(xy), cfg.max_contour_samples), dtype=int)])

    def objective(x):
        stations = coarse @ control(x)
        error = envelope_distance(points, stations, tube) * 1000
        loss = np.hypot(error, cfg.depth_loss_scale_mm) - cfg.depth_loss_scale_mm
        cost = cfg.depth_weight * weighted_loss(loss, weights, cfg.depth_normalization)
        if cfg.completion_prior_weight and prior is not None and len(prior):
            residual = envelope_distance(prior, stations, tube) * 1000
            cost += cfg.completion_prior_weight * np.mean(np.hypot(residual, cfg.depth_loss_scale_mm) - cfg.depth_loss_scale_mm)
        probes = probe_sections(stations, "tube" if tube else "frustum")
        for boundary, contour in zip(boundaries, outlines):
            uv, z = project(boundary.view, probes.reshape(-1, 3))
            if not np.isfinite(uv).all():
                return cfg.invalid_projection_cost
            sdf = map_coordinates(boundary.original_sdf, uv[:, ::-1].T, order=1,
                                  cval=-max(boundary.mask.shape))
            missing = uncovered_contour(contour, uv.reshape(*probes.shape[:2], 2))
            silhouette_error = (cfg.silhouette_coverage_weight * np.mean(missing)
                                + cfg.silhouette_exterior_weight * np.maximum(0., -sdf).mean())
            cost += silhouette_error * 1000*np.median(z)/boundary.focal
        # Weak stabilization in mm. Straight shapes also stabilize their axis against the observed initialization.
        change = control(x)-seed
        weak_prior = cfg.seed_deviation_weight * 1000 * np.sqrt(np.mean(change**2) + 1e-12)
        if not tube:
            vector = np.diff(stations[:, :3], axis=0)[0]
            initial = seed[-1, :3] - seed[0, :3]
            weak_prior += cfg.straight_axis_weight * (1 - vector @ initial / max(np.linalg.norm(vector)*np.linalg.norm(initial), 1e-12))
        cost += penalty(control(x), stations) if penalty is not None else 0.
        return cost + regularizer(stations, tube) + weak_prior

    attempts = []
    if initial is not None:
        start_r = initial[:, 3] if not uniform else initial[:1, 3]
        parameters = np.r_[((initial[:, :3] - origin) / unit).ravel(), start_r / unit]
    elif not tube and cfg.seek_feasible_straight_start:
        # Occlusion can put the silhouette seed across a forbidden rim. Find a smaller
        # feasible start along the observed axis without changing the fitting objective.
        rings = probe_sections(seed, "frustum")
        t = np.linspace(0, 1, cfg.start_probe_sections)[:, None, None]
        shell = (1-t)*rings[0] + t*rings[1]
        middle = shell.mean(1, keepdims=True)
        shell = np.concatenate((shell, (middle+shell)/2, middle), axis=1).reshape(-1, 3)
        start = None
        for scale in cfg.start_scales:
            for fraction in cfg.start_axial_fractions:
                anchor = (1-fraction)*seed[0, :3] + fraction*seed[1, :3]
                samples = anchor + scale*(shell-anchor)
                if min(b.margin(samples).min() for b in boundaries) < cfg.start_clearance_px:
                    continue
                positions = anchor + scale*(seed[:, :3]-anchor)
                candidate = np.r_[((positions-origin)/unit).ravel(), scale*r0/unit]
                if all(lo <= value <= hi for (lo, hi), value in zip(bounds, candidate)):
                    start = candidate
                    break
            if start is not None:
                parameters = start
                break
    initial_cost = objective(parameters) if admission is not None else None
    for sections, reserve in zip(cfg.constraint_sections, cfg.constraint_reserves_px):
        design = basis(sections)

        def inequality(x):
            stations = design @ control(x)
            probes = probe_sections(stations, "tube" if tube else "frustum")
            if not tube:
                # Include section interiors and all intermediate rings along the straight wall.
                a, b = probes
                t = np.linspace(0, 1, sections)[:, None, None]
                probes = (1-t)*a + t*b
                mid = probes.mean(1, keepdims=True)
                probes = np.concatenate((probes, (probes+mid)/2, mid), axis=1)
            return np.concatenate([b.margin(probes.reshape(-1, 3)).reshape(probes.shape[:2]).min(1)-reserve
                                   for b in boundaries])

        constraints = [{"type": "ineq", "fun": inequality}]
        if len(guards):
            constraints.append({"type": "ineq", "fun": lambda x: cfg.corroborated_surface_bound_mm
                                - 1000 * np.abs(envelope_distance(guards, fine @ control(x), tube))})
        if coverage_margin is not None:
            constraints.append({"type": "ineq", "fun": lambda x: coverage_margin(fine @ control(x))})
        result = minimize(objective, parameters, method="SLSQP", bounds=bounds,
                          constraints=constraints,
                          options={"maxiter": cfg.solver_max_iterations, "ftol": cfg.solver_ftol,
                                   "eps": cfg.solver_difference_step})
        parameters = result.x
        stations = fine @ control(parameters)
        mesh = mesh_from_stations(stations, tube)
        if admission is None:
            audit = {b.view.get("role", CAMERAS[i]): b.validate(mesh) for i, b in enumerate(boundaries)}
            passed = (float(inequality(parameters).min()) + reserve >= -cfg.max_probe_exterior_px
                      and all(audit_passes(row) for row in audit.values()))
        else:
            audit, passed = admission(mesh, boundaries, float(inequality(parameters).min()) + reserve)
        if cfg.corroborated_surface_bound_mm is not None and np.any(corroborated):
            errors_mm = 1000 * np.abs(envelope_distance(train[corroborated], stations, tube))
            passed = passed and np.max(errors_mm) <= cfg.corroborated_surface_bound_mm
        attempts.append(dict(iterations=int(result.nit), solver=result.message, accepted=bool(passed),
                             audit=audit))
        if passed:
            break
    summary = dict(attempts=attempts, controls_xyzr_m=control(parameters).tolist())
    if admission is not None:
        summary.update(start_cost=initial_cost, fit_cost=objective(parameters))
    if not passed:
        return None, summary
    delta = abs(envelope_distance(heldout, stations, tube)) * 1000
    summary.update(heldout_p50_p90_mm=np.round(np.percentile(delta, [50, 90]), cfg.heldout_decimals_mm).tolist(),
                   visible_iou=[a["visible_iou"] for a in audit.values()])
    percentile = settings().selection.depth_percentile
    if percentile != 50:
        score_mm = float(np.round(np.percentile(delta, percentile), cfg.heldout_decimals_mm))
        summary.update(heldout_percentile=percentile, heldout_score_mm=score_mm)
    return mesh, summary


def family_depth_score(candidate, percentile):
    """Read an actual measured percentile, including the P50 and P90 in older reports."""
    if percentile == 50:
        return candidate["heldout_p50_p90_mm"][0]
    if percentile == 90:
        return candidate["heldout_p50_p90_mm"][1]
    if candidate.get("heldout_percentile") == percentile and "heldout_score_mm" in candidate:
        return candidate["heldout_score_mm"]
    raise ValueError(f"Candidate lacks held-out P{percentile:g}. Refit it with the requested depth percentile.")


def select(candidates):
    """Use the semantic ordering unless an admitted alternative improves every localized view and the depth score."""
    cfg = settings().fit
    percentile = settings().selection.depth_percentile
    best = None
    for name, item in candidates.items():
        if "visible_iou" not in item:
            continue
        if best is None:
            best = name
            continue
        old = candidates[best]
        if (np.all(np.array(item["visible_iou"]) >= np.array(old["visible_iou"]) + cfg.family_min_iou_gain) and
                family_depth_score(item, percentile) < family_depth_score(old, percentile) - cfg.family_min_depth_gain_mm):
            best = name
    return best
