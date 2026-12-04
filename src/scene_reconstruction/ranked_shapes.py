"""Fit a semantic shortlist to frozen stereo observations and validate the resulting exterior meshes."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, minimize

from .cases import case_sources
from .hard_hull import Boundary, measured_split
from .replay import load_segmented_views
from .rgbd import project
from .silhouette import SIDES
from .silhouette_primitives import isosurface, probe_sections, shape_distance, uncovered_contour
from .stereo_centerline import medial_path, spline_basis, stereo_seed
from .surfaces import load_surfaces, save_surfaces

FAMILIES = {"swept_tube", "uniform_swept_tube", "tapered_cylinder", "cylinder"}


def validate_ranks(ranks, entities):
    """Require a complete per-entity ranked shortlist containing supported family names only."""
    if not isinstance(ranks, dict) or set(ranks) != set(entities):
        raise ValueError("Supply ranked hypotheses for every instance")
    for name, options in ranks.items():
        if (not isinstance(options, list) or not 2 <= len(options) <= 3 or
                not all(isinstance(v, str) and v in FAMILIES for v in options) or len(set(options)) != len(options)):
            raise ValueError(f"{name}: expected two or three distinct supported representations")


def request_ranks(capture, prompts, model):
    """Request representation names once from Astra using the original images and instance boxes."""
    boxes = {name: {s: options[s].get("box") for s in SIDES} for name, options in prompts.items()}
    prompt = ("For each instance, rank two or three plausible exterior shape representations from "
              + ", ".join(sorted(FAMILIES)) + ". A swept tube is a curved sphere sweep with rounded ends. "
              "The straight families have planar ends. Return a JSON object mapping each supplied instance "
              "to a ranked array of unique family names. Estimate no dimensions and call no tools. "
              "Images are left wrist then right wrist. Instance bounding boxes by view: " + json.dumps(boxes))
    with tempfile.TemporaryDirectory() as tmp:
        response = Path(tmp) / "response.json"
        cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--model", model, "--sandbox", "read-only"]
        for side in SIDES:
            cmd.extend(["-i", str((capture / side / "rgb.png").resolve())])
        subprocess.run([*cmd, "-o", str(response), "-"], cwd=tmp, input=prompt, text=True, check=True)
        ranks = json.loads(response.read_text())
    validate_ranks(ranks, prompts)
    return ranks


def straight_seed(views, boundaries, train, *, alternatives=False):
    """Estimate straight axial endpoints and terminal radii using depth and both masks' projected extents."""
    center = np.median(train, axis=0)
    axes = np.vstack(([0., 0., 1.], np.linalg.svd(train - center, full_matrices=False)[2]))
    seeds = []
    for axis in axes:
        axis = axis if axis[np.argmax(np.abs(axis))] >= 0 else -axis
        u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        z = (train - center) @ axis
        lo, hi = np.percentile(z, [2, 98])
        span = max(hi - lo, .005)
        extent = max(np.linalg.norm(np.ptp(train, axis=0)), .01)
        directions, targets = [], []
        for view, boundary in zip(views, boundaries):
            ends, _ = project(view, np.stack((center, center + .01 * axis)))
            direct = ends[1] - ends[0]
            if np.linalg.norm(direct) < 1e-6:
                break
            direct /= np.linalg.norm(direct)
            basis = np.column_stack((direct, [-direct[1], direct[0]]))
            directions.append(basis)
            y, x = np.nonzero(boundary.original)
            image = np.column_stack((x, y)) @ basis
            targets.append(np.r_[image.min(axis=0), image.max(axis=0)])
        if len(directions) != 2:
            continue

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
                    return np.full(8 + len(sample), 1e3)
                image = uv @ basis
                terms.extend((np.r_[image.min(0), image.max(0)] - target) *
                             np.median(depth) / view["K"][0, 0] * 1000)
            # Sparse observed surface still distinguishes front/back offsets with similar silhouettes.
            terms.extend(shape_distance(sample, knots, "frustum") * 1000 / np.sqrt(len(sample)))
            return np.asarray(terms)

        sample = train[np.linspace(0, len(train)-1, min(64, len(train)), dtype=int)]
        p0 = [0., 0., (lo+hi)/2, span, extent/4, extent/4]
        result = least_squares(residual, p0, bounds=([-extent]*3 + [.001]*3, [extent]*3 + [2*extent]*3),
                               loss="soft_l1", f_scale=2, max_nfev=35)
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


def mesh_from_stations(stations, tube, step=.002):
    """Sample only the fitted metric envelope on the common comparison grid."""
    low = (stations[:, :3] - stations[:, 3:]).min(0) - 2*step
    high = (stations[:, :3] + stations[:, 3:]).max(0) + 2*step
    axes = [np.arange(lo, hi+step, step) for lo, hi in zip(low, high)]
    shape = tuple(len(a) for a in axes)
    if np.prod(shape) > 8_000_000:
        raise ValueError("Fitted envelope exceeds grid budget")
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return isosurface(-envelope_distance(xyz, stations, tube), xyz, shape, step)


def regularizer(stations, tube):
    """Metric smoothness in mm. Tubes penalize tangent and radius changes; frusta penalize steep taper."""
    centers, radii = stations[:, :3]*1000, stations[:, 3]*1000
    lengths = np.maximum(np.linalg.norm(np.diff(centers, axis=0), axis=1), .01)
    if tube:
        tangents = np.diff(centers, axis=0) / lengths[:, None]
        turning = np.sum(np.linalg.norm(np.diff(tangents, axis=0), axis=1)**2) * (len(lengths)-1)
        slope = np.diff(radii) / lengths
        return .2 * turning + .65 * np.mean(slope*slope)
    return .5 * ((radii[1] - radii[0]) / lengths[0])**2


def fit_shape(family, seed, boundaries, train, heldout, *, admission=None, penalty=None, initial=None):
    """Optimize centers and radii, then require native triangle agreement before admitting a candidate."""
    tube = family in ("swept_tube", "uniform_swept_tube")
    uniform = family in ("uniform_swept_tube", "cylinder")
    count = len(seed)
    unit = max(float(np.linalg.norm(np.ptp(seed[:, :3], axis=0))), .01)
    origin = seed[:, :3].mean(0)
    base = (seed[:, :3] - origin) / unit
    r0 = np.array([np.median(seed[:, 3])]) if uniform else seed[:, 3]
    parameters = np.r_[base.ravel(), r0/unit]
    bounds = [(p-.8, p+.8) for p in base.ravel()] + [(.0008/unit, 1.5)] * len(r0)
    parameters[-len(r0):] = np.clip(parameters[-len(r0):], .0008/unit, 1.5)

    def control(x):
        return np.column_stack((origin + unit*x[:3*count].reshape(count, 3),
                                np.broadcast_to(unit*x[3*count:], (count,))))

    def basis(n):
        return spline_basis(np.linspace(0, 1, n), count) if tube else np.eye(2)

    coarse, fine = basis(12), basis(33)
    points = train[np.linspace(0, len(train)-1, min(len(train), 256), dtype=int)]
    outlines = []
    for boundary in boundaries:
        loops, _ = cv2.findContours(boundary.original.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        xy = np.concatenate(loops).reshape(-1, 2)
        outlines.append(xy[np.linspace(0, len(xy)-1, min(len(xy), 96), dtype=int)])

    def objective(x):
        stations = coarse @ control(x)
        error = envelope_distance(points, stations, tube) * 1000
        cost = np.mean(np.hypot(error, 2.) - 2.)
        probes = probe_sections(stations, "tube" if tube else "frustum")
        for boundary, contour in zip(boundaries, outlines):
            uv, z = project(boundary.view, probes.reshape(-1, 3))
            if not np.isfinite(uv).all():
                return 1e6
            sdf = map_coordinates(boundary.original_sdf, uv[:, ::-1].T, order=1,
                                  cval=-max(boundary.mask.shape))
            missing = uncovered_contour(contour, uv.reshape(*probes.shape[:2], 2))
            cost += (np.mean(missing) + np.maximum(0., -sdf).mean()) * 1000*np.median(z)/boundary.focal
        # Weak stabilization in mm. Straight shapes also stabilize their axis against the observed initialization.
        change = control(x)-seed
        weak_prior = .015 * 1000 * np.sqrt(np.mean(change**2) + 1e-12)
        if not tube:
            vector = np.diff(stations[:, :3], axis=0)[0]
            initial = seed[-1, :3] - seed[0, :3]
            weak_prior += .15 * (1 - vector @ initial / max(np.linalg.norm(vector)*np.linalg.norm(initial), 1e-12))
        cost += penalty(control(x), stations) if penalty is not None else 0.
        return cost + regularizer(stations, tube) + weak_prior

    attempts = []
    if initial is not None:
        start_r = initial[:, 3] if not uniform else initial[:1, 3]
        parameters = np.r_[((initial[:, :3] - origin) / unit).ravel(), start_r / unit]
    elif not tube:
        # Occlusion can put the silhouette seed across a forbidden rim. Find a smaller
        # feasible start along the observed axis without changing the fitting objective.
        rings = probe_sections(seed, "frustum")
        t = np.linspace(0, 1, 15)[:, None, None]
        shell = (1-t)*rings[0] + t*rings[1]
        middle = shell.mean(1, keepdims=True)
        shell = np.concatenate((shell, (middle+shell)/2, middle), axis=1).reshape(-1, 3)
        start = None
        for scale in (1., .9, .75, .6, .45, .3):
            for fraction in (.5, .3, .7, .15, .85):
                anchor = (1-fraction)*seed[0, :3] + fraction*seed[1, :3]
                samples = anchor + scale*(shell-anchor)
                if min(b.margin(samples).min() for b in boundaries) < 2.:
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
    for sections, reserve in ((13, 1.2), (25, 2.5), (33, 3.5)):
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

        result = minimize(objective, parameters, method="SLSQP", bounds=bounds,
                          constraints=[{"type": "ineq", "fun": inequality}],
                          options={"maxiter": 75, "ftol": 3e-4, "eps": 1e-5})
        parameters = result.x
        stations = fine @ control(parameters)
        mesh = mesh_from_stations(stations, tube)
        if admission is None:
            audit = {s: b.validate(mesh) for s, b in zip(SIDES, boundaries)}
            passed = float(inequality(parameters).min()) + reserve >= 0 and all(
                a["surface_clear"] and not a["violating_pixels"] and not a["off_camera_vertices"] for a in audit.values())
        else:
            audit, passed = admission(mesh, boundaries, float(inequality(parameters).min()) + reserve)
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
    summary.update(heldout_p50_p90_mm=np.round(np.percentile(delta, [50, 90]), 2).tolist(),
                   visible_iou=[a["visible_iou"] for a in audit.values()])
    return mesh, summary


def select(candidates):
    """Prefer the semantic ranking unless a feasible alternative improves both views and median depth error."""
    best = None
    for name, item in candidates.items():
        if "visible_iou" not in item:
            continue
        if best is None:
            best = name
            continue
        old = candidates[best]
        if (np.all(np.array(item["visible_iou"]) >= old["visible_iou"]) and
                item["heldout_p50_p90_mm"][0] < old["heldout_p50_p90_mm"][0]):
            best = name
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("case", "masks", "observed", "hypotheses", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--band-px", type=float, default=4.)
    parser.add_argument("--ask-astra", action="store_true", help="Create a missing shortlist from the two images")
    parser.add_argument("--model", default="gpt-6-astra")
    args = parser.parse_args()
    if not np.isfinite(args.band_px) or args.band_px < 0 or args.output.exists():
        parser.error("Use a nonnegative finite band and a new output directory")
    scene, capture = case_sources(args.case)
    prompts = json.loads((args.case/"prompts.json").read_text())
    if args.ask_astra and not args.hypotheses.exists():
        ranks = request_ranks(capture, prompts, args.model)
        with args.hypotheses.open("x") as stream:
            stream.write(json.dumps(ranks, indent=2) + "\n")
    else:
        ranks = json.loads(args.hypotheses.read_text())
    validate_ranks(ranks, prompts)
    views = load_segmented_views(capture, scene["transforms"], prompts, saved_masks=args.masks)
    raw, frame, _ = load_surfaces(args.observed)
    if any(set(views[s]["masks"]) != set(prompts) for s in SIDES):
        raise ValueError("Each ranked instance needs a corresponding mask in both wrists")
    if frame != scene["frame"] or set(raw) != set(prompts):
        raise ValueError("Partial surface frame or instances do not match the case")
    args.output.mkdir(parents=True)
    meshes, seeds = {}, {}
    report = {"band_px": args.band_px, "objects": {}}
    for name, options in ranks.items():
        bounds = [Boundary(views[s], name, args.band_px, 6., True) for s in SIDES]
        train, heldout = measured_split(raw[name], views, name)
        item = report["objects"][name] = {"rank": options, "candidates": {}, "selected": None}
        cached, feasible = {}, {}
        for family in options:
            tube = family in ("swept_tube", "uniform_swept_tube")
            try:
                if len(heldout) < 2 or len(train) < 8:
                    raise ValueError("Insufficient reliable depth cells")
                if tube not in cached:
                    if tube:
                        paths = [medial_path(b.original) for b in bounds]
                        seed, stats = stereo_seed(list(views.values()), paths, train, args.band_px)
                        item["stereo"] = {**stats, "paths_xyr_px": [p.round(2).tolist() for p in paths]}
                    else:
                        seed = straight_seed(list(views.values()), bounds, train)
                    cached[tube] = seed
                seed = cached[tube].copy()
                if family in ("cylinder", "uniform_swept_tube"):
                    seed[:, 3] = np.median(seed[:, 3])
                seed_mesh = mesh_from_stations(spline_basis(np.linspace(0, 1, 33), len(seed)) @ seed if tube else seed, tube)
                mesh, entry = fit_shape(family, seed, bounds, train, heldout)
                entry["initial_xyzr_m"] = seed.tolist()
                if mesh is not None:
                    feasible[family] = mesh, seed_mesh
            except ValueError as error:
                entry = {"reason": str(error)}
            item["candidates"][family] = entry
            print(name, family, entry.get("visible_iou", entry.get("reason", "mesh rejected")), flush=True)
        best = item["selected"] = select(item["candidates"])
        if best:
            meshes[name], seeds[name] = feasible[best]
        (args.output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_surfaces(args.output/"selected.npz", meshes, frame, "ranked_shapes")
    save_surfaces(args.output/"seeds.npz", seeds, frame, "observation_seed")


if __name__ == "__main__":
    main()
