"""Estimate per-camera axial scatter from marked opaque planar RGB-D regions at different ranges."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from wrist_reconstruction.observation.uncertainty import STREAM_KEYS, use_depth_profile
from wrist_reconstruction.rgbd import deproject_pixels, load_view, project, transform_points


def plane_samples(folder, polygon, tile):
    """Fit inverse optical depth to alternating image tiles and measure axial errors on the other tiles."""
    meta = json.loads((folder / "camera.json").read_text())
    raw = cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.shape != (meta["height"], meta["width"]):
        raise ValueError(f"Depth packet does not match {folder}")
    if not meta["depth_aligned_to_color"] or np.any(meta["distortion_coefficients"]):
        raise ValueError("A rectified, aligned depth packet is required")
    region = np.zeros_like(raw, dtype=np.uint8)
    poly = np.asarray(polygon)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3 or not np.issubdtype(poly.dtype, np.integer):
        raise ValueError("Mark a planar region with a native RGB pixel polygon")
    if np.any(poly < 0) or np.any(poly >= [meta["width"],meta["height"]]):
        raise ValueError("Calibration region outside image")
    cv2.fillPoly(region,[poly.astype(np.int32)],1)
    y,x = np.nonzero(region.astype(bool) & (raw > 0))
    train = (x//tile + y//tile) % 2 == 0
    z = raw[y,x] * meta["depth_scale"]
    rays = np.column_stack(((x-meta["cx"])/meta["fx"], (y-meta["cy"])/meta["fy"], np.ones(len(z))))
    if train.all() or np.linalg.matrix_rank(rays[train]) < 3:
        raise ValueError(f"Insufficient planar depth in {folder}")
    initial = np.linalg.lstsq(rays[train], 1/z[train], rcond=None)[0]
    # Fit with an axial residual in metres so the local quantization step sets the robust-loss scale.
    A, depths = rays[train], z[train]
    sol = least_squares(lambda p: depths-1/(A@p), initial, loss="soft_l1", f_scale=meta["depth_scale"])
    inv_depth = rays[~train] @ sol.x
    if not sol.success or (inv_depth <= 0).any():
        raise ValueError(f"Invalid reference plane in {folder}")
    expected = 1/inv_depth
    return meta, expected, z[~train]-expected


def estimate(rows, tile, k):
    """Use the stream quantization floor, fit the Z² coefficient and validate on separate captures."""
    if tile < 1 or not np.isfinite(k) or k <= 0:
        raise ValueError("Tile size and coverage multiplier must be positive")
    groups, used = {}, set()
    for row in rows:
        directory = Path(row["folder"]).resolve()
        if directory in used or row["split"] not in ("train", "validation"):
            raise ValueError("Use each capture and wrist once in either train or validation")
        used.add(directory)
        meta,z,error = plane_samples(directory, row["polygon"], tile)
        signature = {key:meta[key] for key in STREAM_KEYS}
        wrist = groups.setdefault(meta["role"], {"profile":signature,"patches":[]})
        if wrist["profile"] != signature:
            raise ValueError("Use one camera, preset and stream profile per wrist")
        wrist["patches"].append((row["split"],z,error))
    result = {}
    for side, data in groups.items():
        floor = data["profile"]["depth_scale"]/np.sqrt(12)
        train = [(z,e) for split,z,e in data["patches"] if split=="train"]
        validation = [(z,e) for split,z,e in data["patches"] if split=="validation"]
        if len(train)<2 or not validation:
            raise ValueError("At least two training captures and a separate validation capture are required")
        # Give each capture one vote. The median absolute Gaussian residual is 0.67449 sigma.
        def fit_residual(coefficient):
            return [np.median(np.abs(e)/np.hypot(floor,coefficient[0]*z**2)) - .67448975 for z,e in train]
        initial = np.median([np.median(np.abs(e)/z**2)/.67448975 for z,e in train])
        fit = least_squares(fit_residual, [initial],bounds=(0,np.inf))
        if not fit.success:
            raise ValueError(f"Could not fit axial scatter for {side}")
        a = float(fit.x[0])
        train_z=np.concatenate([z for z,_ in train])
        result[side] = dict(data["profile"], axial_quadratic_per_m=a, quantization_sigma_m=floor,
                            training_range_m=[float(train_z.min()),float(train_z.max())],
                            training_captures=len(train),validation=[])
        for z,e in validation:
            standardized=e/np.hypot(floor,a*z**2)
            result[side]["validation"].append(dict(rays=len(e),median_range_m=float(np.median(z)),
                median_bias_mm=float(np.median(e)*1000),coverage=float(np.mean(abs(standardized)<=k)),
                median_absolute_error_mm=float(np.median(abs(e))*1000)))
    return result


def cross_view_agreement(source, target, k):
    """Compare independent raw noise against actual opposite-view range on overlapping marked planes."""
    view, marked = source
    other, other_marked = target
    model, other_model = view["depth_uncertainty"], other["depth_uncertainty"]
    raw = view["depth"]
    y, x = np.nonzero(marked & model.calibrated(raw))
    source_z = raw[y, x]
    rays = deproject_pixels(np.column_stack((x, y)), np.ones_like(source_z), view["K"])
    xyz = transform_points(rays * source_z[:, None], view["T"])
    uv, z = project(other, xyz)
    height, width = other_marked.shape
    valid = (z > 0) & (uv >= -.5).all(axis=1) & (uv < [width-.5, height-.5]).all(axis=1)
    ids = np.flatnonzero(valid)
    px, py = np.floor(uv[ids] + .5).astype(int).T
    target_z = other["depth"][py, px]
    overlap = other_marked[py, px] & other_model.calibrated(target_z)
    ids, target_z = ids[overlap], target_z[overlap]
    if not len(ids):
        return {"overlap": 0}
    # Rotate a unit change along the source ray onto the destination optical axis.
    axis = view["T"][:3, :3].T @ other["T"][:3, 2]
    dz = (rays[ids] @ axis) * model.depth_sigma(source_z[ids])
    sigma = np.hypot(dz, other_model.depth_sigma(target_z))
    difference = target_z - z[ids]
    return dict(overlap=len(ids), median_target_z_m=float(np.median(target_z)),
                median_signed_error_mm=float(1000*np.median(difference)),
                coverage=float(np.mean(abs(difference) <= k*sigma)),
                median_gate_mm=float(1000*k*np.median(sigma)))


def validate_registration(rows, profile):
    """For held-out stereo pairs with a scene manifest, test raw depth agreement in each direction."""
    pairs = {}
    with use_depth_profile(profile):
        for row in rows:
            if row["split"] != "validation" or "scene" not in row:
                continue
            scene_path = Path(row["scene"])
            scene = json.loads(scene_path.read_text())
            folder = Path(row["folder"])
            view = load_view(folder, scene["transforms"][folder.name])
            mask = np.zeros(view["depth"].shape, np.uint8)
            cv2.fillPoly(mask, [np.asarray(row["polygon"], np.int32)], 1)
            pair = pairs.setdefault(scene_path, {})
            if folder.name in pair:
                raise ValueError(f"Duplicate wrist for {scene_path}")
            pair[folder.name] = view, mask.astype(bool)
    results = {}
    for scene, pair in pairs.items():
        if set(pair) != {"left_wrist", "right_wrist"}:
            raise ValueError(f"Both marked wrists required for {scene}")
        results[str(scene)] = {dst: cross_view_agreement(pair[src], pair[dst], profile["k"])
                               for src, dst in (("left_wrist", "right_wrist"), ("right_wrist", "left_wrist"))}
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tile-px", type=int, required=True)
    parser.add_argument("--k", type=float, required=True)
    parser.add_argument("--root", type=Path, help="Root for relative packet and scene paths (default: manifest directory)")
    args=parser.parse_args()
    rows=json.loads(args.regions.read_text())
    for row in rows:
        for key in ("folder", "scene"):
            if key in row:
                row[key] = str((args.root or args.regions.parent) / row[key])
    calibration=estimate(rows,args.tile_px,args.k)
    profile = {"tile_px": args.tile_px, "k": args.k, "wrists": calibration}
    validation = validate_registration(rows, profile)
    if validation:
        profile["heldout_cross_view"] = {str(Path(path).relative_to(args.root or args.regions.parent)): result
                                         for path, result in validation.items()}
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")

if __name__=="__main__":
    main()
