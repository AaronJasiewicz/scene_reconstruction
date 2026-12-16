"""Calibrated RGB-D deprojection and cross-view numerical evidence, independent of the mesher."""
import json
from wrist_reconstruction.settings import settings
import cv2
import numpy as np
from scipy.spatial import cKDTree


def _check_transform(transform: np.ndarray | None) -> np.ndarray | None:
    """Validate a right-handed rigid transform without repairing its rotation.

    Inputs: 4x4 T_target_from_source with metre translation, or None if absent.
    Returns: float transform matrix or None.
    Raises: ValueError for nonfinite, nonrigid or left-handed transforms.
    """
    if transform is None:
        return None
    T = np.asarray(transform, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError('T_robot_from_camera must be a finite rigid 4x4 transform in metres')
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=settings().observation.rotation_absolute_tolerance) or not np.isclose(np.linalg.det(R), 1, atol=settings().observation.rotation_absolute_tolerance):
        raise ValueError('T_robot_from_camera rotation must be orthonormal and right handed')
    return T


def deproject_pixels(pixels_xy: np.ndarray, depth_z_m: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Convert already selected optical Z samples into camera XYZ.

    Inputs: Nx2 pixels, N metre depths and validated matching 3x3 K.
    Returns: Nx3 metre XYZ in optical X-right, Y-down, Z-forward convention.
    """
    u, v = pixels_xy.T
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    X = (u - cx) * depth_z_m / fx
    Y = (v - cy) * depth_z_m / fy
    return np.column_stack((X, Y, depth_z_m))


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply an admitted rigid transform to an admitted point array.

    Inputs: Nx3 source XYZ and T_target_from_source in matching metre units.
    Returns: Nx3 target XYZ; no inversion, filtering or frame lookup occurs.
    """
    pts_h = np.hstack([points, np.ones((len(points), 1), dtype=points.dtype)])
    return (transform @ pts_h.T).T[:, :3]


def load_view(folder, calibration):
    """Read aligned RGB and metric depth with the camera parameters frozen at capture."""
    meta = json.loads((folder / "camera.json").read_text())
    image = cv2.imread(str(folder / "rgb.png"))
    raw = cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED)
    shape = (meta["height"], meta["width"])
    if image is None or raw is None or image.shape[:2] != shape or raw.shape != shape or raw.dtype != np.uint16:
        raise ValueError(f"RGB/depth input does not match camera metadata in {folder}")
    K = np.array([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1]])
    if not meta["depth_aligned_to_color"] or np.any(meta["distortion_coefficients"]):
        raise ValueError(f"Expected aligned depth and distortion-free color intrinsics in {folder}")
    scale = meta["depth_scale"]
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid metric camera calibration in {folder}")
    packet = json.loads((folder / "frame.json").read_text())
    if (packet["camera_id"] != folder.name or meta["role"] != folder.name
            or str(packet["camera_serial"]) != str(meta["serial"])
            or packet["coordinate_frame"] != calibration["camera_frame"]
            or not packet["depth"]["aligned_to_rgb"] or not np.isclose(scale, packet["depth"]["depth_scale_m"])):
        raise ValueError(f"Frame, camera and calibration metadata disagree for {folder.name}")
    T = np.asarray(calibration["T_platform_from_camera"])
    _check_transform(T)
    from wrist_reconstruction.observation.uncertainty import for_camera
    return {"role": folder.name, "depth_uncertainty": for_camera(meta), "image": cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "depth": raw * scale,
            "K": K, "T": T, "masks": {},
            "capture_key": (str(packet["camera_serial"]), str(packet.get("frame_sequence")), str(packet.get("calibration_id")))}


def project(view, points):
    """Return fractional xy and optical depth for platform-frame XYZ in metres."""
    transform = view["T"]
    xyz = (points - transform[:3, 3]) @ transform[:3, :3]
    uvw = xyz @ view["K"].T
    uv = np.full((len(xyz), 2), np.nan)
    np.divide(uvw[:, :2], xyz[:, 2:], out=uv, where=xyz[:, 2:] > 0)
    return uv, xyz[:, 2]


def deproject(mask, depth_m, K):
    """Return integer xy pixels and their camera-frame XYZ in metres for valid aligned depth."""
    v, u = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0))
    xy = np.column_stack((u, v))
    return xy, deproject_pixels(xy, depth_m[v, u], K)


def check_other_wrist(points, view, mask, tolerance):
    """Compare platform points with observed optical Z at the nearest projected pixel.

    Returns a per-source-point acceptance mask and counts for each amount of available
    evidence. A negative depth residual can also be an occlusion by a nearer surface.
    """
    uv, z = project(view, points)
    h, w = mask.shape
    inside = (z > 0) & (uv[:, 0] >= -0.5) & (uv[:, 0] < w - 0.5)
    inside &= (uv[:, 1] >= -0.5) & (uv[:, 1] < h - 0.5)
    ids = np.flatnonzero(inside)
    u, v = np.floor(uv[ids] + 0.5).astype(np.int64).T
    in_mask = mask[v, u]
    observed = view["depth"][v, u]
    valid = in_mask & np.isfinite(observed) & (observed > 0)
    residual = observed[valid] - z[ids[valid]]
    accept = np.zeros(len(points), dtype=bool)
    accept[ids[valid]] = np.abs(residual) <= tolerance
    return accept, {"in_frame": len(ids), "in_mask": int(in_mask.sum()),
                    "with_depth": int(valid.sum()), "agree": int(accept.sum()),
                    "median_observed_minus_projected_mm": round(float(np.median(residual) * 1000), 1)
                    if len(residual) else None}


def cross_view_mm(clouds):
    """Symmetric nearest-surface distances, indicative of visibility as well as alignment."""
    left, right = clouds
    if not len(left) or not len(right):
        return None
    distances = np.concatenate((cKDTree(left).query(right)[0], cKDTree(right).query(left)[0]))
    return np.round(np.percentile(distances, [50, 90]) * 1000, 1).tolist()
