"""Classify a source vertex using an independent wrist's mask and measured optical depth."""
from dataclasses import dataclass
from typing import NamedTuple
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from wrist_reconstruction.settings import settings
from wrist_reconstruction.rgbd import deproject, project, transform_points


from wrist_reconstruction.capture import WRISTS as SIDES


LABELS = ("unobserved", "in_mask", "mask_margin_or_hole", "possible_occluder",
          "nearer_return", "depth_unresolved", "free_space_conflict")


UNOBSERVED, IN_MASK, MARGIN, OCCLUDER, NEARER, UNRESOLVED, CONFLICT = range(len(LABELS))


def projected_pixels(view, points):
    """Return in-frame source indices, nearest rectified pixels and positive optical Z in metres."""
    with np.errstate(invalid="ignore", over="ignore"):
        uv, z = project(view, points)
    h, w = view["depth"].shape
    inside = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 0)
    inside &= (uv[:, 0] >= -.5) & (uv[:, 0] < w - .5) & (uv[:, 1] >= -.5) & (uv[:, 1] < h - .5)
    ids = np.flatnonzero(inside)
    x, y = np.floor(uv[ids] + .5).astype(np.intp).T
    return ids, x, y, z[ids]


class Evidence(NamedTuple):
    """One code and two continuous residuals per input point. Unobservable residuals are NaN."""
    code: np.ndarray
    exterior_px: np.ndarray
    footprint_gap_mm: np.ndarray

    def counts(self):
        return dict(zip(LABELS, np.bincount(self.code, minlength=len(LABELS)).tolist()))


@dataclass
class WristVisibility:
    """Cache the minimum raw optical Z over the pixel-registration uncertainty of one camera."""
    view: dict
    margin_px: float
    gap_m: float
    depth_floor: np.ndarray

    @classmethod
    def prepare(cls, view, margin_px, gap_m):
        if not np.isfinite([margin_px, gap_m]).all() or min(margin_px, gap_m) < 0:
            raise ValueError("Visibility margins must be finite and nonnegative")
        depth = view["depth"]
        raw = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float64)
        # Every plausible pixel must return a farther surface. Missing/off-image samples veto removal.
        radius = int(np.floor(margin_px))
        if 2 * radius + 1 > min(raw.shape):
            floor = np.zeros_like(raw)
        else:
            dy, dx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
            disk = (dx * dx + dy * dy <= margin_px ** 2).astype(np.uint8)
            floor = cv2.erode(raw, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return cls(view, margin_px, gap_m, floor)

    def classify(self, points, name):
        """Reject only points outside all protected silhouettes with a measured free sightline."""
        code = np.full(len(points), UNOBSERVED, np.uint8)
        exterior = np.full(len(points), np.nan, np.float32)
        gap = np.full(len(points), np.nan, np.float32)
        masks = self.view["masks"]
        if name not in masks or not len(points):
            return Evidence(code, exterior, gap)
        ids, x, y, z = projected_pixels(self.view, points)
        target = masks[name]
        outside = distance_transform_edt(~binary_fill_holes(target))[y, x]
        exterior[ids] = outside
        other_mask = self.view.get("occlusions", {}).get(name, np.zeros_like(target)).copy()
        for other, mask in masks.items():
            if other != name:
                other_mask |= binary_fill_holes(mask)
        possible_occluder = np.zeros(len(ids), bool)
        if other_mask.any():
            possible_occluder = distance_transform_edt(~other_mask)[y, x] <= self.margin_px

        floor = self.depth_floor[y, x]
        gap_m = np.where(floor > 0, floor - z, np.nan)
        gap[ids] = gap_m * 1000
        raw = self.view["depth"][y, x]
        near = np.isfinite(raw) & (raw > 0) & (raw < z - self.gap_m)
        labels = np.full(len(ids), UNRESOLVED, np.uint8)
        labels[possible_occluder] = OCCLUDER
        labels[outside <= self.margin_px] = MARGIN
        labels[target[y, x]] = IN_MASK
        labels[near] = NEARER
        labels[(outside > self.margin_px) & ~possible_occluder & ~near & (gap_m > self.gap_m)] = CONFLICT
        code[ids] = labels
        return Evidence(code, exterior, gap)


def prepare_checks(views, margins):
    """Use the same per-destination uncertainty footprint for every source entity."""
    return {side: WristVisibility.prepare(view, margins[side]["margin_px"], margins[side]["depth_margin_mm"] / 1000)
            for side, view in views.items()}


def registration_margins(views, controls, task_id, context_id, *, centered=False):
    """Measure absolute checkerboard offsets or their scatter about the median XY displacement."""
    report = {}
    if (str(controls["task_id"]), str(controls["context_id"])) != (task_id, context_id):
        raise ValueError("Visibility controls belong to a different capture")
    for side, view in views.items():
        if tuple(controls[f"{side}/capture_key"].tolist()) != view["capture_key"]:
            raise ValueError(f"Visibility controls do not match the frozen {side} frame")
        observed = controls[f"{side}/observed_xy"]
        predicted = controls[f"{side}/projected_xy"]
        if (observed.ndim != 2 or observed.shape[1] != 2 or not len(observed)
                or predicted.shape != observed.shape or not np.isfinite([observed, predicted]).all()):
            raise ValueError(f"Invalid paired registration controls for {side}")
        displacement = predicted.astype(float) - observed
        errors = np.linalg.norm(displacement, axis=1)
        maximum = float(errors.max())
        stats = {"board_corners": len(displacement), "max_corner_error_px": round(maximum, 3)}
        if centered:
            if len(displacement) < 2:
                raise ValueError(f"Need multiple paired corners to measure scatter for {side}")
            median = np.median(displacement, axis=0)
            errors = np.linalg.norm(displacement - median, axis=1)
            maximum = float(errors.max())
            stats.update(median_displacement_xy_px=np.round(median, 3).tolist(),
                         max_centered_error_px=round(maximum, 3))
        stats["margin_px"] = int(np.ceil(np.percentile(errors, settings().observation.registration_error_percentile)))
        report[side] = stats
    return report


def measured_margins(views, path, task_id, context_id):
    """Derive per-destination pixel and axial margins from paired corners and a common bare surface."""
    regions = {}
    with np.load(path, allow_pickle=False) as controls:
        report = registration_margins(views, controls, task_id, context_id)
        for side, view in views.items():
            margin = report[side]["margin_px"]
            region = np.zeros(view["depth"].shape, np.uint8)
            polygon = controls[f"{side}/surface_polygon_xy"]
            h, w = region.shape
            if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                    or not np.issubdtype(polygon.dtype, np.integer)
                    or not np.all((polygon >= 0) & (polygon < [w, h]))):
                raise ValueError(f"Invalid control surface polygon for {side}")
            cv2.fillPoly(region, [polygon.astype(np.int32)], 1)
            foreground = np.zeros_like(region, dtype=bool)
            for mask in (*view["masks"].values(), *view.get("occlusions", {}).values()):
                foreground |= binary_fill_holes(mask)
            regions[side] = region.astype(bool)
            if foreground.any():
                regions[side] &= distance_transform_edt(~foreground) > margin
    from itertools import permutations
    residuals = {s: [] for s in views}
    for side, other in permutations(views, 2):
        view, dest = views[side], views[other]
        _, xyz = deproject(regions[side], view["depth"], view["K"])
        _, x, y, z = projected_pixels(dest, transform_points(xyz, view["T"]))
        measured = dest["depth"][y, x]
        valid = regions[other][y, x] & np.isfinite(measured) & (measured > 0)
        if valid.any():
            residuals[other].append(np.abs(measured[valid] - z[valid]) * 1000)
    for other, measurements in residuals.items():
        if not measurements:
            raise ValueError(f"No common control surface measurements projecting into {other}")
        residual = np.concatenate(measurements)
        report[other].update(control_rays=len(residual), median_axial_error_mm=round(float(np.median(residual)), 3),
                             max_axial_error_mm=round(float(residual.max()), 3),
                             depth_margin_mm=int(np.ceil(np.percentile(residual, settings().observation.axial_error_percentile))))
    return report
