"""Per-instance, native-resolution wrist evidence for rigid composition and hidden joins."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt
from wrist_reconstruction.observation.occlusion import reliable_depth
from wrist_reconstruction.observation.visibility import WristVisibility, projected_pixels
from wrist_reconstruction.rgbd import deproject, transform_points
from wrist_reconstruction.settings import settings


@dataclass
class WristEvidence:
    view: dict
    mask: np.ndarray
    distance: np.ndarray
    interior: np.ndarray
    other: np.ndarray
    foreground: np.ndarray
    stable_target: np.ndarray
    corroborated: np.ndarray
    floor: np.ndarray
    band: float
    z_band: np.ndarray
    contour: object = None
    boundary_weight: float = 0.

    @classmethod
    def from_view(cls, view, name, margin):
        raw = view["depth"]
        mask = view["masks"][name]
        foreign = view.get("occlusions", {}).get(name, np.zeros_like(mask)).copy()
        for key, pixels in view["masks"].items():
            if key != name:
                foreign |= pixels
        foreign &= ~mask
        gap = margin["depth_margin_mm"] / 1000
        # A metre per pixel depends on range and optics. Use it as the minimum
        # resolvable local interval when the supplied axial margin is zero.
        fallback = np.maximum(gap, raw / min(view["K"][0, 0], view["K"][1, 1]))
        uncertainty = view.get("depth_uncertainty")
        band_z = fallback if uncertainty is None else np.maximum(fallback, uncertainty.agreement(raw, gap))
        cfg = settings().observation
        def stable(region):
            return reliable_depth(region, raw, band_z, width=cfg.occluder_support_window_px,
                                  min_votes=cfg.occluder_support_min_votes)
        floor = WristVisibility.prepare(view, margin["margin_px"], gap).depth_floor
        return cls(view, mask, distance_transform_edt(~mask), distance_transform_edt(mask), foreign, stable(foreign),
                   stable(mask), np.zeros_like(mask), floor, margin["margin_px"], band_z)

    def rays(self, z, y, x):
        """Mutually exclusive measured flags. A target mask overrides apparent background depth."""
        raw = self.view["depth"][y, x]
        dz = z - raw
        tol = self.z_band[y, x]
        covered = self.mask[y, x]
        foreign = self.foreground[y, x]
        hidden = foreign & (dz > tol)
        material = foreign & (np.abs(dz) <= tol)
        free = ~covered & (self.distance[y, x] > self.band) & (self.floor[y, x] > z + tol)
        return covered, hidden, material, free

    def grade(self, front, details=False):
        """Score the complete projection, keeping measured conflict separate from missing raw depth."""
        y, x = np.where(np.isfinite(front))
        covered, hidden, foreign, free = self.rays(front[y, x], y, x)
        visible = np.isfinite(front)
        visible[y[hidden], x[hidden]] = False
        area = int(self.mask.sum())
        both = int(covered.sum())
        union = int(visible.sum()) + area - both
        unsupported = ~covered & ~hidden
        excess = unsupported & (self.distance[y, x] > self.band)
        checked = self.corroborated[y, x]
        # Robust optical-Z disagreement is bounded and counts only independently
        # corroborated samples. Missing raw depth costs zero, never a positive vote.
        relative = np.full(len(x), np.inf)
        np.divide(np.abs(front[y,x]-self.view["depth"][y,x]), self.z_band[y,x],
                  out=relative, where=self.z_band[y,x] > 0)
        depth_cost = float(np.minimum(relative[checked], 1.).sum()) / area
        row = dict(iou=both / union, intersection_px=both, union_px=union,
                    visible_px=int(visible.sum()), missing_px=area-both,
                    excess_px=int(excess.sum()), visible_exterior_px=int((excess & ~(self.other[y,x] & ~self.foreground[y,x])).sum()), free_space_px=int(free.sum()),
                    foreign_surface_px=int(foreign.sum()), hidden_px=int(hidden.sum()),
                    unordered_foreign_px=int((unsupported & self.other[y, x] & ~self.foreground[y, x]).sum()),
                    agreeing_raw_px=int((checked & (relative <= 1.)).sum()),
                    corroborated_raw_px=int(self.corroborated.sum()), mask_px=area,
                    depth_loss=depth_cost + np.count_nonzero(self.corroborated & ~visible) / area)
        if self.contour is not None:
            fraction = self.contour.unsupported_fraction(visible, np.isfinite(front) & ~visible)
            row["unsupported_contour"] = fraction
            row["structure_cost"] = self.boundary_weight * fraction if fraction is not None else 0.
        if not details:
            return row,visible
        def image(values):
            result = np.zeros_like(visible)
            result[y[values],x[values]] = True
            return result
        maps = {"raw":image(checked & (relative<=1.)), "hidden":image(hidden),
                "conflict":image(free|foreign), "unordered":image(unsupported & self.other[y,x] & ~self.foreground[y,x])}
        return row,visible,maps


def prepare_evidence(views, name, margins, *, boundary_weight=None, registration_px=None):
    eyes = {s: WristEvidence.from_view(v, name, margins[s]) for s, v in views.items()
            if name in v["masks"] and v["masks"][name].any()}
    if boundary_weight is not None:
        from wrist_reconstruction.coverage.contours import ObservedContour
        for side, eye in eyes.items():
            eye.contour = ObservedContour(eye.mask, eye.view["K"], (registration_px or {}).get(side))
            eye.boundary_weight = boundary_weight
    from itertools import permutations
    for first, second in permutations(eyes.values(), 2):
        xy, cam = deproject(first.stable_target, first.view["depth"], first.view["K"])
        xyz = transform_points(cam, first.view["T"])
        idx, x, y, z = projected_pixels(second.view, xyz)
        sx, sy = xy[idx].T
        uncertainty = np.hypot(first.z_band[sy, sx], second.z_band[y, x])
        agrees = second.stable_target[y, x] & (np.abs(second.view["depth"][y, x] - z) <= uncertainty)
        first.corroborated[sy[agrees], sx[agrees]] = True
    return eyes


def loss(scores, cfg):
    """Dimensionless native-mask error plus verified conflicts and local raw-depth disagreement."""
    per_eye = []
    for row in scores.values():
        area = row["mask_px"]
        per_eye.append((row["missing_px"] + row["excess_px"]
                        + cfg.conflict_weight * (row["free_space_px"] + row["foreign_surface_px"])) / area
                       + cfg.depth_weight * row["depth_loss"] + row.get("structure_cost", 0.))
    return float(np.mean(per_eye))


def material_fronts(views, surface, *, first_faces=None):
    """First triangle intersection in metres on original camera rays for one material mesh."""
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
    from wrist_reconstruction.material.evidence import first_hits
    from wrist_reconstruction.material.shell import as_poly
    from wrist_reconstruction.raster import projected_front_depth
    locator = vtkStaticCellLocator()
    locator.SetDataSet(as_poly(surface))
    locator.BuildLocator()
    depths = {}
    for side, view in views.items():
        front = projected_front_depth(view, surface)
        # Use the pixel-centre intersection consistently for silhouette and optical depth.
        footprint = np.isfinite(front)
        yy, xx = np.where(footprint)
        ids = np.empty(len(xx), np.int64) if first_faces is not None else None
        hits = first_hits(locator, surface, view, np.column_stack((xx, yy)), face_ids=ids)
        if first_faces is not None:
            first_faces[side] = np.full(front.shape, -1, np.int64)
            first_faces[side][yy, xx] = ids
        front[yy, xx] = hits
        depths[side] = front
    return depths


def grade_surface(eyes, surface, *, details=False):
    """Raster coverage plus perspective-correct optical Z on measured and foreign rays."""
    fronts = material_fronts({s:e.view for s,e in eyes.items()}, surface)
    scores, visible, maps = {}, {}, {}
    for side, eye in eyes.items():
        result = eye.grade(fronts[side], details)
        scores[side], visible[side] = result[:2]
        if details:
            maps[side] = result[2]
    return (scores, visible, maps) if details else (scores, visible)


def preserves_support(eyes, before, after, before_maps, after_maps):
    for side, eye in eyes.items():
        # A confirmed stereo surface ray is spatially indexed. An improvement
        # on another part of the object cannot compensate for losing this ray.
        if (before_maps[side]["raw"] & ~after_maps[side]["raw"]).any():
            return False
        lost = before[side] & eye.mask & ~after[side]
        if lost.any() and (not after[side].any() or
                           np.any(distance_transform_edt(~after[side])[lost] > eye.band)):
            return False
    return True


def vertex_evidence(eyes, surface, sides):
    """Two uint8 ray-evidence codes per exported vertex, in the unmodified PLY vertex order."""
    result = np.zeros((len(surface.points),len(sides)), np.uint8)
    for col,side in enumerate(sides):
        if side not in eyes:
            continue
        eye = eyes[side]
        idx,x,y,z = projected_pixels(eye.view,surface.points)
        mask,hidden,foreign,free = eye.rays(z,y,x)
        agrees = eye.stable_target[y,x] & (np.abs(z-eye.view["depth"][y,x]) <= eye.z_band[y,x])
        ordered = (np.ones(len(z),bool), mask, agrees, agrees & eye.corroborated[y,x],
                   hidden, foreign, free, eye.other[y,x] & ~eye.foreground[y,x])
        for bit,flag in enumerate(ordered):
            result[idx[flag],col] |= np.uint8(1 << bit)
    return result


EVIDENCE_BITS = ("in_frame","target_mask","local_raw_agreement","stereo_raw_agreement",
                 "behind_foreign","foreign_surface","verified_free","unordered_foreign")
