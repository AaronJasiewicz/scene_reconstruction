"""Negative-only measured sightlines for a wrist without a target contour."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from wrist_reconstruction.observation.occlusion import reliable_depth
from wrist_reconstruction.observation.visibility import WristVisibility, projected_pixels
from wrist_reconstruction.settings import settings


class Sightline:
    def __init__(self, view, margin):
        self.view = view
        depth = view["depth"]
        gap = margin["depth_margin_mm"] / 1000
        self.tolerance = np.maximum(gap, depth / min(view["K"][0,0], view["K"][1,1]))
        profile = view.get("depth_uncertainty")
        if profile is not None:
            self.tolerance = np.maximum(self.tolerance, profile.agreement(depth, gap))
        self.band = margin["margin_px"]
        self.floor = WristVisibility.prepare(view, self.band, gap).depth_floor
        cfg = settings().observation
        self.support = reliable_depth(np.isfinite(depth) & (depth > 0), depth, self.tolerance,
                                      width=cfg.occluder_support_window_px,
                                      min_votes=cfg.occluder_support_min_votes)
        self.context = {}

    def material_masks(self, owner):
        if owner not in self.context:
            target = self.view["masks"].get(owner)
            protected = (distance_transform_edt(~target) <= self.band if target is not None and target.any()
                         else np.zeros(self.support.shape, bool))
            foreign = self.view.get("occlusions", {}).get(owner, np.zeros_like(protected)).copy()
            for other, mask in self.view["masks"].items():
                if other != owner:
                    foreign |= mask
            # At a foreign edge, registration could put the ray on the background.
            core = (distance_transform_edt(foreign) > self.band) if foreign.any() else foreign
            self.context[owner] = protected, core
        return self.context[owner]

    def classify(self, owner, y, x, z, half_cell=0.):
        protected, foreign = self.material_masks(owner)
        observed = self.support[y,x] & ~protected[y,x]
        tol = self.tolerance[y,x] + half_cell
        free = observed & (self.floor[y,x] > z + tol)
        occupied = observed & foreign[y,x] & (np.abs(self.view["depth"][y,x] - z) <= self.tolerance[y,x])
        return free, occupied, observed


def prepare_sightlines(views, margins):
    return {s:Sightline(view, margins[s]) for s,view in views.items()}


def conflicts(checks, localized, owner, xyz, pitch):
    veto = np.zeros(len(xyz), bool)
    for side, check in checks.items():
        if side in localized:
            continue
        idx,x,y,z = projected_pixels(check.view, xyz)
        free, occupied, _ = check.classify(owner, y, x, z, pitch/2)
        veto[idx] |= free | occupied
    return veto
