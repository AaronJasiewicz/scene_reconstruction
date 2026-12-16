"""Deproject the wrist masks and build organized metric observations."""
from contextlib import nullcontext
from itertools import permutations
import cv2
import numpy as np
from wrist_reconstruction.rgbd import transform_points, check_other_wrist, cross_view_mm, deproject, load_view
from wrist_reconstruction.observation.pcl import reconstruct
from wrist_reconstruction.surfaces import Observation
from wrist_reconstruction.observation.visibility import CONFLICT
from wrist_reconstruction.capture import camera_roles, CAMERAS


def load_segmented_views(capture, transforms, prompts, predictor=None, saved_masks=None):
    """Load a frozen stereo pair with the original instance masks or recompute them from its prompts."""
    if saved_masks is None:
        from wrist_reconstruction.observation.mobilesam import segment_view
    views = {}
    with (np.load(saved_masks, allow_pickle=False) if saved_masks else nullcontext()) as masks:
        for side in camera_roles(transforms):
            view = views[side] = load_view(capture / side, transforms[side])
            selected = {name: p[side] for name, p in prompts.items() if side in p}
            view["occlusions"] = {}
            for name, prompt in selected.items():
                key = f"occlusion/{side}/{name}"
                if masks is not None and key in masks:
                    foreground = masks[key]
                    if foreground.dtype != bool or foreground.shape != view["depth"].shape:
                        raise ValueError(f"Invalid cached foreground mask for {side}/{name}")
                    view["occlusions"][name] = foreground
                elif "occlusion_mask" in prompt:
                    path = capture / side / prompt["occlusion_mask"]
                    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if mask is None or mask.shape != view["depth"].shape:
                        raise ValueError(f"Occlusion mask must match the frozen camera image: {path}")
                    view["occlusions"][name] = mask != 0
            if masks is None:
                view["masks"] = segment_view(predictor, view["image"], selected)
            else:
                if tuple(masks[f"{side}/capture_key"].tolist()) != view["capture_key"]:
                    raise ValueError(f"Mask archive does not match the frozen {side} frame")
                view["masks"] = {name: masks[f"{side}/{name}"] for name in selected}
                for name, mask in view["masks"].items():
                    if mask.dtype != bool or mask.shape != view["depth"].shape or not mask.any():
                        raise ValueError(f"Invalid saved mask for {side}/{name}")
    return views


def save_masks(path, views):
    """Store the exact boolean instance masks with their wrist capture identities for numerical replay."""
    arrays = {f"{side}/{name}": mask for side, view in views.items() for name, mask in view["masks"].items()}
    arrays.update({f"occlusion/{side}/{name}": mask for side, view in views.items()
                   for name, mask in view.get("occlusions",{}).items()})
    arrays.update({f"{side}/capture_key": view["capture_key"] for side, view in views.items()})
    np.savez_compressed(path, **arrays)


def observe(views, prompts, correct=None, corrected_entities=(), exclude_target_priors=False, visibility=None):
    """Deproject each final depth image and optionally test its samples against the opposite raw wrist."""
    samples = {name: {} for name in prompts}
    details = {name: {} for name in prompts}
    for side in views:
        i = CAMERAS.index(side)
        view = views[side]
        targets = set(view["masks"]).intersection(corrected_entities)
        if targets:
            prior = view["depth"].copy()
            if exclude_target_priors:
                for name in targets:
                    prior[view["masks"][name]] = 0
            refined = correct(view["image"], prior)
        for name, mask in view["masks"].items():
            raw = view["depth"]
            record = details[name][side] = {"mask_px": int(mask.sum()),
                                            "valid_depth_px": int(np.count_nonzero(mask & (raw > 0)))}
            xy, xyz = deproject(mask, refined if name in targets else raw, view["K"])
            if name in targets:
                record["estimated_depth_px"] = len(xy)
            points = transform_points(xyz, view["T"])
            if visibility:
                evidence = {s:check.classify(points, name) for s,check in visibility.items()
                            if s != side and name in views[s]["masks"]}
                record["visibility"] = {s:e.counts() for s,e in evidence.items()}
                keep = np.ones(len(points), bool)
                for e in evidence.values():
                    keep &= e.code != CONFLICT
                xy, xyz, points = xy[keep], xyz[keep], points[keep]
            samples[name][side] = Observation(i, mask.shape, xy, xyz, points, np.zeros(len(xy), bool))
    return samples, details


def reconstruct_objects(samples, views, details, agreement, max_edge):
    """Cross-check wrist depths and triangulate metric samples using the organized PCL mesh."""
    results = {}
    for name, sources in samples.items():
        print(f"Reconstructing {name}", flush=True)
        info = details[name]
        if len(sources) == 2:
            info["cross_view_nearest_p50_p90_mm"] = cross_view_mm([s.platform_xyz for s in sources.values()])
        for side, other in permutations(sources, 2):
            obs = sources[side]
            agrees, counts = check_other_wrist(obs.platform_xyz, views[other], views[other]["masks"][name], agreement)
            obs.agrees |= agrees
            info[side].setdefault("in_other_views", {})[other] = counts
        mesh = reconstruct(list(sources.values()), max_edge=max_edge)
        results[name] = mesh
        info["pcl"] = {"triangles": len(mesh.faces)}
        if mesh.checked is not None:
            info["pcl"]["cross_checked"] = int(mesh.checked.sum())
    return results
