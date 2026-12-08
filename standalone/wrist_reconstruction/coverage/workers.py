"""Fit raw-support alternatives in isolated CPU workers and select exterior meshes by native-mask IoU."""
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.coverage.review import CoverageReview
from wrist_reconstruction.coverage.hypotheses import ShapePool, winning_report
from wrist_reconstruction.exterior.fit import fit
from wrist_reconstruction.observation.build import write_raw_support
from wrist_reconstruction.observation.occlusion import OcclusionTrialConstraint
from wrist_reconstruction.observation.samples import load_segmented_views
from wrist_reconstruction.observation.uncertainty import use_depth_profile
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.settings import Group, settings, use_settings
from wrist_reconstruction.surfaces import Surface, load_surfaces, save_surfaces


def masked_views(case, prompts, masks):
    """Reload one frozen image pair using exactly the detections saved by segmentation."""
    scene, capture = case_sources(case)
    with np.load(masks, allow_pickle=False) as archive:
        detected = {name: {s: p for s, p in sides.items() if f"{s}/{name}" in archive}
                    for name, sides in prompts.items()}
    return scene, load_segmented_views(capture, scene["transforms"], detected, saved_masks=masks)


def fit_worker(label, profile, config, case, root, output, prompts, ranks, corrected, margins, landmarks):
    """Read shared PCL and masks, fit one support policy, and return its object reports and elapsed time."""
    start = monotonic()
    with use_settings(Group(config)), use_depth_profile(profile):
        scene, views = masked_views(case, prompts, root / "masks.npz")
        clouds, frame, _ = load_surfaces(root / "candidate_input.npz")
        if frame != scene["frame"]:
            raise ValueError("Shared point cloud is in a different frame")
        counts = write_raw_support(output, scene, prompts, clouds, corrected, views, margins)
        review = CoverageReview(config["coverage"], landmarks)
        pool = ShapePool(config["worker_pool"]["sources"], landmarks)
        report = fit(case, prompts, ranks, root / "masks.npz", output / "observed.npz", output,
                     review=review, backend=label, render=False, collect=pool.collect)
        variants = pool.save(output, frame)
    return report, counts, round(monotonic()-start, 3), variants


def score_mask(mask, footprint):
    """Count exact native-pixel intersection and union; the mask remains at its original resolution."""
    intersection = int(np.count_nonzero(mask & footprint))
    union = int(np.count_nonzero(mask | footprint))
    return {"intersection_px": intersection, "union_px": union, "iou": intersection / union}


def worker_order(scores):
    """Sort both wrists' IoU by mean and worst view, preserving input order on ties."""
    def score(label):
        ious = [scores[label][side]["iou"] for side in SIDES]
        return sum(ious) / len(ious), min(ious)
    return sorted((label for label, row in scores.items() if row is not None), key=score, reverse=True)


def select_worker(scores):
    return next(iter(worker_order(scores)), None)


def select_material(row, build):
    """Test distinct already-fitted candidates in score order until their material is admissible."""
    rejected = row["topology_rejections"] = {}
    row["winner"] = None
    for label in worker_order(row["scores"]):
        if label in row["identical_meshes"]:
            continue
        try:
            result = build(label)
        except ValueError as exc:
            rejected[label] = str(exc)
            continue
        row["winner"] = label
        return result
    return None


def score_objects(views, candidates, names, workers=1):
    """Project candidates in parallel against the same immutable masks and observed occlusion evidence."""
    cfg = settings()
    decisions, overlays = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in names:
            scores = {label: None for label in candidates}
            panels = {}
            representatives = {}
            duplicates = {}
            for label, meshes in candidates.items():
                mesh = meshes.get(name)
                if mesh is None or not len(mesh.faces):
                    continue
                duplicate = next((other for other, ref in representatives.items()
                                  if np.array_equal(ref.points, mesh.points) and np.array_equal(ref.faces, mesh.faces)), None)
                if duplicate is None:
                    representatives[label] = mesh
                else:
                    duplicates[label] = duplicate
            if all(name in views[side]["masks"] for side in SIDES):
                for side in SIDES:
                    view = views[side]
                    mask = view["masks"][name]
                    ordering = OcclusionTrialConstraint.prepare(
                        view, name, 0., cfg.fit.occluder_gap_mm / 1000, "depth",
                        foreground_agreement=cfg.observation.occluder_support_agreement_mm / 1000)
                    jobs = {label: pool.submit(projected_front_depth, view, mesh) for label, mesh in representatives.items()}
                    panels[side] = {}
                    for label, job in jobs.items():
                        front = job.result()
                        visible = np.isfinite(front)
                        if ordering.occluder is not None:
                            visible &= ~((ordering.occluder > 0) & (front > ordering.foreground_depth + ordering.depth_margin_m))
                        if scores[label] is None:
                            scores[label] = {}
                        scores[label][side] = score_mask(mask, visible)
                        panels[side][label] = visible
                for label, original in duplicates.items():
                    scores[label] = scores[original]
            decisions[name] = {"winner": select_worker(scores), "scores": scores, "identical_meshes": duplicates}
            overlays[name] = panels
    return decisions, overlays


def score_material(case, root, prompts, selection):
    """Report the final material's projected overlap after hollowing or contact refinement."""
    materials, _, _ = load_surfaces(root / "topology" / "selected.npz")
    exteriors, _, _ = load_surfaces(root / "selected.npz")
    _, views = masked_views(case, prompts, root / "masks.npz")
    changed = {}
    for name in prompts:
        row = selection["objects"][name]
        previous, current = exteriors.get(name), materials.get(name)
        if previous is not None and current is not None and np.array_equal(previous.faces, current.faces) and np.array_equal(previous.points, current.points):
            row["final_material"] = row["scores"][row["winner"]]
        elif current is not None:
            changed[name] = current
        else:
            row["final_material"] = None
    if changed:
        scores, _ = score_objects(views, {"material": changed}, changed)
        for name, result in scores.items():
            selection["objects"][name]["final_material"] = result["scores"]["material"]


def ranked_fit(case, root, prompts, ranks, corrected, landmarks, observations, profile, workers, prepared):
    """Compare fixed and calibrated evidence, merge chosen observations and meshes, then render once."""
    from wrist_reconstruction.render.meshes import write_mesh_views
    from wrist_reconstruction.render.overlays import write_overlay
    from wrist_reconstruction.render.worker_scores import write_score_panels
    config = settings().as_dict()
    configs = {label: (profile if label == "calibrated" else None) for label in config["worker_pool"]["depth_support"]}
    masks = root / "masks.npz"
    with TemporaryDirectory(dir=root.parent, prefix="fit-workers-") as temp:
        outputs = {label: Path(temp) / label for label in configs}
        # Spawn avoids inheriting live PyTorch/OpenMP state from shared RGB-D inference.
        with ProcessPoolExecutor(max_workers=min(workers, len(configs)), mp_context=get_context("spawn")) as pool:
            jobs = {label: pool.submit(fit_worker, label, model, config, case, root, outputs[label], prompts, ranks,
                                       corrected, observations["visibility_margins"], landmarks)
                    for label, model in configs.items()}
            results = {label: job.result() for label, job in jobs.items()}
        scene, views = masked_views(case, prompts, masks)
        candidates, origins, records = {}, {}, {}
        # Put the reviewed candidate first on an exact tie when it is first in the profile.
        for method in config["worker_pool"]["sources"]:
            for policy, out in outputs.items():
                variants = results[policy][3]
                if method == "reviewed":
                    key = f"{policy}/reviewed"
                    candidates[key] = load_surfaces(out / "selected.npz")[0]
                    origins[key] = policy
                    continue
                for strategy, (path, data) in variants.items():
                    if strategy.split("/")[0] == method:
                        key = f"{policy}/{strategy}"
                        candidates[key] = load_surfaces(path)[0]
                        origins[key], records[key] = policy, data
        observed = {label: load_surfaces(out / "observed.npz")[0] for label, out in outputs.items()}
        decisions, panels = score_objects(views, candidates, prompts, workers)
        selected, samples, objects, alternatives = {}, {}, {}, {}
        from wrist_reconstruction.material.admission import construct_material
        from wrist_reconstruction.material.workflow import topology_specs
        specs, _ = topology_specs(case, json.loads((root / "semantics.json").read_text()))
        policy = {k: v for k, v in settings().topology.items() if v is not None}
        priors = {}
        for name, row in decisions.items():
            spec = specs.get(name, {})
            if spec.get("type") not in ("solid", "hollow"):
                spec = {"type": "solid"}  # Historical capture without a binary annotation.
            prepared[name] = select_material(row, lambda key: construct_material(
                candidates[key][name], spec, views, policy))
            label = row["winner"]
            # The first available evidence policy feeds the original occupancy fallback.
            evidence = origins[label] if label else next(iter(configs))
            report, counts, _, variants = results[evidence]
            objects[name] = report["objects"][name]
            if label:
                selected[name] = candidates[label][name]
            if label in records:
                with use_depth_profile(configs[evidence]):
                    _, own_views = masked_views(case, prompts, masks)
                    objects[name] = winning_report(name, records[label][name], selected[name], objects[name], own_views)
            samples[name] = observed[evidence][name]
            observations["raw_support"][name] = counts[name]
            options = dict(report.get("alternative_fits", {}).get(name, {}))
            reviewed = report["objects"][name]
            if label in records and "xyz_radius_m" in reviewed:
                options[reviewed["family"]] = reviewed["xyz_radius_m"]
            options.pop(objects[name].get("family"), None)
            if options:
                alternatives[name] = options
            if config["fit"]["completion_prior_weight"]:
                with np.load(outputs[evidence] / "completion_priors.npz", allow_pickle=False) as archive:
                    names = archive["entities"].tolist()
                    if name in names:
                        priors[name] = archive[str(names.index(name))]
        if config["fit"]["completion_prior_weight"]:
            np.savez_compressed(root / "completion_priors.npz", entities=np.asarray(list(priors), dtype=str),
                                **{str(i): p for i, p in enumerate(priors.values())})
        save_surfaces(root / "selected.npz", selected, scene["frame"], "mask_ranked")
        save_surfaces(root / "observed.npz", samples, scene["frame"], "observed")
        (root / "candidate_input.npz").unlink()
        aligned = {name: selected.get(name, Surface.empty()) for name in prompts}
        iou = write_overlay(root / "wrists.png", views, prompts, {"selected": aligned}, outline_masks=True)
        write_score_panels(root / "coverage.png", views, decisions, panels)
        write_mesh_views(root)
        return dict(task=scene["task_id"], context=scene["context_id"], frame=scene["frame"],
                    objects=objects, alternative_fits=alternatives, coverage_policy=config["coverage"], wrist_iou=iou,
                    worker_selection={"metric": "mean_visible_mask_iou", "eligibility": "validated_semantic_topology", "tie_break": "worst_view_then_worker_order",
                                      "order": list(candidates), "concurrency_limit": workers,
                                      "fit_processes": min(workers, len(configs)),
                                      "fit_seconds": {label: data[2] for label, data in results.items()},
                                      "objects": decisions})
