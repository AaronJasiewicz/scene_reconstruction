"""Visible part, physical instance and scene-level reconstruction alternatives."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import math
import numpy as np

# Candidate-local numerical and geometry backend failures. I/O and programming errors propagate.
NUMERICAL_ERRORS = (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError)


class WorkerPool(ThreadPoolExecutor):
    """Pass the submitting run's settings and calibration context to every numerical job."""
    def submit(self, fn, /, *args, **kwargs):
        return super().submit(copy_context().run, fn, *args, **kwargs)


def failure_note(exc):
    return f"{type(exc).__name__}: {exc}"


BRIDGE_SELECTION = "owner_continuity_then_reward"


PART = ("silhouette", "registered_depth", "raw_band", "raw_components", "ellipsoid", "axial")
OBJECT = ("identity", "mask", "appearance", "metric", "boundary", "joint")
SCENE = ("visible", "raw_interior", "silhouette_interior", "thin_join", "section_join",
         "routed_join", "raw_and_join", "hull_and_join", "whole_mask", "whole_band", "whole_join", "whole_occlusion_join", "whole_body")


def validate_policy(cfg):
    trial = getattr(cfg, "assembly_repair", None)
    if trial is not None:
        if type(trial.enabled) is not bool:
            raise ValueError("assembly_repair.enabled must be a boolean")
        methods = trial.strategies
        if not methods or len(set(methods)) != len(methods) or set(methods) - {"anchored_extent", "interface_pose"}:
            raise ValueError("Choose distinct supported assembly repair strategies")
        if (type(trial.max_objective_calls) is not int or trial.max_objective_calls < 1 or
                not math.isfinite(trial.worker_timeout_s) or trial.worker_timeout_s <= 0):
            raise ValueError("Invalid assembly repair budget")
        weights = list(trial.loss_weights.values())
        if not any(weights) or not all(math.isfinite(v) and v >= 0 for v in weights):
            raise ValueError("Expected finite nonnegative repair weights with a positive sum")
    if type(cfg.compare_retained_exterior) is not bool:
        raise ValueError("compare_retained_exterior must be a boolean")
    if not math.isfinite(cfg.exterior_boundary_weight) or cfg.exterior_boundary_weight < 0:
        raise ValueError("exterior_boundary_weight must be finite and nonnegative")
    for workers, methods in ((cfg.part_workers, PART), (cfg.object_workers, OBJECT),
                             (cfg.scene_workers, SCENE)):
        if not workers or len(set(workers)) != len(workers) or set(workers) - set(methods):
            raise ValueError(f"Unknown, empty or repeated hierarchical worker in {workers}")
    if "visible" not in cfg.scene_workers or "identity" not in cfg.object_workers:
        raise ValueError("Keep the visible-only scene and the original association as reference candidates")
    if cfg.retain_parts is not None and (type(cfg.retain_parts) is not int or cfg.retain_parts < 1):
        raise ValueError("retain_parts is an optional positive integer search budget")
    if min(cfg.partition_states, cfg.max_rounds) < 1 or cfg.grid_axis_budget < 2:
        raise ValueError("Hierarchical search budgets must be positive")
    if cfg.max_rounds not in (1, 2):
        raise ValueError("Choose one initial round or one additional local-mask refinement round")
    if cfg.crop_context_fraction < 0:
        raise ValueError("Crop context cannot be negative")
    bridge = cfg.wrap_bridge
    if type(bridge["enabled"]) is not bool or not all(math.isfinite(bridge[k]) and bridge[k]>0
            for k in ("alpha_pitches","offset_pitches","worker_timeout_s")):
        raise ValueError("The bridge worker requires a boolean switch and finite positive scales and time limit")
    if not math.isfinite(bridge.opening_weight) or bridge.opening_weight < 0:
        raise ValueError("Bridge opening weight must be finite and nonnegative")
    for weights in (cfg.part_reward, cfg.object_reward, cfg.scene_reward):
        if min(weights.values()) < 0 or not sum(weights.values()):
            raise ValueError("Rewards need nonnegative weights and a positive sum")


def reward(terms, weights):
    """Weighted mean of dimensionless costs; larger rewards are better."""
    if terms.keys() != weights.keys():
        raise ValueError(f"Reward terms and configured weights disagree: {list(terms)}")
    if not all(math.isfinite(v) for v in terms.values()):
        raise ValueError("Nonfinite candidate cost")
    return -float(sum(weights[k]*v for k, v in terms.items()) / sum(weights.values()))
