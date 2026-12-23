"""Load a strict E8.1 YAML profile, scope it to a run, and preserve the effective settings."""
import hashlib
import math
import os
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
import yaml


DEFAULT_PATH = Path(__file__).with_name("parameters.yaml")


_UNSET = object()


_ACTIVE = ContextVar("e81_parameters", default=None)


class Group(Mapping):
    """Read-only nested settings, available both by field and mapping key."""
    __slots__ = ("_values",)

    def __init__(self, values):
        self._values = MappingProxyType({key: _freeze(val) for key, val in values.items()})

    def as_dict(self):
        """Return serializable settings for a spawned numerical worker."""
        return _plain(self)

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __getattr__(self, key):
        try:
            return self._values[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _freeze(value):
    if isinstance(value, dict):
        return Group(value)
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


class _Loader(yaml.SafeLoader):
    """Reject duplicate settings instead of silently choosing their last value."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate setting at YAML line {node.start_mark.line + 1}")
        return mapping


def read_yaml(path):
    try:
        with Path(path).open() as stream:
            data = yaml.load(stream, Loader=_Loader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a settings mapping in {path}")
    return data


def _merge(base, value, key="", schema=_UNSET):
    """Check an override against the structure and leaf types of the packaged profile."""
    schema = base if schema is _UNSET else schema
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{key or 'profile'} must be a mapping")
        if key == "observation.depth_overrides":
            return {**base, **value}
        unknown = value.keys() - schema.keys()
        if unknown:
            raise ValueError(f"Unknown setting in {key or 'profile'}: {sorted(map(str, unknown))}")
        return {k: _merge(v, value[k], f"{key}.{k}".strip("."), schema[k]) if k in value else v
                for k, v in base.items()}
    if isinstance(schema, list):
        if not isinstance(value, list) or (not value and key != "coverage.refit_order"):
            raise ValueError(f"{key} requires a nonempty list")
        return [_merge(schema[0], item, key) for item in value]
    if schema is None or type(schema) is float:
        # Historical visibility profiles use null to derive margins from capture controls.
        if value is None and (schema is None or key.startswith("observation.visibility_margins.")):
            return None
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{key} requires a finite number")
        return value
    if type(schema) is not type(value):
        raise ValueError(f"{key} requires {type(schema).__name__}")
    return value


def _validate(cfg):
    from wrist_reconstruction._validation import validate_axes, validate_fit, validate_observation

    pool = cfg.worker_pool
    if type(pool.concurrency) is not int or pool.concurrency < 1:
        raise ValueError("worker_pool.concurrency must be a positive integer")
    for labels, supported in ((pool.sources, {"reviewed", "seed", "fit"}),
                              (pool.contexts, {"scene", "object_only"}),
                              (pool.depth_support, {"fixed", "calibrated"})):
        if not isinstance(labels, tuple) or not labels or len(set(labels)) != len(labels) or set(labels) - supported:
            raise ValueError("worker_pool requires an ordered list of distinct supported choices")
    from wrist_reconstruction.hierarchy import validate_policy
    validate_policy(cfg.hierarchy)
    runtime, sem, sel = cfg.runtime, cfg.semantics, cfg.selection
    if runtime.device not in ("cpu", "cuda") or min(runtime.openblas_threads, runtime.torch_threads) < 1:
        raise ValueError("runtime requires a supported device and positive thread counts")
    if not runtime.cublas_workspace:
        raise ValueError("runtime.cublas_workspace must be set")
    if cfg.recovery.max_extra_registration_bands < 0:
        raise ValueError("Recovery registration bands must be nonnegative")
    if sem.model_catalog not in ("cli", "prefer_bundled"):
        raise ValueError("semantics.model_catalog must be cli or prefer_bundled")
    if not sem.model or sem.timeout_s < 1:
        raise ValueError("semantics requires a model and a positive timeout_s")
    if not 1 <= sem.minimum_families <= sem.maximum_families <= len(sem.enabled_families):
        raise ValueError("semantics family count must fit the enabled shortlist")
    if len(set(sem.enabled_families)) != len(sem.enabled_families) or set(sem.enabled_families) - SUPPORTED_FAMILIES:
        raise ValueError("semantics.enabled_families contains duplicate or unsupported shape families")
    if len(sem.positive_clicks) != 2 or not 1 <= sem.positive_clicks[0] <= sem.positive_clicks[1]:
        raise ValueError("semantics.positive_clicks requires increasing positive minimum and maximum")
    if sem.reasoning_effort not in ("inherit", "low", "medium", "high", "xhigh"):
        raise ValueError("Invalid semantic reasoning effort")
    if sel.seed_wrist_metric not in ("worst", "mean") or not 0 <= sel.depth_percentile <= 100:
        raise ValueError("selection needs a worst/mean wrist metric and a percentile in [0,100]")
    if sel.seed_policy not in ("evidence", "admitted_only", "fit_only"):
        raise ValueError("selection.seed_policy must be evidence, admitted_only, or fit_only")
    if not 0 <= sel.seed_min_iou_gain <= 1 or not sel.seed_min_depth_gain_mm >= 0:
        raise ValueError("Invalid selection gain thresholds")
    if not cfg.observation.sam_encoder or not cfg.observation.priorda_version:
        raise ValueError("Set the observation encoder and PriorDA version")
    if cfg.observation.priorda_alignment not in ("double_global", "local_knn"):
        raise ValueError("Unknown PriorDA alignment method")
    order = cfg.coverage.refit_order
    if cfg.coverage.coverage_band_px < 0 or len(set(order)) != len(order) or set(order) - {"conditioned_e6", "paired_ends", "constrain_rays"}:
        raise ValueError("Invalid coverage band or ordered refit methods")
    if min(cfg.observation.rotation_absolute_tolerance, cfg.fit.seed_axis_projection_floor_px,
           cfg.curved.skeleton_neighbor_slack_px, cfg.axis.collinearity_tolerance_m) < 0:
        raise ValueError("Geometry tolerances must be nonnegative")
    if min(cfg.fit.regularizer_segment_floor_m, cfg.curved.minimum_centerline_length_m, cfg.curved.homogeneous_w_epsilon, cfg.sampling.shell_padding_cells, cfg.sampling.distance_batch_size) <= 0:
        raise ValueError("Numerical floors, padding and batch size must be positive")
    relation = cfg.relations
    if (not relation.admission_scales or relation.admission_scales[0] != 1
        or any(not 0 < scale <= 1 for scale in relation.admission_scales)
        or tuple(sorted(set(relation.admission_scales), reverse=True)) != relation.admission_scales):
        raise ValueError("Admission scales must start at one and strictly decrease")
    if len(relation.up_axis) != 3 or not math.isclose(sum(v*v for v in relation.up_axis), 1.):
        raise ValueError("relations.up_axis must be a unit direction in the scene frame")
    if (len(relation.contact_search_band) != 2 or not 0 <= relation.contact_search_band[0] < relation.contact_search_band[1] <= 1
        or any(weight <= 0 for weight in relation.proposal_contact_weights)):
        raise ValueError("Invalid relation search band or contact weights")
    if not (0 < relation.support_normal_min_z <= 1 and 0 < relation.site_separation_fraction <= 1
            and 0 <= relation.max_iou_loss <= 1 and 0 < relation.max_rotation_deg < 180
            and all(value > 0 for key,value in relation.items() if key not in
                    ("enabled","admission_scales","up_axis","contact_search_band","proposal_contact_weights","support_normal_min_z","site_separation_fraction","max_iou_loss","max_rotation_deg"))):
        raise ValueError("Invalid relational reconstruction settings")
    c = cfg.composition
    if (not c.families or len(set(c.families)) != len(c.families)
            or set(c.families) - {"ellipsoid","cylinder","box","native_patch","raw_extension_patch","registered_patch"}
            or tuple(sorted(set(c.grid_cells))) != c.grid_cells or min(c.grid_cells) < 2
            or min(c.max_edits,c.native_shortlist,c.path_slices,c.path_rings) < 1
            or c.patch_cost < 1 or min(c.conflict_weight,c.depth_weight,c.complexity_weight) < 0):
        raise ValueError("Invalid rigid composition families, compute budget or loss weights")
    a = cfg.assembly
    if (a.directions < 4 or a.directions % 2 or a.radial_segments < 6 or
            not 0 < a.depth_inlier_percentile <= 100 or min(a.depth_samples,a.max_evaluations,a.material_shortlist) < 1 or
            min(a.extent_multiplier,a.robust_loss_px,a.min_axis_span_mm) <= 0 or
            min(a.exterior_weight,a.depth_weight,a.aperture_direction_weight,a.joint_reprojection_px) < 0 or
            not 0 < a.attachment_radius_fraction <= 1 or not a.candidate_scales or min(a.candidate_scales) <= 0 or len(set(a.candidate_scales)) != len(a.candidate_scales)):
        raise ValueError("Invalid assembly sampling, search or two-wrist admission settings")
    validate_observation(cfg.observation)
    validate_fit(cfg.fit)
    validate_axes(cfg.curved, cfg.axis)


SUPPORTED_FAMILIES = frozenset({"cylinder", "tapered_cylinder", "swept_tube", "uniform_swept_tube"})


def load_settings(path=None, overrides=None):
    """Resolve the shipped defaults, optional experiment YAML, then explicit CLI options."""
    schema = read_yaml(DEFAULT_PATH)
    values = _merge(schema, schema)
    if path is not None:
        profile = read_yaml(path)
        # Archived profiles record two retired whole-object rejection thresholds.
        # A requested historical skeleton trial must never be silently reinterpreted.
        old = profile.get("assembly", {})
        if isinstance(old,dict):
            if old.get("skeleton_guidance"):
                raise ValueError("This profile requests the retired compound skeleton experiment")
            for key in ("skeleton_guidance","skeleton_samples","skeleton_prior_weight",
                        "max_exterior_fraction","min_mask_coverage"):
                old.pop(key,None)
        values = _merge(values, profile)
    if overrides:
        values = _merge(values, overrides, schema=schema)
    cfg = Group(values)
    _validate(cfg)
    # Disabled trials leave historical effective profiles and hashes unchanged.
    if not cfg.hierarchy.assembly_repair.enabled:
        del values["hierarchy"]["assembly_repair"]
        return Group(values)
    return cfg


@lru_cache(maxsize=1)
def _defaults():
    return load_settings()


def settings():
    """Return the profile for this run or the packaged baseline for direct library callers."""
    active = _ACTIVE.get()
    return _defaults() if active is None else active


@contextmanager
def use_settings(profile):
    token = _ACTIVE.set(profile)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def save_profile(profile, output):
    """Publish one complete YAML per effective profile shared by sibling runs."""
    payload = yaml.safe_dump(_plain(profile), sort_keys=False).encode()
    folder = output.parent / "profiles"
    folder.mkdir(exist_ok=True)
    name = "profile-" + hashlib.sha256(payload).hexdigest()[:20] + ".yaml"
    path = folder / name
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Stored settings conflict with {path}")
    else:
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                tmp.write(payload)
                tmp.flush()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    return os.path.relpath(path, output)
