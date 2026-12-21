"""Expose fitted shape families and initializations already computed by E6 for independent scoring."""
from pathlib import Path
import numpy as np
from wrist_reconstruction.coverage.metrics import evaluate, score
from wrist_reconstruction.coverage.review import sweep_observations
from wrist_reconstruction.exterior.boundary import Boundary, audit_passes
from wrist_reconstruction.exterior.depth_evidence import max_surface_error_mm
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import save_surfaces


class ShapePool:
    """Collect exact E6 mesh and parameter pairs before the normal E8.1 selection and review."""

    def __init__(self, sources, landmarks):
        self.sources = sources
        self.landmarks = landmarks
        self.meshes = {}
        self.records = {}

    def seed(self, name, family, controls, mesh, stereo, bounds, guards):
        """Keep a metric initialization independently of optimizer convergence."""
        cfg = settings()
        if "seed" not in self.sources or cfg.selection.seed_policy == "fit_only":
            return
        if cfg.selection.seed_policy == "admitted_only" and not all(audit_passes(b.validate(mesh)) for b in bounds):
            return
        bound = cfg.fit.corroborated_surface_bound_mm
        maximum = max_surface_error_mm(mesh, guards) if bound is not None and len(guards) else None
        if maximum is not None and maximum > bound:
            return
        tips = None
        if stereo is not None:
            _, ends, _ = sweep_observations({"bounds":bounds, "stereo_observations":stereo}, self.landmarks.get(name))
            tips = [np.asarray(row).tolist() for row in ends]
        key = f"seed/{family}"
        self.meshes.setdefault(key, {})[name] = mesh
        self.records.setdefault(key, {})[name] = dict(family=family, source="seed", xyz_radius_m=controls.tolist(),
                                                       paired_ends=tips, maximum_guard_error_mm=maximum)

    def collect(self, name, chosen, guards):
        """Keep supported families' existing solutions and paired endpoint evidence for the final audit."""
        cfg = settings()
        for item in [chosen, *chosen.get("alternatives", [])]:
            family = item["family"]
            tips = None
            if family.endswith("swept_tube"):
                data = dict(item, stereo_observations=chosen["stereo_observations"])
                _, ends, _ = sweep_observations(data, self.landmarks.get(name))
                tips = [np.asarray(row).tolist() for row in ends]
            for source in self.sources:
                if source in ("reviewed", "seed"):
                    continue
                geometry = item[source]
                mesh = geometry["mesh"]
                bound = cfg.fit.corroborated_surface_bound_mm
                maximum = None
                if bound is not None and len(guards):
                    maximum = max_surface_error_mm(mesh, guards)
                    if maximum > bound:
                        continue
                key = f"{source}/{family}"
                self.meshes.setdefault(key, {})[name] = mesh
                self.records.setdefault(key, {})[name] = dict(family=family, source=source,
                    xyz_radius_m=geometry["controls"].tolist(), paired_ends=tips, maximum_guard_error_mm=maximum)

    def save(self, output, frame):
        """Stage each strategy's family meshes by index. Worker names never become filesystem paths."""
        result = {}
        for index, (key, meshes) in enumerate(self.meshes.items()):
            path = Path(output) / f"hypothesis_{index}.npz"
            save_surfaces(path, meshes, frame, key)
            result[key] = (path, self.records[key])
        return result


def winning_report(name, proposal, mesh, reviewed, views):
    """Audit the winning raw family against its own evidence, retaining its exact controls and status."""
    cfg = settings()
    bounds = [Boundary(views[side], name, cfg.fit.silhouette_band_px, cfg.fit.occluder_gap_mm,
                       cfg.fit.allow_depth_occlusion, foreground_agreement=cfg.observation.occluder_support_agreement_mm / 1000)
              for side in views if name in views[side]["masks"] and views[side]["masks"][name].any()]
    ends = proposal["paired_ends"]
    tips = None if ends is None else [np.asarray(t) for t in ends]
    tolerance = cfg.coverage.coverage_band_px
    rows, _, _ = evaluate(bounds, mesh, np.asarray(proposal["xyz_radius_m"]), tips, tolerance)
    qualified = score(rows, tolerance) == (False, 0., 0)
    result = {k: reviewed[k] for k in ("families", "training_cells", "heldout_cells", "depth_evidence", "initialization_views", "centerline_search") if k in reviewed}
    if "depth_evidence" in result:
        result["depth_evidence"] = dict(result["depth_evidence"])
        result["depth_evidence"].pop("maximum_guard_error_mm", None)
        if proposal["maximum_guard_error_mm"] is not None:
            result["depth_evidence"]["maximum_guard_error_mm"] = proposal["maximum_guard_error_mm"]
    result.update(family=proposal["family"], xyz_radius_m=proposal["xyz_radius_m"], source=proposal["source"],
                  coverage=dict(final=rows, qualified=qualified, final_source=proposal["source"]))
    if not qualified:
        result["unresolved"] = "Partial silhouette coverage, unmatched end, or exterior boundary violation"
    return result
