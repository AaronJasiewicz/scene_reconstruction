"""Refit source-wrist points after testing their visibility on the opposite wrist's original image."""
import json
import os
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_propagation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .filter_cloud import load_filter_inputs, retain_vertices
from .mask_projections import project_mask, projected_front_depth, source_counts
from .silhouette import SIDES
from .strict_refit import inside_faces
from .surfaces import Surface, save_surfaces
from .views import projected_labels, write_overlay, write_point_projections


REASONS = ("mask_hit", "nearer_raw_surface", "nearer_instance_surface", "possible_occluder",
           "unobservable", "free_space_conflict", "mask_only_mismatch")
HIT, NEAR_RAW, NEAR_INSTANCE, POSSIBLE, UNOBSERVABLE, FREE, MASK_ONLY = range(len(REASONS))


@dataclass
class Sightline:
    """Original raw depth and other-instance evidence in one destination image for a single target."""
    target: np.ndarray | None
    raw: np.ndarray
    other: np.ndarray
    other_depth: np.ndarray
    marked: np.ndarray
    tolerance: float

    def classify_pixels(self, x, y, z):
        """Compare projected optical Z in metres with evidence on those same target-image rays."""
        raw = self.raw[y, x]
        native = self.other_depth[y, x]
        has_raw = np.isfinite(raw) & (raw > 0)
        nearest = np.minimum(np.where(has_raw, raw, np.inf), native)
        known = np.isfinite(nearest)
        result = np.full(len(x), MASK_ONLY, np.uint8)
        result[known & (nearest > z + self.tolerance)] = FREE
        uncertain_other = self.other[y, x] & (~known | (np.abs(nearest - z) <= self.tolerance))
        result[uncertain_other | self.marked[y, x]] = POSSIBLE
        result[native < z - self.tolerance] = NEAR_INSTANCE
        result[has_raw & (raw < z - self.tolerance)] = NEAR_RAW
        result[self.target[y, x]] = HIT
        return result

    def allows_pixels(self, x, y, z):
        """Accept silhouette hits and depth-ordered or explicitly marked occlusion."""
        return self.classify_pixels(x, y, z) < FREE

    def classify(self, projection, size):
        """Classify every source vertex; off-image rays and an absent target mask abstain."""
        result = np.full(size, UNOBSERVABLE, np.uint8)
        if self.target is not None:
            result[projection.indices] = self.classify_pixels(projection.x, projection.y, projection.depth)
        return result


def sightlines(view, meshes, projections, wrist, tolerance):
    """Use only native samples for occluder depths, so a cross-projected artifact cannot protect itself."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid source replay depth tolerance")
    layers = {}
    shape = view["depth"].shape
    for name, mesh in meshes.items():
        p = projections[name]
        layer = np.full(shape, np.inf)
        if len(p.indices):
            native = (mesh.wrist[p.indices] == wrist) & p.inside
            np.minimum.at(layer, (p.y[native], p.x[native]), p.depth[native])
        layers[name] = layer
    result = {}
    for name in meshes:
        other = np.zeros(shape, bool)
        depth = np.full(shape, np.inf)
        for other_name, mask in view["masks"].items():
            if other_name != name:
                other |= mask
                if other_name in layers:
                    np.minimum(depth, layers[other_name], out=depth)
        marked = view.get("occlusions", {}).get(name, np.zeros(shape, bool))
        result[name] = Sightline(view["masks"].get(name), view["depth"], other, depth, marked, tolerance)
    return result


def attached_to_observation(mesh, views, name):
    """Keep hidden patches connected to observed target pixels or faces; an unobservable wrist abstains."""
    size = len(mesh.points)
    anchored = np.zeros(size, bool)
    if not size:
        return anchored
    for wrist in range(len(SIDES)):
        source = mesh.wrist == wrist
        if not source.any():
            continue
        view = views[SIDES[1-wrist]]
        target = view["masks"].get(name)
        p = project_mask(view, mesh.points, name)
        src = source[p.indices]
        ids, x, y = p.indices[src], p.x[src], p.y[src]
        if target is None or not p.inside[src].any():
            # No observed attachment for this entire source layer. Keep its single-view evidence.
            anchored |= source
            continue
        anchored[source] = True
        own_faces = mesh.faces[source[mesh.faces].all(axis=1)]
        footprint = projected_labels(view, [Surface(mesh.points, own_faces)]) != 0
        footprint[y, x] = True
        # Allow missing depth to disconnect the 3D PCL when the image still connects the patches.
        reachable = binary_propagation(target, structure=np.ones((3, 3), bool), mask=target | footprint)
        anchored[ids] = reachable[y, x]
        marked = view.get("occlusions", {}).get(name)
        if marked is not None:
            anchored[ids] |= marked[y, x]

    # Edges are the original wrist triangles admitted by the visibility check. No distance cutoff.
    graph = coo_matrix((np.ones(mesh.faces.size, bool),
                        (mesh.faces.ravel(), np.roll(mesh.faces, -1, axis=1).ravel())), shape=(size, size))
    _, labels = connected_components(graph.tocsr(), directed=False)
    return (np.bincount(labels, weights=anchored) > 0)[labels]


def compact_faces(mesh, keep):
    """Remove rejected faces and unused inferred vertices, preserving the remaining metric coordinates."""
    faces = mesh.faces[keep]
    used, remap = np.unique(faces, return_inverse=True)
    return Surface(mesh.points[used], remap.reshape(-1, 3).astype(np.int32))


def refit_opposite(task, source, output, checkpoint=None, masks_file=None):
    """Write four point projections and rebuild PyVista from the admitted source vertices."""
    from .reconstruction.pyvista_fit import fit_points

    if (output / "visibility.json").exists():
        raise ValueError("Choose a separate directory from the free-space comparison")
    report_file = output / "refit.json"
    mode = "opposite_mask_with_occlusion"
    if report_file.exists() and json.loads(report_file.read_text()).get("mask_rule") != mode:
        raise ValueError("Choose a separate directory from the other refit")
    prior, meshes, views, masks_file = load_filter_inputs(task, source, output, checkpoint, masks_file)
    spacing = prior["sample_spacing_mm"] / 1000
    tolerance = prior["depth_agreement_mm"] / 1000
    projections = {s: {n: project_mask(views[s], m.points, n) for n, m in meshes.items()} for s in SIDES}
    rays = {s: sightlines(views[s], meshes, projections[s], i, tolerance) for i, s in enumerate(SIDES)}
    clouds, fitted, entities = {}, {}, {}
    visible = {side: {} for side in SIDES}
    for name, mesh in meshes.items():
        size = len(mesh.points)
        keep = np.zeros(size, bool)
        support = [projections[s][name].supported(size) for s in SIDES]
        entity_rays = {s: rays[s][name] for s in SIDES}
        by_source = {}
        for i, origin in enumerate(SIDES):
            src = mesh.wrist == i if size else np.zeros(0, bool)
            dest = SIDES[1-i]
            p = projections[dest][name]
            codes = entity_rays[dest].classify(p, size)
            keep[src] = support[i][src] & (codes[src] < FREE)
            by_source[origin] = dict(zip(REASONS, np.bincount(codes[src], minlength=len(REASONS)).tolist()))

        cloud = retain_vertices(mesh, keep)
        faces = inside_faces(cloud, views, name, sightlines=entity_rays)
        cloud.faces = cloud.faces[faces]
        if cloud.checked is not None:
            cloud.checked = cloud.checked[faces]
        attached = attached_to_observation(cloud, views, name)
        detached = np.bincount(cloud.wrist[~attached], minlength=len(SIDES)) if len(cloud.points) else [0, 0]
        cloud = clouds[name] = retain_vertices(cloud, attached)
        fit = fit_points(cloud.points, spacing)
        # A newly inferred vertex needs an actual mask in at least one camera.
        fit_support = [project_mask(views[s], fit.points, name).supported(len(fit.points)) for s in SIDES]
        eligible = (fit_support[0] | fit_support[1])[fit.faces].all(axis=1)
        fit = compact_faces(fit, eligible)
        fitted[name] = compact_faces(fit, inside_faces(fit, views, name, sightlines=entity_rays))
        entities[name] = {"pcl_input": size, "in_both": int((support[0] & support[1]).sum()),
                          "in_either": int((support[0] | support[1]).sum()), "pcl_kept": len(cloud.points),
                          "detached_withheld_by_source": dict(zip(SIDES, map(int, detached))),
                          "opposite_view_by_source": by_source, "final_triangles": len(fitted[name].faces)}
        by_view = entities[name]["views"] = {}
        for side in SIDES:
            mask = views[side]["masks"].get(name)
            counts = source_counts(mesh, projections[side][name], mask is not None)
            by_view[side] = {"by_source": counts}
            front_depth = projected_front_depth(views[side], fitted[name])
            footprint = np.isfinite(front_depth)
            visible[side][name] = np.zeros_like(footprint) if mask is None else footprint
            if mask is not None:
                y, x = np.nonzero(footprint & ~mask)
                codes = entity_rays[side].classify_pixels(x, y, front_depth[y, x])
                if np.any(codes >= FREE):
                    raise RuntimeError(f"Exported {name} has exterior pixels without occlusion evidence in {side}")
                hidden = {REASONS[c]: int((codes == c).sum()) for c in (NEAR_RAW, NEAR_INSTANCE, POSSIBLE)}
                footprint[y, x] = False
                by_view[side].update(mask_px=int(mask.sum()), covered_px=int(footprint.sum()),
                                     outside_px=len(x), exterior_reasons=hidden)

    output.mkdir(parents=True, exist_ok=True)
    for backend, surfaces in (("pcl", clouds), ("pyvista", fitted)):
        save_surfaces(output / f"{backend}.npz", surfaces, prior["frame"], backend, prior.get("depth_correction"),
                      mask_rule=mode)
    write_point_projections(output, views, meshes, projections)
    write_overlay(output / "wrist_comparison.png", views, meshes,
                  {"Original PCL": meshes, "PCL after opposite-wrist check": clouds, "PyVista refit (all projections)": fitted},
                  outline_masks=True, visible_masks=visible)
    report = {"task": prior["task"], "context": prior["context"], "source": os.path.relpath(source, output),
              "masks": os.path.relpath(masks_file, output), "mask_rule": mode,
              "sample_spacing_mm": prior["sample_spacing_mm"], "depth_order_tolerance_mm": prior["depth_agreement_mm"],
              "entities": entities}
    report_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
