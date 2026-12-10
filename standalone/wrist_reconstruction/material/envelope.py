"""Construct an occupied planning envelope when the exterior fitter returns no triangles."""
import numpy as np
import pyvista as pv
from wrist_reconstruction.rgbd import deproject_pixels, transform_points
from wrist_reconstruction.material.shell import as_surface


def occupied_bounds(points, voxel_mm):
    """Enclose finite evidence in a metric box, allowing one grid cell on degenerate axes."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (hi + lo) / 2
    half = np.maximum(hi - lo, voxel_mm / 1000) / 2
    bounds = np.column_stack((center-half, center+half)).ravel()
    return as_surface(pv.Box(bounds=bounds).triangulate())


def observation_envelope(observation, annotations, views, voxel_mm):
    """Use object samples first, otherwise bound RGB rays over the original scene's visible depth range."""
    if observation is not None:
        points = observation.points
        points = points[np.isfinite(points).all(axis=1)]
        if len(points):
            return occupied_bounds(points, voxel_mm), "observed_points_box"
    def frustum_boxes(boxes):
        corners = []
        for side, box in boxes.items():
            view = views[side]
            depth = view["depth"]
            positive = depth[np.isfinite(depth) & (depth > 0)]
            if not len(positive):
                continue
            x0, y0, x1, y1 = box
            pixels = np.array([[x0,y0], [x0,y1], [x1,y0], [x1,y1]])
            for z in (positive.min(), positive.max()):
                camera = deproject_pixels(pixels, np.full(len(pixels), z), view["K"])
                corners.extend(transform_points(camera, view["T"]))
        return np.asarray(corners)

    boxes = {s: v["box"] for s, v in annotations.get("views", {}).items() if s in views and isinstance(v, dict)}
    corners = frustum_boxes(boxes)
    if len(corners):
        return occupied_bounds(corners, voxel_mm), "image_box_over_scene_depth"
    frame_boxes = {s: [0, 0, v["depth"].shape[1]-1, v["depth"].shape[0]-1] for s, v in views.items()}
    corners = frustum_boxes(frame_boxes)
    if not len(corners):
        # The calibrated pixel cone is still a usable exclusion when no finite far plane is evidenced.
        return None, "image_ray_exclusion"
    return occupied_bounds(corners, voxel_mm), "capture_volume_reservation"
