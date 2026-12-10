"""Localize aperture patches on the exterior using outward normals and calibrated image anchors."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import distance_transform_edt
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.surfaces import Surface


GUIDANCE = """Choose material detail for the task. Use {"type":"solid"} for an exterior-only grasp or obstacle.
Use open_hollow when an opening affects access, grasp, support or containment. State task_use
and localize each relevant entrance. For sealed_hollow the task must depend on an enclosed cavity:
state the task_use, the semantic construction implying an enclosed volume, and a visible closure cue
with its wrist and pixel. A missing mouth or an object name alone establishes no seal.
When an interior has no task consequence, model the occupied exterior as solid.
For each mouth annotate its region, coarse outward direction in platform coordinates (+Z up),
and one pixel inside it in each wrist where visible.
Add rim_edges keyed by wrist. Each entry is a list of [[outer_u,outer_v],[inner_u,inner_v]]
at the same position across the lip in original RGB pixels. Trace the physical edge pair
where distinguishable. Omit hidden edges, reflections, occluders and liquid lines.
Use the visible evidence without an arc quota. The numerical stage computes metric separation.
Example mouth: {"region":"mouth","direction":[0,0,1],"pixels":{"left_wrist":[u,v]},
"rim_edges":{"left_wrist":[[[uo,vo],[ui,vi]]]}}."""


@dataclass
class Aperture:
    region: str
    triangles: np.ndarray
    normal: np.ndarray
    center: np.ndarray
    area: float
    errors: dict
    pixels: dict


def connected_faces(faces):
    """Group selected triangles by shared edges, including disconnected coplanar caps."""
    edges = np.sort(np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]]), axis=1)
    owners = np.tile(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    pairs = np.all(edges[order[:-1]] == edges[order[1:]], axis=1)
    i, j = owners[order[:-1][pairs]], owners[order[1:][pairs]]
    graph = coo_matrix((np.ones(len(i)), (i,j)), shape=(len(faces),len(faces)))
    count, labels = connected_components(graph, directed=False)
    return [np.flatnonzero(labels == k) for k in range(count)]


def localize(mesh, spec, views, policy):
    """Return one connected cap supported by the directional cue and the available wrist clicks."""
    if not isinstance(spec, dict) or set(spec) - {"region", "direction", "pixels", "extent", "rim_edges"} or not {"region", "direction", "pixels"} <= set(spec):
        raise ValueError("An opening needs region, direction and pixels")
    if spec.get("extent", "whole_face") != "whole_face":
        raise ValueError("A partial-face opening needs a localized rim patch")
    try:
        direction = np.asarray(spec["direction"], dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid opening direction") from exc
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError("Opening direction must be a nonzero finite platform vector")
    direction = direction / np.linalg.norm(direction)
    region, pixels = spec["region"], spec["pixels"]
    if not isinstance(region, str) or not region.strip() or not isinstance(pixels, dict):
        raise ValueError("Name the opening and supply a wrist pixel map")
    for side, xy in pixels.items():
        uv = np.asarray(xy)
        if side not in views or uv.shape != (2,) or not np.issubdtype(uv.dtype, np.integer):
            raise ValueError("Expected integer [u,v] in a captured wrist")
        if (uv < 0).any() or (uv >= views[side]["depth"].shape[::-1]).any():
            raise ValueError(f"Opening anchor outside {side}")

    tri = mesh.points[mesh.faces].astype(float)
    cross = np.cross(tri[:,1] - tri[:,0], tri[:,2] - tri[:,0])
    area2 = np.linalg.norm(cross, axis=1)
    ids = np.flatnonzero((area2 > 0) & ((cross @ direction) >= area2*np.cos(np.deg2rad(policy["cap_normal_deg"]))))
    front = {s: projected_front_depth(views[s], mesh) for s in pixels}
    matches = []
    for group in connected_faces(mesh.faces[ids]) if len(ids) else ():
        part = ids[group]
        area = area2[part].sum()/2
        normal = cross[part].sum(axis=0)
        normal /= np.linalg.norm(normal)
        center = np.average(tri[part].mean(axis=1), weights=area2[part], axis=0)
        flat = (cross[part] @ normal) >= area2[part]*np.cos(np.deg2rad(policy["planar_core_deg"]))
        rms = np.sqrt(np.average(np.mean(((tri[part]-center)@normal)**2, axis=1), weights=area2[part]))
        if area2[part][flat].sum() < policy["minimum_planar_fraction"]*2*area or rms*1000 > policy["max_plane_rms_mm"]:
            continue
        patch = Surface(mesh.points, mesh.faces[part])
        errors = {}
        for side, (x, y) in pixels.items():
            z = projected_front_depth(views[side], patch)
            visible = np.isfinite(z) & (z == front[side])
            if not visible.any():
                break
            gap = 0. if visible[y,x] else distance_transform_edt(~visible)[y,x]
            if gap > policy["anchor_tolerance_px"]:
                break
            errors[side] = round(float(gap), 3)
        if len(errors) == len(pixels):
            matches.append(Aperture(region, part, normal, center, area, errors, pixels))
    if len(matches) != 1:
        raise ValueError(f"{region}: {len(matches)} connected cap patches match the image anchors")
    return matches[0]
