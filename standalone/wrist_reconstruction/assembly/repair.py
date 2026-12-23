"""Attribute an assembled obstruction and grade local edits on frozen camera evidence."""
from copy import deepcopy
from dataclasses import replace
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

from wrist_reconstruction.material.evidence import first_hits
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface
from .aperture_fit import assembly_gaps
from .connectivity import assembly_groups, material_groups
from .evidence import loss, material_fronts
from .repair_fit import contacts, observations
from .workflow import describe_joints


def piece(mesh, part):
    faces = mesh.faces[slice(*part["material_faces"])]
    ids = np.unique(faces)
    return Surface(mesh.points[ids], np.searchsorted(ids, faces))


def hit(mesh, view, xy):
    locator = vtkStaticCellLocator()
    locator.SetDataSet(as_poly(mesh))
    locator.BuildLocator()
    face = np.full(1, -1, np.int64)
    depth = first_hits(locator, mesh, view, np.array([xy]), face_ids=face)[0]
    return int(face[0]), float(depth)


def poses(tree):
    result = {tree["root"]: np.array(tree["T_platform_from_root"])}
    for _ in tree["joints"]:
        for joint in tree["joints"]:
            if joint["parent"] in result and joint["child"] not in result:
                result[joint["child"]] = result[joint["parent"]] @ joint["T_parent_from_child_at_capture"]
    return result


def diagnosis(ext, material, row, views, eyes, record):
    """A marker by itself cannot justify adding or removing material."""
    info = material.diagnostics
    tree = info["assembly"]
    cfg = settings()
    parts = {p["id"]:p for p in tree["parts"]}
    sources = {p["id"]:p for p in row["assembly"]["parts"]}
    rays, blockers = {}, set()
    for issue in info["opening_conflicts"]:
        index, role = issue["opening"], issue["camera"]
        aperture = material.apertures[index]
        xy = aperture.pixels[role]
        view = views[role]
        face, z = hit(ext, view, xy)
        _, cap_z = hit(Surface(ext.points, ext.faces[aperture.triangles]), view, xy)
        names = [p for p in parts if face in range(*parts[p]["exterior_faces"])]
        if len(names) != 1 or not np.isfinite(cap_z) or not z < cap_z:
            return "unattributed_blocker"
        key = names[0]
        if role not in eyes or not sources[key]["outlines"].get(role):
            return "no_independent_evidence"
        eye = eyes[role]
        x, y = map(int, xy)
        if eye.foreground[y, x] and view["depth"][y, x]+eye.z_band[y, x] < cap_z:
            return "external_occlusion"
        poly = np.array(sources[key]["outlines"][role], np.float32)
        distance = -cv2.pointPolygonTest(poly, tuple(map(float, xy)), True)
        record.setdefault("markers", []).append(dict(issue, pixel=list(xy), blocker=key, face=face,
            first_hit_m=z, cap_m=cap_z, outside_part_px=distance,
            isolated_gap_px=info["openings"][index]["anchor_gap_px"][role]))
        if distance <= eye.band:
            return "contradictory_evidence"
        rays.setdefault(role, []).append((xy, cap_z))
        blockers.add(key)
    if len(blockers) != 1:
        return "unsupported_edit"
    key = blockers.pop()
    part = parts[key]
    incident = [e for e in tree["joints"] if key in (e["parent"], e["child"])]
    if (len(incident) != 1 or incident[0]["child"] != key or incident[0]["type"] != "fixed"
            or incident[0].get("attachment_status") != "surface_contact" or "attachment" in incident[0]
            or part["topology"] != "solid" or part["shape"] == "bowl"):
        return "unsupported_edit"
    masks, data, directions = observations(eyes, sources[key]["outlines"], rays, cfg.assembly)
    if not rays.keys() <= masks.keys():
        return "no_independent_evidence"
    parent = parts[incident[0]["parent"]]
    footprint = contacts(piece(material.surface, part), piece(material.surface, parent))
    pose = poses(tree)[key]
    record.update(part=key, parent=parent["id"], views=list(views),
                  contact_samples=len(footprint), original_pose=pose.tolist(), original_semiaxes_m=part["semiaxes_m"])
    job = dict(data=data, directions=directions, size=np.array(part["semiaxes_m"]), pose=pose,
               shape=part["shape"], contact=footprint, segments=cfg.assembly.radial_segments,
               depth_weight=cfg.assembly.depth_weight, tolerance=cfg.topology.anchor_tolerance_px)
    return job, masks, part, parent


def rebuild(ext, material, part, job, proposal, views):
    """Apply one primitive transform to both meshes. All other vertices are copied bit for bit."""
    new, size = proposal["pose"], proposal["size"]
    old = job["pose"]
    if not (np.all(np.isfinite(new)) and np.all(np.isfinite(size)) and np.all(size > 0)):
        raise ValueError("Invalid parameter update")
    def update(mesh, field):
        a, b = part[field]
        ids = np.unique(mesh.faces[a:b])
        if np.intersect1d(ids, np.r_[mesh.faces[:a].ravel(), mesh.faces[b:].ravel()]).size:
            raise ValueError("Interface shares vertices with a protected component")
        points = mesh.points.copy()
        local = (points[ids]-old[:3, 3]) @ old[:3, :3]
        points[ids] = (local*(size/job["size"])) @ new[:3, :3].T + new[:3, 3]
        return replace(mesh, points=points)
    modified = update(ext, "exterior_faces")
    surface = update(material.surface, "material_faces")
    info = deepcopy(material.diagnostics)
    tree = info["assembly"]
    key = part["id"]
    mapping = poses(tree)
    mapping[key] = new
    target = next(p for p in tree["parts"] if p["id"] == key)
    target["semiaxes_m"] = size.tolist()
    joint = next(j for j in tree["joints"] if j["child"] == key)
    joint.update(describe_joints({"joints":[joint]}, mapping, views)[0])
    joint["sampled_gap_m"] = 0.  # Verified by the direct material-contact test in measure().
    return modified, replace(material, surface=surface, diagnostics=info)


def written(mesh):
    return Surface(mesh.points.astype(np.float32).astype(float), mesh.faces)


def measure(pair, views, eyes, masks, part, parent, reference=None):
    """Use matched exteriors for virtual cap visibility and actual material for all sensor tests."""
    ext, fit = pair
    info = fit.diagnostics
    cfg = settings()
    surface = written(fit.surface)
    opening_rows = list(zip(fit.apertures, info["openings"]))
    assembly_gaps(written(ext), opening_rows, views)
    conflicts = []
    for i, (_, stats) in enumerate(opening_rows):
        gaps = stats["assembled_gap_px"]
        conflicts.extend(dict(opening=i, camera=r, gap_px=g) for r, g in gaps.items()
                         if g > cfg.topology.anchor_tolerance_px)
    info.pop("opening_conflicts", None)
    if conflicts:
        info["opening_conflicts"] = conflicts
    leaf = piece(surface, part)
    groups = assembly_groups(surface, info["assembly"])
    direct = material_groups([leaf, piece(surface, parent)]) == 1
    grades, counts, support, contours = {}, {}, {}, {}
    view_map = {r:e.view for r, e in eyes.items()}
    first = {}
    depths = material_fronts(view_map, surface, first_faces=first)
    fronts = material_fronts(view_map, leaf)
    for r, eye in eyes.items():
        front = depths[r]
        grades[r], vis, maps = eye.grade(front, details=True)
        a, b = part["material_faces"]
        silhouette = (a <= first[r]) & (first[r] < b) & ~maps["hidden"]
        contours[r] = silhouette
        support[r] = (vis & eye.mask, maps)
        before, previous = (reference or support)[r]
        missing = before & ~vis
        beyond = distance_transform_edt(~vis) > eye.band if vis.any() else np.ones_like(vis)
        raw = previous["raw"] & ~maps["raw"]
        # Protect a registered sample if a first hit within its uncertainty
        # window still agrees with that sample's original optical depth.
        y, x = np.where(raw)
        retained = np.zeros(len(x), bool)
        if len(x):
            radius = int(np.floor(eye.band))
            for dy in range(-radius, radius+1):
                for dx in range(-radius, radius+1):
                    if np.hypot(dx, dy) > eye.band:
                        continue
                    v = np.clip(y+dy, 0, vis.shape[0]-1)
                    u = np.clip(x+dx, 0, vis.shape[1]-1)
                    retained |= vis[v, u] & (np.abs(front[v, u]-eye.view["depth"][y, x]) <= eye.z_band[y, x])
        entry = counts[r] = dict(supported=int(before.sum()), lost=int(missing.sum()),
            beyond_band=int((missing & beyond).sum()), shifted_raw=int(raw.sum()), lost_raw=int((~retained).sum()),
            new_conflicts=int((maps["conflict"] & ~previous["conflict"]).sum()))
        if r in masks:
            target = masks[r]
            use = target & eye.corroborated
            entry.update(part_intersection=int((target & silhouette).sum()), part_union=int((target | silhouette).sum()),
                         depth_samples=int(use.sum()), depth_error=float(np.minimum(1.,
                         np.abs(fronts[r][use]-eye.view["depth"][use])/eye.z_band[use]).sum()))
    result = dict(views=grades, support=counts, groups=groups, direct=direct, conflicts=conflicts,
                  gaps=[stats["assembled_gap_px"] for _, stats in opening_rows],
                  bands={r:eye.band or 1. for r,eye in eyes.items()}, object_loss=loss(grades, cfg.composition))
    return result, support, contours
