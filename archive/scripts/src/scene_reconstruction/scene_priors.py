"""Numerical evidence for admitting meshes, preserving seed parameters and testing support hypotheses."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .ranked_shapes import envelope_distance
from .rgbd import deproject, transform_points
from .silhouette import SIDES
from .silhouette_primitives import probe_sections


class ExteriorRule:
    def __init__(self, percent, max_px):
        if not 0 <= percent <= 100 or not np.isfinite(max_px) or max_px < 0:
            raise ValueError("Invalid exterior tolerance")
        self.percent, self.max_px = percent, max_px

    def accepts(self, audit):
        return all(a["footprint_px"] > 0 and a["off_camera_vertices"] == 0 and
                   100 * a["violating_pixels"] <= self.percent * a["footprint_px"] and
                   a["max_exterior_px"] <= self.max_px for a in audit.values())

    def __call__(self, mesh, boundaries, sampled_margin=0.):
        audit = {side: b.validate(mesh, exterior=True) for side, b in zip(SIDES, boundaries)}
        return audit, self.accepts(audit) and sampled_margin >= -self.max_px


def parameters(controls):
    centers = controls[:, :3]
    direction = centers[-1] - centers[0]
    norm = np.linalg.norm(direction)
    axis = direction / max(1e-12, norm)
    length = np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()
    return centers.mean(0), axis, np.r_[length, controls[:, 3]]


def seed_prior(seed, alternatives, tube, coverage=1.):
    """Estimate per-parameter uncertainty from seed resamples and plausible axes; units mm/rad."""
    center, axis, size = parameters(seed)
    length = max(size[0], .001)
    alternatives = [(cost, k if (k[-1,:3]-k[0,:3]) @ axis >= 0 else k[::-1]) for cost,k in alternatives]
    costs = np.array([c for c, _ in alternatives])
    weights = np.exp(-(costs-costs.min()) / max(.1*costs.min(), 1.))
    weights /= weights.sum()
    ct, angles, dims = [], [], []
    for _, k in alternatives:
        t, a, s = parameters(k)
        ct.append((1000*(t-center))**2)
        angles.append(np.arccos(np.clip(a @ axis, -1, 1))**2)
        dims.append((1000*(s-size))**2)
    ct_var = weights @ np.array(ct)
    rot_var = weights @ angles
    dim_var = weights @ np.array(dims)
    # Conservative floors acknowledge shared calibration even when resamples coincide.
    missing = max(0., 1.-coverage) * length * 1000
    sigma_t = np.sqrt(ct_var + 6.**2 + missing**2)
    sigma_rot = np.sqrt(rot_var + np.radians(5.)**2 + (1.-coverage)**2)
    sigma_s = np.sqrt(dim_var + (np.maximum(3., .08*1000*size))**2 + missing**2)
    stats = dict(center_sigma_mm=sigma_t.round(2).tolist(), axis_sigma_deg=round(float(np.degrees(sigma_rot)),2),
                 size_sigma_mm=sigma_s.round(2).tolist())

    def energy(k):
        t, a, s = parameters(k)
        # Straight axial symmetry leaves roll unobservable. A bent curve has an observable 3D frame.
        if tube:
            aa = seed[:,:3] - center
            bb = k[:,:3] - t
            if np.linalg.svd(aa, compute_uv=False)[1] > length*.01 and np.linalg.svd(bb,compute_uv=False)[1] > length*.01:
                u, _, vt = np.linalg.svd(aa.T @ bb)
                sign = np.linalg.det(vt.T @ u.T)
                rot = vt.T @ np.diag([1., 1., sign]) @ u.T
                angle = Rotation.from_matrix(rot).magnitude()
            else:
                angle = np.arccos(np.clip(a @ axis, -1, 1))
        else:
            angle = np.arctan2(np.linalg.norm(np.cross(a,axis)), a@axis)
        return float(np.sum(((t-center)*1000/sigma_t)**2) + (angle/sigma_rot)**2 +
                     ((s[0]-size[0])*1000/sigma_s[0])**2 +
                     np.mean(((s[1:]-size[1:])*1000/sigma_s[1:])**2))
    return energy, stats


def validate_relations(rows, names):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of support relationships")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"object","target","type","region"}:
            raise ValueError("Each relation needs object, target, type and region")
        obj, target = row["object"], row["target"]
        if (obj not in names or obj == target or row["type"] != "supported_by" or
            not ((row["region"] == "plane" and target == "table") or
                 (row["region"] == "upper_rim" and target in names)) or
            (obj,target,row["region"]) in seen):
            raise ValueError(f"Unsupported relation {row}")
        seen.add((obj,target,row["region"]))


def ask_relations(capture, names, model):
    prompt = ("Inspect the two wrist RGB images (left then right). Return only a JSON list of visually plausible "
              "support hypotheses using these instance IDs: " + json.dumps(list(names)) +
              '. Each row has object, type ("supported_by"), target and region. For a table support use target '
              '"table" and region "plane"; for support on a vessel use its instance ID and "upper_rim". '
              "No numbers or tools. Empty list is valid.")
    with tempfile.TemporaryDirectory() as folder:
        response = Path(folder)/"relations.json"
        cmd = ["codex","exec","--ephemeral","--skip-git-repo-check","--model",model,"--sandbox","read-only"]
        for s in SIDES:
            cmd.extend(["-i", str((capture/s/"rgb.png").resolve())])
        subprocess.run([*cmd,"-o",str(response),"-"],cwd=folder,input=prompt,text=True,check=True)
        rows = json.loads(response.read_text())
    validate_relations(rows, names)
    return rows


def support_plane(views, controls, scene):
    """Fit designated tabletop patches, excluding object masks. Compare wrist planes at the scene."""
    clouds, planes = [], []
    with np.load(controls, allow_pickle=False) as data:
        if any(str(data[k].item()) != scene[k] for k in ("task_id","context_id")):
            raise ValueError("Support plane controls belong to a different capture")
        for s in SIDES:
            view = views[s]
            if tuple(data[s+"/capture_key"].tolist()) != tuple(view["capture_key"]):
                raise ValueError("Support plane capture key mismatch")
            mask = np.zeros(view["depth"].shape, np.uint8)
            cv2.fillPoly(mask,[data[s+"/surface_polygon_xy"].astype(np.int32)],1)
            outside = ~np.logical_or.reduce(list(view["masks"].values()))
            _, points = deproject(mask.astype(bool) & outside,view["depth"],view["K"])
            points = transform_points(points[::max(1,len(points)//2000)],view["T"])
            for _ in range(3):
                if len(points)<5:
                    raise ValueError("Too few depth samples for support plane")
                center = np.median(points,axis=0)
                normal = np.linalg.svd(points-center,full_matrices=False)[2][-1]
                normal *= 1 if normal[2]>=0 else -1
                offset = np.median(points@normal)
                residual = abs(points@normal-offset)
                points = points[residual <= max(.002,3*np.median(residual))]
            clouds.append(points)
            planes.append(np.r_[normal,-offset])
    center = np.vstack(clouds).mean(0)
    separation = abs(np.dot(np.r_[center,1],planes[0]-planes[1]))*1000
    angle = np.degrees(np.arccos(np.clip(planes[0][:3]@planes[1][:3],-1.,1.)))
    # Normalize the mean plane; account for cross-wrist disagreement in its evidence weight.
    plane = np.mean(planes,axis=0)
    plane /= np.linalg.norm(plane[:3])
    return plane, dict(wrist_separation_mm=round(float(separation),3),angle_deg=round(float(angle),3),
                       wrist_planes=np.asarray(planes).tolist(),support_counts=[len(p) for p in clouds])


def contacts(rows, scene_shapes, plane):
    """Signed contact gaps in mm; a negative minimum indicates penetration of the sampled contact region."""
    out = {}
    for row in rows:
        name,target = row["object"],row["target"]
        if name not in scene_shapes:
            continue
        shape,tube = scene_shapes[name]
        if row["region"]=="plane" and plane is not None:
            # Min distance of a disk or ball sweep to an affine plane.
            signed = shape[:,:3]@plane[:3]+plane[3]
            if tube:
                signed -= shape[:,3]
            else:
                axis = parameters(shape)[1]
                signed -= shape[:,3] * np.sqrt(max(0.,1-(axis@plane[:3])**2))
            gap = signed.min()
        elif row["region"]=="upper_rim" and target in scene_shapes:
            support, curved = scene_shapes[target]
            if curved:
                continue
            ends = probe_sections(support,"frustum")
            rim = ends[np.argmax(support[:2,2])]
            gap = envelope_distance(rim,shape,tube).min()
        else:
            continue
        out[(name,target,row["region"])] = float(gap*1000)
    return out


def relation_cost(gaps, plane_sigma):
    return sum((g/(plane_sigma if k[-1]=="plane" else 6.))**2 for k,g in gaps.items())
