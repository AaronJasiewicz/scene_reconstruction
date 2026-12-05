"""Fit intact frusta or tapered capsule chains inside a two-wrist silhouette boundary."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .cases import case_sources
from .e81.settings import settings
from .mask_projections import projected_front_depth
from .observation_first import extract_fit, voxel_centers
from .replay import load_segmented_views
from .rgbd import project
from .silhouette import SIDES
from .silhouette_constraint import OcclusionTrialConstraint, signed_pixels
from .silhouette_primitives import (expanded_views, hull_grid, initial_knots, isosurface,
                                   probe_sections, shape_distance, uncovered_contour)
from .surfaces import load_surfaces, save_surfaces


def audit_passes(row):
    """Apply the configured native-mesh clearance, raster and field-of-view gates for one wrist."""
    cfg = settings().fit
    return (row["surface_clear"] and row["violating_pixels"] <= cfg.max_outside_pixels
            and row["off_camera_vertices"] <= cfg.max_off_camera_vertices)


class Boundary:
    """One allowed silhouette cone with an optional measured, depth-ordered extension."""
    def __init__(self, view, name, band, depth_mm, occlusion, *, foreground_agreement=None):
        self.view = view
        self.original = view["masks"][name]
        self.mask = distance_transform_edt(~self.original) <= band
        self.sdf = signed_pixels(self.mask)
        self.original_sdf = signed_pixels(self.original)
        self.focal = np.mean(view["K"].diagonal()[:2])
        self.depth_mm = depth_mm
        self.audit = OcclusionTrialConstraint.prepare(view, name, 0., depth_mm/1000, "depth",
                                                      foreground_agreement=foreground_agreement)
        self.occ = self.audit.occluder if occlusion else None
        if self.occ is not None:
            nearest = distance_transform_edt(self.occ <= 0, return_distances=False, return_indices=True)
            self.front = self.audit.foreground_depth[tuple(nearest)]

    def margin(self, points):
        """Continuous signed pixel clearance used by SLSQP; negative values violate the boundary."""
        uv,z = project(self.view, points)
        h,w = self.mask.shape
        xy = np.nan_to_num(uv, nan=-w)
        coords = np.clip(xy,[0,0],[w-1,h-1])[:,::-1].T
        field = map_coordinates(self.sdf, coords, order=1)
        if self.occ is not None:
            occ = map_coordinates(self.occ,coords,order=1)
            foreground = map_coordinates(self.front,coords,order=1)
            gap = (z-foreground-self.depth_mm/1000)*self.focal/np.maximum(z,1e-9)
            field = np.maximum(field,np.minimum(occ,gap))
        frame = np.minimum(np.min(xy,axis=1)+.5, np.min([w-.5,h-.5]-xy,axis=1))
        return np.where(z>0,np.minimum(field,frame),-float(max(h,w)))

    def validate(self, mesh, *, exterior=False):
        """Test all triangles in the frozen image, including interiors and disjoint mask holes."""
        uv,z = project(self.view,mesh.points)
        h,w = self.mask.shape
        off = (z<=0) | ~np.isfinite(uv).all(axis=1) | (uv<-.5).any(axis=1) | (uv>=[w-.5,h-.5]).any(axis=1)
        front = projected_front_depth(self.view,mesh)
        footprint = np.isfinite(front)
        hidden = np.zeros_like(footprint)
        if self.audit.occluder is not None:
            hidden = (self.audit.occluder>0) & footprint & (front>self.audit.foreground_depth+self.depth_mm/1000)
        outside = footprint & ~self.mask
        bad = outside & ~hidden if self.occ is not None else outside
        visible = footprint & ~hidden
        tri = mesh.points[mesh.faces]
        surface_samples = np.vstack((mesh.points, tri.mean(axis=1),
                                     ((tri + np.roll(tri, 1, axis=1))*.5).reshape(-1,3)))
        minimum = float(self.margin(surface_samples).min())
        result = dict(violating_pixels=int(bad.sum()), off_camera_vertices=int(off.sum()),
                    surface_min_px=round(minimum,5),surface_clear=bool(minimum>=-settings().fit.max_surface_exterior_px),
                    hidden_outside_band_px=int((outside & hidden).sum()),
                    visible_iou=round(float((visible & self.original).sum()/(visible | self.original).sum()),
                                      settings().fit.iou_decimals))
        if exterior:
            allowed = self.mask | hidden if self.occ is not None else self.mask
            raster_max = float(distance_transform_edt(~allowed)[bad].max()) if bad.any() else 0.
            result.update(footprint_px=int(footprint.sum()), max_exterior_px=max(raster_max, -minimum, 0.))
        return result


def station_template(volume, family, count, upright):
    """Place centerline stations using the calibrated hull before optimizing pose, length and radii."""
    origin = volume.mean(0)
    points = volume-origin
    if family=="frustum" and upright:
        knots = initial_knots(points,"frustum",.002)
    else:
        axis = np.linalg.svd(points,full_matrices=False)[2][0]
        heights = points@axis
        knots=[]
        for q in np.linspace(.05,.95,count):
            mid=np.quantile(heights,q)
            band=points[np.abs(heights-mid)<=max(.002,.045*np.ptp(heights))]
            center=band.mean(0)
            radial=band-center
            radius=np.percentile(np.linalg.norm(radial-(radial@axis)[:,None]*axis,axis=1),85)
            knots.append([*center,max(radius,.001)])
        knots=np.asarray(knots)
    knots[:,:3]+=origin
    return knots


class Model:
    """Rigid pose, centerline length scale and one radius per station; each candidate stays parametric."""
    def __init__(self, template, family):
        self.origin = template[:,:3].mean(0)
        self.offsets = template[:,:3]-self.origin
        self.radii = template[:,3]
        self.unit = max(np.ptp(template[:,:3],axis=0).max(),self.radii.max())
        self.family = family
        axis = self.offsets[-1]-self.offsets[0]
        axis /= np.linalg.norm(axis)
        u = np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
        u /= np.linalg.norm(u)
        self.basis = (u,np.cross(axis,u))

    def knots(self,x):
        centers = self.origin+self.unit*x[:3]+Rotation.from_rotvec(x[3:6]).apply(self.offsets*x[6])
        return np.column_stack((centers,self.radii*x[7:]))

    def samples(self, density):
        # Cover intervening stations and cap interiors as well as the primitive boundary.
        t = np.linspace(0,len(self.radii)-1,(len(self.radii)-1)*density+1)
        ii = np.minimum(t.astype(int),len(self.radii)-2)
        mix = (t-ii)[:,None]
        centers = self.offsets[ii]*(1-mix)+self.offsets[ii+1]*mix
        if self.family=="frustum":
            angles=np.arange(16*density)*2*np.pi/(16*density)
            ring=np.cos(angles)[:,None]*self.basis[0]+np.sin(angles)[:,None]*self.basis[1]
        else:
            idx=np.arange(24*density)
            z=1-(2*idx+1)/len(idx)
            angle=np.pi*(3-np.sqrt(5))*idx
            ring=np.column_stack((np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z))
        directions=np.vstack((np.zeros((1,3)),.5*ring[::3],ring))
        def generate(x):
            r=self.radii*x[7:]
            radius=r[ii]*(1-mix[:,0])+r[ii+1]*mix[:,0]
            local=centers[:,None,:]*x[6]+radius[:,None,None]*directions
            pts=Rotation.from_rotvec(x[3:6]).apply(local.reshape(-1,3))
            return pts+self.origin+self.unit*x[:3], len(t)
        return generate


def residual_mm(knots, family, points, contours, soft):
    depth=shape_distance(points,knots,family)*1000
    terms=[np.mean(np.hypot(depth,2.)-2.)]
    if soft:
        probes=probe_sections(knots,family)
        for boundary,outline in contours:
            uv,z=project(boundary.view,probes.reshape(-1,3))
            if not np.isfinite(uv).all():
                return 1e6
            scale=1000*np.median(z)/boundary.focal
            missing=uncovered_contour(outline,uv.reshape(*probes.shape[:2],2))
            sdf=map_coordinates(boundary.original_sdf,uv[:,::-1].T,order=1,cval=-max(boundary.mask.shape))
            terms.extend((scale*np.mean(missing),scale*np.mean(np.maximum(0.,-sdf))))
    return sum(terms)


def solve(template, family, boundaries, raw, soft, seed=None):
    model=Model(template,family)
    contours=[]
    for b in boundaries:
        loops,_=cv2.findContours(b.original.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        contour=np.concatenate(loops).reshape(-1,2)
        contours.append((b,contour[np.linspace(0,len(contour)-1,min(96,len(contour)),dtype=int)]))
    points=raw[np.linspace(0,len(raw)-1,min(len(raw),384),dtype=int)]
    def objective(x):
        return residual_mm(model.knots(x),family,points,contours,soft)+np.mean((x[7:]-1)**2)+(x[6]-1)**2+.2*np.sum(x[3:6]**2)
    bounds=[(-1.,1.)]*3+[(-.9,.9)]*3+[(.12,1.6)]+[(max(.001/r,.025),2.) for r in model.radii]
    x=np.r_[np.zeros(6),.78,np.full(len(template),.55)] if seed is None else np.asarray(seed)
    attempts=[]
    for density,reserve in ((2,1.),(4,2.),(5,3.5)):
        make_samples=model.samples(density)
        def constraints(parameters):
            samples,n=make_samples(parameters)
            return np.concatenate([b.margin(samples).reshape(n,-1).min(axis=1)-reserve for b in boundaries])
        result=minimize(objective,x,method="SLSQP",bounds=bounds,constraints=[{"type":"ineq","fun":constraints}],
                        options={"maxiter":65,"ftol":2e-4,"eps":2e-5})
        x=result.x
        knots=model.knots(x)
        mesh=extract_fit(knots,family,.002)
        audit={s:b.validate(mesh) for s,b in zip(SIDES,boundaries)}
        minimum=float(constraints(x).min())
        passed=minimum+reserve>=0 and all(a["violating_pixels"]==0 and a["off_camera_vertices"]==0 and a["surface_clear"] for a in audit.values())
        attempts.append(dict(solver=str(result.message),min_sample_clearance_px=round(minimum+reserve,4),solver_converged=bool(result.success),
                             iterations=result.nit,probe_reserve_px=reserve,mesh=audit,passed=passed))
        if passed:
            break
    delta=np.abs(shape_distance(raw,knots,family))*1000
    report=dict(family=family,stations=len(template),objective=round(objective(x),4),passed=passed,
                raw_error_p50_p90_mm=np.round(np.percentile(delta,[50,90]),2).tolist(), attempts=attempts,
                knots_xyz_radius_m=knots.tolist())
    return x,mesh,report


def measured_split(cloud, views, name):
    """Verify source pixels and optical depth, then split occupied cells deterministically."""
    cfg = settings().observation
    if cloud.wrist is None or cloud.pixel_xy is None:
        raise ValueError("Use a wrist-tagged partial surface from observation-first fitting")
    for index, side in enumerate(SIDES):
        view = views[side]
        selected = cloud.wrist == index
        uv, z = project(view, cloud.points[selected])
        xy = cloud.pixel_xy[selected]
        x, y = xy.T
        if (not np.array_equal(np.floor(uv + .5), xy) or
                not np.allclose(z, view["depth"][y, x], atol=cfg.raw_provenance_tolerance_mm / 1000, rtol=0)):
            raise ValueError(f"{name}: source pixels or depth differ from the frozen observations")
    cells = voxel_centers(cloud.points, cfg.cell_size_mm / 1000)
    split = np.random.default_rng(cfg.split_seed).permutation(len(cells))
    heldout = np.arange(0, len(cells), cfg.holdout_every)
    return cells[np.delete(split, heldout)], cells[split[heldout]]


def fit_with_occlusion(template, family, strict, boundaries, train):
    """Compare fresh and strict-fit starts; retain the best feasible objective."""
    seed, incumbent_mesh, incumbent = solve(template, family, strict, train, True)
    if not incumbent["passed"]:
        return solve(template, family, boundaries, train, True)[1:]
    _, warm_mesh, warm = solve(template, family, boundaries, train, True, seed=seed)
    _, cold_mesh, cold = solve(template, family, boundaries, train, True)
    mesh, trial = warm_mesh, warm
    if cold["passed"] and (not warm["passed"] or cold["objective"] < warm["objective"]):
        mesh, trial = cold_mesh, cold
    trial["start_results"] = {
        key: {"passed": entry["passed"], "objective": entry["objective"]}
        for key, entry in (("strict_warm", warm), ("hull_seed", cold))
    }
    trial["strict_seed_objective"] = incumbent["objective"]
    if trial["passed"] and trial["objective"] <= incumbent["objective"]:
        return mesh, trial
    audit = {side: boundary.validate(incumbent_mesh) for side, boundary in zip(SIDES, boundaries)}
    if not all(v["violating_pixels"] == 0 and v["off_camera_vertices"] == 0 and v["surface_clear"]
               for v in audit.values()):
        raise RuntimeError("Expanding the admissible region invalidated the strict seed")
    trial["attempts"].append({**incumbent["attempts"][-1], "origin": "strict feasible incumbent", "mesh": audit})
    for key in ("passed", "objective", "raw_error_p50_p90_mm", "knots_xyz_radius_m"):
        trial[key] = incumbent[key]
    return incumbent_mesh, trial


def fit_object(volume, cloud, views, name, stage, band, families):
    """Fit each candidate to a shared training split, then rank admitted meshes on held-out returns."""
    train, heldout = measured_split(cloud, views, name)
    item = {"selected": None}
    if len(train) + len(heldout) < 10:
        item["reason"] = "Insufficient raw depth for separate fitting and validation"
        return None, item
    occlusion = stage in ("5.4", "5.5")
    boundaries = [Boundary(views[s], name, band, 6., occlusion) for s in SIDES]
    strict = [Boundary(views[s], name, band, 6., False) for s in SIDES] if occlusion else boundaries
    item["candidates"] = {}
    best_score, best_mesh = np.inf, None
    for family, count, upright in families:
        label = f"{family}_{count}" + ("_upright" if upright else "")
        template = station_template(volume, family, count, upright)
        if occlusion:
            mesh, trial = fit_with_occlusion(template, family, strict, boundaries, train)
        else:
            _, mesh, trial = solve(template, family, boundaries, train, stage != "5.2")
        item["candidates"][label] = trial
        if not trial["passed"]:
            continue
        knots = np.array(trial["knots_xyz_radius_m"])
        distances = np.abs(shape_distance(heldout, knots, family)) * 1000
        audit = trial["attempts"][-1]["mesh"]
        iou = np.mean([a["visible_iou"] for a in audit.values()])
        # The 6 mm normalization uses the same depth-agreement scale as the occlusion test.
        score = np.mean(np.log1p(distances / 6.)) + (1 - iou) + (7 + count) * np.log(len(train)) / len(train)
        trial.update(validation_score=round(float(score), 5), heldout_p90_mm=round(float(np.percentile(distances, 90)), 2))
        if score < best_score:
            best_score, best_mesh = score, mesh
            item["selected"] = label
    return best_mesh, item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("case", "masks", "observed", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--band-px", type=int, required=True)
    parser.add_argument("--stage", choices=("5.1", "5.2", "5.3", "5.4", "5.5"), required=True)
    parser.add_argument("--tube", action="append", default=[])
    parser.add_argument("--frustum", action="append", default=[])
    args = parser.parse_args()
    if args.band_px < 0 or (args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir()))):
        parser.error("Use a nonnegative pixel tolerance and an empty output directory")
    scene, capture = case_sources(args.case)
    prompts = json.loads((args.case / "prompts.json").read_text())
    views = load_segmented_views(capture, scene["transforms"], prompts, saved_masks=args.masks)
    partial, frame, _ = load_surfaces(args.observed)
    if set(partial) != set(prompts) or frame != scene["frame"]:
        parser.error("Observed surfaces and masks must match this case")
    if any(set(views[s]["masks"]) != set(prompts) for s in SIDES):
        parser.error("Each entity needs a corresponding mask in both wrists")
    if args.stage in ("5.2", "5.3", "5.4") and sorted(args.tube + args.frustum) != sorted(prompts):
        parser.error("Provide one manual family per entity for this stage")
    expanded = expanded_views(views, dict.fromkeys(views, args.band_px))
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"stage": args.stage, "band_px": args.band_px, "objects": {}}
    meshes = {}
    for name in prompts:
        start = perf_counter()
        xyz, shape, field = hull_grid(expanded, name, .002)
        volume = xyz[field >= 0]
        item = report["objects"][name] = {"hull_voxels": len(volume), "hull_volume_ml": round(len(volume) * .008, 1)}
        if args.stage == "5.1":
            meshes[name] = isosurface(field, xyz, shape, .002)
            continue
        if args.stage == "5.5":
            families = [("frustum", 2, False), ("frustum", 2, True)] + [("tube", n, False) for n in (3, 5, 7)]
        else:
            families = [("tube", 7, False)] if name in args.tube else [("frustum", 2, True)]
        best_mesh, fit = fit_object(volume, partial[name], views, name, args.stage, args.band_px, families)
        item.update(fit, seconds=round(perf_counter() - start, 2))
        if best_mesh is not None:
            meshes[name] = best_mesh
        print(args.stage, args.band_px, name, item["selected"], flush=True)
    save_surfaces(args.output / "meshes.npz", meshes, frame, "hard_hull_" + args.stage)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
