"""Replay E8 straight-axis reconstruction while freezing other entities at their saved reference fits."""
import argparse
import json
from pathlib import Path

import numpy as np

from .ranked_shapes import envelope_distance, mesh_from_stations
from .relational_fit import hypotheses
from .scene_priors import ExteriorRule
from .straight_profile import axis_agreement, estimate_radii, joint_fit, make_profile, scan_walls, stereo_axis
from .surfaces import load_surfaces, save_surfaces
from .views import write_overlay


def metrics(mesh, controls, tube, boundaries, test):
    audit, admitted = ExteriorRule(.1,2.)(mesh,boundaries)
    delta = abs(envelope_distance(test,controls,tube))*1000
    axis = controls[-1,:3]-controls[0,:3]
    return dict(axis_length_mm=round(float(np.linalg.norm(axis)*1000),2),
                tilt_deg=round(float(np.degrees(np.arccos(np.clip(abs(axis[2])/np.linalg.norm(axis),0,1)))),2),
                radii_mm=np.round(controls[:,3]*1000,2).tolist(),
                visible_iou=[v["visible_iou"] for v in audit.values()],
                exterior_percent=[round(100*v["violating_pixels"]/v["footprint_px"],3) for v in audit.values()],
                max_exterior_px=[round(v["max_exterior_px"],2) for v in audit.values()],
                admitted_e7=admitted, depth_p50_p90_mm=np.round(np.percentile(delta,[50,90]),2).tolist())


def run(case, masks, observed, reference, output, seed_entities):
    ranks = json.loads((case/"shape_hypotheses.json").read_text())
    scene,_,views,objects = hypotheses(case,masks,observed,ranks)
    fits,frame,_ = load_surfaces(reference/"selected.npz")
    seeds,seed_frame,_ = load_surfaces(reference/"seeds.npz")
    previous = json.loads((reference/"report.json").read_text())["objects"]
    if frame!=scene["frame"] or frame!=seed_frame or any(set(m)!=set(ranks) for m in (fits,seeds,previous)):
        raise ValueError("Reference and observation instances or frames differ")
    if set(seed_entities)-set(ranks):
        raise ValueError("Unknown seed entity")
    stages = [{} for _ in range(5)]
    report = dict(task=scene["task_id"],context=scene["context_id"],seed_entities=seed_entities,
                  section_fractions=np.linspace(0,1,7).round(3).tolist(),objects={})
    for name,obj in previous.items():
        family = obj["selected"]
        seed = name in seed_entities
        entry = report["objects"][name] = dict(family=family,reference="seed" if seed else "fit")
        bounds,train,test = objects[name]
        source = obj["candidates"][family]
        previous_audit = source["attempts"][-1]["audit"]
        for side,boundary in zip(views,bounds):
            if boundary.validate(fits[name]) != previous_audit[side]:
                raise ValueError(f"{name}: E6 fit audit disagrees with this capture")
        original = (seeds if seed else fits)[name]
        stages[0][name] = original
        if family.endswith("swept_tube"):
            entry["frozen"] = True
            for stage in stages[1:]:
                stage[name] = original
            continue
        reference_k = np.array(source["initial_xyzr_m" if seed else "controls_xyzr_m"])
        base_metrics = metrics(original,reference_k,False,bounds,test)
        entry["stages"] = [base_metrics]
        length = np.linalg.norm(reference_k[-1,:3]-reference_k[0,:3])
        fallback = np.linspace(reference_k[0,3],reference_k[-1,3],7)
        try:
            wall = [scan_walls(b,reference_k[[0,-1],:3]) for b in bounds]
        except ValueError as exc:
            entry["unresolved_profile"] = str(exc)
            for stage in stages[1:]:
                stage[name] = original
            continue
        ref_axis = (reference_k[-1,:3]-reference_k[0,:3])/length
        ref_center = reference_k[[0,-1],:3].mean(0)
        center,axis = ref_center,ref_axis
        entry["axis"] = {"selected":"reference"}
        try:
            c,a,diagnostics = stereo_axis(wall,reference_k)
            entry["axis"].update(diagnostics,stereo_direction=a.tolist(),stereo_center_m=c.tolist(),
                                 departure_deg=round(float(np.degrees(np.arccos(np.clip(a@axis,-1,1)))),2))
            scores = axis_agreement(wall,[(ref_center,ref_axis),(c,a)],length)
            entry["axis"]["cross_prediction_mm"] = np.round(scores,3).tolist()
            if np.mean(scores[1]) < np.mean(scores[0]):
                center,axis = c,a
                entry["axis"]["selected"] = "stereo"
        except ValueError as exc:
            entry["axis"]["unresolved"] = str(exc)
        k1 = make_profile(center,axis,length,fallback)
        # Reslice the original masks on the reconstructed stereo axis for E8.2–4.
        wall = [scan_walls(b,k1[[0,-1],:3]) for b in bounds]
        profiles = [k1]
        for trusted in (False,True):
            radii, evidence, accepted, side_points = estimate_radii(wall,center,axis,length,train,fallback,trusted)
            profiles.append(make_profile(center,axis,length,radii))
            key = "screened" if trusted else "unscreened"
            entry[key+"_radii_mm_L_R_depth"] = [
                [round(1000*float(x),2) if np.isfinite(x) else None for x in row] for row in evidence]
            entry[key+"_missing_stations"] = np.flatnonzero(~accepted.any(axis=1)).tolist()
            if trusted:
                entry["accepted_L_R_depth"] = accepted.astype(int).tolist()
        entry["exterior_depth_samples"] = [len(side_points),len(train)]
        if accepted.any():
            joint,entry["optimizer"] = joint_fit(wall,profiles[-1],side_points,accepted)
            profiles.append(joint)
        else:
            entry["unresolved_profile"] = "No corroborated side-wall radii; retained axis and reference dimensions"
            profiles.append(profiles[-1])
        for i,k in enumerate(profiles,1):
            mesh = mesh_from_stations(k,False)
            stages[i][name] = mesh
            values = metrics(mesh,k,False,bounds,test)
            values["axis_ends_m"] = k[[0,-1],:3].round(8).tolist()
            entry["stages"].append(values)
    labels = ["E8.0  Reference","E8.1  Stereo axis","E8.2  Section radii",
              "E8.3  Screened observations","E8.4  Joint fit"]
    output.mkdir(parents=True,exist_ok=False)
    for i,meshes in enumerate(stages):
        save_surfaces(output/f"e8_{i}.npz",meshes,frame,f"e8.{i}")
    write_overlay(output/"wrists.png",views,ranks,dict(zip(labels,stages)),outline_masks=True)
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case","masks","observed","reference","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--seed", action="append", default=[],help="Use this entity's E6 seed in the baseline")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    run(args.case,args.masks,args.observed,args.reference,args.output,args.seed)


if __name__=="__main__":
    main()
