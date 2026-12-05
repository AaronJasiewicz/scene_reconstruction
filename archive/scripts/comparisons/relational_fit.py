"""Regenerate the E7 wrist overlays, matched mesh views and cross-stage measurements from the archive."""
import json
from pathlib import Path

archive = Path(__file__).resolve().parents[2]
import runpy

import numpy as np
from scipy.ndimage import distance_transform_edt

from scene_reconstruction.cases import case_sources
from scene_reconstruction.relational_fit import stations
from scene_reconstruction.replay import load_segmented_views
from scene_reconstruction.scene_priors import contacts
from scene_reconstruction.silhouette import SIDES
from scene_reconstruction.surfaces import load_surfaces
from scene_reconstruction.views import projected_labels, write_overlay


def main():
    out = archive / "outputs" / "task_00031_relational_fit"
    case = archive / "inputs/task_00031"
    e6 = (archive / "outputs/task_00031_ranked_shapes")
    scene, capture = case_sources(case)
    names = json.loads((case/"prompts.json").read_text())
    views = load_segmented_views(capture, scene["transforms"], names,
                                 saved_masks=archive/"outputs/task_00031_priorda_masked/masks.npz")
    tips = json.loads((archive/"outputs/task_00031_exterior_band/comparison.json").read_text())["banana_tip_xy"]
    e6_report = json.loads((e6/"report.json").read_text())
    data = {"E6 seed":load_surfaces(e6/"seeds.npz")[0], "E6 fit":load_surfaces(e6/"selected.npz")[0]}
    reports = {key:json.loads((out/key/"report.json").read_text()) for key in
               ("s1_01","s1_05","s1_10","s2","s3","s4","s5")}
    rows = reports["s3"]["relations"]
    plane = np.asarray(reports["s3"]["plane"]["coefficients"])
    records = {}
    def record(label, meshes, shapes):
        gaps = contacts(rows, shapes, plane)
        record = records[label] = {"signed_gaps_mm":{"/".join(k):round(v,2) for k,v in gaps.items()}}
        record["banana_tip_gaps_px"] = {}
        for side in SIDES:
            dist = distance_transform_edt(projected_labels(views[side], [meshes["banana"]])==0)
            record["banana_tip_gaps_px"][side] = [round(float(dist[y,x]),1) for x,y in tips[side]]
    for stage,field in (("E6 seed","initial_xyzr_m"), ("E6 fit","controls_xyzr_m")):
        shapes = {}
        for name,o in e6_report["objects"].items():
            family = o["selected"]
            tube = family.endswith("swept_tube")
            shapes[name] = (stations(np.array(o["candidates"][family][field]),tube),tube)
        record(stage,data[stage],shapes)
    for key,report in reports.items():
        meshes = load_surfaces(out/key/"selected.npz")[0]
        shapes = {}
        for name,o in report["objects"].items():
            tube = o["family"].endswith("swept_tube")
            shapes[name] = (stations(np.array(o["controls"]),tube),tube)
        record(key,meshes,shapes)
        if key=="s4":
            seed_meshes = load_surfaces(out/key/"seeds.npz")[0]
            seed_shapes = {}
            for name,o in report["objects"].items():
                family = o["family"]
                tube = family.endswith("swept_tube")
                seed_shapes[name] = (stations(np.array(o["candidates"][family]["seed"]),tube),tube)
            record("E7.4 selected family seed",seed_meshes,seed_shapes)
        for name,o in report["objects"].items():
            m = o["metrics"]
            records[key][name] = dict(family=o["family"], visible_iou=m["visible_iou"],
                                      heldout_mm=np.round(m["heldout_mm"],2).tolist(),
                                      length_mm=round(m["length_mm"],1), tilt_deg=round(m["tilt_deg"],1))
        label = {"s1_01":"E7.1   0.1%","s2":"E7.2   Priors","s3":"E7.3   Support",
                 "s4":"E7.4   Extend ends","s5":"E7.5   Select"}.get(key)
        if label:
            data[label] = meshes
    panels = list(data.items())
    runpy.run_path(str(Path(__file__).with_name("hard_hull.py")))["sheet"](
        out/"meshes.png", [panels,panels], names,
        ["Two opposing views at common scale.   Gold  banana      Cyan  receiving beaker      Pink  source beaker"])
    write_overlay(out/"wrists.png",views,names,data,outline_masks=True)
    (out/"comparison.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
