"""Replay E7 as controlled, cumulative comparisons against an unchanged stereo capture."""
import argparse
import json
from pathlib import Path

import numpy as np

from .cases import case_sources
from .e81.settings import settings
from .hard_hull import Boundary, measured_split
from .ranked_shapes import envelope_distance, fit_shape, mesh_from_stations, select, straight_seed, validate_ranks
from .replay import load_segmented_views
from .scene_priors import ExteriorRule, ask_relations, contacts, parameters, relation_cost, seed_prior, support_plane, validate_relations
from .silhouette import SIDES
from .stereo_centerline import medial_path, spline_basis, stereo_seed
from .surfaces import load_surfaces, save_surfaces


def stations(k, tube):
    return spline_basis(np.linspace(0, 1, settings().fit.mesh_stations), len(k)) @ k if tube else k


def inputs(options, bounds, train, stage):
    """Build per-family seeds and uncertainty from the depth split, silhouettes and optional endpoint observations."""
    out = {}
    cache = {}
    for family in options:
        tube = family.endswith("swept_tube")
        if tube not in cache:
            views = [b.view for b in bounds]
            splits = [train[i::3] for i in range(3) if len(train[i::3])>=8]
            if tube:
                paths = [medial_path(b.original) for b in bounds]
                checked = bounds if stage>=4 else None
                seed, info = stereo_seed(views,paths,train,4.,endpoint_bounds=checked)
                alternatives = [(1.,seed)]
                if stage>=2:
                    for split in splits:
                        try:
                            alt,_ = stereo_seed(views,paths,split,4.,endpoint_bounds=checked)
                        except ValueError:
                            continue
                        alternatives.append((1.,alt))
                coverage = min(info["span"])
            else:
                alternatives = straight_seed(views,bounds,train,alternatives=True)
                cost,seed = min(alternatives,key=lambda entry:entry[0])
                if stage>=2:
                    for split in splits:
                        # Normalize costs within each resample, preserving within-split axis ambiguity.
                        axes = straight_seed(views,bounds,split,alternatives=True)
                        minimum = min(a for a,_ in axes)
                        alternatives.extend((cost + (a-minimum)*cost/max(minimum,1.), k) for a,k in axes)
                info,coverage = {},1.
            cache[tube] = seed, alternatives, info, coverage
        seed, alternatives, info, coverage = cache[tube]
        seed = seed.copy()
        if family in ("uniform_swept_tube","cylinder"):
            seed[:,3] = np.median(seed[:,3])
            alternatives = [(c,np.column_stack((k[:,:3],np.full(len(k),np.median(k[:,3]))))) for c,k in alternatives]
        prior,stats = seed_prior(seed,alternatives,tube,coverage)
        out[family] = (seed,tube,prior,{**info,"uncertainty":stats})
    return out


def hypotheses(case, mask_path, raw_path, ranks):
    scene, capture = case_sources(case)
    prompts = json.loads((case/"prompts.json").read_text())
    validate_ranks(ranks,prompts)
    views = load_segmented_views(capture,scene["transforms"],prompts,saved_masks=mask_path)
    raw,frame,_ = load_surfaces(raw_path)
    if set(raw)!=set(prompts) or frame!=scene["frame"]:
        raise ValueError("Partial surface frame or instances differ from capture")
    objects = {}
    for n in ranks:
        bounds = [Boundary(views[s],n,4.,6.,True) for s in SIDES]
        train,test = measured_split(raw[n],views,n)
        objects[n] = (bounds,train,test)
    return scene,capture,views,objects


def measure(k, tube, audit, heldout):
    st = stations(k,tube)
    held = abs(envelope_distance(heldout,st,tube))*1000
    center,axis,size = parameters(st)
    return dict(visible_iou=[a["visible_iou"] for a in audit.values()],
                exterior_percent=[100*a["violating_pixels"]/max(a["footprint_px"],1) for a in audit.values()],
                max_exterior_px=[a["max_exterior_px"] for a in audit.values()],
                heldout_mm=np.percentile(held,[50,90]).tolist(),
                center_m=center.tolist(), length_mm=size[0]*1000,
                diameters_mm=(2000*st[[0,-1],3]).tolist(),
                tilt_deg=float(np.degrees(np.arccos(np.clip(abs(axis[2]),0,1)))))


def observation_frontier(metrics):
    """Keep admitted options unless another is at least as good in both wrists and held-out median depth."""
    costs = {key:np.r_[-np.array(row["visible_iou"]),row["heldout_mm"][0]]
             for key,row in metrics.items() if row["admitted"]}
    return {k for k,v in costs.items() if not any(np.all(w<=v) and np.any(w<v) for w in costs.values())}


def run(args):
    ranks = json.loads((args.case/"shape_hypotheses.json").read_text())
    scene,capture,views,objects = hypotheses(args.case,args.masks,args.observed,ranks)
    rule = ExteriorRule(args.percent,args.max_px)
    stage = args.stage
    rows,plane,plane_info = [],None,{}
    if stage>=3:
        if args.relations is None:
            raise ValueError("Supply --relations for E7.3 and later")
        if args.ask_astra and not args.relations.exists():
            rows = ask_relations(capture,ranks,args.model)
            with args.relations.open("x") as stream:
                stream.write(json.dumps(rows,indent=2)+"\n")
        else:
            rows = json.loads(args.relations.read_text())
        validate_relations(rows,ranks)
        if any(r["region"]=="plane" for r in rows):
            plane,plane_info = support_plane(views,args.case/"visibility_controls.npz",scene)
    sigma = max(6.,plane_info.get("wrist_separation_mm",0.))
    report = {"stage":stage,"exterior_percent_limit":args.percent,"max_displacement_px":args.max_px,
              "plane":plane_info,"objects":{}}
    if plane is not None:
        report["plane"].update(coefficients=plane.tolist(),sigma_mm=sigma)
    states, families, meshes, templates = {}, {}, {}, {}
    # E7.5 consumes the preceding deterministic fits; no new geometry optimization.
    saved = json.loads(args.previous.read_text()) if args.previous else None
    if stage==5 and (not saved or saved["stage"]!=4 or saved["exterior_percent_limit"]!=args.percent
                     or saved["max_displacement_px"]!=args.max_px or saved["case"]!=scene["task_id"]
                     or saved["relations"]!=rows or saved["plane"]!=report["plane"]):
        raise ValueError("Stage 5 needs a matching stage 4 report")
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if baseline and (stage!=5 or baseline["stage"]!=3 or any(
        baseline[k]!=saved[k] for k in ("case","exterior_percent_limit","max_displacement_px","relations","plane"))):
        raise ValueError("The optional pre-extension baseline must be a matched E7.3 report")
    report.update(case=scene["task_id"],relations=rows)
    for n, options in ranks.items():
        bounds, train, test = objects[n]
        entries = report["objects"][n] = {"candidates": {}}
        templates[n] = {}
        feasible = {}
        for group in ([f for f in options if f.endswith("swept_tube")],
                      [f for f in options if not f.endswith("swept_tube")]):
            if not group:
                continue
            try:
                templates[n].update(inputs(group,bounds,train,stage))
            except ValueError as exc:
                entries["candidates"].update({f:{"reason":str(exc)} for f in group})
        for family in options:
            if family not in templates[n]:
                continue
            seed,tube,prior,meta = templates[n][family]
            if stage==5:
                continue
            penalty = (lambda k, st: prior(k)) if stage>=2 else None
            mesh,item = fit_shape(family,seed,bounds,train,test,admission=rule,penalty=penalty)
            item.update(seed=seed.tolist(),initialization=meta)
            entries["candidates"][family] = item
            if mesh is not None:
                feasible[family] = mesh,np.asarray(item["controls_xyzr_m"])
        best = saved["objects"][n]["family"] if stage==5 else select(entries["candidates"])
        entries["family"] = best
        if best is None:
            continue
        seed,tube,_,_ = templates[n][best]
        if stage==5:
            if not np.allclose(seed,saved["objects"][n]["candidates"][best]["seed"],atol=1e-10,rtol=0):
                raise ValueError("Wrong saved initialization")
            k = np.asarray(saved["objects"][n]["controls"])
            mesh = mesh_from_stations(stations(k,tube),tube)
        else:
            mesh,k = feasible[best]
        families[n],states[n],meshes[n] = best,k,mesh

    def shapes():
        return {n:(stations(k,templates[n][families[n]][1]),templates[n][families[n]][1]) for n,k in states.items()}

    def scene_gaps():
        return {"/".join(key):value for key,value in contacts(rows,shapes(),plane).items()}

    if 3<=stage<=4:
        # Block-coordinate minimization. Compare to the feasible incumbent with the same neighbors.
        for sweep in range(2):
            moved = False
            for n,family in families.items():
                linked = [r for r in rows if n in (r["object"],r["target"])]
                if not linked:
                    continue
                seed,tube,prior,_ = templates[n][family]
                fixed = shapes()
                def energy(k,st):
                    # Contact evaluations use the same 33-section geometry in every block.
                    gaps = contacts(linked,{**fixed,n:(stations(k,tube),tube)},plane)
                    return prior(k) + relation_cost(gaps,sigma)
                bounds,train,test = objects[n]
                mesh,item = fit_shape(family,seed,bounds,train,test,admission=rule,penalty=energy,initial=states[n])
                accepted = bool(mesh is not None and item["fit_cost"]+1e-5 < item["start_cost"])
                report["objects"][n].setdefault("relation_updates",[]).append({
                    "sweep":sweep+1,"accepted":accepted,"objective_before_after":[item["start_cost"],item["fit_cost"]]})
                if accepted:
                    states[n],meshes[n] = np.array(item["controls_xyzr_m"]), mesh
                    moved = True
            if not moved:
                break
    if stage==5:
        choices, current = {}, {}
        for n in ranks:
            opts = choices[n] = {}
            entry = report["objects"][n]
            entry["selection"] = {}
            old = saved["objects"][n]
            for family in ranks[n]:
                if family not in templates[n]:
                    continue
                seed,tube,prior,_ = templates[n][family]
                old_trial = old["candidates"][family]
                if "seed" in old_trial and not np.allclose(seed,old_trial["seed"],atol=1e-10,rtol=0):
                    raise ValueError("Saved and current seed disagree")
                candidates = {"seed":seed}
                if family==old["family"]:
                    candidates["fit"] = np.array(old["controls"])
                if "visible_iou" in old_trial:
                    independent = np.array(old_trial["controls_xyzr_m"])
                    if "fit" not in candidates:
                        candidates["fit"] = independent
                    elif not np.array_equal(independent, candidates["fit"]):
                        candidates["independent_fit"] = independent
                if baseline and baseline["objects"][n]["family"]==family:
                    candidates["pre_extension_fit"] = np.array(baseline["objects"][n]["controls"])
                for source,k in candidates.items():
                    key = family+"/"+source
                    st = stations(k,tube)
                    mesh = mesh_from_stations(st,tube)
                    audit,ok = rule(mesh,objects[n][0])
                    metrics = measure(k,tube,audit,objects[n][2])
                    # Fixed size scale across seeds and fits of one family, so shrinkage cannot cheapen errors.
                    radius = np.mean(seed[:,3])*1000
                    score = metrics["heldout_mm"][0] + radius*(1-min(metrics["visible_iou"])) + prior(k)
                    entry["selection"][key] = {"admitted":ok,"score":score,**metrics}
                    if ok:
                        opts[key] = (family,k,mesh,score)
            if opts:
                eligible = observation_frontier(entry["selection"])
                for key, row in entry["selection"].items():
                    row["on_observation_frontier"] = key in eligible
                incumbent = (old["family"]+"/fit") if old["family"] else None
                if incumbent is not None and incumbent not in opts:
                    raise ValueError("Saved incumbent failed revalidation")
                opts = choices[n] = {k:v for k,v in opts.items() if k in eligible}
                key = incumbent if incumbent in opts else min(opts,key=lambda x:opts[x][3])
                current[n] = key
                families[n],states[n],meshes[n],_ = opts[key]
        # Contact feasibility and scores are evaluated with current neighbors after every switch.
        # The finite scene score decreases strictly on each accepted move.
        while True:
            changed = False
            for n,old in list(current.items()):
                original = shapes()
                old_gaps = contacts(rows,original,plane)
                best_key = old
                best = choices[n][old][3] + relation_cost(old_gaps,sigma)
                for key,(family,k,mesh,unary) in choices[n].items():
                    tube = templates[n][family][1]
                    gaps = contacts(rows,{**original,n:(stations(k,tube),tube)},plane)
                    if set(gaps)!=set(old_gaps):
                        continue
                    value = unary + relation_cost(gaps,sigma)
                    if value < best-1e-7:
                        best,best_key = value,key
                if best_key!=old:
                    current[n] = best_key
                    families[n],states[n],meshes[n],_ = choices[n][best_key]
                    changed = True
            if not changed:
                break
        for n,key in current.items():
            report["objects"][n].update(family=families[n],source=key.split("/")[-1])
    report["signed_gaps_mm"]=scene_gaps()
    report["unevaluated_relations"] = [row for row in rows if
        "/".join([row["object"],row["target"],row["region"]]) not in report["signed_gaps_mm"]]
    initial_meshes = {}
    for n,k in states.items():
        seed,tube,_,_ = templates[n][families[n]]
        initial_meshes[n] = mesh_from_stations(stations(seed,tube),tube)
        if stage == 5 and report["objects"][n].get("source") == "pre_extension_fit":
            source_seed = np.array(baseline["objects"][n]["candidates"][families[n]]["seed"])
            initial_meshes[n] = mesh_from_stations(stations(source_seed,tube),tube)
        audit,ok = rule(meshes[n],objects[n][0])
        if not ok:
            raise ValueError("Selected mesh disagrees with its audit")
        report["objects"][n].update(controls=k.tolist(),metrics=measure(k,tube,audit,objects[n][2]))
        print(f"E7.{stage} {n}: {families[n]}",flush=True)
    serialized = json.dumps(report,indent=2,allow_nan=False)+"\n"
    args.output.mkdir(parents=True,exist_ok=False)
    save_surfaces(args.output/"selected.npz",meshes,scene["frame"],f"e7.{stage}")
    save_surfaces(args.output/"seeds.npz",initial_meshes,scene["frame"],f"e7.{stage}_seeds")
    (args.output/"report.json").write_text(serialized)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("case","masks","observed","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--stage",type=int,choices=range(1,6),required=True)
    p.add_argument("--percent",type=float,default=.1)
    p.add_argument("--max-px",type=float,default=2.)
    p.add_argument("--relations",type=Path)
    p.add_argument("--previous",type=Path,help="Matching E7.4 report for E7.5")
    p.add_argument("--baseline",type=Path,help="Also re-audit the matched E7.3 fits before endpoint extension")
    p.add_argument("--ask-astra",action="store_true")
    p.add_argument("--model",default="gpt-6-astra")
    args=p.parse_args()
    if args.output.exists():
        p.error("Use a new output directory")
    run(args)


if __name__=="__main__":
    main()
