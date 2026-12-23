"""Independently replay score, partition, repair and tie decisions from saved receipts."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from wrist_reconstruction.capture import WRISTS
from . import BRIDGE_SELECTION, reward
from .association import NoPartition, exclusive_partition
from .handoff import json_bytes


def need(ok, message):
    if not ok:
        raise ValueError(message)


def cell_digest(visible, envelope):
    digest=sha256()
    for ids in (visible,envelope):
        a=np.asarray(ids,dtype="<i8")
        digest.update(a.size.to_bytes(8,"little"))
        digest.update(a.tobytes())
    return digest.hexdigest()


def verified_profile(root, initial, profile):
    if profile is None:
        import json
        report=json.loads((root/"report.json").read_text())
        ref=Path(report["settings"])
        failed=root.name=="diagnostics" and (root/"failure.json").is_file()
        expected=Path("../../profiles") if failed else Path("../profiles")
        need(ref.parent==expected and ref.name.startswith("profile-"),"Invalid numerical profile reference")
        path=root/ref
        profile=yaml.safe_load(path.read_text())
    need(sha256(json_bytes(profile)).hexdigest()==initial["profile"],"Numerical profile differs from the frozen decision rules")
    return profile["hierarchy"]


def verify_costs(rows, weights, owner):
    for method, row in rows.items():
        if "reason" in row:
            continue
        expected=reward(row["terms"],weights)
        need(row["reward"]==expected,f"{owner}/{method}: reward differs from the recorded costs")


def verify_quality_routes(row, owners, weights, owner, exclusive, continuity=False, roles=WRISTS):
    """Recompute dimensional fractions, rewards and the stable route/retention decision."""
    from math import isclose, isfinite
    primary = row["route"]
    routes = {primary:row, **row["other_routes"]}
    need(primary not in row["other_routes"] and set(routes)=={"clearance_first","direct"},f"{owner}: route inventory changed")
    gains = {}
    for method in ("clearance_first","direct"):
        trial = routes[method]
        if "same_as" in trial:
            need(method=="direct" and trial["same_as"]=="clearance_first" and method!=primary,
                 f"{owner}: invalid duplicate connector")
            continue
        if "comparison" not in trial:
            need("quality" not in trial and trial["reason"] not in ("incumbent_reward_preferred","connectivity_improved","wrist_evidence_regressed","added_volume_has_another_owner"),
                 f"{owner}: missing bridge grade")
            continue
        quality = trial["quality"]
        pair = trial["comparison"]
        need(set(pair)=={"incumbent","bridge"}, f"{owner}: no incumbent comparison")
        verify_costs(pair,weights,owner)
        measured = quality["material"]
        lost = quality["openings"]
        volume,overlap = quality["added_mm3"],quality["overlap_mm3"]
        need(isfinite(volume) and volume>0 and 0<=overlap<=volume and quality["resolution_mm"]>0
             and isclose(quality["penetration_fraction"],overlap/volume),f"{owner}: inconsistent overlap volume")
        need(all(m["owner"] in owners and 0<m["overlap_mm3"]<=overlap for m in measured) and
             (sum(m["overlap_mm3"] for m in measured)>=overlap or isclose(sum(m["overlap_mm3"] for m in measured),overlap)),
             f"{owner}: penetration has no attributable material")
        need(len({(v["owner"],v["index"]) for v in lost})==len(lost) and
             all(v["owner"] in owners and v["aperture_mm2"]>0 and 0<=v["newly_blocked_mm2"]<=v["aperture_mm2"] and
                 isclose(v["fraction"],v["newly_blocked_mm2"]/v["aperture_mm2"]) for v in lost),f"{owner}: inconsistent opening area")
        need(quality["opening_fraction"]==max((v["fraction"] for v in lost),default=0.),f"{owner}: incorrect protected opening cost")
        before,after=row["groups_before"],trial["groups_after"]
        need(1<=after<before and trial["changed_remote_faces"]==0,f"{owner}: inconsistent bridge locality or connectivity")
        for label in ("incumbent","bridge"):
            changed=label=="bridge"
            terms=pair[label]["terms"]
            need(terms["penetration"]==(quality["penetration_fraction"] if changed else 0.) and
                 terms["opening_obstruction"]==(quality["opening_fraction"] if changed else 0.) and
                 terms["attachment"]==((after-1)/(before-1) if changed else 1.),f"{owner}: measurements differ from reward inputs")
        need(set(trial["wrists"])==set(roles),f"{owner}: missing wrist evidence")
        physical=any(v["new_conflict_px"] or v["lost_witness_px"] for v in trial["wrists"].values())
        if continuity:
            gains[method]=(before-after,pair["bridge"]["reward"]-pair["incumbent"]["reward"])
            need(trial["reason"]=="connectivity_improved",f"{owner}: invalid fixed-owner offer")
            continue
        need(physical==(trial["reason"]=="wrist_evidence_regressed"),f"{owner}: route evidence conflicts with its decision")
        if exclusive:
            need(all((v["owner"]!=owner and v["id"]==v["owner"]) if v["feature"]=="material"
                     else v["owner"]==owner for v in measured),f"{owner}: inconsistent material ownership")
            foreign=any(v["owner"]!=owner for v in measured)
            need((foreign and not physical)==(trial["reason"]=="added_volume_has_another_owner"),
                 f"{owner}: bridge decision violates exclusive material ownership")
            if foreign:
                continue
        if not physical:
            gains[method]=pair["bridge"]["reward"]-pair["incumbent"]["reward"]
            need(trial["reason"]==("connectivity_improved" if gains[method]>0 else "incumbent_reward_preferred"),
                 f"{owner}: route reward and reason disagree")
    if gains:
        winner=max(gains,key=gains.get)
        need(winner==primary and (continuity or gains[winner]>0)==(row["outcome"]=="accepted"),f"{owner}: winner differs from verified gains or tie order")
    else:
        need(row["outcome"]!="accepted",f"{owner}: accepted without a scored and admissible route")


def verify_bridges(receipt, bank, owners, semantic=None, pitch=None, config=None, weights=None):
    """Check each bounded offer, its fixed-joint identity, and any submitted inferred cells."""
    need(set(receipt["owners"])==set(owners),"Bridge receipt has a different physical inventory")
    if pitch is not None:
        need(receipt["alpha_m"]==pitch*config["alpha_pitches"] and
             receipt["offset_m"]==pitch*config["offset_pitches"],"Bridge scale differs from the frozen profile")
    from .surface_wrap import verify_surfaces
    from wrist_reconstruction.settings import settings
    cfg = config if config is not None else settings().hierarchy.wrap_bridge
    base = weights if weights is not None else settings().hierarchy.scene_reward
    verify_surfaces(receipt,bank,owners,semantic,dict(base,opening_obstruction=cfg["opening_weight"]))
    used=set()
    for name,rows in receipt["owners"].items():
        roles = semantic[name].get("views", WRISTS) if semantic is not None else WRISTS
        need(bool(rows),f"{name}: no bridge outcome")
        has_surface = name in receipt.get("surfaces",{})
        need(has_surface==any(row["outcome"]=="compared" for row in rows),f"{name}: missing surface decision")
        sites=set()
        for index,row in enumerate(rows):
            site=tuple(row.get("site",()))
            need(site not in sites and len(site) in (0,2),f"{name}: repeated or invalid bridge site")
            sites.add(site)
            if semantic is not None and site:
                edges=(semantic[name].get("assembly") or {}).get("joints",[])
                need(any(e["type"]=="fixed" and (e["parent"],e["child"])==site for e in edges),
                     f"{name}: bridge crosses an undeclared or movable joint")
            if "proposed_cells" in row:
                total,clear,wrist=(row[k] for k in ("joins_inside_wrap","joins_clear_of_other_geometry","joins_permitted_by_wrists"))
                need(0<=wrist<=clear<=total and 0<=row["proposed_cells"]<=row["wrist_permitted_cells"]<=row["unoccupied_cells"]<=row["wrap_cells"],
                     f"{name}: inconsistent bridge evidence counts")
                if not row["proposed_cells"] and row["outcome"]!="failed":
                    reason=("wrap_does_not_span_existing_fragments" if not total else "bridge_intersects_protected_geometry" if not clear
                            else "no_wrist_supported_path_inside_wrap" if not wrist else "no_local_connector")
                    need(row["reason"]==reason,f"{name}: bridge rejection disagrees with the permitted paths")
            continuity = receipt.get("selection")==BRIDGE_SELECTION
            exclusive = receipt.get("selection")=="owner_exclusive_bridge_reward"
            quality_rule = continuity or exclusive or receipt.get("selection")=="bridge_quality_reward"
            relative = quality_rule or receipt.get("selection")=="scene_reward"
            if quality_rule:
                from wrist_reconstruction.settings import settings
                bridge_config=config if config is not None else settings().hierarchy.wrap_bridge
                base=weights if weights is not None else settings().hierarchy.scene_reward
                costs=dict(base,opening_obstruction=bridge_config["opening_weight"])
                if "route" in row:
                    verify_quality_routes(row,owners,costs,name,exclusive,continuity,roles)
                    if continuity:
                        for label,trial in {row["route"]:row, **row["other_routes"]}.items():
                            if "comparison" not in trial:
                                continue
                            key=f"route/{name}/{index}/{label}"
                            need(trial.get("candidate_ref")==key and key in bank and len(bank[key])>0,
                                 f"{name}: missing scored bridge geometry")
                else:
                    need("proposed_cells" not in row and "comparison" not in row and row["outcome"]!="accepted",f"{name}: missing route receipts")
            if relative and row["reason"]=="protected_opening_or_material_intersection":
                need(row.get("blocked_by",{}).get("owner") in owners,f"{name}: no identified blocking owner")
            if relative and not quality_rule and (row["outcome"]=="accepted" or row["reason"]=="incumbent_reward_preferred"):
                need(row.get("groups_after",0)<row.get("groups_before",0) and row.get("changed_remote_faces")==0,
                     f"{name}: reward comparison requires a local connectivity improvement")
                need(set(row.get("wrists",{}))==set(roles) and
                     not any(v["new_conflict_px"] or v["lost_witness_px"] for v in row["wrists"].values()),
                     f"{name}: compared bridge conflicts with observations")
                from wrist_reconstruction.settings import settings
                comparison = row.get("comparison",{})
                need(set(comparison)=={"incumbent","bridge"}, f"{name}: missing bridge reward comparison")
                verify_costs(comparison,weights if weights is not None else settings().hierarchy.scene_reward,name)
                need((comparison["bridge"]["reward"]>comparison["incumbent"]["reward"])==(row["outcome"]=="accepted"),
                     f"{name}: bridge selection disagrees with relative reward or tie order")
            if row["outcome"]!="accepted":
                need("added_ref" not in row and "added_cells" not in row and "sha256" not in row,
                     f"{name}: an unselected bridge supplied material")
                if row.get("reason")=="wrist_evidence_regressed":
                    need(any((eye["lost_witness_px"] or eye["new_conflict_px"]) if relative else any(eye.values())
                             for eye in row["wrists"].values()),f"{name}: unexplained wrist rejection")
                continue
            need(semantic is None or site or (semantic[name]["topology"]["type"]=="solid" and
                 semantic[name]["connectivity"]=="continuous" and semantic[name]["representation"]=="compound"),
                 f"{name}: whole-object bridge violates the frozen design")
            need(row["changed_remote_faces"]==0,f"{name}: accepted bridge changed nonlocal material")
            need(row["reason"]=="connectivity_improved" and row["groups_after"]<row["groups_before"],
                 f"{name}: accepted bridge did not improve connectivity")
            need(set(row["wrists"])==set(roles) and
                 (continuity or all((not wrist["new_conflict_px"] and not wrist["lost_witness_px"]) if relative else not any(wrist.values())
                     for wrist in row["wrists"].values())),
                 f"{name}: accepted bridge conflicts with observations")
            key=f"wrap/{name}/{index}"
            need(row["added_ref"]==key and key in bank,f"{name}: missing accepted bridge geometry")
            cells=bank[key]
            need(cells.dtype.kind in "iu" and cells.ndim==1 and len(cells)==row["added_cells"]>0 and
                 (np.diff(cells)>0).all() and cell_digest([],cells)==row["sha256"],
                 f"{name}: bridge geometry differs from the recorded cells")
            need(not np.intersect1d(cells,bank[name+"/visible"]).size and
                 not np.setdiff1d(cells,bank[name+"/inferred"]).size,f"{name}: bridge mixes observed and inferred material")
            if continuity:
                need(np.array_equal(bank[row["candidate_ref"]],cells),f"{name}: selected route geometry changed")
            used.add(key)
    need(used=={k for k in bank if k.startswith("wrap/")},"Undeclared geometry in the bridge bank")


def verify_scene(decision, plan, bank=None, *, owners=None, bridges=None):
    rows=decision["workers"]
    need(list(rows)==list(plan["scene_workers"]),"Scene candidates differ from the frozen profile")
    if "by_owner" in decision:
        verify_owner_selection(decision,plan,bank,owners,bridges)
        return
    verify_costs(rows,plan["scene_reward"],"scene")
    eligible=[method for method in rows if rows[method].get("admissible")]
    winner=max(eligible,key=lambda m:(rows[m]["continuous_objects"],rows[m]["reward"])) if eligible else "retained_visible"
    need(winner==decision["selected"],"Scene winner differs from the eligible, ranked candidates")


def check_part(key, row, plan, round_no):
    workers=row["workers"]
    verify_costs(workers,plan["part_reward"],key)
    valid=[m for m in plan["part_workers"] if m in workers and "reward" in workers[m]]
    unique={}
    for m in sorted(valid,key=lambda m:-workers[m]["reward"]):
        unique.setdefault(workers[m]["geometry_sha256"],m)
    expected=[f"r{round_no}/{m}" for m in list(unique.values())[:plan["retain_parts"]]]
    need(expected==row["retained"],f"{key}: retained rank, distinct geometry or tie order changed")


def check_association(stage, part_owners, inventory, plan, previous):
    groups=sorted({inventory[n][0] for n in stage["trials"]})
    comparisons=stage["comparisons"]
    need(set(comparisons)==(set(groups) if previous is not None else set()),"Missing or unexpected local repair comparison")
    accepted=[]
    for group in groups:
        names=sorted(n for n,v in inventory.items() if v[0]==group)
        keys=[key for key,owner in part_owners.items() if inventory[owner][0]==group]
        options={}
        for n in names:
            rows=stage["trials"][n]["workers"]
            verify_costs(rows,plan["object_reward"],n)
            options[n]={m:SimpleNamespace(owner=n,method=m,choices=rows[m]["parts"],score=rows[m]["reward"])
                        for m in plan["object_workers"] if "parts" in rows[m]}
        try:
            winners=exclusive_partition(names,options,keys,plan["partition_states"])
        except NoPartition:
            winners={}
        adopt=True
        if previous is not None:
            grades=comparisons[group]
            adopt=grades["challenger"]>grades["incumbent"]
            if adopt:
                accepted.append(group)
        for n in names:
            method=winners[n].method if winners else "retained_parts"
            need(stage["trials"][n]["selected"]==method,f"{n}: exclusive partition or tie changed")
            output=stage["ownership"][n]
            if not adopt:
                need(output==previous[n],f"{n}: unsuccessful local repair changed the retained geometry")
            elif winners:
                need(output==dict(worker=method,parts=winners[n].choices),f"{n}: winning object did not reach the handoff")
            else:
                need(output["worker"]==method and set(output["parts"])=={k for k in keys if part_owners[k]==n},
                     f"{n}: failure fallback reassigned a frozen part")
    need(sorted(stage["accepted_groups"])==accepted,"Repair acceptance differs from recorded comparison")
    if previous is not None:
        for n in set(inventory)-stage["trials"].keys():
            need(stage["ownership"][n]==previous[n],f"{n}: an unaffected object changed during repair")


def verify_owner_selection(decision, plan, bank, owners, bridges):
    """Replay all owner ranks and link the actual selected cells to each downstream layer."""
    from .scene import choose
    if bank is not None:
        whole_refs = set()
        for name, entry in decision.get("whole_evidence",{}).items():
            refs = ["whole/"+name+"/"+suffix for suffix in ("strict","registered")]
            whole_refs.update(refs)
            need(all(key in bank for key in refs),f"{name}: missing frozen envelope")
            strict, registered = (bank[key] for key in refs)
            need(len(strict)==entry["strict_cells"] and len(registered)==entry["registered_cells"]
                 and not np.setdiff1d(strict,registered).size
                 and cell_digest(strict,registered)==entry["geometry_sha256"], f"{name}: changed frozen envelope")
        need(whole_refs=={k for k in bank if k.startswith("whole/")},"Undeclared whole mask geometry")
    by_owner=decision["by_owner"]
    if owners is not None:
        need(set(by_owner)==owners,"Unexpected residual owner inventory")
    counts={m:0 for m in plan["scene_workers"]}
    references=set()
    for name,record in by_owner.items():
        rows=record["candidates"]
        need(list(rows)==list(counts),f"{name}: incorrect completion order")
        graded={k:v for k,v in rows.items() if "reward" in v}
        verify_costs(graded,plan["scene_reward"],name)
        prior=set()
        for method, row in rows.items():
            if "same_geometry_as" in row:
                need(row["same_geometry_as"] in prior,f"{name}: invalid duplicate completion")
            elif "reward" in row:
                counts[method]+=1
                prior.add(method)
                if bank is not None:
                    keys=[f"offer/{name}/{method}/{kind}" for kind in ("front","hidden")]
                    references.update(keys)
                    need(all(k in bank for k in keys),f"{name}: missing completion geometry")
                    front,hidden=(bank[k] for k in keys)
                    need(len(front)>0 and not np.intersect1d(front,hidden).size and
                         all(x.ndim==1 and x.dtype.kind in "iu" and np.all(x[1:]>x[:-1]) for x in (front,hidden))
                         and cell_digest(front,hidden)==row["geometry_sha256"],f"{name}: completion cells changed")
        label=choose(rows)
        need(label==record["selected"],f"{name}: wrong owner winner or tie order")
        if bank is None:
            continue
        if label=="retained_visible":
            front,hidden=bank["incumbent/"+name],np.empty(0,np.int64)
        else:
            prefix=f"offer/{name}/{label}/"
            front,hidden=bank[prefix+"front"],bank[prefix+"hidden"]
        observed=bank[name+"/visible"]
        base=f"completion/{name}/base"
        if base in bank:
            received=np.setdiff1d(bank[base],observed)
        else:
            received=bank[name+"/inferred"]
            for key in bank:
                if key.startswith(f"wrap/{name}/"):
                    received=np.setdiff1d(received,bank[key])
            trial=(bridges or {}).get("surfaces",{}).get(name,{})
            if trial.get("selected")=="wrap":
                received=np.setdiff1d(received,bank[f"surface/{name}/added"])
        need(not np.setdiff1d(observed,front).size and not np.setdiff1d(received,hidden).size
             and cell_digest(observed,received)==record["received_sha256"],f"{name}: winner lost in scene handoff")
    if bank is not None:
        need(references=={k for k in bank if k.startswith("offer/")},"Undeclared completion geometry")
    expected="per_object" if not by_owner or any(counts.values()) else "retained_visible"
    need(decision["selected"]==expected and decision["distinct_geometries"]==sum(counts.values())
         and decision["workers"]=={k:dict(evaluated=v,admissible=bool(v)) for k,v in counts.items()},
         "Completion summary differs from the owner decisions")
