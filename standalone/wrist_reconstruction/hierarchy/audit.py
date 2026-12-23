"""Audit one published hierarchy and all cross-stage references without invoking a model."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .handoff import digest_file, json_bytes, location, read


def require(condition, message):
    if not condition:
        raise ValueError(message)



def check_assembly_parts(parts, history, ranked):
    """Verify direct links to built material. Older runs predate the optional part ledger."""
    expected = {p["id"] for p in parts}
    bank = history["part_candidates"]
    require(set(bank) == expected, "Assembly candidate bank differs from the declared parts")
    for entries in bank.values():
        for key, row in entries.items():
            if "same_as" in row:
                original = entries.get(row["same_as"], {})
                require("same_as" not in original and ("loss" in original or "failure" in original),
                        f"Invalid or indirect part alias {key}")
    for label, trial in ranked.items():
        require(set(trial.get("parts", {})) == expected, f"Incomplete assembly {label}")
        for part, key in trial["parts"].items():
            row = bank[part].get(key, {})
            require("loss" in row and "failure" not in row and "same_as" not in row
                    and row.get("iou") == trial.get("part_wrist_iou", {}).get(part),
                    f"{label} has no matching material evidence for {part}")


def check_claims(ownership, inventory, parts, candidates):
    require(set(ownership)==set(inventory), "Association inventory differs from the frozen physical IDs")
    claims = {}
    for owner, fit in ownership.items():
        for key, candidate in fit["parts"].items():
            require(key in parts and key not in claims, f"Duplicate or undeclared part {key}")
            require(parts[key]==inventory[owner][0],
                    f"Part {key} crosses group ownership")
            if isinstance(candidate,str):
                require(candidate in candidates[key],f"{key} references a non-retained candidate {candidate}")
            else:
                require(isinstance(candidate,dict) and bool(candidate.get("reason")) and not candidates[key],
                        f"Absent, invalid or discarded geometry for {key}")
            claims[key]=owner
    require(set(claims)==set(parts),"Some declared parts have no physical owner")


def check_bank(root, row, folder, keys, known, grid_size):
    round_no = row["round"]
    with np.load(location(root,row["bank"]),allow_pickle=False) as archive:
        referenced=set()
        for key, obj in row["parts"].items():
            require(obj["outcome"]==("retained" if obj["retained"] else "unsupported"),f"{key}: inconsistent part state")
            require(bool(obj.get("reason")) or bool(obj["retained"]),f"{key}: missing evidence outcome")
            for side,crop in obj["crops"].items():
                a,b,c,d=crop["xyxy_exclusive"]
                require(c>a and d>b and min(a,b)>=0,f"{key}: invalid crop coordinates")
                for suffix in ["rgb","mask"]+(["alternate"] if crop["alternate"] else []):
                    with Image.open(location(root,f"{folder}/{key}/{side}_{suffix}.png")) as im:
                        require(im.size==(c-a,d-b),f"{key}: crop registration mismatch")
                with np.load(location(root,f"{folder}/{key}/{side}_depth.npz"),allow_pickle=False) as z:
                    require(z["depth_m"].shape==(d-b,c-a),f"{key}: optical-depth registration mismatch")
            for candidate in obj["retained"]:
                method=candidate.partition("/")[2]
                require(candidate==f"r{round_no}/{method}" and "reward" in obj["workers"].get(method,{}),
                        f"{key}: retained candidate has no matching reward")
                prefix=f"{key}/{candidate}/"
                for variant in ("visible","envelope"):
                    ref=prefix+variant
                    require(ref in archive.files,f"Missing {ref} in candidate bank")
                    cells=archive[ref]
                    require(cells.dtype.kind in "iu" and cells.ndim==1 and len(cells)>0 and
                            np.all(cells[1:]>cells[:-1]) and 0<=cells[0]<=cells[-1]<grid_size,
                            f"Invalid cell IDs in {ref}")
                    referenced.add(ref)
                require(not np.setdiff1d(archive[prefix+"visible"],archive[prefix+"envelope"]).size,
                        f"Visible support outside the candidate envelope for {key}")
                if row["version"]>=3:
                    from .decisions import cell_digest
                    require(cell_digest(archive[prefix+"visible"],archive[prefix+"envelope"])==obj["workers"][method]["geometry_sha256"],f"{key}: retained geometry differs from the graded candidate")
                known.setdefault(key,set()).add(candidate)
            known.setdefault(key,set())
            keys[key]=obj["group"]
        require(set(archive.files)==referenced,"The part bank and its declared candidates differ")


def check_wrist_counts(row, owner, side):
    """Check physical count identities even when the original capture is unavailable."""
    label = f"{owner}/{side}"
    require(isinstance(row,dict), f"{label}: missing wrist measurements")
    depth_only = row.get("mode") == "depth_only"
    fields = (("projected_px","usable_depth_px","free_px","foreign_px") if depth_only else
              ("mask_px","uncovered_px","exterior_px","free_px","foreign_px","agreeing_raw_px",
               "corroborated_raw_px","ambiguous_front_px"))
    require(all(type(row.get(k)) is int and row[k] >= 0 for k in fields), f"{label}: invalid pixel count")
    if depth_only:
        require(max(row["free_px"],row["foreign_px"]) <= row["usable_depth_px"] <= row["projected_px"],
                f"{label}: inconsistent depth ray counts")
        return
    area = row["mask_px"]
    iou = row.get("iou")
    require(area > 0 and row["uncovered_px"] <= area and
            row["agreeing_raw_px"] <= row["corroborated_raw_px"] <= area and
            row["free_px"] <= row["exterior_px"], f"{label}: inconsistent localized pixel counts")
    # Exterior counts exclude pixels within the registration band, so the exact
    # union may be larger than mask + exterior. This bound is valid for both.
    upper = (area-row["uncovered_px"])/(area+row["exterior_px"])
    require(type(iou) in (int,float) and 0 <= iou <= upper, f"{label}: impossible intersection over union")


def verify_material_groups(surface, item, topology, owner):
    """Recount continuous material using the physical representation recorded at export."""
    info = item["connectivity"]
    if info["expected"] != "continuous":
        return
    from wrist_reconstruction.assembly.material import shell_groups
    if "assembly" in topology:
        from wrist_reconstruction.assembly.connectivity import assembly_groups
        require(item.get("geometry")==topology["assembly"],f"{owner}: assembly description changed")
        measured = assembly_groups(surface, topology["assembly"])
    elif item["design"]=="sealed_hollow" and topology["geometry"]=="uniform_shell":
        # Disconnected inward-facing skins may bound multiple internal cavities.
        # The shell constructor validates this design; counting boundary skins alone
        # would misclassify the number of connected material bodies.
        require(info.get("material_groups")==1, f"{owner}: inconsistent sealed shell record")
        return
    else:
        measured = shell_groups(surface)
    require(info.get("material_groups")==measured, f"{owner}: material group count differs from PLY")
    if info["result"]=="satisfied":
        require(measured==1, f"{owner}: disconnected continuous material reported as satisfied")


def audit(root, *, inspection=False, profile=None):
    root=Path(root)
    previous="hierarchy/00_input.json"
    initial=read(root,previous,"input")
    source=json.loads(location(root,initial["proposals_ref"]).read_text())
    semantic=json.loads(location(root,initial["semantics_ref"]).read_text())
    withheld_input = source.get("withheld_observations", [])
    require(source["capture"]==semantic["capture"] and source["instruction"]==semantic["instruction"],
            "Proposals and expanded identities refer to different inputs")
    require(hashlib.sha256(json_bytes(source)).hexdigest()==initial["source_sha256"]["proposals"],"Visual proposal changed")
    require(list(semantic["objects"])==initial["objects"],"Physical inventory changed")
    from .contract import attributes, needs_template
    pinned = initial["source_sha256"]
    strict = initial["version"] >= 2
    if strict:
        require({"object_contract","physical_observations"} <= pinned.keys(),"Unpinned physical attributes")
    if strict:
        require(pinned["physical_observations"] == hashlib.sha256(json_bytes(semantic["objects"])).hexdigest(),
                "The frozen object observations or attributes changed")
        contracts = {n:attributes(row) for n,row in semantic["objects"].items()}
        require(pinned["object_contract"]==hashlib.sha256(json_bytes(contracts)).hexdigest(),"Object contract changed")
    verify=initial["version"]>=3
    if verify:
        from .decisions import verified_profile, check_part, check_association, verify_scene
        rules=verified_profile(root,initial,profile)
    previous_ownership=None
    part_owners={}
    inventory={n:(s.get("mask_group") or n,n) for n,s in semantic["objects"].items()}
    known,parts={},{}
    totals=dict(part=0,object=0,scene=0)
    grid_size=0
    retry=[]
    locked={}
    rounds=[]
    receipts=[initial]
    for number in range(1,initial["workers"]["max_rounds"]+1):
        ref=f"hierarchy/01_parts_r{number}.json"
        stage=read(root,ref,"parts")
        require(stage["parent"]==previous and stage["round"]==number,"Part transition out of order")
        if number>1:
            require(set(stage["parts"])==set(retry),"Local repair exceeded or missed the nominated parts")
        grid=stage["lattice"]
        if "shape" in grid:
            grid_size=int(np.prod(grid["shape"],dtype=np.int64))
        check_bank(root,stage,"hierarchy/crops",parts,known,grid_size)
        for k,r in stage["parts"].items():
            part_owners[k]=r["provisional_owner"]
            if verify:
                check_part(k,r,rules,number)
            if strict and number==2:
                sides=r.get("replaced_wrists",[])
                require(bool(sides) and all(r["crops"].get(s,{}).get("alternate") for s in sides),
                        f"{k}: repair did not identify original alternate wrist masks")
            require(r["provisional_owner"] in inventory and inventory[r["provisional_owner"]][0]==r["group"],
                    f"Invalid parent for {k}")
            if strict:
                owner=r["provisional_owner"]
                regions=semantic["objects"][owner].get("region_parts",[])
                if not regions or any(p["id"]==r["region"] and p.get("anchor")==owner for p in regions):
                    locked[k]=owner
            require(not r["workers"] or list(r["workers"])==initial["workers"]["part"],f"{k}: part worker list differs")
            totals["part"]+=len(r["workers"])
        receipts.append(stage)
        previous=f"hierarchy/02_objects_r{number}.json"
        obj=read(root,previous,"objects")
        require(obj["parent"]==ref and obj["round"]==number,"Object transition out of order")
        check_claims(obj["ownership"],inventory,parts,known)
        require(all(p in obj["ownership"][n]["parts"] for p,n in locked.items()),
                "A declared or anchored part changed physical owner")
        affected={v["group"] for v in stage["parts"].values()}
        for name, run in obj["trials"].items():
            require(name in inventory and inventory[name][0] in affected and run["anchor"] in parts,"Invalid physical owner or anchor")
            require(list(run["workers"])==initial["workers"]["object"] and (run["selected"] in run["workers"] or
                    (verify and run["selected"]=="retained_parts")),"Missing object worker")
            for worker in run["workers"].values():
                if verify and "reason" in worker:
                    continue
                for p,claim in worker["parts"].items():
                    require(p in known and parts[p]==inventory[name][0],f"Invalid trial part {p}")
                    require(claim in known[p] if isinstance(claim,str) else not known[p],f"Invalid trial geometry for {p}")
            totals["object"]+=len(run["workers"])
        require(set(obj["trials"])=={n for n in inventory if inventory[n][0] in affected},"Incomplete group evaluation")
        if verify:
            check_association(obj,part_owners,inventory,rules,previous_ownership)
        previous_ownership=obj["ownership"]
        receipts.append(obj)
        retry=obj["retry"]
        require(set(retry)<=set(parts) and bool(retry)==(obj["next"]=="local_refinement"),"Invalid local retry")
        rounds.append(previous)
        if not retry:
            break
    require(not retry,"Undischarged local refinement")
    scene_parent = previous
    if initial["version"] == 4:
        from .repair import verify as verify_repair, RECEIPT
        receipt = read(root, RECEIPT, "assembly_repair")
        verify_repair(root, receipt, previous, initial["objects"], rules.get("assembly_repair"))
        receipts.append(receipt)
        scene_parent = RECEIPT
    result=read(root,"hierarchy/03_scene.json","scene")
    require(result["parent"]==scene_parent,"Scene choice refers to the wrong round")
    decision=result["decision"]
    if "selected" in decision:
        require(list(decision["workers"])==initial["workers"]["scene"],"Invalid scene worker count")
        workers=decision["workers"]
        if verify:
            verify_scene(decision,rules)
        if "by_owner" not in decision:
            admissible=[m for m in initial["workers"]["scene"] if workers[m].get("admissible")]
            winner=max(admissible,key=lambda m:(workers[m].get("continuous_objects",0),workers[m]["reward"])) if admissible else "retained_visible"
            require(decision["selected"]==winner,"Scene selection violates the declared ordering or tie rule")
        totals["scene"]=decision["distinct_geometries"] if "whole_evidence" in decision else len(workers)
    with np.load(location(root,result["cells"]),allow_pickle=False) as bank:
        materials=set()
        # The scene bank stores each distinct alternative once. Other policies
        # reference its method. Preserve the exact input to owner-local completion.
        templates=set(decision.get("topology_templates",[]))
        expected_templates = ({n for n, record in semantic["objects"].items() if needs_template(record)}
                              if verify else templates)
        require(templates <= expected_templates, "Unexpected topology template")
        if verify and "by_owner" in decision:
            if "whole_evidence" in decision:
                evidence,missing = decision["whole_evidence"],decision.get("whole_failures",{})
                require(set(evidence).isdisjoint(missing) and set(evidence)|set(missing)==set(inventory),
                        "Incomplete whole-mask inventory")
                for name,row in decision["by_owner"].items():
                    continuous = semantic["objects"][name]["connectivity"]=="continuous"
                    require(name not in evidence or row["cameras"]==evidence[name]["cameras"],
                            f"{name}: completion changed camera set")
                    for proposal in row["candidates"].values():
                        if "reward" in proposal:
                            require(proposal["connected"]==(continuous and proposal["groups"]==1),
                                    f"{name}: incorrect connectivity rank")
            verify_scene(decision,rules,bank,owners=set(obj["ownership"])-expected_templates,
                         bridges=result.get("wrap_bridges"))
        if any(k.startswith("scene/") for k in bank):
            for method, row in decision["workers"].items():
                if "reason" in row:
                    continue
                source = row.get("same_geometry_as",method)
                for name in set(obj["ownership"])-expected_templates:
                    key=f"scene/{source}/{name}"
                    require(key in bank,f"{name}: missing geometry for scene worker {method}")
                    cells = bank[key]
                    require(np.array_equal(cells,np.unique(cells)),f"{name}: invalid scene proposal cells")
                    base=f"completion/{name}/base"
                    if method==decision["selected"] and base in bank:
                        require(np.array_equal(np.union1d(bank[name+"/visible"],cells),bank[base]),
                                f"{name}: selected scene geometry changed before completion")
        if verify:
            from .owner_completion import verify_completion
            from .geometry import Lattice
            lattice = object.__new__(Lattice)
            if "shape" in grid:
                lattice.shape, lattice.base, lattice.pitch = tuple(grid["shape"]),np.asarray(grid["base_cells"]),grid["pitch_m"]
            verify_completion(decision.get("owner_completion",{}),bank,obj["ownership"],
                              rules["scene_reward"]["hidden_volume"],grid=lattice,instances=semantic["objects"])
            bridge_rules=rules.get("wrap_bridge",{})
            expected=bool(bridge_rules.get("enabled") and decision.get("selected") not in (None,"retained_visible"))
            require(expected==("wrap_bridges" in result),"Missing or unexpected Stage 03 bridge decision")
            if expected:
                from . import BRIDGE_SELECTION
                from .decisions import verify_bridges
                selection=result["wrap_bridges"].get("selection")
                declared=initial["workers"].get("bridge_selection")
                require(selection==declared if declared else selection not in (BRIDGE_SELECTION,"owner_exclusive_bridge_reward"),
                        "Bridge ownership policy differs from the frozen input")
                grid_record=read(root,f"hierarchy/01_parts_r{len(rounds)}.json","parts")["lattice"]
                require(hashlib.sha256(json_bytes(result["wrap_bridges"]["cgal_version"])).hexdigest()==initial["source_sha256"].get("cgal_wrap_runtime"),
                        "Bridge worker version differs from the frozen input")
                verify_bridges(result["wrap_bridges"],bank,obj["ownership"],semantic["objects"],
                               grid_record["pitch_m"],bridge_rules,rules["scene_reward"])
        for name,fit in obj["ownership"].items():
            require(name+"/visible" in bank,f"Missing visible layer for {name}")
            for key,claim in fit["parts"].items():
                if isinstance(claim,str):
                    part_round=int(claim.split("/")[0][1:])
                    with np.load(root/f"hierarchy/parts_r{part_round}.npz",allow_pickle=False) as source_bank:
                        require("parts/"+key in bank and np.array_equal(bank["parts/"+key],source_bank[f"{key}/{claim}/visible"]),
                                f"Selected geometry disagrees with source part {key}")
            if name in expected_templates:
                continue
            require(name+"/inferred" in bank,f"Missing inferred layer for {name}")
            visible=bank[name+"/visible"]; inferred=bank[name+"/inferred"]
            require(not np.intersect1d(visible,inferred).size,"Visible material relabeled as inferred")
            cells=set(visible.tolist())|set(inferred.tolist())
            require(materials.isdisjoint(cells),"Multiple owners for the same scene cell")
            materials.update(cells)
    fit_report=json.loads((root/"report.json").read_text()) if (root/"report.json").is_file() else {}
    selection = fit_report.get("worker_selection", {})
    handoff = selection.get("exterior_handoff")
    if handoff:
        from wrist_reconstruction.coverage.workers import worker_rank
        from wrist_reconstruction.surfaces import load_surfaces
        require(handoff["parent"] == previous, "Exterior workers used a different object handoff")
        bank = load_surfaces(location(root, handoff["bank"]))[0] if "bank" in handoff else {}
        retained = set()
        for owner, row in selection["objects"].items():
            trial = row.get("exterior_before_assembly", row)
            incumbent = trial.get("stage02_incumbent")
            if incumbent is None:
                continue
            retained.add(owner)
            require(owner in bank and len(bank[owner].faces) > 0, f"{owner}: missing retained exterior")
            winner = trial["winner"]
            grades = trial["scores"]
            require(winner == incumbent or worker_rank(grades[winner])[0] > worker_rank(grades[incumbent])[0],
                    f"{owner}: replacement did not improve the retained exterior reward")
        require(set(bank) == retained, "Exterior mesh bank and recorded incumbents differ")
    for owner,row in fit_report.get("objects",{}).items():
        if "candidate_meshes_ref" not in row:
            continue
        from wrist_reconstruction.surfaces import load_surfaces
        history=row["assembly_trials"]
        sources=history.get("part_sources",{})
        for ref in sources.values():
            key,variant=ref.split("/",1)
            require(obj["ownership"][owner]["parts"].get(key)==variant,f"{owner}: assembly source differs from ownership")
        meshes,_,_=load_surfaces(location(root,row["candidate_meshes_ref"]))
        ranked={k:v for k,v in history.items() if "rank" in v}
        if "part_candidates" in history:
            check_assembly_parts(semantic["objects"][owner]["assembly"]["parts"], history, ranked)
        require(set(meshes)==set(ranked) and all(len(m.faces)>0 for m in meshes.values()),
                f"{owner}: scored assembly mesh missing")
        winner=min(ranked,key=lambda k:ranked[k]["rank"])
        require(row["source"]==winner,f"{owner}: assembly selection differs from recorded ranking")
    final=read(root,"hierarchy/04_export.json","export")
    require(final["parent"]=="hierarchy/03_scene.json" and final["evaluations"]==totals,"Invalid export boundary or evaluation totals")
    scene=json.loads(location(root,final["scene_ref"]).read_text())
    wrist_path = location(root,final["verification_ref"])
    scores=json.loads(wrist_path.read_text())
    current = "verification_sha256" in final
    if current:
        require(digest_file(wrist_path)==final["verification_sha256"],"Final wrist measurements changed")
        mask_path = root/"masks.npz"
        require(mask_path.is_file()==("masks_sha256" in final), "Final mask archive reference changed")
        if mask_path.is_file():
            require(digest_file(mask_path)==final["masks_sha256"],"Final observation masks changed")
    ids=[r[0] for r in scene["entities"]["rows"]]
    require(ids==initial["objects"] and set(final["objects"])==set(ids)==set(scores) and scene["status"]==final["status"],
            "Export inventory or verification differs from the frozen inventory")
    rows=scene["entities"]["rows"]
    withheld = scene.get("withheld_observations", [])
    require(withheld == semantic.get("withheld_observations", []) ==
            withheld_input,
            "Withheld visual observations changed")
    complete=bool(rows) and not withheld and all(state=="material" for _,_,state in rows)
    require((scene["status"]=="complete")==complete,"Scene status disagrees with physical material results")
    topology=json.loads(location(root,"topology/report.json").read_text())["objects"] if strict else {}
    for n,ref,state in rows:
        row=final["objects"][n];item=json.loads(location(root,ref).read_text())
        require(row["record"]==ref and row["status"]==state and item["entity_id"]==n,"Incorrect material handoff")
        design=semantic["objects"][n].get("topology",{}).get("type")
        if design in ("solid","open_hollow","sealed_hollow"):
            require(design==item["design"],f"Material design changed for {n}")
        if strict:
            contract=contracts[n]
            require(item.get("representation")==contract["representation"] and
                    item.get("connectivity",{}).get("expected")==contract["connectivity"] and
                    item.get("planning_use")==("material_geometry" if state=="material" else "inspection_only"),
                    f"{n}: exported physical attributes or planning eligibility changed")
            require((state=="material")== (not item.get("admission_issues") and
                    item["connectivity"]["result"]=="satisfied"),f"{n}: material admission disagrees with evidence")
        from wrist_reconstruction.semantics.connectivity import captured_pose_only
        if captured_pose_only(semantic["objects"][n]) and state != "missing_material":
            require(state == "partial_material" and item.get("motion_scope") == "captured_pose_only"
                    and "unsupported_joint" in item.get("admission_issues", []),
                    f"{n}: a captured pose has no verified joint model")
        if state=="missing_material":
            require("mesh" not in row and bool(row.get("reason")),"Missing material needs an explicit reason")
        else:
            require(row.get("mesh")==item.get("mesh_ref") and row["sha256"]==digest_file(location(root,row["mesh"])),
                    f"Material bytes or reference changed for {n}")
            if strict:
                import pyvista as pv
                poly=pv.read(location(root,row["mesh"]))
                require(poly.n_cells>0 and poly.is_all_triangles and np.isfinite(poly.points).all(),
                        f"{n}: invalid material PLY")
                t=topology[n]
                if verify:
                    require(n not in expected_templates or n in templates, f"{n}: missing topology template")
                    require(not t.get("opening_conflicts") or
                            "opening_landmark_obstructed" in item.get("admission_issues", []),
                            f"{n}: obstructed opening marker requires inspection")
                    from wrist_reconstruction.surfaces import Surface
                    verify_material_groups(Surface(poly.points,poly.faces.reshape(-1,4)[:,1:]),item,t,n)
                require(t.get("through_openings",0)==contract["openings"] and
                        bool(t.get("cavity_access"))==(contract["design"]=="open_hollow"),
                        f"{n}: published material violates the opening commitment")
                if state=="material":
                    require(item["connectivity"]["result"]=="satisfied" and
                            all(isinstance(v,str) for v in obj["ownership"][n]["parts"].values()),
                            f"{n}: missing required material or connectivity")
        require(set(scores[n])==set(scene["transforms"]),f"No per-wrist verification for {n}")
        if verify:
            for side, wrist in scores[n].items():
                check_wrist_counts(wrist,n,side)
    require(all(r["version"]==initial["version"] for r in [*receipts,result,final]),"Mixed handoff versions")
    if not inspection:
        missing=[f"{n} ({state})" for n,_,state in rows if state!="material"]
        if withheld:
            missing.append(f"{len(withheld)} withheld observations")
        require(complete, "Material handoff refused: "+(", ".join(missing) or "empty inventory"))
    return dict(planning_ready=complete,objects=len(ids),parts=len(parts),rounds=len(rounds),evaluations=totals,export=scene["status"],
                decision_sha256=hashlib.sha256(json_bytes([obj["ownership"],decision,final["objects"]])).hexdigest(),
                handoffs_sha256=hashlib.sha256(json_bytes([*receipts,result,final,scores])).hexdigest())


def verify_capture(run, case):
    """Replay the published PLYs against the capture without calling a model or writing to the run."""
    from wrist_reconstruction.capture import case_sources
    from wrist_reconstruction.capture import camera_roles
    scene,cameras = case_sources(case)
    initial = read(run,"hierarchy/00_input.json","input")
    expected = initial["source_sha256"]
    require(hashlib.sha256(json_bytes(scene["transforms"])).hexdigest()==expected["camera_transforms"],
            "Different camera transforms")
    for side in camera_roles(scene["transforms"]):
        for name in ("rgb.png","depth.png","frame.json","camera.json"):
            require(digest_file(cameras/side/name)==expected[f"{side}/{name}"],f"Different {side}/{name}")
    if initial["version"] < 3:
        return {"capture_verified":True}
    import pyvista as pv
    from wrist_reconstruction.settings import load_settings, use_settings
    from wrist_reconstruction.observation.uncertainty import use_depth_profile
    from wrist_reconstruction.scene_export import read_export_views
    from wrist_reconstruction.surfaces import Surface
    from .verification import wrist_measurements
    report = json.loads((run/"report.json").read_text())
    semantics = json.loads(location(run,initial["semantics_ref"]).read_text())["objects"]
    final = read(run,"hierarchy/04_export.json","export")
    stored = json.loads(location(run,final["verification_ref"]).read_text())
    depth_profile = None
    if "depth_uncertainty" in expected:
        depth_profile = json.loads(location(run,report["depth_uncertainty"]).read_text())
        require(hashlib.sha256(json_bytes(depth_profile)).hexdigest()==expected["depth_uncertainty"],"Different depth profile")
    meshes = {}
    for owner,row in final["objects"].items():
        if "mesh" in row:
            ply = pv.read(location(run,row["mesh"]))
            meshes[owner] = Surface(ply.points,ply.faces.reshape(-1,4)[:,1:])
    if "pair_checks" in final:
        from .verification import material_intersections
        require(material_intersections(meshes)==final["pair_checks"],"PLY pairwise material checks changed")
    with use_settings(load_settings(run/report["settings"])), use_depth_profile(depth_profile):
        views,_ = read_export_views(run,scene,semantics,cameras)
        replay = wrist_measurements(initial["objects"],meshes,views,report["observations"].get("visibility_margins"))
    for name in initial["objects"]:
        for side in camera_roles(scene["transforms"]):
            require(replay[name][side]==stored[name][side],f"{name}/{side}: PLY reprojection differs from saved measurements")
    return {"capture_verified":True,"wrist_reprojection_verified":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--case",type=Path,help="Verify original wrist packets, optical transforms and v3 PLY reprojections")
    parser.add_argument("--compare",type=Path,help="Compare the complete numerical handoffs and output mesh identities with another run")
    parser.add_argument("--inspection",action="store_true",help="Verify diagnostic artifacts even when the material handoff was refused")
    args=parser.parse_args()
    result=audit(args.run,inspection=args.inspection)
    if args.case:
        result.update(verify_capture(args.run,args.case))
    if args.compare:
        other=audit(args.compare,inspection=args.inspection)
        require(result["decision_sha256"]==other["decision_sha256"],"Selected ownership, scene policy or material geometry differs")
        require(result["handoffs_sha256"]==other["handoffs_sha256"],"Worker results, input receipt or final wrist verification differs")
        result["repeat_verified"]=True
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
