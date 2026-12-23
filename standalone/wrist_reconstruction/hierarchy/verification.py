"""Evaluate the material read back from disk in the original images with scene-wide depth ordering."""
import json
import numpy as np
from PIL import Image, ImageDraw
from wrist_reconstruction.assembly.evidence import material_fronts, prepare_evidence
from wrist_reconstruction.render.compound import outline
from wrist_reconstruction.render.meshes import font_at
from wrist_reconstruction.render.overlays import COLORS
from .handoff import digest_file, emit, read, write_json


def wrist_measurements(names, exported, views, margins, layers=None):
    """Reproject actual material once in scene depth order. Drawing is optional."""
    fronts = {name:material_fronts(views,mesh) for name,mesh in exported.items()}
    from .sightlines import prepare_sightlines
    sightlines = prepare_sightlines(views,margins) if margins else {}
    scores = {}
    depth = {s:np.minimum.reduce([f[s] for f in fronts.values()]) if fronts
             else np.full(v["depth"].shape,np.inf) for s,v in views.items()}
    for i,name in enumerate(names):
        scores[name] = {}
        eyes = prepare_evidence(views,name,margins) if margins else {}
        for side in views:
            if side not in eyes:
                row = {"mode":"depth_only","projected_px":0,"usable_depth_px":0,"free_px":0,"foreign_px":0}
                if side in sightlines and name in fronts:
                    own = fronts[name][side]
                    y,x = np.where(np.isfinite(own))
                    check = sightlines[side]
                    free,occupied,observed = check.classify(name,y,x,own[y,x])
                    row.update(projected_px=len(y),usable_depth_px=int(observed.sum()),
                               free_px=int(free.sum()),foreign_px=int(occupied.sum()))
                scores[name][side] = row
                continue
            eye = eyes[side]
            own = fronts[name][side] if name in exported else np.full_like(depth[side], np.inf)
            # Treat depth ties within calibrated axial uncertainty as ambiguous ownership.
            front = np.where(own<=depth[side]+eye.z_band,own,np.inf)
            row, visible = eye.grade(front)
            competing = np.zeros(own.shape,bool)
            for other, values in fronts.items():
                if other != name:
                    competing |= np.isfinite(values[side]) & (values[side]<=depth[side]+eye.z_band)
            scores[name][side] = dict(iou=row["iou"],mask_px=row["mask_px"],uncovered_px=row["missing_px"],
                exterior_px=row["excess_px"],free_px=row["free_space_px"],foreign_px=row["foreign_surface_px"],
                agreeing_raw_px=row["agreeing_raw_px"],corroborated_raw_px=row["corroborated_raw_px"],
                ambiguous_front_px=int((visible & competing).sum()))
            if layers is not None:
                outline(layers[side],eye.mask,(255,255,255))
                outline(layers[side],visible,COLORS[i%len(COLORS)])
    return scores


def material_intersections(exported):
    """Report mesh contacts or containment separately from projected occlusion.

    A shared boundary can be an intended physical contact. This test cannot
    distinguish such a contact from penetration without a task relationship.
    """
    from itertools import combinations
    from . import NUMERICAL_ERRORS, failure_note
    from wrist_reconstruction.assembly.connectivity import material_groups
    pairs = []
    for a,b in combinations(sorted(exported),2):
        try:
            hit = material_groups([exported[a],exported[b]]) == 1
            pairs.append(dict(owners=[a,b],result="contact_or_overlap" if hit else "separate"))
        except NUMERICAL_ERRORS as exc:
            pairs.append(dict(owners=[a,b],result="check_failed",reason=failure_note(exc)))
    return pairs


def verify_export(root, exported, views, masks, margins, status):
    decision=read(root,"hierarchy/03_scene.json","scene")["decision"]
    manifest = json.loads((root/"scene.json").read_text())
    rows = manifest["entities"]["rows"]
    layers = {s:v["image"].copy() for s,v in views.items()}
    objects = {}
    for name,record,outcome in rows:
        item = json.loads((root/record).read_text())
        entry = objects[name] = dict(record=record,status=outcome)
        if name in exported:
            ref = item["mesh_ref"]
            entry.update(mesh=ref,sha256=digest_file(root/ref))
        else:
            entry["reason"] = item["failure"]
    scores = wrist_measurements([r[0] for r in rows], exported, views, margins, layers)
    # The read-back mesh, including a fitted template, can cross measured free space
    # in a maskless wrist. Downgrade the actual consumer manifest before handoff.
    for record in rows:
        name,ref,outcome = record
        if outcome != "material":
            continue
        issues=[]
        if decision.get("by_owner",{}).get(name,decision).get("selected")=="retained_visible":
            issues.append("no_admissible_scene_grade")
        if any(s.get("mode")=="depth_only" and (s["free_px"] or s["foreign_px"]) for s in scores[name].values()):
            issues.append("contradicted_by_depth_only_wrist")
        localized=[s for s in scores[name].values() if "mask_px" in s]
        if not localized or any(s["uncovered_px"]==s["mask_px"] for s in localized):
            issues.append("no_material_intersection_in_localized_wrist")
        if issues:
            item = json.loads((root/ref).read_text())
            item["admission_issues"] = issues
            item["planning_use"] = "inspection_only"
            write_json(root/ref,item)
            record[2] = objects[name]["status"] = "partial_material"
            status = manifest["status"] = "partial"
    write_json(root/"scene.json",manifest)
    from wrist_reconstruction.diagnostics import review
    review(draw_verification, root/"final_wrist_check.png", layers, [r[0] for r in rows])
    write_json(root/"hierarchy/wrist_check.json",scores)
    summary = json.loads((root/"hierarchy/search.json").read_text())
    evidence = dict(verification_sha256=digest_file(root/"hierarchy/wrist_check.json"),
                    pair_checks=material_intersections(exported))
    if (root/"masks.npz").is_file():
        evidence["masks_sha256"] = digest_file(root/"masks.npz")
    return emit(root,"04_export.json","export",parent="hierarchy/03_scene.json",scene_ref="scene.json",
                verification_ref="hierarchy/wrist_check.json",status=status,objects=objects,
                evaluations=summary["evaluations"], **evidence)


def draw_verification(path, layers, names):
    sizes = [Image.fromarray(layers[s]) for s in layers]
    w,h = sizes[0].size
    out=Image.new("RGB",(sum(im.width for im in sizes),max(im.height for im in sizes)+80+22*((len(names)+2)//3)),"#172229")
    draw=ImageDraw.Draw(out)
    draw.text((10,7),"Exported material in calibrated views  |  white: MobileSAM  /  colour: visible PLY",font=font_at(19),fill="white")
    x=0
    for side,im in zip(layers,sizes):
        draw.text((x+9,37),side,font=font_at(15),fill="white")
        out.paste(im,(x,61))
        x+=im.width
    for i,name in enumerate(names):
        draw.text((9+i%3*(out.width//3),64+max(im.height for im in sizes)+22*(i//3)),name,
                   font=font_at(14),fill=COLORS[i%len(COLORS)])
    out.save(path)
