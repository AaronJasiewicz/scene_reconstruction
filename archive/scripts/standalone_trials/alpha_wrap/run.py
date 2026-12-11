"""Evaluate per-object CGAL wraps of the visible cells before any inferred attachment."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv
import yaml
from scipy.spatial import cKDTree
from wrist_reconstruction.assembly.evidence import grade_surface, prepare_evidence
from wrist_reconstruction.coverage.workers import masked_views
from wrist_reconstruction.hierarchy.audit import audit
from wrist_reconstruction.hierarchy.geometry import Lattice
from wrist_reconstruction.hierarchy.handoff import digest_file, read
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.render.meshes import font_at, four_angles
from wrist_reconstruction.surfaces import Surface, save_surfaces



from wrist_reconstruction.alpha_wrap import wrap


def fixed_sites(spec, owned, native, bank, lattice):
    parts = {native[k]["region"]:lattice.xyz(bank["parts/"+k]) for k in owned
             if "parts/"+k in bank}
    sites = {}
    for edge in (spec.get("assembly") or {}).get("joints",[]):
        a,b = edge["parent"],edge["child"]
        if edge["type"]=="fixed" and a in parts and b in parts:
            distance,idx=cKDTree(parts[a]).query(parts[b])
            j=np.argmin(distance)
            sites[f"{a}/{b}"]=np.array([parts[a][idx[j]],parts[b][j]])
    return sites


def grade(mesh, eyes, sites, openings):
    poly=as_poly(mesh)
    bodies=poly.connectivity().split_bodies()
    links={key:any(pv.PolyData(points).select_enclosed_points(
             body.extract_surface(),tolerance=0.,check_surface=False)["SelectedPoints"].all()
             for body in bodies) for key,points in sites.items()}
    mouth={}
    for opening in openings:
        center=np.array(opening["center_m"])
        normal=np.array(opening["direction"])
        normal/=np.linalg.norm(normal)
        reach=np.max(np.linalg.norm(mesh.points-center,axis=1))
        hit,_=poly.ray_trace(center+normal*reach,center-normal*reach,first_point=True)
        mouth[opening["region"]] = float(1000*((center-hit)@normal)) if len(hit) else None
    scores,visible,maps=grade_surface(eyes,mesh,details=True)
    stats=dict(groups=len(bodies),triangles=len(mesh.faces),fixed_links=links,opening_axis_first_hit_mm=mouth,
               wrists={s:dict(iou=r["iou"],free_px=r["free_space_px"],foreign_px=r["foreign_surface_px"],
                              exterior_px=r["excess_px"]) for s,r in scores.items()})
    return stats,visible,maps


def draw_candidate(draw,sheet,col,row,title,name,mesh,full_image,first,details,new_conflict):
    width,height=225,152
    x,y=col*width,row*height+43
    image=four_angles({name:mesh},{name:(95,204,202)},(width,height-23),font_at(10))[0]
    sheet.paste(image,(x,y+19))
    draw.text((x+4,y),title,fill="white",font=font_at(12))
    for side in SIDES:
        if side not in first:
            continue
        eye=first[side]
        view=eye.view["image"].copy()
        for mask,color in ((eye.mask,(255,255,255)),(details[side],(54,211,223))):
            contours=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(view,contours,-1,color,1,cv2.LINE_AA)
        view[new_conflict[side]]=(255,93,65)
        # Identical framing across variants uses the original observed bounding box.
        yy,xx=np.where(eye.mask)
        pad=max(1,int(np.ceil(eye.band)))
        box=(max(0,xx.min()-pad),max(0,yy.min()-pad),min(view.shape[1],xx.max()+pad+1),min(view.shape[0],yy.max()+pad+1))
        tile=Image.fromarray(view).crop(box)
        scale=min((width-4)/tile.width,(height-22)/tile.height)
        tile=tile.resize((max(1,round(tile.width*scale)),max(1,round(tile.height*scale))),Image.NEAREST)
        full_image[side].paste(tile,(x+(width-tile.width)//2,y+20+(height-24-tile.height)//2))
        ImageDraw.Draw(full_image[side]).text((x+3,y),title,fill="white",font=font_at(12))


def write_review(dest, summary):
    lines = [
        "# CGAL wrapping of the visible wrist geometry", "",
        "Read the outputs in the order below. Each row in the images follows one physical object across the same alpha settings.", "",
        "1. [Left wrist and measured conflicts](01_left_wrist.png)",
        "2. [Right wrist and measured conflicts](02_right_wrist.png)",
        "3. [Visible mesh and four wrapped meshes](03_meshes.png)",
        "4. [All per-object and per-wrist measurements](04_metrics.json)", "",
        "The table gives the smallest tested alpha that produced one connected mesh. New conflicts count wrist pixels where this wrap first contradicts measured free space or another observed surface. The two wrist counts are summed.", "",
        "| Object | Alpha (mm) | Left / right mask IoU | New conflicting pixels |",
        "|---|---:|---|---:|",
    ]
    for name, variants in summary["objects"].items():
        result = "— | — | —"
        for factor in sorted(summary["alpha_pitch"]):
            candidate = variants[f"alpha_{factor:g}"]
            if candidate["groups"] != 1:
                continue
            wrists = candidate["wrists"]
            overlap = " / ".join(
                f"{wrists[side]['iou']:.3f}" if side in wrists and wrists[side]['iou'] is not None else "—"
                for side in SIDES
            )
            conflict = sum(view["new_conflict_px"] for view in wrists.values())
            result = f"{1000 * factor * summary['pitch_m']:.2f} | {overlap} | {conflict}"
            break
        lines.append(f"| {name.replace('_', ' ')} | {result} |")
    lines += ["", "A connected wrap can fill a real opening or join physically separate material. Inspect both wrist overlays before interpreting a bridge.", ""]
    (dest / "00_REVIEW.md").write_text("\n".join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--objects",nargs="+",help="Physical IDs to compare. Defaults to the full input inventory.")
    parser.add_argument("--config",type=Path,default=Path(__file__).with_name("parameters.yaml"))
    args=parser.parse_args()
    audit(args.run,inspection=True)
    cfg=yaml.safe_load(args.config.read_text())
    factors=cfg["alpha_pitch"]
    if not factors or len(set(factors))!=len(factors) or not np.isfinite([*factors,cfg["offset_pitch"]]).all() or min(*factors,cfg["offset_pitch"])<=0:
        parser.error("Supply distinct finite positive scales")
    root=args.run
    spec=json.loads((root/"semantics.json").read_text())["objects"]
    names=list(spec) if args.objects is None else args.objects
    if len(set(names))!=len(names) or set(names)-spec.keys():
        parser.error("Select distinct, declared physical IDs")
    scene,views=masked_views(args.case,{n:{s:v for s,v in rec["views"].items() if isinstance(v,dict)}
                                      for n,rec in spec.items()},root/"masks.npz")
    s=read(root,"hierarchy/03_scene.json","scene")
    objects=read(root,s["parent"],"objects")["ownership"]
    first=read(root,"hierarchy/01_parts_r1.json","parts")
    metric=first["lattice"]
    if "shape" not in metric:
        metric=read(root,"hierarchy/01_parts_r2.json","parts")["lattice"]
    lattice=object.__new__(Lattice)
    lattice.pitch=metric["pitch_m"]
    lattice.base=np.array(metric["base_cells"])
    lattice.shape=tuple(metric["shape"])
    report=json.loads((root/"report.json").read_text())
    final=json.loads((root/"topology/report.json").read_text())["objects"]
    dest=args.output
    if dest.exists():
        parser.error("Choose a fresh trial directory")
    variants=["visible"]+[f"alpha_{f:g}" for f in factors]
    sheets={v:Image.new("RGB",(len(variants)*225,len(names)*152+43),"#18242c") for v in ("meshes",*SIDES)}
    for view,im in sheets.items():
        ImageDraw.Draw(im).text((7,8),f"Visible cells and CGAL alpha wraps / {view} / alpha in grid pitches",fill="white",font=font_at(16))
    results={}
    trials={key:{} for key in variants}
    with np.load(root/s["cells"],allow_pickle=False) as bank:
        for i,name in enumerate(names):
            spec_row=spec[name]
            eyes=prepare_evidence(views,name,report["observations"]["visibility_margins"])
            sites=fixed_sites(spec_row,objects[name]["parts"],first["parts"],bank,lattice)
            mesh=lattice.mesh(bank[name+"/visible"])
            if not len(mesh.faces):
                raise ValueError(f"{name}: no measured or stereo-supported visible cell material to wrap")
            results[name]={}
            for j,label in enumerate(variants):
                print(name,label,flush=True)
                candidate=mesh if j==0 else wrap(mesh,factors[j-1]*lattice.pitch,cfg["offset_pitch"]*lattice.pitch)
                stats,pixels,maps=grade(candidate,eyes,sites,final[name].get("openings",[]))
                if j==0:
                    original={s:m["conflict"] for s,m in maps.items()}
                for side in maps:
                    stats["wrists"][side]["new_conflict_px"]=int(np.count_nonzero(maps[side]["conflict"] & ~original[side]))
                trials[label][name]=candidate
                results[name][label]=stats
                title=f"{name.replace('_',' ')} | {label}"
                new_conflict={s:m["conflict"] & ~original[s] for s,m in maps.items()}
                draw_candidate(ImageDraw.Draw(sheets["meshes"]),sheets["meshes"],j,i,title,name,candidate,sheets,eyes,pixels,new_conflict)
    dest.mkdir(parents=True,exist_ok=False)
    for side in SIDES:
        ImageDraw.Draw(sheets[side]).text((7,27),"White: segmented object    Cyan: predicted surface    Red: new measured conflicts",fill="white",font=font_at(12))
    for i,view in enumerate(("left_wrist","right_wrist","meshes"),1):
        sheets[view].save(dest/f"0{i}_{view}.png")
    for label,meshes in trials.items():
        save_surfaces(dest/(label+".npz"),meshes,scene["frame"],"alpha_wrap_trial")
    summary=dict(physical_use="experiment_only",source_run=root.name,source_cell_sha256=digest_file(root/s["cells"]),
                 pitch_m=lattice.pitch,alpha_pitch=factors,offset_pitch=cfg["offset_pitch"],objects=results)
    (dest/"04_metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    write_review(dest, summary)


if __name__=="__main__":
    main()
