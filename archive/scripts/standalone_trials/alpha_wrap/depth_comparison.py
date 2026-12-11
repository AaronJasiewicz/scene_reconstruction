"""Compare measured and stereo-only reconstruction, with an optional smooth grasp proposal per owner."""
import argparse
import json
from os.path import relpath
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from wrist_reconstruction.alpha_wrap import wrap_in_worker
import cv2
import numpy as np
from PIL import Image,ImageDraw
import pyvista as pv
import yaml

from wrist_reconstruction.assembly.evidence import material_fronts, prepare_evidence
from wrist_reconstruction.assembly.material import shell_groups
from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.coverage.workers import masked_views
from wrist_reconstruction.hierarchy.audit import audit
from wrist_reconstruction.hierarchy.geometry import Lattice
from wrist_reconstruction.hierarchy.handoff import digest_file, json_bytes, read
from wrist_reconstruction.hierarchy.sightlines import prepare_sightlines
from wrist_reconstruction.material.shell import as_poly, as_surface
from wrist_reconstruction.observation.visibility import SIDES,projected_pixels
from wrist_reconstruction.render.meshes import ANGLES,basis,font_at,tile
from wrist_reconstruction.settings import load_settings,use_settings
from wrist_reconstruction.surfaces import Surface,save_surfaces

MODES=("measured","stereo_only")

LABELS=["inferred_or_unverified","direct_surface_witness","measured_conflict"]


def load_run(case, root, mode):
    result=audit(root,inspection=True)
    source=read(root,"hierarchy/00_input.json","input")
    if source.get("fit_depth")!=mode:
        raise ValueError(f"{root} is not a {mode} fit")
    captured,packets=case_sources(case)
    import hashlib
    if hashlib.sha256(json_bytes(captured["transforms"])).hexdigest()!=source["source_sha256"]["camera_transforms"]:
        raise ValueError("Camera transforms differ from the original capture")
    for side in SIDES:
        for filename in ("rgb.png","depth.png","frame.json","camera.json"):
            if digest_file(packets/side/filename)!=source["source_sha256"][f"{side}/{filename}"]:
                raise ValueError(f"Different packet {side}/{filename}")
    first=read(root,"hierarchy/01_parts_r1.json","parts")
    primary_parts=first["parts"]
    if "shape" not in first["lattice"] and (root/"hierarchy/01_parts_r2.json").exists():
        first=read(root,"hierarchy/01_parts_r2.json","parts")
    lattice=None
    if "shape" in first["lattice"]:
        lattice=object.__new__(Lattice)
        lattice.base=np.array(first["lattice"]["base_cells"])
        lattice.pitch=first["lattice"]["pitch_m"]
        lattice.shape=tuple(first["lattice"]["shape"])
    scene=read(root,"hierarchy/03_scene.json","scene")
    exported=read(root,"hierarchy/04_export.json","export")
    report=json.loads((root/"report.json").read_text())
    topology=json.loads((root/"topology/report.json").read_text())["objects"]
    names=source["objects"]
    semantic=json.loads((root/"semantics.json").read_text())["objects"]
    ownership=read(root,scene["parent"],"objects")["ownership"]
    from .run import fixed_sites
    attachments={}
    objects={}
    with np.load(root/scene["cells"],allow_pickle=False) as bank:
        for name in names:
            row=exported["objects"][name]
            mesh=as_surface(pv.read(root/row["mesh"])) if "mesh" in row else Surface.empty()
            cells=bank[name+"/visible"]
            visible=lattice.mesh(cells) if lattice is not None and len(cells) else Surface.empty()
            objects[name]=(mesh,visible,row,topology[name].get("openings",[]))
            attachments[name]=fixed_sites(semantic[name],ownership[name]["parts"],primary_parts,bank,lattice) if lattice is not None else {}
    return dict(root=root,names=names,source=source,profile=report["settings"],metrics=report["observations"]["visibility_margins"],
                time_s=report["times_s"]["total"],lattice=lattice,objects=objects,attachments=attachments,
                scene_policy=scene["decision"].get("selected"),handoff=result["handoffs_sha256"])


def verify_pair(first,second):
    if (first["names"]!=second["names"] or first["source"]["profile"]!=second["source"]["profile"] or
            first["source"]["source_sha256"]!=second["source"]["source_sha256"]):
        raise ValueError("Control and treatment must use identical original packets, hypotheses, calibration, code and profile")
    with np.load(first["root"]/"masks.npz",allow_pickle=False) as a,np.load(second["root"]/"masks.npz",allow_pickle=False) as b:
        if set(a)!=set(b) or any(not np.array_equal(a[k],b[k]) for k in a):
            raise ValueError("The original per-object segmentation masks differ between the trials")


def observe_mesh(mesh, views, eyes, checks, owner, foreign_agreement, *, fronts=None):
    if fronts is None:
        fronts=material_fronts(views,mesh) if len(mesh.faces) else {s:np.full(v["depth"].shape,np.inf) for s,v in views.items()}
    stats, maps={},{}
    for s,front in fronts.items():
        footprint=np.isfinite(front)
        y,x=np.where(footprint)
        blank=np.zeros(footprint.shape,bool)
        if s not in eyes:
            free,foreign,usable=checks[s].classify(owner,y,x,front[y,x])
            conflict=blank.copy()
            conflict[y,x]=free|foreign
            stats[s]=dict(without_target_mask=True,projected_px=len(y),usable_px=int(usable.sum()),conflict_px=int(conflict.sum()))
            maps[s]=(footprint,blank,conflict,blank)
            continue
        eye=eyes[s]
        score,visible,details=eye.grade(front,details=True)
        hidden=details["hidden"] & ~eye.mask
        checked_foreign=hidden & foreign_agreement[s]
        stats[s]=dict(depth_explained_beyond_band_with_stereo_occluder_px=int((checked_foreign & (eye.distance>eye.band)).sum()),
                      mask_px=score["mask_px"],raw_silhouette_iou=int((footprint&eye.mask).sum())/int((footprint|eye.mask).sum()),
                      visible_iou=score["iou"],projected_px=int(footprint.sum()),outside_px=int((footprint&~eye.mask).sum()),
                      depth_explained_outside_px=int(hidden.sum()),depth_explained_beyond_band_px=int((hidden&(eye.distance>eye.band)).sum()),
                      conflict_px=int(details["conflict"].sum()),corroborated_hit_px=score["agreeing_raw_px"])
        maps[s]=(footprint,hidden,details["conflict"],checked_foreign)
    return stats,maps,fronts


def surface_witness(mesh, reference, eyes, checks, owner, fronts, scene_front, pitch):
    """Screen triangle centers; no occluded pixel can be a positive witness for contact."""
    triangles=mesh.points[mesh.faces]
    centers=triangles.mean(axis=1)
    votes=np.zeros(len(centers),np.uint8)
    direct_stereo=np.zeros(len(centers),bool)
    conflict=np.zeros(len(centers),bool)
    margin=np.zeros(len(centers))
    for side,line in checks.items():
        ids,x,y,z=projected_pixels(line.view,centers)
        if side not in eyes:
            free,other,_=line.classify(owner,y,x,z)
            conflict[ids] |= free|other
            continue
        eye=eyes[side]
        target,hidden,other,free=eye.rays(z,y,x)
        conflict[ids] |= free|other
        tol=eye.z_band[y,x]
        direct=(target & ~hidden & ~other & ~free & np.isfinite(fronts[side][y,x]) &
                (np.abs(z-fronts[side][y,x])<=tol) & (z<=scene_front[side][y,x]+tol))
        votes[ids] += direct
        direct_stereo[ids] |= direct & eye.corroborated[y,x] & (np.abs(z-eye.view["depth"][y,x])<=tol)
        limit=np.maximum(tol,z*eye.band/min(eye.view["K"][0,0],eye.view["K"][1,1]))
        margin[ids]=np.maximum(margin[ids],np.where(direct,limit,0.))
    labels=np.zeros(len(centers),np.uint8)
    if len(centers) and len(reference.faces):
        signed=pv.PolyData(centers).compute_implicit_distance(as_poly(reference))["implicit_distance"]
        near=np.abs(signed)<=np.maximum(margin,pitch*np.sqrt(3)/2)
        labels[near & ((votes==2)|direct_stereo)]=1
    labels[conflict]=2
    areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)/2
    return labels,{name:float(areas[labels==i].sum()*1e6) for i,name in enumerate(LABELS)}


def axial_openings(mesh,openings):
    if not len(mesh.faces):
        return {}
    poly=as_poly(mesh)
    result={}
    for opening in openings:
        center=np.array(opening["center_m"])
        normal=np.array(opening["direction"],float)
        normal/=np.linalg.norm(normal)
        reach=np.max(np.linalg.norm(mesh.points-center,axis=1))
        hit,_=poly.ray_trace(center+normal*reach,center-normal*reach,first_point=True)
        result[opening["region"]]=float(1000*((center-hit)@normal)) if len(hit) else None
    return result


def board(names, columns, legend, row_height=180):
    image=Image.new("RGB",(len(columns)*292,78+row_height*len(names)),"#17242d")
    draw=ImageDraw.Draw(image)
    draw.text((8,8),legend,font=font_at(17),fill="white")
    for j,title in enumerate(columns):
        draw.text((j*292+8,46),title,font=font_at(17),fill="#b9ddf1")
    return image


def row_plots(sheets,i,name,variants,views,eyes,labels,variants_per_fit):
    width,height=292,180
    for sheet in sheets.values():
        ImageDraw.Draw(sheet).text((7,78+i*height),name.replace("_"," "),fill="white",font=font_at(15))
    for side in SIDES:
        eye=eyes.get(side)
        target=eye.mask if eye is not None else np.zeros(views[side]["depth"].shape,bool)
        box_mask=target.copy()
        for mesh, maps in variants:
            box_mask |= maps[side][0]
        if not box_mask.any():
            continue
        yy,xx=np.where(box_mask)
        pad=int(np.ceil(eye.band)) if eye is not None else 1
        box=(max(0,xx.min()-pad),max(0,yy.min()-pad),min(target.shape[1],xx.max()+pad+1),min(target.shape[0],yy.max()+pad+1))
        for j,(mesh,maps) in enumerate(variants):
            im=views[side]["image"].copy()
            projected,hidden,conflict,checked_foreign=maps[side]
            for mask,color in ((target,(255,255,255)),(projected,(49,224,225))):
                contours=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
                cv2.drawContours(im,contours,-1,color,1,cv2.LINE_AA)
            im[hidden]=(250,183,63)
            im[checked_foreign]=(173,119,255)
            im[conflict]=(255,78,75)
            crop=Image.fromarray(im).crop(box)
            scaled=min((width-6)/crop.width,(height-27)/crop.height)
            crop=crop.resize((max(1,round(crop.width*scaled)),max(1,round(crop.height*scaled))),Image.NEAREST)
            sheets[side].paste(crop,(j*width+(width-crop.width)//2,99+i*height))
    for kind,angle in (("oblique",0),("reverse",1),("evidence",0)):
        projection=basis(ANGLES[angle][1])
        triangles=[mesh.points[mesh.faces]@projection for mesh,_ in variants]
        nonempty=[t for t in triangles if len(t)]
        if not nonempty: continue
        span=np.ptp(np.concatenate(nonempty)[:,:,:2],axis=(0,1))
        size=(width,height-23)
        scale=np.min((np.asarray(size)-[36,35])/np.maximum(span,np.finfo(float).eps))
        for j,t in enumerate(triangles):
            if kind=="evidence" and j%variants_per_fit==0:
                continue
            column=j-j//variants_per_fit-1 if kind=="evidence" else j
            if not len(t):
                ImageDraw.Draw(sheets[kind]).text((column*width+10,115+i*height),"No mesh",font=font_at(14),fill="#efb296")
                continue
            colors=([[115,192,209]] if kind!="evidence" else
                    np.array([[109,125,133],[51,214,177],[244,100,84]])[labels[column]])
            rgb=np.broadcast_to(colors,(len(t),3))
            panel=tile(t,rgb,size,scale,font_at(10))
            sheets[kind].paste(panel,(column*width,99+i*height))


def aggregate(rows):
    votes=[v for r in rows for v in r["wrists"].values() if "mask_px" in v]
    if not votes: return {}
    return dict(raw_iou=sum(x["projected_px"]-x["outside_px"] for x in votes)/sum(x["mask_px"]+x["outside_px"] for x in votes),
                depth_explained_beyond_band_px=sum(x["depth_explained_beyond_band_px"] for x in votes),
                stereo_occluder_px=sum(x["depth_explained_beyond_band_with_stereo_occluder_px"] for x in votes),
                conflict_px=sum(v["conflict_px"] for r in rows for v in r["wrists"].values()))


def write_report(dest, result):
    lines=["# Measured depth and stereo-only reconstruction", "",
           "Both fits use the same frozen RGB images, calibration, masks and object decisions. The stereo-only fitter receives zero raw returns and skips PriorDA. The checks below use the original depth for both fits. Each alpha is held fixed across the two depth conditions. Both scales use the same offset.", "",
           "Original run reviews: "+" · ".join(f"[{mode}]({run['source_run']}/00_REVIEW.md)" for mode,run in result['runs'].items())+".", "",
           "1. [Left wrist overlay](01_left_wrist.png)",
           "2. [Right wrist overlay](02_right_wrist.png)",
           "3. [Oblique surface comparison](03_oblique_meshes.png)",
           "4. [Reverse surface comparison](04_reverse_meshes.png)",
           "5. [Face-center evidence on the wraps](05_surface_evidence.png)",
           "6. [Per-object measurements, file hashes, and branch provenance](06_metrics.json)",
           "7. [Wrap scales side by side from two angles, measured fit](07_wrap_scales.png)", "",
           "Tested alpha in millimetres: "+", ".join(f"{v:.2f}" for v in result['alpha_mm'].values())+f". Offset is {result['offset_mm']:.2f} mm. The reference lattice pitch is {result['reference_pitch_mm']:.3f} mm.", "",
           "| Fit | Material meshes | Admitted for geometry | Wrapped objects | Fit time |",
           "|---|---:|---:|---:|---:|"]
    for mode,run in result["runs"].items():
        items=result["objects"][mode].values()
        lines.append(f"| {mode} | {sum(r['material']['faces']>0 for r in items)} | {sum(r['material_status']=='material' for r in items)} | {sum(all(r[k]['faces']>0 for k in result['alpha_mm']) for r in items)} | {run['time_s']:.1f} s |")
    lines+=["","| Mesh | Whole-projection mask IoU, pooled | Outside beyond tolerance explained by depth, pixels | Of these, corroborated foreign surfaces | Measured conflict, pixels |",
            "|---|---:|---:|---:|---:|"]
    for mode,rows in result["objects"].items():
        for label in ("material",*result['alpha_mm']):
            d=aggregate([r[label] for r in rows.values()])
            lines.append(f"| {mode} / {label} | {d['raw_iou']:.3f} | {d['depth_explained_beyond_band_px']} | {d['stereo_occluder_px']} | {d['conflict_px']} |")
    lines+=["","### Wrap scale by object on the measured fit","",
            "| Object | Alpha | Edge-connected skins | Whole-projection IoU | New conflicting pixels versus visible cells | Fixed joins witnessed |",
            "|---|---|---:|---:|---:|---|"]
    for name,row in result["objects"]["measured"].items():
        for label in result["alpha_mm"]:
            data=row[label]
            d=aggregate([data])
            links=data["fixed_links_with_observed_endpoints"]
            joined=f"{sum(links.values())}/{row['declared_fixed_joints']}" if row["declared_fixed_joints"] else "—"
            extra=sum(w['new_conflict_px'] for w in data['wrists'].values())
            lines.append(f"| {name.replace('_',' ')} | {label.replace('_',' ')} | {data['edge_connected_skins']} | {d['raw_iou']:.3f} | {extra} | {joined} |")
    lines+=["","IoU compares the entire projected outline to the original mask before any occlusion discount. Genuine occlusion can lower it. Gold pixels are exterior projections explained by a nearer foreign surface in that wrist alone. Violet indicates that the other wrist also corroborates the measured depth of the same foreground object. Red pixels contradict measured free space or another surface. Counts sum the two native wrist views across owners and can include overlapping rays.",
            "","Opening-axis hits are measured from the mouth centers localized in the measured-depth fit, shared by both branches. A negative hit is in front of that fitted plane. This is a one-ray diagnostic.",
            "","Teal in the face-center view marks a visible surface near the read-back material, supported by both wrists or independently corroborated depth. Grey includes hidden, unsupported and unseen surfaces. Red marks contradicted centers. These labels support inspection and approach proposals. Contact, full pad clearance, swept-volume checks, physical retention and preservation of an opening still require their own checks. The experiment exports candidate wraps separately from admitted material.", ""]
    (dest/"00_REVIEW.md").write_text("\n".join(lines))


def compare(case, measured, stereo, dest, cfg):
    runs={mode:load_run(case,root,mode) for mode,root in zip(MODES,(measured,stereo))}
    a,b=runs.values()
    verify_pair(a,b)
    if a["lattice"] is None: raise ValueError("Measured reference has no metric lattice")
    pitch=a["lattice"].pitch
    factors=cfg["alpha_pitches"]
    alphas=[factor*pitch for factor in factors]
    offset=cfg["offset_pitch"]*pitch
    timeout=cfg["worker_timeout_s"]
    if not alphas or len(set(alphas))!=len(alphas) or not np.isfinite([*alphas,offset,timeout]).all() or min(*alphas,offset,timeout)<=0:
        raise ValueError("All wrap parameters must be finite and positive")
    names=a["names"]
    semantic=json.loads((measured/"semantics.json").read_text())["objects"]
    scene,views=masked_views(case,{n:{s:v for s,v in rec["views"].items() if isinstance(v,dict)}
                              for n,rec in semantic.items()},measured/"masks.npz")
    profile=load_settings(measured/a["profile"])
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as temp, use_settings(profile):
        tmp=Path(temp)
        artifact=tmp/"result"
        artifact.mkdir()
        lines=prepare_sightlines(views,a["metrics"])
        ordinary={}
        reports={}
        for mode,run in runs.items():
            ordinary[mode]={n:material_fronts(views,m) if len(m.faces) else
                                 {s:np.full(v["depth"].shape,np.inf) for s,v in views.items()}
                            for n,(m,*_) in run["objects"].items()}
            reports[mode]={}
        near_scene={mode:{s:np.minimum.reduce([f[s] for f in faces.values()]) for s in SIDES} for mode,faces in ordinary.items()}
        methods=["material"]+[f"alpha_{f:g}" for f in factors]
        columns=[m+" / "+k.replace("_"," ") for m in ("Measured","Stereo only") for k in methods]
        sheets={s:board(names,columns,"White = mask    Cyan = whole projection    Gold = hidden by depth in one wrist    Violet = occluder corroborated by the other wrist    Red = measured conflict") for s in SIDES}
        sheets.update({k:board(names,columns,"One scale per row  /  "+k+" view") for k in ("oblique","reverse")})
        sheets["evidence"]=board(names,[title for title in columns if not title.endswith("material")],"Teal = witnessed face center    Grey = unverified    Red = conflict")
        wrapped={mode:{k:{} for k in methods[1:]} for mode in MODES}
        object_eyes={n:prepare_evidence(views,n,a["metrics"]) for n in names}
        witness={}
        for i,n in enumerate(names):
            eyes=object_eyes[n]
            foreign_agreement={s:np.zeros(v["depth"].shape,bool) for s,v in views.items()}
            for other,observations in object_eyes.items():
                if n!=other:
                    for s,eye in observations.items():
                        foreign_agreement[s] |= eye.corroborated
            variants=[]
            labels=[]
            for mode,run in runs.items():
                reference,visible,item,openings=run["objects"][n]
                _,visible_maps,_=observe_mesh(visible,views,eyes,lines,n,foreign_agreement)
                reference_openings=a["objects"][n][3]
                row=reports[mode][n]=dict(material_status=item["status"],visible_input_faces=len(visible.faces),
                                          reference_ply_sha256=item.get("sha256"))
                count_declared=sum(j["type"]=="fixed" for j in (semantic[n].get("assembly") or {}).get("joints",[]))
                row["declared_fixed_joints"]=count_declared
                for index,kind in enumerate(methods):
                    mesh,error=(reference,None) if index==0 else wrap_in_worker(tmp,visible,alphas[index-1],offset,timeout)
                    stats,maps,_=observe_mesh(mesh,views,eyes,lines,n,foreign_agreement,
                                              fronts=None if index else ordinary[mode][n])
                    for side in maps:
                        stats[side]["new_conflict_px"]=int((maps[side][2] & ~visible_maps[side][2]).sum())
                    row[kind]=dict(faces=len(mesh.faces),edge_connected_skins=shell_groups(mesh),wrists=stats,
                                   opening_axis_hit_mm=axial_openings(mesh,reference_openings))
                    variants.append((mesh,maps))
                    if not index:
                        continue
                    wrapped[mode][kind][n]=mesh
                    if error: row[kind]["failure"]=error
                    sites=run["attachments"][n]
                    links={}
                    if sites and len(mesh.faces):
                        bodies=as_poly(mesh).connectivity().split_bodies()
                        for key,points in sites.items():
                            links[key]=any(bool(pv.PolyData(points).select_enclosed_points(
                                body.extract_surface(),tolerance=0.,check_surface=False)["SelectedPoints"].all()) for body in bodies)
                    row[kind]["fixed_links_with_observed_endpoints"]=links
                    face_labels,areas=surface_witness(mesh,reference,eyes,lines,n,ordinary[mode][n],near_scene[mode],run["lattice"].pitch if run["lattice"] is not None else pitch)
                    witness[mode+"/"+kind+"/"+n]=face_labels
                    labels.append(face_labels)
                    row[kind]["area_mm2_by_center_evidence"]=areas
                print(mode,n,row["material_status"],flush=True)
            row_plots(sheets,i,n,variants,views,eyes,labels,len(methods))
        for key,filename in zip((*SIDES,"oblique","reverse","evidence"),
                ("01_left_wrist.png","02_right_wrist.png","03_oblique_meshes.png","04_reverse_meshes.png","05_surface_evidence.png")):
            sheets[key].save(artifact/filename)
        for mode in MODES:
            for kind,meshes in wrapped[mode].items():
                save_surfaces(artifact/(mode+"_"+kind+".npz"),meshes,scene["frame"],"experimental_grasp_proposal")
        focused=board(names,[f'{f:g}x / {side}' for side in ('oblique','reverse') for f in factors],
                      'Measured depth  /  same material samples and offset for both alpha values')
        for i,n in enumerate(names):
            ImageDraw.Draw(focused).text((7,78+i*180),n.replace('_',' '),font=font_at(15),fill='white')
            for j,side in enumerate(('oblique','reverse')):
                for col,_ in enumerate(factors):
                    box=((col+1)*292,99+i*180,(col+2)*292,99+i*180+157)
                    focused.paste(sheets[side].crop(box),((j*len(factors)+col)*292,99+i*180))
        focused.save(artifact/'07_wrap_scales.png')
        np.savez_compressed(artifact/"face_evidence.npz",labels=np.array(LABELS),**witness)
        result=dict(physical_use="proposal_only",alpha_mm={k:round(1000*v,6) for k,v in zip(methods[1:],alphas)},offset_mm=1000*offset,reference_pitch_mm=1000*pitch,
                    parameters=cfg,objects=reports,
                    runs={m:dict(handoff_sha256=r["handoff"],source_run=relpath(r["root"],dest),time_s=r["time_s"],scene_policy=r["scene_policy"],
                                 pitch_mm=1000*r["lattice"].pitch if r["lattice"] is not None else None) for m,r in runs.items()},
                    original=runs["measured"]["source"]["source_sha256"],files={p.name:digest_file(p) for p in sorted(artifact.iterdir())})
        (artifact/"06_metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        write_report(artifact,result)
        artifact.rename(dest)


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--wrap-one":
        from .run import wrap
        src,dest,alpha,offset=sys.argv[2:]
        with np.load(src,allow_pickle=False) as data:
            candidate=wrap(Surface(data["points"],data["faces"]),float(alpha),float(offset))
        np.savez(dest,points=candidate.points,faces=candidate.faces)
        return
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("case","measured","stereo_only","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--config",type=Path,default=Path(__file__).with_name("depth_parameters.yaml"))
    args=parser.parse_args()
    compare(args.case,args.measured,args.stereo_only,args.output,yaml.safe_load(args.config.read_text()))


if __name__=="__main__":
    main()
