"""Show accepted Stage 03 bridges in two actual exports of the same upstream fit."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import pyvista as pv
from wrist_reconstruction.capture import case_sources
from wrist_reconstruction.hierarchy.audit import audit
from wrist_reconstruction.hierarchy.handoff import digest_file, json_bytes
from wrist_reconstruction.material.shell import as_surface
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.render.meshes import ANGLES, BACKGROUND, basis, font_at, tile
from wrist_reconstruction.rgbd import load_view, project


def load(root, name):
    return json.loads((root/name).read_text())


def wrist_tile(view, mask, centers, pitch, size):
    rgb=view["image"].copy()
    outline=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    cv2.drawContours(rgb,outline,-1,(255,255,255),1,cv2.LINE_AA)
    uv,z=project(view,centers)
    h,w=rgb.shape[:2]
    i=np.isfinite(uv).all(1)&(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    if not i.any():
        return Image.new("RGB",size,BACKGROUND)
    px=uv[i]
    screen_pitch=pitch*min(view["K"][0,0],view["K"][1,1])/np.median(z[i])
    for xy in np.rint(px).astype(int):
        cv2.circle(rgb,tuple(xy),max(1,round(screen_pitch/2)),(250,156,62),-1,cv2.LINE_AA)
    # Display a little of the neighboring object surface on either side of the edit.
    span=max(np.ptp(px,axis=0).max(),screen_pitch)
    window=max(24,round(10*span))
    mid=px.mean(0)
    half=np.array([window,window*size[1]/size[0]])/2
    box=tuple(np.rint([*(mid-half),*(mid+half)]).astype(int))
    return Image.fromarray(rgb).crop(box).resize(size,Image.NEAREST)


def compare(case,base,trial,destination):
    for root in (base,trial):
        audit(root,inspection=True)
    a,b=[load(r,"hierarchy/00_input.json") for r in (base,trial)]
    if a["objects"]!=b["objects"] or a["fit_depth"]!=b["fit_depth"]:
        raise ValueError("Runs used different object inventories or depth conditions")
    scene,packets=case_sources(case)
    for side in SIDES:
        for key in ("rgb.png","depth.png","frame.json","camera.json"):
            actual=digest_file(packets/side/key)
            if a["source_sha256"][side+"/"+key]!=actual or b["source_sha256"][side+"/"+key]!=actual:
                raise ValueError(f"{side}: different original camera evidence")
    camera_hash=hashlib.sha256(json_bytes(scene["transforms"])).hexdigest()
    if any(v["source_sha256"]["camera_transforms"]!=camera_hash for v in (a,b)):
        raise ValueError("Runs used different calibration")
    with np.load(base/"masks.npz",allow_pickle=False) as m0,np.load(trial/"masks.npz",allow_pickle=False) as m1:
        if set(m0)!=set(m1) or any(not np.array_equal(m0[k],m1[k]) for k in m0):
            raise ValueError("The segmentation masks differ between runs")
    parents=sorted(path.name for path in (base/"hierarchy").glob("0[12]_*.json"))
    if (parents!=sorted(path.name for path in (trial/"hierarchy").glob("0[12]_*.json")) or
            any((base/"hierarchy"/n).read_bytes()!=(trial/"hierarchy"/n).read_bytes() for n in parents)):
        raise ValueError("The part fits or object assignments changed between runs")
    start,end=[load(root,"hierarchy/03_scene.json") for root in (base,trial)]
    if start.get("wrap_bridges") or start["decision"]!=end["decision"]:
        raise ValueError("A comparison needs the same underlying scene decision with an unwrapped control")
    pairs=[(name,row) for name,rows in end["wrap_bridges"]["owners"].items()
           for row in rows if row["outcome"]=="accepted"]
    if not pairs:
        return False
    grid=load(trial,"hierarchy/01_parts_r1.json")["lattice"]
    if "shape" not in grid:
        grid=load(trial,"hierarchy/01_parts_r2.json")["lattice"]
    pitch=grid["pitch_m"]
    export=[load(r,"hierarchy/04_export.json")["objects"] for r in (base,trial)]
    views={s:load_view(packets/s,scene["transforms"][s]) for s in SIDES}
    w,h=320,218
    image=Image.new("RGB",(4*w,len(pairs)*(h+44)+95),BACKGROUND)
    draw=ImageDraw.Draw(image)
    draw.text((10,7),"Accepted local bridges",font=font_at(23),fill="white")
    draw.text((10,41),"Orange = changed mesh triangles or inferred cells projected into each wrist    White = original mask",font=font_at(16),fill="white")
    for j,title in enumerate(("Control material","Export after Stage 03","Left wrist","Right wrist")):
        draw.text((j*w+9,69),title,font=font_at(16),fill="#c9dce6")
    camera=basis(ANGLES[0][1])
    with np.load(trial/end["cells"],allow_pickle=False) as bank,np.load(trial/"masks.npz",allow_pickle=False) as masks:
        for i,(name,row) in enumerate(pairs):
            ids=bank[row["added_ref"]]
            centers=(np.stack(np.unravel_index(ids,grid["shape"]),axis=-1)+grid["base_cells"])*pitch
            y=94+i*(h+44)
            draw.text((10,y+3),f'{name.replace("_"," ")}    {row["groups_before"]} → {row["groups_after"]} components    {len(ids)} inferred cells',font=font_at(16),fill="white")
            # Match the crop in physical coordinates around the inferred patch.
            from scipy.spatial import cKDTree
            tree=cKDTree(centers)
            radius=2*max(np.ptp(centers,axis=0).max(),3*pitch)
            geometry=[]
            control_faces=set()
            for j,(root,records) in enumerate(zip((base,trial),export)):
                mesh=as_surface(pv.read(root/records[name]["mesh"]))
                faces=mesh.points[mesh.faces]
                distances=tree.query(faces.mean(axis=1),p=np.inf)[0]
                keep=distances<=radius
                crop=faces[keep]
                signatures=[tuple(sorted(p.tobytes() for p in tri)) for tri in crop]
                if j==0:
                    control_faces.update(signatures)
                geometry.append((crop@camera,np.array([k not in control_faces for k in signatures],dtype=bool)))
            dimensions=np.ptp(np.concatenate([g for g,_ in geometry]),axis=(0,1))
            scale=np.min((np.asarray((w,h))-[38,48])/np.maximum(dimensions[:2],pitch))
            for j,(triangles,patch) in enumerate(geometry):
                colors=np.tile([115,192,209],(len(triangles),1))
                if j: colors[patch]=[250,156,62]
                image.paste(tile(triangles,colors,(w,h),scale,font_at(12)),(j*w,y+28))
            for j,s in enumerate(SIDES):
                mask=masks[s+"/"+name] if s+"/"+name in masks else np.zeros(views[s]["depth"].shape,bool)
                image.paste(wrist_tile(views[s],mask,centers,pitch,(w,h)),((j+2)*w,y+28))
    image.save(destination)
    return True


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("case","control","trial","image"):
        parser.add_argument(key,type=Path)
    opt=parser.parse_args()
    compare(opt.case,opt.control,opt.trial,opt.image)
