"""Ordered visual evidence of each ownership and geometry decision."""
from PIL import Image,ImageDraw
import numpy as np
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.render.compound import outline
from wrist_reconstruction.render.meshes import font_at,render_material_views
from wrist_reconstruction.render.overlays import COLORS


def crops_sheet(root,parts,roles=SIDES):
    width,height=219,126
    out=Image.new("RGB",(2*width*len(roles),48+(len(parts)+1)//2*height),"#172229")
    draw=ImageDraw.Draw(out)
    draw.text((10,8),"Local MobileSAM crops  |  " + " / ".join(roles),fill="white",font=font_at(21))
    for i,p in enumerate(parts):
        y=48+i//2*height;x=i%2*width*len(roles)
        draw.text((x+5,y),f"{p.key}  {p.owner} / {p.local_id}"[:76],fill="white",font=font_at(12))
        for j,s in enumerate(roles):
            if s not in p.crop_info:
                draw.text((x+j*width+12,y+52),s+" / no matched region",fill="#a9bbca",font=font_at(12))
                continue
            folder=root/"hierarchy"/"crops"/p.key
            im=np.array(Image.open(folder/f"{s}_rgb.png"))
            a,b,c,d=p.crop_info[s]["xyxy_exclusive"]
            outline(im,p.seeds[s][b:d,a:c],(255,255,255))
            outline(im,p.masks[s][b:d,a:c],(20,225,172))
            tile=Image.fromarray(im)
            scale=min((width-4)/tile.width,(height-22)/tile.height)
            tile=tile.resize((max(1,round(tile.width*scale)),max(1,round(tile.height*scale))))
            out.paste(tile,(x+j*width+(width-tile.width)//2,y+20))
    out.save(root/"part_crops.png")


def object_sheet(root,fits,views,eyes,lattice,frame):
    imgs=[]
    for s in views:
        im=views[s]["image"].copy()
        for i,(name,fit) in enumerate(fits.items()):
            if s not in eyes[name]:
                continue
            outline(im,eyes[name][s].mask,(245,245,245))
            outline(im,np.isfinite(fit.fronts[s]),COLORS[i%len(COLORS)])
        imgs.append(Image.fromarray(im))
    out=Image.new("RGB",(sum(im.width for im in imgs),42+max(im.height for im in imgs)),"#172229");draw=ImageDraw.Draw(out)
    draw.text((8,8),"Visible object associations  |  white: original SAM   colour: selected parts",fill="white",font=font_at(20))
    x=0
    for im in imgs:
        out.paste(im,(x,42))
        x+=im.width
    out.save(root/"object_associations.png")
    meshes={n:lattice.mesh(f.cells) for n,f in fits.items() if len(f.cells)}
    if meshes:
        render_material_views(root,meshes,frame,scene_file="visible_composition.png",individuals=False)


def grade_sheet(root, log):
    sections=[]
    for stage in log["rounds"]:
        sections.append((f"Part scores  /  round {stage['round']}",[
            (n,row.get("workers",{}),next(iter(row.get("retained",[])),None)) for n,row in stage["parts"].items()]))
        sections.append((f"Object scores  /  round {stage['round']}",[
            (n,row["workers"],row["selected"]) for n,row in stage["objects"].items()]))
    if "selected" in log["scene"]:
        if "by_owner" in log["scene"]:
            sections.append(("Stage 03 completion by physical owner", [
                (n, row["candidates"], row["selected"]) for n,row in log["scene"]["by_owner"].items()]))
        else:
            sections.append(("Scene scores", [("all objects", log["scene"]["workers"],log["scene"]["selected"])]))
    row_h=22;start_x=235;cell=max(125,max((int(font_at(12).getlength(k))+12 for _,rows in sections for _,workers,_ in rows for k in workers),default=0))
    width=start_x+max((len(workers) for _,entries in sections for _,workers,_ in entries),default=1)*cell
    height=48+sum(55+len(entries)*row_h for _,entries in sections)
    im=Image.new("RGB",(width,height),"#172229");draw=ImageDraw.Draw(im);y=10
    draw.text((10,y),"Worker rewards  |  higher is better within one row  /  green marks the selection",fill="white",font=font_at(18));y+=34
    for label,entries in sections:
        draw.text((8,y),label,fill="white",font=font_at(16));y+=23
        names=list(dict.fromkeys(k for _,workers,_ in entries for k in workers))
        for i,k in enumerate(names):
            draw.text((start_x+cell*i,y),k,fill="#cedbe6",font=font_at(12))
        y+=20
        for n,workers,winner in entries:
            draw.text((8,y),n,fill="white",font=font_at(13))
            for i,k in enumerate(names):
                v=workers.get(k,{})
                if k==winner:draw.rectangle((start_x+cell*i-2,y-2,start_x+cell*(i+1)-6,y+16),fill="#245d4e")
                score=v.get("reward");val="—" if score is None else f"{score:.4f}"
                draw.text((start_x+cell*i,y),val,fill="white",font=font_at(13))
            y+=row_h
        y+=12
    im.save(root/"hierarchical_scores.png")
