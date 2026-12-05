"""Show the selected opening faces in the RGB images and material sections in the shared frame."""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.surfaces import Surface
from wrist_reconstruction.render.meshes import BACKGROUND, font_at
from wrist_reconstruction.material.shell import as_poly


def section_loops(surface, center, horizontal, vertical):
    """Intersect the actual mesh triangles with a plane and return its connected 2D contours."""
    cut = as_poly(surface).slice(origin=center, normal=np.cross(horizontal, vertical)).strip(join=True)
    lines = cut.lines
    projected = (cut.points-center) @ np.column_stack((horizontal, vertical))
    loops, i = [], 0
    while i < len(lines):
        count = lines[i]
        loops.append(projected[lines[i+1:i+1+count]])
        i += count+1
    return loops


def write_sections(path, exterior, material, opened, palette):
    """Fill the planar intersections of the exterior and material meshes at identical metric scale."""
    width, height = 385, 310
    image = Image.new("RGB", (2*width, 52+len(opened)*height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for j,title in enumerate(("Exterior envelope", "Reconstructed material")):
        draw.text((j*width+15,12), title, font=font_at(21), fill="white")
    for row,(name,apertures) in enumerate(opened.items()):
        s = exterior[name]
        up = apertures[0].normal if apertures else np.array([0.,0.,1.])
        center = apertures[0].center if apertures else (s.points.min(0)+s.points.max(0))/2
        axis = np.eye(3)[np.argmin(np.abs(up))]
        horizontal = axis - up*(axis @ up)
        horizontal /= np.linalg.norm(horizontal)
        sections = [section_loops(m,center,horizontal,up) for m in (s,material[name])]
        vertices = np.concatenate(sections[0])
        middle = (vertices.min(0)+vertices.max(0))/2
        scale = np.min([width-48,height-76]/np.maximum(np.ptp(vertices,axis=0),np.finfo(float).eps))
        for j,paths in enumerate(sections):
            tile = np.full((height,width,3), BACKGROUND, np.uint8)
            loops = [np.rint((p-middle)*[scale,-scale]+[width/2,height/2]).astype(np.int32) for p in paths if len(p)>2]
            if loops:
                cv2.fillPoly(tile,loops,palette[name],lineType=cv2.LINE_AA)
            y = 52+row*height
            image.paste(Image.fromarray(tile),(j*width,y))
            draw.text((j*width+14,y+3),name.replace("_"," "), font=font_at(16), fill=palette[name])
            bar = 10**np.floor(np.log10((width/4)/scale))
            end = j*width+14+round(bar*scale)
            draw.line((j*width+14,y+height-16,end,y+height-16),fill="white",width=2)
            draw.text((end+6,y+height-25),f"{bar*1000:g} mm",font=font_at(13),fill="white")
    image.save(path)


def write_openings(path, views, oriented, opened, palette, specs):
    """Outline the selected mesh patches on the original wrists, and mark the semantic clicks."""
    panels = []
    for side,view in views.items():
        rgb = view["image"].copy()
        for name,apertures in opened.items():
            obj = oriented[name]
            for a, spec in zip(apertures, specs[name]["openings"]):
                z = projected_front_depth(view, Surface(obj.points,obj.faces[a.triangles]))
                contours,_ = cv2.findContours(np.isfinite(z).astype('uint8'), cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(rgb,contours,-1,palette[name],2,cv2.LINE_AA)
                if side in a.pixels:
                    cv2.drawMarker(rgb,tuple(a.pixels[side]),(255,255,255),cv2.MARKER_CROSS,12,2)
                edges = spec.get("rim_edges", {})
                pairs = edges.get(side) if isinstance(edges, dict) else None
                for pair in pairs if isinstance(pairs, (list, tuple)) else ():
                    try:
                        xy = np.asarray(pair, float)
                    except (TypeError, ValueError):
                        continue
                    if (xy.shape != (2,2) or not np.isfinite(xy).all() or np.any(xy < 0)
                            or np.any(xy >= rgb.shape[1::-1])):
                        continue
                    outer, inner = np.rint(xy).astype(int)
                    cv2.line(rgb, tuple(outer), tuple(inner), (250,250,250), 1)
                    cv2.drawMarker(rgb,tuple(outer),(255,145,35),cv2.MARKER_TILTED_CROSS,5,1)
                    cv2.drawMarker(rgb,tuple(inner),(80,255,170),cv2.MARKER_CROSS,5,1)
        panels.append((side,Image.fromarray(rgb)))
    canvas=Image.new("RGB",(sum(im.width for _,im in panels),42+max(im.height for _,im in panels)),BACKGROUND)
    draw=ImageDraw.Draw(canvas)
    x=0
    for side,im in panels:
        draw.text((x+12,9),side.replace("_"," ").title()+"   /   mouth   /   outer × orange   inner + green",font=font_at(16),fill="white")
        canvas.paste(im,(x,42))
        x+=im.width
    canvas.save(path)
