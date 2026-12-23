"""One row per informative native camera with a common crop for each comparison."""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from .review import font_at


def render(path, views, figures):
    rows = []
    for name, record, masks, contours, active in figures:
        for role, mask in masks.items():
            support = np.logical_or.reduce([mask]+[c[role] for c in contours.values()])
            y, x = np.where(support)
            focus = [(tuple(m["pixel"]), m["opening"]) for m in record["markers"] if m["camera"] == role]
            pad = max(np.ptp(x), np.ptp(y))//5 + 1
            rect = (max(0,int(x.min())-pad), max(0,int(y.min())-pad),
                    int(x.max())+pad+1, int(y.max())+pad+1)
            tiles = []
            for slot, score in record["scores"].items():
                array = views[role]["image"].copy()
                for region, color in [(mask,(255,255,255)),(contours[int(slot)][role],(50,238,205) if int(slot)==active else (255,172,40))]:
                    paths = cv2.findContours(region.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
                    cv2.drawContours(array, paths, -1, color, 1)
                for pixel, _ in focus:
                    cv2.drawMarker(array, pixel, (250,45,95), markerSize=9, thickness=1)
                im = Image.fromarray(array).crop(rect)
                scale = min(380/im.width, 240/im.height)
                im = im.resize((max(1, round(im.width*scale)), max(1, round(im.height*scale))),
                               getattr(Image, "Resampling", Image).NEAREST)
                title = "Incumbent" if slot=="0" else record["strategies"][int(slot)-1].replace("_"," ").title()
                title += "  /  selected" if int(slot)==active else ""
                gap = "    ".join(f"Gap {score['gaps'][i][role]:.2f} px" for _,i in focus)
                tiles.append((im,title,gap))
            rows.append((f"{name}  /  {record['part']}  /  {role}",tiles))
    width = max(390, max(im.width for _,tiles in rows for im,_,_ in tiles)+12)
    out = Image.new("RGB",(width*max(2,max(len(tiles) for _,tiles in rows)),60+len(rows)*344),"#12202d")
    draw = ImageDraw.Draw(out)
    draw.text((12,8),"02.05   Assembly repair    /    original camera crops",font=font_at(21),fill="white")
    draw.text((12,35),"White = observed part    Orange = alternative    Green = selected    Pink + = disputed marker",font=font_at(15),fill="#d7e3ef")
    for i,(label,tiles) in enumerate(rows):
        top = 60+i*344
        draw.text((12,top),label,font=font_at(17),fill="#9dc7ec")
        for j,(im,title,gap) in enumerate(tiles):
            x = j*width
            draw.text((x+12,top+26),title,font=font_at(17),fill="white")
            out.paste(im,(x+(width-im.width)//2,top+54))
            draw.text((x+12,top+300),gap,font=font_at(18),fill="white")
    out.save(path)
