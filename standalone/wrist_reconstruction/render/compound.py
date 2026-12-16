"""Show the accepted material and depth-order evidence in each original wrist."""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from wrist_reconstruction.assembly.evidence import grade_surface
from wrist_reconstruction.capture import camera_roles
from wrist_reconstruction.render.meshes import font_at


def outline(image, mask, color):
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image,contours,-1,color,1,cv2.LINE_AA)


def write_compound_evidence(path, evidence, prepared):
    names = list(evidence)
    if not names:
        return
    roles = camera_roles({s for eyes in evidence.values() for s in eyes})
    width,height = 470,245
    sheet = Image.new("RGB",(len(roles)*width,58+height*len(names)),"#172229")
    draw=ImageDraw.Draw(sheet)
    draw.text((10,6),"Compound material in the original camera images",fill="white",font=font_at(19))
    draw.text((10,32),"White: SAM     Cyan: visible fit     Violet: behind measured foreground     Orange: depth conflict",fill="white",font=font_at(15))
    for i,name in enumerate(names):
        eyes=evidence[name]
        result=prepared.get(name)
        if result is None:
            draw.text((10,58+i*height),f'{name}   no admitted material at this stage',fill='white',font=font_at(14))
            continue
        scores,visible,layers=grade_surface(eyes,result.surface,details=True)
        for j,side in enumerate(roles):
            if side not in eyes:
                continue
            eye=eyes[side]
            raw=eye.view["image"].copy()
            mask=eye.mask
            hidden=layers[side]["hidden"]
            conflict=layers[side]["conflict"]
            y,x=np.where(mask|visible[side]|hidden)
            if not len(y):
                continue
            for region,color in ((hidden,(174,100,245)),(conflict,(255,135,42))):
                raw[region]=np.rint(.55*raw[region]+.45*np.asarray(color)).astype(np.uint8)
            outline(raw,mask,(255,255,255))
            outline(raw,visible[side],(19,232,224))
            outline(raw,hidden,(186,128,255))
            h,w=mask.shape
            pad=max(5,int(np.ceil(eye.band)))
            tile=Image.fromarray(raw).crop((max(0,x.min()-pad),max(0,y.min()-pad),
                                           min(w,x.max()+pad+1),min(h,y.max()+pad+1)))
            scale=min((width-12)/tile.width,(height-33)/tile.height)
            tile=tile.resize((max(1,round(tile.width*scale)),max(1,round(tile.height*scale))),Image.BILINEAR)
            left,top=j*width,58+i*height
            g=scores[side]
            draw.text((left+7,top),f'{name}   {side.split("_")[0]}   IoU {g["iou"]:.3f}   hidden {g["hidden_px"]} px',
                      fill="white",font=font_at(14))
            sheet.paste(tile,(left+(width-tile.width)//2,top+25))
    sheet.save(path)
