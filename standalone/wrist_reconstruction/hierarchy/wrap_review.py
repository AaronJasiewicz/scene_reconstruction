"""Show what the local Stage 03 connector actually contributes to each material mesh."""
import numpy as np
from PIL import Image, ImageDraw
from wrist_reconstruction.render.meshes import ANGLES, BACKGROUND, basis, font_at, tile


def render(path, before, figures, after, receipt):
    w,h=286,182
    owners=list(receipt["owners"])
    heights={n:h+16*sum("quality" in r for r in receipt["owners"][n]) for n in owners}
    image=Image.new("RGB",(4*w,84+sum(heights.values())),BACKGROUND)
    draw=ImageDraw.Draw(image)
    draw.text((10,7),"Stage 03  /  CGAL surface and bridge choices",font=font_at(23),fill="white")
    for j,title in enumerate(("Incumbent material","Full wrap proposal","Local routes in orange","Final material")):
        draw.text((j*w+9,48),title,font=font_at(16),fill="#c9dce6")
    camera=basis(ANGLES[0][1])
    y=82
    for name in owners:
        origin=y
        y+=heights[name]
        old=[before[name]] if name in before else []
        info=figures.get(name,{})
        groups=[old,info.get("envelopes",[]),old+info.get("patches",[]),
                [after[name].surface] if after.get(name) is not None else []]
        geometry=[[m.points[m.faces]@camera for m in pieces if len(m.faces)] for pieces in groups]
        bounds=[np.ptp(np.concatenate(g)[:,:,:2],axis=(0,1)) for g in geometry if g]
        draw.line((5,origin,4*w-5,origin),fill="#40515b")
        rows=receipt["owners"][name]
        status=", ".join(dict.fromkeys(
            (f'{r["groups_before"]} → {r["groups_after"]} components, {r["added_cells"]} inferred cells'
             if r["outcome"]=="accepted" else r["reason"].replace("_"," ")) for r in rows))
        trial=receipt.get("surfaces",{}).get(name)
        if trial:
            scores=trial["candidates"]
            status=f"Selected {trial['selected']}   /   incumbent {scores['incumbent']['reward']:.4f}    wrap {scores['wrap']['reward']:.4f}"
        draw.text((10,origin+3),name.replace("_"," ")+"   /   "+status,font=font_at(14),fill="white")
        graded=[r for r in rows if "quality" in r]
        top=21
        for detail in graded:
            q=detail["quality"]
            scores=detail["comparison"]
            gain=scores["bridge"]["reward"]-scores["incumbent"]["reward"]
            line=(f'Reward change {gain:+.4f}    |    Estimated overlap {q["overlap_mm3"]:.2f} / '
                  f'{q["added_mm3"]:.2f} mm³    |    Newly obstructed aperture {q["opening_fraction"]:.1%}')
            draw.text((10,origin+top),line,font=font_at(12),fill="#bfced8")
            top+=16
        if not bounds:
            continue
        size=(w,max(24,heights[name]-top-3))
        scale=np.min((np.asarray(size)-[32,32])/np.maximum(np.max(bounds,axis=0),np.finfo(float).eps))
        for j,g in enumerate(geometry):
            if not g:
                draw.text((j*w+10,origin+68),"—",font=font_at(15),fill="#81919b")
                continue
            colors=[np.broadcast_to([244,151,72] if j==2 and k>=len(old) else [115,192,209],(len(t),3))
                    for k,t in enumerate(g)]
            image.paste(tile(np.concatenate(g),np.concatenate(colors),size,scale,font_at(10)),(j*w,origin+top))
    image.save(path)
