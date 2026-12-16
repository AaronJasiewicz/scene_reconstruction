"""Show each wrist's measured samples in both native images with the original instance contours."""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from wrist_reconstruction.observation.visibility import projected_pixels
from wrist_reconstruction.render.meshes import font_at
from wrist_reconstruction.render.overlays import COLORS


def write_cross_wrist(path, views, masks, cloud, objects):
    """Make all labeled source/destination panels using only raw-backed samples and SAM masks."""
    panels = []
    for index, source in enumerate(views):
        for target in views:
            view = views[target]
            rgb = view["image"].copy()
            for color_index, name in enumerate(objects):
                color = COLORS[color_index % len(COLORS)]
                mask = masks[target].get(name)
                if mask is not None:
                    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
                    cv2.drawContours(rgb, contours, -1, color, 1)
                mesh = cloud.get(name)
                if mesh is None or mesh.wrist is None:
                    continue
                _, x, y, _ = projected_pixels(view, mesh.points[mesh.wrist == index])
                rgb[y, x] = color
            panels.append((source, target, Image.fromarray(rgb)))
    width = max(p.width for _, _, p in panels)
    height = max(p.height for _, _, p in panels) + 32
    sheet = Image.new("RGB", (len(views) * width, len(views) * height + 32), "#172229")
    draw = ImageDraw.Draw(sheet)
    for i, (source, target, panel) in enumerate(panels):
        x, y = (i % len(views)) * width, (i // len(views)) * height
        draw.text((x+8, y+7), f"{source} depth samples projected into {target}", font=font_at(14), fill="white")
        sheet.paste(panel, (x, y+32))
    x = 8
    for i, name in enumerate(objects):
        draw.text((x, len(views)*height+8), name, fill=COLORS[i % len(COLORS)], font=font_at(14))
        x += int(draw.textlength(name, font=font_at(14))) + 24
    sheet.save(path)
