"""Draw the exact observed and predicted pixel sets used for two-wrist candidate selection."""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.render.meshes import font_at


def write_score_panels(path, views, decisions, panels):
    """Show each candidate against the native mask, with wrist IoU and the selected worker marked."""
    width, height = 320, 220
    rows = [(name, label) for name, result in panels.items() if result
            for label, score in decisions[name]["scores"].items() if score is not None and label not in decisions[name]["identical_meshes"]]
    if not rows:
        return
    sheet = Image.new("RGB", (len(SIDES)*width, 33+height*len(rows)), "#172229")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "White = original mask     Cyan = predicted visible exterior     * = selected",
              fill="white", font=font_at(14))
    for i, (name, label) in enumerate(rows):
        for j, side in enumerate(SIDES):
            view = views[side]
            mask = view["masks"][name]
            images = panels[name][side]
            combined = mask.copy()
            for pixels in images.values():
                combined |= pixels
            y, x = np.where(combined)
            h, w = mask.shape
            box = (max(0, x.min()-8), max(0, y.min()-8), min(w, x.max()+9), min(h, y.max()+9))
            left, top = j*width, 33+i*height
            value = decisions[name]["scores"][label][side]["iou"]
            selected = " *" if label == decisions[name]["winner"] else ""
            draw.text((left+5, top), f"{name} · {side.split('_')[0]} · {value:.3f}{selected}",
                      fill="white", font=font_at(14))
            draw.text((left+5, top+17), label.replace("/", " / "), fill="white", font=font_at(13))
            rgb = view["image"].copy()
            layers = [(mask, (255, 255, 255))]
            if label in images:
                layers.append((images[label], (25, 222, 243)))
            for region, color in layers:
                contours = cv2.findContours(region.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
                cv2.drawContours(rgb, contours, -1, color, 1, cv2.LINE_AA)
            tile = Image.fromarray(rgb).crop(box)
            scale = min((width-8)/tile.width, (height-44)/tile.height)
            tile = tile.resize((max(1, round(tile.width*scale)), max(1, round(tile.height*scale))), Image.BILINEAR)
            sheet.paste(tile, (left+(width-tile.width)//2, top+40))
    sheet.save(path)
