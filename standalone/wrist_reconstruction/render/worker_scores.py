"""Draw the exact observed and predicted pixel sets used for two-wrist candidate selection."""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from wrist_reconstruction.observation.visibility import SIDES
from wrist_reconstruction.render.meshes import font_at


def write_score_panels(path, views, decisions, panels):
    """Show each candidate against the native mask, with wrist IoU and the selected worker marked."""
    width, height = 320, 220
    rows = []
    for name, result in decisions.items():
        labels = [label for label, score in result["scores"].items()
                  if score is not None and label not in result["identical_meshes"]]
        rows.extend((name, label) for label in labels or [None])
    if not rows:
        return
    sheet = Image.new("RGB", (len(SIDES)*width, 33+height*len(rows)), "#172229")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "White = original mask     Cyan = predicted visible exterior     * = selected",
              fill="white", font=font_at(14))
    for i, (name, label) in enumerate(rows):
        for j, side in enumerate(SIDES):
            view = views[side]
            mask = view["masks"].get(name, np.zeros(view["depth"].shape, bool))
            images = panels[name].get(side, {})
            combined = mask.copy()
            for pixels in images.values():
                combined |= pixels
            y, x = np.where(combined)
            h, w = mask.shape
            box = ((max(0, x.min()-8), max(0, y.min()-8), min(w, x.max()+9), min(h, y.max()+9))
                   if len(x) else (0, 0, w, h))
            left, top = j*width, 33+i*height
            grade = decisions[name]["scores"].get(label)
            value = f'{grade[side]["iou"]:.3f}' if grade and side in grade else "no scored observation"
            selected = " *" if label and label == decisions[name]["winner"] else ""
            reward = f" · R {grade['reward']:.3f}" if grade and "reward" in grade else ""
            draw.text((left+5, top), f"{name} · {side.split('_')[0]} · {value}{reward}{selected}",
                      fill="white", font=font_at(14))
            draw.text((left+5, top+17), (label or "No scored mesh").replace("/", " / "), fill="white", font=font_at(13))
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
