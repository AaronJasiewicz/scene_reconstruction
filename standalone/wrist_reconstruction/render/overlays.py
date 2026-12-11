"""Project the selected exterior meshes onto the two captured wrists."""
import cv2
import numpy as np
from wrist_reconstruction.rgbd import project


COLORS = [(255, 191, 47), (63, 215, 246), (238, 108, 173), (113, 220, 141), (161, 134, 247),
          (255, 114, 81), (99, 150, 255)]


def projected_labels(view, meshes):
    """Rasterize visible mesh labels, sorting small triangles by camera depth."""
    labels = np.zeros(view["image"].shape[:2], dtype=np.int32)
    pixels, depths, ids = [], [], []
    for i, mesh in enumerate(meshes, 1):
        if not len(mesh.faces):
            continue
        uv, z = project(view, mesh.points)
        faces = mesh.faces
        faces = faces[(z[faces] > 0).all(axis=1)]
        pixels.append(np.rint(uv[faces]).astype(np.int32))
        depths.extend(z[faces].mean(axis=1))
        ids.extend([i] * len(faces))
    if not pixels:
        return labels
    polys = np.concatenate(pixels)
    for k in np.argsort(depths)[::-1]:
        cv2.fillConvexPoly(labels, polys[k], ids[k])
    return labels


def overlay(image, masks):
    """Tint each object mask and draw its silhouette on an RGB capture."""
    out = image.copy()
    for i, mask in enumerate(masks):
        color = COLORS[i % len(COLORS)]
        out[mask] = (0.65 * out[mask] + 0.35 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 1, cv2.LINE_AA)
    return out


def write_overlay(path, views, objects, results, depth_correction="raw", rejected_pixels=None,
                  outline_masks=False, visible_masks=None, allowed_masks=None):
    """Compare image-only segmentation and independent reprojections of the fused mesh."""
    from PIL import Image, ImageDraw, ImageFont
    width = sum(v["image"].shape[1] for v in views.values())
    height = max(v["image"].shape[0] for v in views.values())
    rows_count = 1 + len(results) + int(rejected_pixels is not None) + int(visible_masks is not None)
    sheet = Image.new("RGB", (width, rows_count * (height + 37) + 40), "#172229")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    ious = {}
    x = 0
    for key, view in views.items():
        masks = [view["masks"].get(name, np.zeros(view["depth"].shape, dtype=bool)) for name in objects]
        rows = [("MobileSAM masks", masks)]
        ious[key] = {}
        for backend, surfaces in results.items():
            labels = projected_labels(view, surfaces.values())
            projections = [labels == i for i in range(1, len(objects) + 1)]
            ious[key][backend] = {name: round(float((a & b).sum() / (a | b).sum()), 3)
                                  for name, a, b in zip(objects, masks, projections) if a.any()}
            title = {"pcl": "PCL measured triangles", "pyvista": "PyVista implicit fit"}.get(backend, backend)
            if depth_correction != "raw":
                title = f"{backend.upper()} with {depth_correction} depth"
            rows.append((title, projections))
        if visible_masks is not None:
            rows.append(("Visible fit (occlusion rule applied)", [visible_masks[key][n] for n in objects]))
        if rejected_pixels is not None:
            rows.append(("Rejected projections from other wrist (3 px markers)", [rejected_pixels[key][n] for n in objects]))
        limits = []
        if allowed_masks is not None:
            for name in objects:
                contours, _ = cv2.findContours(allowed_masks[key][name].astype(np.uint8),
                                               cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                limits.extend(contours)
        for r, (title, layer) in enumerate(rows):
            y = r * (height + 37)
            draw.text((x + 10, y + 7), f"{key.replace('_', ' ').title()}   |   {title}", font=font)
            panel = overlay(view["image"], layer)
            if limits and r:
                cv2.drawContours(panel, limits, -1, (105, 255, 122), 1)
            if outline_masks and r:
                for mask in masks:
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(panel, contours, -1, (255, 255, 255), 1)
            sheet.paste(Image.fromarray(panel), (x, y + 37))
        x += view["image"].shape[1]
    x = 12
    y = sheet.height - 32
    for i, name in enumerate(objects):
        label = name.replace("_", " ")
        draw.rectangle((x, y + 4, x + 15, y + 18), fill=COLORS[i % len(COLORS)])
        draw.text((x + 23, y), label, font=font)
        x += 50 + int(draw.textlength(label, font=font))
    if outline_masks:
        legend = "White outline = original mask"
        if allowed_masks is not None:
            legend += "     Green = outer registration limit"
        draw.text((x + 12, y), legend, fill="white", font=font)
    sheet.save(path)
    return ious
