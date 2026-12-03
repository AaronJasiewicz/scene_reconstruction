"""Show the same fitted triangles in both calibrated cameras and in a rotatable scene."""
import cv2
import numpy as np

from .rgbd import project
from .surfaces import load_surfaces

COLORS = [(255, 191, 47), (63, 215, 246), (238, 108, 173), (113, 220, 141), (161, 134, 247)]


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


def write_overlay(path, views, objects, results):
    """Compare image-only segmentation and independent reprojections of the fused mesh."""
    from PIL import Image, ImageDraw, ImageFont
    width = sum(v["image"].shape[1] for v in views.values())
    height = max(v["image"].shape[0] for v in views.values())
    sheet = Image.new("RGB", (width, (1 + len(results)) * (height + 37) + 40), "#172229")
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
            rows.append((title, projections))
        for r, (title, layer) in enumerate(rows):
            y = r * (height + 37)
            draw.text((x + 10, y + 7), f"{key.replace('_', ' ').title()}   |   {title}", font=font)
            sheet.paste(Image.fromarray(overlay(view["image"], layer)), (x, y + 37))
        x += view["image"].shape[1]
    x = 12
    y = sheet.height - 32
    for i, name in enumerate(objects):
        label = name.replace("_", " ")
        draw.rectangle((x, y + 4, x + 15, y + 18), fill=COLORS[i % len(COLORS)])
        draw.text((x + 23, y), label, font=font)
        x += 50 + int(draw.textlength(label, font=font))
    sheet.save(path)
    return ious


def show_scene(path, screenshot=None, wrist=None, checked_only=False):
    """Open the saved neutral mesh in a native orbit viewer or render a still."""
    import pyvista as pv
    meshes, frame, backend = load_surfaces(path)
    which = ("left", "right").index(wrist) if wrist else None
    surfaces = {name: mesh.select(which, checked_only) for name, mesh in meshes.items()}
    plot = pv.Plotter(off_screen=bool(screenshot), window_size=(1000, 700))
    try:
        plot.set_background("#18242c")
        n_faces = 0
        for i, (name, surface) in enumerate(surfaces.items()):
            if not len(surface.faces):
                continue
            cells = np.column_stack((np.full(len(surface.faces), 3), surface.faces))
            poly = pv.PolyData(surface.points, cells).clean()
            plot.add_mesh(poly, color=np.array(COLORS[i % len(COLORS)]) / 255,
                          label=name.replace("_", " "), smooth_shading=False)
            n_faces += len(cells)
        title = f"{backend.upper()}  |  {frame} (m)  |  {n_faces:,} triangles"
        if wrist:
            title += f"  |  {wrist} wrist"
        if checked_only:
            title += "  |  cross-checked"
        plot.add_axes()
        if n_faces:
            plot.add_legend(bcolor="#26343e")
        plot.add_text(title, font_size=12, color="white", position="upper_left")
        plot.view_vector((0.9, 1.7, 0.85), viewup=(0, 0, 1))
        plot.camera.zoom(1.35)
        plot.show(screenshot=str(screenshot) if screenshot else None)
    finally:
        plot.close()
