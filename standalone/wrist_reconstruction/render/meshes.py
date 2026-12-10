"""Render assembled and isolated metric meshes at matched orthographic angles from a saved trial."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from wrist_reconstruction.surfaces import load_surfaces
from wrist_reconstruction.render.overlays import COLORS


ANGLES = (("Oblique A", (.8, 1.8, .75)), ("Oblique B", (-.9, -1.4, 1.25)),
          ("Side  /  from -Y", (0, -1, 0)), ("Top  /  from +Z", (0, 0, 1)))


BACKGROUND = (24, 36, 44)


def basis(direction):
    """Return orthonormal image-right, image-up and toward-camera axes in the archive frame."""
    normal = np.asarray(direction, dtype=float)
    normal /= np.linalg.norm(normal)
    up = (0, 1, 0) if abs(normal[2]) == 1 else (0, 0, 1)
    right = np.cross(up, normal)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(normal, right), normal))


def tile(triangles, colors, size, scale, font):
    """Shade projected triangles with the archive palette and draw a metric scale bar."""
    width, height = size
    xy = triangles[:, :, :2]
    center = (xy.min(axis=(0, 1)) + xy.max(axis=(0, 1))) / 2
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), np.finfo(float).eps)
    normal[normal[:, 2] < 0] *= -1
    shade = .42 + .58 * np.maximum(0, normal @ [-.33, .48, .81])
    depth = triangles[:, :, 2].mean(axis=1)
    polys = np.rint(((xy - center) * [scale, -scale] + [width/2, height/2]) * 32).astype(np.int32)
    image = np.full((2*height, 2*width, 3), BACKGROUND, np.uint8)
    rgb = np.rint(colors * shade[:, None]).astype(np.uint8)
    for i in np.argsort(depth, kind="stable"):
        cv2.fillConvexPoly(image, polys[i], rgb[i].tolist(), shift=4)
    panel = Image.fromarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
    draw = ImageDraw.Draw(panel)
    max_length = (width / 6) / scale
    decade = 10 ** np.floor(np.log10(max_length))
    length = max(m * decade for m in (1, 2, 5) if m * decade <= max_length)
    end = 16 + round(length * scale)
    y = height - 12
    draw.line((16, y, end, y), fill="white", width=2)
    draw.text((end + 6, y - 9), f"{length*1000:g} mm", font=font, fill="white")
    return panel


def four_angles(meshes, palette, size, font):
    """Project the same scene or isolated object four times at one metres-to-pixels scale."""
    geometry = np.concatenate([m.points[m.faces] for m in meshes.values()])
    colors = np.concatenate([np.broadcast_to(palette[name], (len(m.faces), 3)) for name, m in meshes.items()])
    views = [geometry @ basis(direction) for _, direction in ANGLES]
    span = np.maximum.reduce([np.ptp(v[:, :, :2], axis=(0, 1)) for v in views])
    scale = np.min((np.asarray(size) - [40, 54]) / np.maximum(span, np.finfo(float).eps))
    return [tile(v, colors, size, scale, font) for v in views]


def font_at(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def write_mesh_views(output):
    """Render scene.png and meshes.png from selected.npz in their original shared metric frame."""
    output = Path(output)
    objects, frame, _ = load_surfaces(output / "selected.npz")
    render_material_views(output, objects, frame)


def render_material_views(output, objects, frame, *, scene_file="scene.png", individuals=True, individuals_file="meshes.png"):
    """Render the supplied metric meshes from four angles in their common frame."""
    palette = {name: COLORS[i % len(COLORS)] for i, name in enumerate(objects)}
    meshes = {name: mesh for name, mesh in objects.items() if len(mesh.faces)}
    if not meshes:
        return
    title, body, small = (font_at(s) for s in (24, 18, 14))
    cell = (500, 306)
    views = four_angles(meshes, palette, cell, small)
    labels, x, y = [], 16, 50
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for name in meshes:
        label = name.replace("_", " ")
        length = 38 + round(measure.textlength(label, font=body))
        if x > 16 and x + length > 2*cell[0]:
            x, y = 16, y + 26
        labels.append((x, y, label, palette[name]))
        x += length
    header = y + 32
    scene = Image.new("RGB", (2*cell[0], header + 2*(cell[1]+32)), BACKGROUND)
    draw = ImageDraw.Draw(scene)
    draw.text((16, 10), f"Fitted scene  /  {frame}", font=title, fill="white")
    for x, y, label, color in labels:
        draw.rectangle((x, y+4, x+12, y+16), fill=color)
        draw.text((x+19, y), label, font=body, fill="white")
    for j, panel in enumerate(views):
        x, y = (j%2)*cell[0], header + (j//2)*(cell[1]+32)
        draw.text((x+16, y+5), ANGLES[j][0], font=body, fill="#cfdae2")
        scene.paste(panel, (x, y+32))
    scene.save(output / scene_file)
    if not individuals:
        return

    width, height = 328, 210
    row_h = height+32
    sheet = Image.new("RGB", (4*width, 82+len(meshes)*row_h), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 10), "Individual mesh surfaces", font=title, fill="white")
    for j, (label, _) in enumerate(ANGLES):
        draw.text((j*width+16, 53), label, font=body, fill="#cfdae2")
    for i, (name, mesh) in enumerate(meshes.items()):
        y = 82 + row_h*i
        draw.line((0, y, sheet.width, y), fill="#344551")
        draw.text((16, y+4), name.replace("_", " "), font=body, fill=palette[name])
        for j, panel in enumerate(four_angles({name:mesh}, palette, (width, height), small)):
            sheet.paste(panel, (j*width, y+32))
    sheet.save(output / individuals_file)
