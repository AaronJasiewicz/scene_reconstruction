"""Regenerate the hard-boundary figures and common metrics for frozen task_00031 from the archive."""
import json
from pathlib import Path

archive = Path(__file__).resolve().parents[2]

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv
from scipy.ndimage import distance_transform_edt

from scene_reconstruction.cases import case_sources
from scene_reconstruction.hard_hull import Boundary
from scene_reconstruction.replay import load_segmented_views
from scene_reconstruction.surfaces import load_surfaces, Surface
from scene_reconstruction.views import COLORS, projected_labels, write_overlay


def panel_image(meshes, names, basis, center, scale, size):
    width, height = size
    image = np.full((height, width, 3), [24, 36, 44], np.uint8)
    polys, depths, colors = [], [], []
    for index, name in enumerate(names):
        if name not in meshes:
            continue
        mesh = meshes[name]
        triangles = (mesh.points @ basis)[mesh.faces]
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-15)
        shade = .45 + .55 * np.abs(normal @ [-.33, .48, .81])
        xy = (triangles[:, :, :2] - center) * [scale, -scale] + np.array(size) / 2
        polys.extend(np.rint(xy * 16).astype(np.int32))
        colors.extend((shade[:, None] * COLORS[index]).clip(0, 255).astype(np.uint8))
        depths.extend(triangles[:, :, 2].mean(axis=1))
    for i in np.argsort(depths, kind="stable"):
        cv2.fillConvexPoly(image, polys[i], colors[i].tolist(), shift=4)
    return Image.fromarray(image)


def sheet(path, rows, names, notes):
    width, height = 280, 218
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    canvas = Image.new("RGB", (width * len(rows[0]), (height + 36) * len(rows) + 26 * len(notes)), "#18242c")
    draw = ImageDraw.Draw(canvas)
    for r, panels in enumerate(rows):
        normal = np.array([.8, 1.8, .75] if r == 0 or path.stem == "bands" else [-.9, -1.4, 1.25])
        normal /= np.linalg.norm(normal)
        x = np.cross([0, 0, 1.], normal)
        x /= np.linalg.norm(x)
        basis = np.stack([x, np.cross(normal, x), normal], axis=1)
        points = np.vstack([m.points @ basis[:, :2] for row in rows for _, meshes in row for m in meshes.values()])
        center = (points.max(0) + points.min(0)) / 2
        scale = np.min(([width - 16, height - 16]) / np.ptp(points, axis=0))
        for c, (label, meshes) in enumerate(panels):
            x0, y0 = c * width, r * (height + 36)
            draw.text((x0 + 8, y0 + 8), label, font=font)
            canvas.paste(panel_image(meshes, names, basis, center, scale, (width, height)), (x0, y0 + 34))
    for i, text in enumerate(notes):
        draw.text((8, len(rows) * (height + 36) + i * 26), text, font=font)
    canvas.save(path)


def main():
    out = archive / "outputs" / "task_00031_hard_hull"
    case = archive / "inputs/task_00031"
    scene, capture = case_sources(case)
    prompts = json.loads((case / "prompts.json").read_text())
    views = load_segmented_views(capture, scene["transforms"], prompts,
                                 saved_masks=(archive / "outputs/task_00031_priorda_masked/masks.npz"))
    tips = json.loads((archive / "outputs/task_00031_exterior_band/comparison.json").read_text())["banana_tip_xy"]
    meshes = {"archive": load_surfaces((archive / "outputs/task_00031_selected_shapes/selected.npz"))[0]}
    for path in sorted(out.glob("*/meshes.npz")):
        meshes[path.parent.name] = load_surfaces(path)[0]
    stages = {"archive": "Archived reference", "5.2_4": "E5.2   Depth", "5.3_4": "E5.3   Original silhouettes",
              "5.4_4": "E5.4   Depth occlusion", "5.5_4": "E5.5   Automatic families"}
    comparisons = [(label, meshes[key]) for key, label in stages.items()]
    sheet(out / "meshes.png", [comparisons, comparisons], prompts,
          ["Two opposing views at common scale per row.   Gold  banana      Cyan  receiving beaker      Pink  source beaker"])
    rows = [[(f"E{stage}   {kind}   {band} px", meshes[f"{stage}_{band}"]) for band in (2, 4, 8)]
            for stage, kind in (("5.1", "Hull"), ("5.3", "Fit"))]
    sheet(out / "bands.png", rows, prompts,
          ["At 2 px the receiving beaker fit failed the mesh audit. Each hull shows permissible volume."])
    write_overlay(out / "wrists.png", views, prompts,
                  {label: {n: objects.get(n, Surface.empty()) for n in prompts} for label, objects in comparisons},
                  outline_masks=True)
    metrics = {}
    for key, objects in meshes.items():
        if key.startswith("5.1"):
            continue
        report = json.loads((out / key / "report.json").read_text())["objects"] if key != "archive" else {}
        band = int(key.split("_")[-1]) if report else 4
        metrics[key] = {}
        for name in prompts:
            if name not in objects:
                metrics[key][name] = {"accepted": False}
                continue
            mesh = objects[name]
            poly = pv.PolyData(mesh.points, np.column_stack([np.full(len(mesh.faces), 3), mesh.faces]))
            item = metrics[key][name] = {"volume_ml": round(poly.volume * 1e6, 1), "open_edges": poly.n_open_edges}
            if report:
                candidate = report[name]["candidates"][report[name]["selected"]]
                item.update(family=report[name]["selected"], heldout_p90_mm=candidate["heldout_p90_mm"],
                            converged=candidate["attempts"][-1]["solver_converged"])
            for side, view in views.items():
                audit = Boundary(view, name, band, 6., key.startswith(("5.4", "5.5"))).validate(mesh)
                item[side] = audit
                if report:
                    assert audit == candidate["attempts"][-1]["mesh"][side], (key, name, side)
                if name == "banana":
                    distance = distance_transform_edt(projected_labels(view, [mesh]) == 0)
                    audit["tip_gaps_px"] = [round(float(distance[y, x]), 1) for x, y in tips[side]]
    (out / "comparison.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
