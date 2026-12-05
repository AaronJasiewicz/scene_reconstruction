"""Rebuild figures and common metrics for task_00031 E6, from the archive."""
import json
import runpy
from pathlib import Path

archive = Path(__file__).resolve().parents[2]

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
import pyvista as pv

from scene_reconstruction.cases import case_sources
from scene_reconstruction.hard_hull import Boundary
from scene_reconstruction.replay import load_segmented_views
from scene_reconstruction.silhouette import SIDES
from scene_reconstruction.surfaces import Surface, load_surfaces
from scene_reconstruction.views import write_overlay, projected_labels

out = archive / "outputs" / "task_00031_ranked_shapes"
case = archive / "inputs/task_00031"
scene, capture = case_sources(case)
prompts = json.loads((case/"prompts.json").read_text())
views = load_segmented_views(capture, scene["transforms"], prompts,
                             saved_masks=(archive / "outputs/task_00031_priorda_masked/masks.npz"))
last = (archive / "outputs/task_00031_hard_hull")
results = {}
for label, path in [("Archive", (archive / "outputs/task_00031_selected_shapes/selected.npz")),
                    ("E5.4", last/"5.4_4/meshes.npz"), ("E6 initialization", out/"seeds.npz"),
                    ("E6 constrained fit", out/"selected.npz")]:
    results[label] = load_surfaces(path)[0]
panels = list(results.items())
runpy.run_path(str(Path(__file__).with_name("hard_hull.py")))["sheet"](out/"meshes.png", [panels, panels], prompts,
    ["Two opposing views at the same scale per row.   Gold  banana      Cyan  receiving beaker      Pink  source beaker"])
write_overlay(out/"wrists.png", views, prompts, {k: {n: m.get(n, Surface.empty()) for n in prompts}
              for k, m in panels}, outline_masks=True)
tips = json.loads((archive / "outputs/task_00031_exterior_band/comparison.json").read_text())["banana_tip_xy"]
metrics = {}
for label, meshes in panels:
    metrics[label] = {}
    for name, mesh in meshes.items():
        poly = pv.PolyData(mesh.points, np.column_stack([np.full(len(mesh.faces), 3), mesh.faces]))
        row = metrics[label][name] = dict(exterior_volume_ml=round(poly.volume*1e6, 1), open_edges=poly.n_open_edges)
        for side in SIDES:
            audit = Boundary(views[side], name, 4., 6., True).validate(mesh)
            row[side] = {k: audit[k] for k in ("visible_iou", "violating_pixels", "surface_min_px")}
            if name == "banana":
                distance = distance_transform_edt(projected_labels(views[side], [mesh]) == 0)
                row[side]["tip_gaps_px"] = [round(float(distance[y, x]), 1) for x, y in tips[side]]
(out/"comparison.json").write_text(json.dumps(metrics, indent=2)+"\n")
objects = json.loads((out/"report.json").read_text())["objects"]
font = ImageFont.truetype("DejaVuSans.ttf", 17)
for name, obj in objects.items():
    if "stereo" not in obj:
        continue
    info = obj["stereo"]
    pairs = np.array(info["pairs"])
    w = sum(views[s]["image"].shape[1] for s in SIDES)
    h = max(views[s]["image"].shape[0] for s in SIDES)
    canvas = Image.new("RGB", (w, h+65), "#18242c")
    draw = ImageDraw.Draw(canvas)
    offset = 0
    for k, s in enumerate(SIDES):
        panel = views[s]["image"].copy()
        contours, _ = cv2.findContours(views[s]["masks"][name].astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, (255, 255, 255), 1)
        path = np.array(info["paths_xyr_px"][k])
        cv2.polylines(panel, [path[:, :2].round().astype(np.int32)], False, (55, 215, 244), 2)
        for j, match in enumerate(pairs):
            x, y, r = path[match[k]].round().astype(int)
            value = np.uint8([[int(210*j/max(1,len(pairs)-1))]])
            color = cv2.applyColorMap(value, cv2.COLORMAP_TURBO)[0,0,::-1].tolist()
            cv2.circle(panel, (x,y), 3, color, -1, cv2.LINE_AA)
            if j%7 == 0:
                cv2.circle(panel, (x,y), r, color, 1, cv2.LINE_AA)
        canvas.paste(Image.fromarray(panel), (offset, 28))
        draw.text((offset+8, 3), s.replace("_", " "), font=font)
        offset += panel.shape[1]
    draw.text((8,h+33), "Same colors indicate matched stations. Cyan line shows the medial path. Rings show local mask half-width.", font=font)
    canvas.save(out/(name+"_matches.png"))
