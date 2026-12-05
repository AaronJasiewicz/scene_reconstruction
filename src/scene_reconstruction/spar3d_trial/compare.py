"""Compare registered meshes in the same two image crops and a shared metric 3D view."""
import json
from pathlib import Path

import numpy as np

from scene_reconstruction.silhouette import SIDES
from scene_reconstruction.surfaces import load_surfaces
from scene_reconstruction.views import projected_labels


def compare(args, output):
    """Render the selected instance from each archive and score its isolated footprint."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads((args.inputs / "input.json").read_text())
    name = meta["instance"]
    models = {}
    for label, path in args.mesh:
        meshes, frame, _ = load_surfaces(Path(path))
        if frame != meta["frame"] or name not in meshes or label in models:
            raise ValueError(f"{label}: expected a unique label and {name} in {meta['frame']}")
        models[label] = meshes[name]

    with np.load(args.inputs / "input.npz", allow_pickle=False) as archive:
        views = {side: {"image": archive[side+"_rgba"][:,:,:3], "mask": archive[side+"_rgba"][:,:,3] > 0,
                        "K": archive[side+"_K"], "T": archive[side+"_T"]} for side in SIDES}
    footprints = {side: {label: projected_labels(view, [mesh]) == 1 for label, mesh in models.items()}
                  for side, view in views.items()}
    coords = np.concatenate([mesh.points for mesh in models.values()]) * 1000
    xyz_center = (coords.max(0) + coords.min(0)) / 2
    half_width = np.ptp(coords, axis=0).max() * 0.53
    fig = plt.figure(figsize=(11, 3.35*len(models)), layout="constrained")
    grid = fig.add_gridspec(len(models), 3)
    scores = {}
    for row, (label, mesh) in enumerate(models.items()):
        scores[label] = {}
        for col, (side, view) in enumerate(views.items()):
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(view["image"])
            mask = view["mask"]
            predicted = footprints[side][label]
            iou = np.count_nonzero(mask & predicted) / np.count_nonzero(mask | predicted)
            scores[label][side] = round(float(iou), 3)
            for binary, color in [(mask, "white"), (predicted, "#00dfec")]:
                if binary.any():
                    ax.contour(binary, levels=[0.5], colors=color, linewidths=1.25)
            yy, xx = np.where(np.logical_or.reduce([mask, *footprints[side].values()]))
            pad = max(np.ptp(xx), np.ptp(yy)) * .07
            ax.set(xlim=(xx.min()-pad, xx.max()+pad), ylim=(yy.max()+pad, yy.min()-pad))
            ax.set_axis_off()
            ax.set_title(f"{label} · {side.replace('_', ' ')}\nMask IoU {iou:.3f}", fontsize=10)

        ax = fig.add_subplot(grid[row, 2], projection="3d", proj_type="ortho")
        xyz = mesh.points * 1000
        ax.plot_trisurf(*xyz.T, triangles=mesh.faces, color="#58a7ae", linewidth=0,
                        antialiased=False, shade=True)
        for setter, center in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), xyz_center):
            setter(center-half_width, center+half_width)
        ax.set_box_aspect((1,1,1))
        ax.view_init(elev=27, azim=-55)
        ax.locator_params(nbins=3)
        ax.tick_params(labelsize=7, pad=0)
        ax.set(xlabel="X", ylabel="Y", zlabel="Z")
        ax.set_title(f"{label} · metric mesh", fontsize=10)
    fig.suptitle(f"{meta['task']}  |  {name.replace('_', ' ')}\n"
                 "White = original mask     Cyan = mesh footprint     3D axes in platform mm", fontsize=13)
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    (output / "iou.json").write_text(json.dumps(scores,indent=2)+"\n")
