"""Measure dense raw-depth reprojection and the agreement of independently observed tabletop planes."""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt
from .table_match import table_displacement
from scene_reconstruction.cases import case_sources
from scene_reconstruction.replay import load_segmented_views
from scene_reconstruction.rgbd import deproject, transform_points
from scene_reconstruction.scene_priors import support_plane
from scene_reconstruction.silhouette import measured_margins, projected_pixels, SIDES


def analyze(case, reference, output):
    scene, capture = case_sources(case)
    names = list(json.loads((reference/"report.json").read_text())["objects"])
    masks = reference/"masks.npz"
    views = load_segmented_views(capture,scene["transforms"],
                                 {n: dict.fromkeys(SIDES, {}) for n in names}, saved_masks=masks)
    controls = case/"visibility_controls.npz"
    _, plane = support_plane(views, controls, scene)
    stats = measured_margins(views, controls, scene["task_id"], scene["context_id"])
    output.mkdir(parents=True,exist_ok=True)
    with np.load(controls, allow_pickle=False) as archive:
        matches,shift = table_displacement(views,plane["wrist_planes"],archive,output)
    report = {"table_texture": matches, "task": scene["task_id"], "table_control": plane, "controls_by_destination": stats, "raw": {}}
    fig, axes = plt.subplots(len(names), 4, figsize=(14,3.35*len(names)), layout="constrained",squeeze=False)
    for i,name in enumerate(names):
        report["raw"][name] = {}
        for j,(source,dest) in enumerate((SIDES,SIDES[::-1])):
            view,other = views[source],views[dest]
            mask, dst = view["masks"][name],other["masks"][name]
            xy, opt = deproject(mask,view["depth"],view["K"])
            world = transform_points(opt,view["T"])
            normal = plane["wrist_planes"][j]
            height = (world@normal[:3]+normal[3])*1000
            ids, u, v, _ = projected_pixels(other,world)
            hit = dst[v,u]
            residual = distance_transform_edt(~dst)[v,u]
            report["raw"][name][source] = {
                "mask_pixels": int(mask.sum()), "valid": len(xy), "opposite_in_frame": len(ids),
                "opposite_inside": int(hit.sum()), "p90_exterior_px_in_frame": round(float(np.percentile(residual,90)),1),
                "height_above_own_table_mm_p10_p50_p90": np.round(np.percentile(height,[10,50,90]),1).tolist(),
                "valid_within_5mm_of_own_table_pct":round(float(100*np.mean(np.abs(height)<=5)),1)}
            if shift is not None:
                # The correction is tested only on held-out objects; preserve all capture transforms.
                adjusted = world + (shift if j == 0 else -shift)
                test_ids, x, y, _ = projected_pixels(other, adjusted)
                # Same points and denominator for this before/after comparison.
                _, i0, i1 = np.intersect1d(ids,test_ids,return_indices=True)
                report["raw"][name][source]["translation_test"] = {
                    "in_frame_both": len(i0), "inside_before": int(hit[i0].sum()),
                    "inside_after": int(dst[y[i1],x[i1]].sum())}
            ax_src,ax_dst = axes[i,2*j:2*j+2]
            for ax, side, local_mask in ((ax_src,view,mask),(ax_dst,other,dst)):
                y,x = np.where(local_mask)
                pad = max(np.ptp(x),np.ptp(y))*.23
                ax.imshow(side["image"])
                ax.set(xlim=(x.min()-pad,x.max()+pad),ylim=(y.max()+pad,y.min()-pad))
                ax.contour(local_mask,[.5],colors="white",linewidths=.8)
                ax.set_axis_off()
            ax_src.scatter(*xy[::6].T,c=height[::6],vmin=0,vmax=150,s=2,cmap="viridis")
            for h,c in [(True,"#00dcf6"),(False,"#f74839")]:
                ax_dst.scatter(u[hit==h][::6],v[hit==h][::6],s=2,color=c,linewidths=0)
            ax_src.set_title(f"{name.replace('_',' ')} · {source.split('_')[0]} raw depth",fontsize=10)
            ax_dst.set_title(f"Projected to {dest.split('_')[0]} · {hit.sum()/len(ids):.0%} inside",fontsize=10)
    fig.suptitle("Dense raw depth before completion or meshing  |  Object crops\n"
                 "Source: height above its own tabletop (purple 0 mm → yellow 150 mm)     "
                 "Opposite wrist: cyan inside mask, red outside; off-crop samples included in scores",fontsize=12)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"raw_depth.png",dpi=150)
    plt.close(fig)
    (output/"raw_depth.json").write_text(json.dumps(report,indent=2)+"\n")
    return views, plane


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("case","reference","output"):
        cli.add_argument(key,type=Path)
    args=cli.parse_args()
    analyze(args.case, args.reference, args.output)
