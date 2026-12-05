"""Rebuild the E8 matched mesh views and per-wrist radius measurements from the archive."""
import json
from pathlib import Path

archive = Path(__file__).resolve().parents[2]
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scene_reconstruction.surfaces import load_surfaces


def main():
    out = archive / "outputs" / "task_00031_straight_profiles"
    labels = ["E8.0 Reference","E8.1 Stereo-axis selection","E8.2 Seven radii",
              "E8.3 Screened radius profile","E8.4 Joint fit"]
    panels = [(label,load_surfaces(out/f"e8_{i}.npz")[0]) for i,label in enumerate(labels)]
    sheet = runpy.run_path(str(Path(__file__).with_name("hard_hull.py")))["sheet"]
    sheet(out/"meshes.png",[panels,panels],list(panels[0][1]),
          ["Two opposing views at common scale.    Gold  frozen banana       Cyan  receiving beaker       Pink  source beaker"])
    report = json.loads((out/"report.json").read_text())
    objects = {k:v for k,v in report["objects"].items() if "screened_radii_mm_L_R_depth" in v}
    fig,axes = plt.subplots(1,len(objects),figsize=(5.5*len(objects),4.2),squeeze=False)
    x = np.linspace(0,1,len(report["section_fractions"]))
    for ax,(name,obj) in zip(axes.flat,objects.items()):
        values = np.array(obj["screened_radii_mm_L_R_depth"],dtype=float)
        allowed = np.array(obj["accepted_L_R_depth"],dtype=bool)
        for j,(source,color) in enumerate(zip(("Left wrist","Right wrist","Raw depth"),("#0072B2","#D55E00","#009E73"))):
            ax.scatter(x[allowed[:,j]],values[allowed[:,j],j],color=color,label=source,zorder=4)
            ax.scatter(x[~allowed[:,j]],values[~allowed[:,j],j],edgecolors=color,facecolors="none",zorder=4)
        for stage,style,c in ((0,":","#666666"),(3,"-","#111111"),(4,"--","#AA4499")):
            radii = obj["stages"][stage]["radii_mm"]
            ax.plot(np.linspace(0,1,len(radii)),radii,style,color=c,label=f"E8.{stage}")
        ax.set(xlabel="Fraction of axial length",ylabel="Radius (mm)",title=name.replace("_"," "))
        ax.grid(alpha=.18)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=6,frameon=False)
    fig.suptitle("Cross-section observations and fitted profiles\nOpen markers denote excluded estimates")
    fig.tight_layout(rect=(0,.10,1,.90))
    fig.savefig(out/"radii.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()
