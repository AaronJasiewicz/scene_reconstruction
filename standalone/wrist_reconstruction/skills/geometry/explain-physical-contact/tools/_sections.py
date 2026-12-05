"""Draw true-scale sections through inferred contact sites in the exported scene."""
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.settings import settings


def section_segments(mesh, center, horizontal, vertical):
    """Intersect triangles with the witness plane and return 2D metric line segments.

    Inputs: metric mesh, section origin and two orthogonal unit directions.
    Returns: section polylines in mm.
    """
    lines = as_poly(mesh).slice(normal=np.cross(horizontal, vertical), origin=center)
    xy = (lines.points-center) @ np.column_stack((horizontal,vertical))*1000
    cells = lines.lines
    parts=[]
    index=0
    while index<len(cells):
        n=cells[index]
        parts.append(xy[cells[index+1:index+n+1]])
        index+=n+1
    return parts


def write_contacts(output, before, final, relations, previews):
    """Render one section per relationship. World-up is vertical for support contacts.

    Inputs: destination folder, original and exported meshes, solver results and rejected previews.
    Returns: None; writes contacts.png when site coordinates exist.
    """
    rows=[(name,record,i,entry) for name,record in relations["subjects"].items()
          for i,entry in enumerate(record.get("before",[])) if entry["xyz_m"]]
    if not rows:
        return
    figure=Figure(figsize=(7,3.8*len(rows)),constrained_layout=True)
    FigureCanvasAgg(figure)
    axes=figure.subplots(len(rows),1,squeeze=False)[:,0]
    colors=("#5a6675","#a4541b","#076c9a")
    for ax,(name,record,i,entry) in zip(axes,rows):
        accepted=record["outcome"]=="refined"
        result=record["attempts"][-1]["contacts"][i] if accepted else entry
        sites=np.array(result["xyz_m"])
        vertical=np.asarray(settings().relations.up_axis)
        axis=sites[-1]-sites[0] if len(sites)>1 else np.ptp(final[name].points,axis=0)
        axis=axis-vertical*(axis@vertical)
        if np.linalg.norm(axis) <= np.finfo(float).eps:
            axis=np.cross(vertical,np.eye(3)[np.argmin(np.abs(vertical))])
        horizontal=axis/np.linalg.norm(axis)
        center=sites.mean(0)
        target=entry["target"]
        outlines=[(final[target],colors[0],"-","Reference material"),(final[name],colors[2],"-","Exported subject")]
        if accepted:
            outlines.append((before[name],colors[1],"--","Initial subject"))
        elif name in previews:
            outlines.append((previews[name],colors[1],"--","Closest rejected proposal"))
        for mesh,color,style,_ in outlines:
            parts=section_segments(mesh,center,horizontal,vertical)
            ax.add_collection(LineCollection(parts,colors=color,linewidths=1.25,linestyles=style))
        points=(sites-center) @ np.column_stack((horizontal,vertical))*1000
        subject=(np.array(result["subject_xyz_m"])-center) @ np.column_stack((horizontal,vertical))*1000
        ax.add_collection(LineCollection(np.stack((points,subject),axis=1),colors="#8b1852",linewidths=2))
        ax.scatter(*points.T,marker="+",color="#8b1852",s=38,zorder=4)
        ax.scatter(*subject.T,marker="o",facecolors="white",edgecolors="#8b1852",s=14,zorder=4)
        label=lambda values:", ".join(f"{v:.1f}" for v in values)
        extra=""
        if name in previews:
            gaps=record["closest_rejected"]["contacts"][i]["gaps_mm"]
            extra=f"    rejected [{label(gaps)}]"
        ax.set_title(f"{name} / {target} ({entry['region']})    {record['outcome']}\n"
                     f"Site gaps in mm    initial [{label(entry['gaps_mm'])}]    exported [{label(result['gaps_mm'])}]{extra}")
        ax.autoscale()
        ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel("Distance along section (mm)")
        ax.set_ylabel("Height (mm)")
        ax.legend(handles=[Line2D([],[],color=c,linestyle=s,label=l)
                           for _,c,s,l in outlines] + [Line2D([],[],color="#8b1852",marker="o",
                            markerfacecolor="white",markersize=4,label="Surface pair (projected)")],
                  loc="best",fontsize=8)
    figure.savefig(output / "contacts.png",dpi=130)
