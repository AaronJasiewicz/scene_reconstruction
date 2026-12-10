"""Measure link gaps and reconstruct evidence-bounded connections for rigidly attached parts."""
import numpy as np
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.raster import projected_front_depth
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface
from .fitting import basis, template


def attach(parts, surfaces, poses, edges, views, name, constraints, margins):
    cfg = settings().assembly
    lookup = {part["id"]: i for i,part in enumerate(parts)}
    extras, reports = [], []
    for edge in edges:
        row = dict(edge)
        i,j = (lookup[edge[k]] for k in ("parent","child"))
        a,b = surfaces[i],surfaces[j]
        # Include triangle interiors, particularly important for the long faces of a cylinder.
        av,bv = as_poly(a),as_poly(b)
        def closest(left,right):
            samples = np.vstack((left.points,left.cell_centers().points))
            _,points = right.find_closest_cell(samples, return_closest_point=True)
            index = np.argmin(np.linalg.norm(points-samples,axis=1))
            return samples[index],points[index]
        first=closest(av,bv)
        second=closest(bv,av)[::-1]
        x,y=min((first,second),key=lambda pair:np.linalg.norm(pair[0]-pair[1]))
        inside=any(v.compute_implicit_distance(w)["implicit_distance"].min() <= 0 for v,w in ((av,bv),(bv,av)))
        gap=0. if inside else float(np.linalg.norm(y-x))
        row["sampled_gap_m"]=gap
        row["attachment_status"] = "joint_pose_only" if edge["type"]!="fixed" else "surface_contact"
        if gap and edge["type"]=="fixed":
            # Make the inferred bridge explicit. Pull each endpoint slightly into its solid
            # participant, and use only a fraction of the narrowest fitted dimension.
            dims = [p[2] for p in (poses[i], poses[j])]
            radius = min(np.min(v) for v in dims)*cfg.attachment_radius_fraction
            # Keep the inferred join on the external convex body of a hollow incident
            # component; embedding inside its cavity would change its declared topology.
            endpoints=[]
            for point,index in ((x,i),(y,j)):
                pose=poses[index][1]
                target=pose[:3,3]
                if parts[index]["shape"]=="bowl" and parts[index]["opening_indices"]:
                    normal=pose[:3,2]
                    if (point-target) @ normal >= -np.finfo(float).eps*32:
                        # Attach at the external lip, never to the virtual cap's interior.
                        local=(point-target)@pose[:3,:3]
                        planar=local[:2]/poses[index][2][:2]
                        if np.linalg.norm(planar)<=np.finfo(float).eps:
                            raise ValueError("Fixed attachment reaches the centre of an open mouth")
                        local[:2]=poses[index][2][:2]*planar/np.linalg.norm(planar)
                        point=target+pose[:3,:3]@local
                    endpoints.append(point)
                else:
                    direction=target-point
                    endpoints.append(point + direction/max(np.linalg.norm(direction),np.finfo(float).eps)*min(radius,np.linalg.norm(direction)))
            start,end=endpoints
            delta=end-start
            length=np.linalg.norm(delta)
            if length<=np.finfo(float).eps:
                raise ValueError("Degenerate inferred attachment")
            unit=template("cylinder",cfg.radial_segments)
            bridge=Surface((unit.points*[radius,radius,length/2]) @ basis(delta).T + (end+start)/2,unit.faces)
            visibility={}
            for side,view in views.items():
                front=projected_front_depth(view,bridge)
                v,u=np.nonzero(np.isfinite(front))
                if not len(u):
                    visibility[side]=1.0
                    continue
                xy=np.column_stack((u,v))
                band,hidden=constraints[side].fields(xy,front[v,u])
                # fields() uses the fit tolerance. Match the calibrated band used
                # for the complete assembly's final visible projections.
                calibrated=band - constraints[side].tolerance_px + margins[side]["margin_px"]
                visible=np.ones(len(u),bool) if hidden is None else hidden<=0
                fraction=float(np.count_nonzero((calibrated<0)&visible)/max(1,visible.sum()))
                visibility[side]=fraction
            if any(f>cfg.max_exterior_fraction for f in visibility.values()):
                row.update(attachment_status="unresolved", rejected_bridge_exterior_fraction=visibility)
                reports.append(row)
                continue
            row["attachment_status"]="inferred_connection"
            row["attachment"] = dict(source="fixed_joint_inference", radius_m=float(radius),
                                      endpoints_platform_m=np.asarray(endpoints).tolist(), exterior_fraction=visibility)
            extras.append((len(reports),bridge))
        reports.append(row)
    return extras,reports
