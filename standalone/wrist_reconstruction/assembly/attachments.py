"""Measure link gaps and reconstruct evidence-bounded connections for rigidly attached parts."""
import numpy as np
from scipy.spatial import cKDTree
from wrist_reconstruction.material.shell import as_poly
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import Surface
from .fitting import basis, template


def attach(parts, surfaces, poses, edges, views, name, constraints, margins, *, eyes=None, preserve_export_contact=False, retained=None, routes=None, neighbors=()):
    cfg = settings().assembly
    if eyes is None:
        from .evidence import prepare_evidence
        calibrated = {s:{"margin_px":m["margin_px"],
                         "depth_margin_mm":m["depth_margin_mm"] if "depth_margin_mm" in m else constraints[s].depth_margin_m*1000}
                      for s,m in margins.items()}
        eyes = prepare_evidence(views,name,calibrated)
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
            def score_seats(seats, records):
                endpoints=[]
                for point,index in zip(seats,(i,j)):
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
                        if preserve_export_contact:
                            # Both touching meshes are independently rounded by the
                            # float32 PLY writer. Seat the join inside the outer wall
                            # by their combined coordinate resolution.
                            direction = target - point
                            if (point - target) @ normal >= -np.finfo(float).eps*32:
                                direction = direction - np.linalg.norm(direction)*normal
                            length = np.linalg.norm(direction)
                            if length:
                                rounding = np.linalg.norm(np.spacing(point.astype(np.float32)))
                                point = point + direction/length * min(2*rounding, radius)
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
                from .continuation import choose_bridge
                return choose_bridge(start, end, radius, bridge, eyes, settings().composition, cfg.radial_segments,record=records,neighbors=neighbors)
            seats = {"fitted": (x,y)}
            left,right = ((retained or {}).get(edge[k]) for k in ("parent","child"))
            if left is not None and right is not None and len(left["visible"]) and len(right["visible"]):
                # Match incident surfaces within this owner, then seat the path on actual material.
                la,rb = left["visible"],right["visible"]
                d,ix = cKDTree(la).query(rb)
                k = np.argmin(d)
                seats["retained"] = (av.find_closest_cell(la[ix[k]],return_closest_point=True)[1],
                                     bv.find_closest_cell(rb[k],return_closest_point=True)[1])
            choice = None
            ledger = {}
            for source, pair in seats.items():
                records = []
                try:
                    candidate = score_seats(pair,records)
                except (ArithmeticError,ValueError) as error:
                    ledger[source] = {"construction_error":str(error)}
                    continue
                ledger[source] = records
                if candidate is not None and (choice is None or candidate[0]<choice[0]):
                    choice = candidate
                    ledger["selected"] = source
            if routes is not None:
                routes.append(dict(parent=edge["parent"],child=edge["child"],routes=ledger))
            if choice is None:
                row["attachment_status"] = "unresolved"
                reports.append(row)
                continue
            _, bridge, path, grades, radii = choice
            row["attachment_status"] = "inferred_connection"
            row["attachment"] = dict(source="fixed_joint_inference", radius_m=float(radius),
                endpoints_platform_m=[path[0].tolist(),path[-1].tolist()], path_m=path.tolist(),
                exterior_fraction={s:v["excess_px"]/max(1,v["visible_px"]) for s,v in grades.items()},
                depth_hidden_px={s:v["hidden_px"] for s,v in grades.items()})
            if radii is not None:
                row["attachment"]["path_radii_m"] = radii.tolist()
            extras.append((len(reports), bridge))
        reports.append(row)
    return extras,reports
