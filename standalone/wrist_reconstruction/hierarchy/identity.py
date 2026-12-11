"""Translate one pooled foreground observation into competing physical identity seeds."""
import cv2
import numpy as np
from scipy import ndimage
from wrist_reconstruction.observation.visibility import SIDES


def region_masks(regions, sizes):
    masks={}
    for record in regions:
        if not isinstance(record,dict) or not {"id","outlines"}<=record.keys():
            raise ValueError("A visible patch needs its local ID and both wrist outlines")
        anchor=record.get("anchor")
        if anchor is not None and (not isinstance(anchor,str) or not anchor.strip() or "/" in anchor):
            raise ValueError("A visible anchor must be an unassigned patch or a physical ID")
        key=record["id"]
        if not isinstance(key,str) or not key or key in masks:
            raise ValueError("Visible regions need distinct local IDs")
        if not isinstance(record["outlines"],dict) or set(record["outlines"])!=set(SIDES):
            raise ValueError(f"{key} needs a region observation in both wrists")
        masks[key]={}
        for s,poly in record["outlines"].items():
            if not poly:
                continue
            w,h=sizes[s]
            xy=np.asarray(poly)
            if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.issubdtype(xy.dtype,np.integer)
                or np.any(xy<0) or np.any(xy>=[w,h])):
                raise ValueError(f"{s}/{key} has an invalid native-pixel polygon")
            im=np.zeros((h,w),np.uint8)
            cv2.fillPoly(im,[xy.astype(np.int32)],1)
            masks[key][s]=im.astype(bool)
        if not masks[key]:
            raise ValueError(f"{key} has no visible observation")
    return masks


def initial_partition(regions, masks, name, bands):
    """Maximum-affinity forest; independent anchor IDs can never be fused by a crossing."""
    ids=list(masks)
    group={k:k for k in ids}
    anchors={p["id"]:p.get("anchor") for p in regions}
    labels={k:({v} if v else set()) for k,v in anchors.items()}
    distance={(k,s):ndimage.distance_transform_edt(~mask) for k,views in masks.items() for s,mask in views.items()}
    widths={(k,s):float(ndimage.distance_transform_edt(mask).max()) for k,v in masks.items() for s,mask in v.items()}
    edges=[]
    for i,k in enumerate(ids):
        for other in ids[:i]:
            sides=masks[k].keys() & masks[other].keys()
            if not sides:
                continue
            strengths=[]
            for s in sorted(sides):
                gap=float(distance[k,s][masks[other][s]].min())
                interval=bands[s]+min(widths[k,s],widths[other,s])
                strengths.append(1/(1+(gap/max(1.,interval))**2))
            edges.append((min(strengths),k,other))
    for support,k,j in sorted(edges,key=lambda v:(-v[0],v[1:])):
        a,b=group[k],group[j]
        if a==b or (labels[a] and labels[b] and labels[a]!=labels[b]):
            continue
        labels[a]|=labels[b]
        group={key:(a if val==b else val) for key,val in group.items()}
    declared=sorted({a for a in anchors.values() if a})
    if not declared:
        raise ValueError(f"{name}: a pooled observation must anchor at least one physical owner")
    # Assign loose patches provisionally to a declared physical owner. Association
    # will re-score them in metric space. A disconnected contour cannot create an ID.
    affinity={}
    for strength,i,j in edges:
        for patch,neighbor in ((i,j),(j,i)):
            for owner in labels[group[neighbor]]:
                key=(group[patch],owner)
                affinity[key]=max(affinity.get(key,0.),strength)
    return {k:(next(iter(labels[group[k]])) if labels[group[k]] else
               max(declared,key=lambda owner:affinity.get((group[k],owner),0.))) for k in ids}


def expand(records, sizes, bands):
    result={}; origins={}
    for name,spec in records.items():
        if not isinstance(spec,dict) or not isinstance(spec.get("topology"),dict) or not spec["topology"].get("type"):
            raise ValueError(f"{name}: hierarchical input requires an explicit material decision from the visual reader")
        regions=spec.get("visible_regions",[])
        if not isinstance(regions,list):
            raise ValueError(f"{name}: visible_regions must be a list")
        if not regions:
            if name in result: raise ValueError(f"Duplicate physical object ID {name}")
            result[name]=spec
            continue
        if spec["topology"]["type"]!="solid" or spec.get("connectivity")=="articulated":
            raise ValueError("Provide separate owners for cavity openings and articulated links in a pooled region")
        if (spec.get("assembly") or {}).get("parts"):
            raise ValueError("Give each owner with named primitive contours its own object row")
        masks=region_masks(regions,sizes)
        if spec.get("views"):
            for key,wrists in masks.items():
                if any(not isinstance(spec["views"].get(s),dict) for s in wrists):
                    raise ValueError(f"{name}/{key}: patch contradicts the parent wrist visibility")
        owner=initial_partition(regions,masks,name,bands)
        group=spec.get("mask_group") or name
        origins[group]=spec["views"]
        for n in dict.fromkeys(owner.values()):
            if n in result or (n!=name and n in records) or not isinstance(n,str) or not n.strip() or "/" in n:
                raise ValueError(f"Ambiguous or invalid physical owner {n}")
            parts=[p for p in regions if owner[p["id"]]==n]
            views={}
            for s in SIDES:
                ready=[(p,masks[p["id"]][s]) for p in parts if s in masks[p["id"]]]
                if not ready:
                    views[s]="occluded"
                    continue
                total=np.logical_or.reduce([m for _,m in ready])
                y,x=np.nonzero(total);w,h=sizes[s]
                positives=[]
                for _,mask in ready:
                    py,px=np.unravel_index(ndimage.distance_transform_edt(mask).argmax(),mask.shape)
                    positives.append([int(px),int(py)])
                negatives=[]
                for p in regions:
                    if not p.get("anchor") or owner[p["id"]]==n or s not in masks[p["id"]]:
                        continue
                    mask=masks[p["id"]][s]
                    py,px=np.unravel_index(ndimage.distance_transform_edt(mask).argmax(),mask.shape)
                    if not total[py,px]: negatives.append([int(px),int(py)])
                pad=int(np.ceil(bands[s]))
                views[s]=dict(visibility="partly_occluded",
                      box=[max(0,int(x.min())-pad),max(0,int(y.min())-pad),
                           min(w-1,int(x.max())+pad),min(h-1,int(y.max())+pad)],
                      positive=positives,negative=negatives)
            row={k:v for k,v in spec.items() if k not in ("visible_regions","assembly","views")}
            row.update(mask_group=group,region_parts=parts,views=views)
            if spec.get("representation")!="single":
                row["assembly"]={"mode":"residual_compound"}
            result[n]=row
    return result, origins
