"""Visible landmarks, secondary MobileSAM crops and native-pixel correspondence."""
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from . import NUMERICAL_ERRORS, failure_note
from wrist_reconstruction.assembly.fitting import triangulate
from wrist_reconstruction.observation.mobilesam import load_predictor, segment
from wrist_reconstruction.observation.visibility import SIDES, projected_pixels
from wrist_reconstruction.rgbd import project
from wrist_reconstruction.settings import settings


@dataclass
class Part:
    key: str
    owner: str
    local_id: str
    group: str
    seeds: dict
    masks: dict = field(default_factory=dict)
    alternate: dict = field(default_factory=dict)
    valid: dict = field(default_factory=dict)
    crop_info: dict = field(default_factory=dict)
    index: int = 0


def regions(mask, band):
    distance = ndimage.distance_transform_edt(mask)
    if not mask.any():
        return []
    # A neck shallower than the registration uncertainty supplies no split cue.
    markers, n = ndimage.label(h_maxima(distance, min(max(1., band), distance.max())))
    if not n:
        return [mask]
    labels = watershed(-distance, markers, mask=mask)
    # A disconnected island may have no local maximum above the camera band.
    # Preserve every original pixel even when no watershed seed reached it.
    missing = mask & (labels == 0)
    if missing.any():
        nearest = ndimage.distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
        labels[missing] = labels[tuple(nearest[:, missing])]
    return [labels == i for i in range(1, n+1)]


def stereo_cost(views, left, right, margins, roles=SIDES):
    centres = {}
    for side, mask in zip(roles, (left,right)):
        y,x = np.nonzero(mask)
        centres[side] = [np.mean(x),np.mean(y)]
    try:
        point = triangulate(views,centres)[None]
    except ValueError:
        return np.inf
    errors = []
    for side, mask in zip(roles,(left,right)):
        uv,z = project(views[side],point)
        radius = np.sqrt(mask.sum()/np.pi) + margins[side]["margin_px"]
        errors.append(np.linalg.norm(uv[0]-centres[side])/radius)
        raw = views[side]["depth"][mask]
        raw = raw[raw > 0]
        if len(raw):
            lo,hi = np.quantile(raw,[.25,.75])
            tol = max(hi-lo, margins[side]["depth_margin_mm"]/1000,
                      radius*z[0]/views[side]["K"][0,0])
            errors.append(max(lo-z[0],z[0]-hi,0)/tol)
    return float(np.mean(errors))


def match_regions(pieces, views, xyz):
    """Join compatible subdivisions through shared calibrated rays, in either direction.

    Each source region votes for its most supported destination in each other
    camera. Several sources may choose the same destination. Union only regions
    with shared metric samples, keeping isolated evidence in its original view.
    """
    from itertools import combinations
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nodes, labels = [], {}
    for side, masks in pieces.items():
        image = np.zeros(views[side]["depth"].shape, np.int32)
        for index, mask in enumerate(masks):
            nodes.append((side, index, mask))
            image[mask] = len(nodes)
        ids, x, y, _ = projected_pixels(views[side], xyz)
        labels[side] = np.zeros(len(xyz), np.int32)
        labels[side][ids] = image[y, x]
    edges = []
    for left, right in combinations(labels.values(), 2):
        valid = (left > 0) & (right > 0)
        if not valid.any():
            continue
        pairs, counts = np.unique(np.stack([left[valid], right[valid]], 1), axis=0, return_counts=True)
        # Equal support resolves by camera order and watershed index.
        for column in (0, 1):
            for source in np.unique(pairs[:, column]):
                rows = np.flatnonzero(pairs[:, column] == source)
                edges.append(pairs[rows[counts[rows].argmax()]] - 1)
    if not edges:
        return []
    graph = coo_matrix((np.ones(len(edges)), np.asarray(edges).T), shape=(len(nodes),)*2)
    _, labels = connected_components(graph, directed=False)
    groups = {}
    for label, (side, index, mask) in zip(labels, nodes):
        ids, seeds = groups.setdefault(label, ([], {}))
        ids.append(f"{side.split('_')[0]}{index+1}")
        seeds[side] = seeds[side] | mask if side in seeds else mask
    return [("regions_" + "_".join(ids), seeds) for ids,seeds in groups.values()]


def subdivisions(name, spec, views, margins, whole=None):
    assembly = spec.get("assembly") or {}
    if spec.get("region_parts") or "parts" in assembly:
        for record in spec.get("region_parts") or assembly["parts"]:
            seeds = {}
            for side, outline in record["outlines"].items():
                if outline:
                    im = np.zeros(views[side]["depth"].shape,np.uint8)
                    cv2.fillPoly(im,[np.asarray(outline,np.int32)],1)
                    seeds[side] = im.astype(bool)
            yield record["id"], seeds
        return
    by_side = {s:v["masks"][name] for s,v in views.items() if name in v["masks"]}
    if assembly.get("mode") != "residual_compound" or not by_side:
        yield "body", by_side
        return
    pieces_by_view = {s:regions(mask, margins[s]["margin_px"]) for s,mask in by_side.items()}
    if whole is not None and len(whole.witnesses):
        matched = match_regions(pieces_by_view, views, whole.witnesses)
        if matched:
            yield from matched
            return
    # No common metric samples. Keep the original wrist matching order. Associate each further view by
    # mean pairwise reprojection cost, with one optional dummy per existing part.
    groups = []
    for side in views:
        if side not in by_side:
            continue
        pieces = pieces_by_view[side]
        used = set()
        if groups and pieces:
            costs = np.array([[np.mean([stereo_cost(views, prior, piece, margins, (src, side))
                                        for src, prior in seeds.items()])
                               for piece in pieces] for _, seeds in groups])
            augmented = np.column_stack((costs, np.ones((len(groups),len(groups)))))
            rows, cols = linear_sum_assignment(augmented)
            for i,j in zip(rows,cols):
                if j < len(pieces) and costs[i,j] <= 1:
                    groups[i][1][side] = pieces[j]
                    used.add(j)
        prefix = "" if side == SIDES[0] else side.split("_")[0] + "_"
        groups.extend((f"{prefix}region_{j+1}", {side:mask})
                      for j,mask in enumerate(pieces) if j not in used)
    yield from groups


def overlap(a,b):
    return int(np.count_nonzero(a & b))/max(1,np.count_nonzero(a | b))


def segment_crop(predictor, view, side, seed, parent, band, folder, predictor_error=None):
    ys,xs = np.nonzero(seed)
    x0,x1,y0,y1 = xs.min(),xs.max()+1,ys.min(),ys.max()+1
    pad = int(np.ceil(max(band+1, max(x1-x0,y1-y0)*settings().hierarchy.crop_context_fraction)))
    h,w = seed.shape
    x,y,r,b = max(0,x0-pad),max(0,y0-pad),min(w,x1+pad),min(h,y1+pad)
    sl=np.s_[y:b,x:r]
    rgb=view["image"][sl].copy()
    local=seed[sl]
    Image.fromarray(rgb).save(folder/f"{side}_rgb.png")
    # Keep original axial samples, unit scale and full-resolution intrinsic offsets.
    np.savez_compressed(folder/f"{side}_depth.npz",depth_m=view["depth"][sl].astype(np.float32))
    distance=ndimage.distance_transform_edt(local)
    py,px=np.unravel_index(distance.argmax(),local.shape)
    xy=[[px,py]]
    # The mask prompt is optional. Bounded clicks keep nearby objects available
    # as negative context without converting the crop edges to physical contours.
    labels=[1]
    near = parent[sl] & (ndimage.distance_transform_edt(~local)>band)
    if near.any():
        ny,nx=np.unravel_index(ndimage.distance_transform_edt(near).argmax(),near.shape)
        xy.append([nx,ny]);labels.append(0)
    box=np.array([max(0,x0-x-band), max(0,y0-y-band), min(r-x-1,x1-1-x+band), min(b-y-1,y1-1-y+band)])
    masks, quality = (), ()
    if predictor_error is None:
        try:
            predictor.set_image(rgb)
            masks, quality, _ = predictor.predict(point_coords=np.array(xy), point_labels=np.array(labels),
                                                   box=box, multimask_output=True)
        except NUMERICAL_ERRORS as exc:
            predictor_error = failure_note(exc)
    observed=parent[sl]
    choices=[]
    for i,mask in enumerate(masks):
        if not mask.any() or not (mask & local).any():
            continue
        union_cost=overlap(mask,local)
        contained=(mask & observed).sum()/mask.sum()
        choices.append(((union_cost,contained,float(quality[i])),mask))
    choices.sort(key=lambda t:t[0],reverse=True)
    results=[]
    for _,mask in choices:
        full=np.zeros_like(seed);full[sl]=mask
        if not any(np.array_equal(full,old) for old in results):
            results.append(full)
    fallback = seed & parent
    if not results:
        results.append(fallback if fallback.any() else seed)
    if len(results)==1 and fallback.any() and not np.array_equal(fallback,results[0]):
        results.append(fallback)
    valid=np.zeros_like(seed)
    valid[y+1:b-1,x+1:r-1]=True
    Image.fromarray((results[0][sl]*255).astype(np.uint8)).save(folder/f"{side}_mask.png")
    info=dict(xyxy_exclusive=[int(t) for t in (x,y,r,b)], sam_candidates=len(choices),
              source="local_sam" if choices else "visible_seed",mask_px=int(results[0].sum()))
    if predictor_error is not None:
        info["sam_error"] = predictor_error
    info["alternate"] = len(results)>1
    if info["alternate"]:
        Image.fromarray((results[1][sl]*255).astype(np.uint8)).save(folder/f"{side}_alternate.png")
    return results[0], results[1] if len(results)>1 else results[0], valid, info


def build_parts(instances, views, margins, checkpoint, device, folder, group_views=None, *, whole=None):
    folder.mkdir()
    predictor_error = None
    try:
        predictor = load_predictor(checkpoint,device)
    except NUMERICAL_ERRORS as exc:
        predictor, predictor_error = None, failure_note(exc)
    groups={n:s.get("mask_group") or n for n,s in instances.items()}
    parents={}
    for side,v in views.items():
        for name,mask in v["masks"].items():
            if name in groups:
                group=groups[name]
                key=(side,group)
                parents[key]=mask.copy() if key not in parents else parents[key]|mask
    joint_masks={}
    group_errors={}
    for side,view in views.items():
        shared=[g for g in dict.fromkeys(groups.values()) if list(groups.values()).count(g)>1 or g in (group_views or {})]
        group_setup_error = predictor_error
        if shared and group_setup_error is None:
            try:
                predictor.set_image(view["image"])
            except NUMERICAL_ERRORS as exc:
                group_setup_error = failure_note(exc)
        for g in shared:
            if group_setup_error is not None:
                group_errors[side,g] = group_setup_error
                continue
            prompts=[instances[n]["views"][side] for n in groups if groups[n]==g and
                     isinstance(instances[n]["views"][side],dict)]
            if not prompts:
                continue
            boxes=np.array([p["box"] for p in prompts])
            box=np.r_[boxes[:,:2].min(0),boxes[:,2:].max(0)].tolist()
            prompt={"box":box,"positive":[pt for p in prompts for pt in p["positive"]]}
            supplied=(group_views or {}).get(g,{}).get(side)
            if isinstance(supplied,dict):
                prompt=supplied
            try:
                joint=segment(predictor,prompt,view["depth"].shape)
            except NUMERICAL_ERRORS as exc:
                group_errors[side,g] = failure_note(exc)
                continue
            joint_masks[f"{side}/{g}"]=joint
            parents[side,g]=parents.get((side,g),joint) | joint
    if joint_masks:
        np.savez_compressed(folder/"group_sam.npz",**joint_masks)
    parts=[]
    for n,spec in instances.items():
        candidates = list(subdivisions(n,spec,views,margins,(whole or {}).get(n))) or [("body", {})]
        for local,seeds in candidates:
            p=Part(f"p{len(parts)+1:03d}",n,local,groups[n],seeds,index=len(parts)+1)
            dest=folder/p.key;dest.mkdir()
            for side,seed in seeds.items():
                if not seed.any():
                    continue
                reference=parents.get((side,p.group),seed)
                p.masks[side],p.alternate[side],p.valid[side],p.crop_info[side]=segment_crop(
                    predictor,views[side],side,seed,reference,margins[side]["margin_px"],dest,predictor_error)
                if (side,p.group) in group_errors:
                    p.crop_info[side]["group_sam_error"] = group_errors[side,p.group]
            parts.append(p)
    return parts,parents
