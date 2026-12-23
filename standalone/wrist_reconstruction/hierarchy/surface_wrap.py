"""Compare a connected solid with its real CGAL envelope."""
from hashlib import sha256
import numpy as np
from wrist_reconstruction.assembly.material import compound_material, shell_groups
from wrist_reconstruction.settings import settings
from wrist_reconstruction.capture import WRISTS
from wrist_reconstruction.surfaces import Surface
from . import reward
from .bridge_quality import measure
from .scene import image_terms, volume_terms
from .wrap_geometry import cells_in, reserved_cells


def mesh_digest(surface):
    return sha256(np.asarray(surface.points,"<f4").tobytes()+
                  np.asarray(surface.faces,"<i8").tobytes()).hexdigest()


def area(mesh):
    triangles = mesh.points[mesh.faces]
    return float(np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],
                                         triangles[:,2]-triangles[:,0]),axis=1).sum()/2)


def compare(owner, env, work, selected, prepared, layers, fronts, cfg, spec, policy, offset, *, template=False):
    """Rank the actual exported triangles. Equal rewards keep the incumbent."""
    from .wrap_bridges import compare_wrists
    lattice = work.lattice
    previous = prepared[owner].surface
    exported = Surface(env.points.astype(np.float32),env.faces)
    fit,_ = compound_material(exported,spec,work.views,policy)
    groups = shell_groups(exported)
    visible = layers[owner+"/visible"]
    prior = layers.get(owner+"/inferred", np.empty(0,np.int64))
    core = layers.get("core/"+owner)
    if template:
        # The fitted primitive supplies the baseline volume for a single solid.
        occupied = cells_in(previous,lattice)
        core = layers.get("whole/"+owner+"/strict")
        prior = np.setdiff1d(occupied,visible)
        visible = np.intersect1d(occupied,visible)
    else:
        occupied = np.union1d(visible,prior)
    added = np.setdiff1d(cells_in(exported,lattice),occupied)
    shared = reserved_cells(owner,added,layers)
    changes, next_fronts = compare_wrists(work,owner,exported,fronts)
    quality = measure(owner,set(),exported,previous,exported,selected,prepared,lattice.pitch,offset)
    base_area, wrap_area = area(previous), area(exported)
    weights = dict(settings().hierarchy.scene_reward,opening_obstruction=cfg.opening_weight)
    scores = {}
    for label,images,inferred,size in (("incumbent",fronts,prior,base_area),
                                        ("wrap",next_fronts,np.union1d(prior,added),wrap_area)):
        terms = image_terms(images,work.eyes,fronts,owner=owner)
        changed = label=="wrap"
        # Do not reward a smoother silhouette that hides a different object's observations.
        if changed:
            for side, counts in changes.items():
                support = sum(int(eyes[side].mask.sum()) for eyes in work.eyes.values() if side in eyes)
                terms["occlusion"] += counts["lost_mask_px"]/max(1,support*len(changes))
                terms["free"] += (counts["new_conflict_px"]+counts["lost_witness_px"])/max(1,support*len(changes))
        # Relative surface area compares two enclosures of the same physical owner.
        # Do not impose an absolute roughness or shape-family threshold.
        excess = 1-min(base_area,wrap_area)/size
        volume,structure = volume_terms(np.union1d(visible,inferred),inferred,core,excess)
        terms.update(structure=structure,hidden_volume=volume,attachment=0.,
                     penetration=quality["penetration_fraction"] if changed else 0.,
                     opening_obstruction=quality["opening_fraction"] if changed else 0.)
        scores[label] = dict(terms=terms,reward=reward(terms,weights))
    record = dict(groups=groups,shared_cells=len(shared),quality=quality,cameras=changes,
                  candidates=scores,areas_m2=[base_area,wrap_area],mesh_sha256=mesh_digest(exported))
    record["selected"] = winner(record)
    ref = "surface/"+owner+"/"
    layers[ref+"points"],layers[ref+"faces"],layers[ref+"added"] = exported.points,exported.faces,added
    if record["selected"]=="wrap":
        prepared[owner],selected[owner] = fit,exported
        layers[owner+"/inferred"] = np.union1d(prior,added)
        return record,next_fronts
    return record,fronts


def winner(row):
    # A whole-body surface may never change physical ownership, close an
    # established entrance of a peer or turn one connected object into several.
    quality=row["quality"]
    eligible = (row["groups"]==1 and not row["shared_cells"] and
                not quality["overlap_mm3"] and not quality["opening_fraction"])
    scores = row["candidates"]
    return "wrap" if eligible and scores["wrap"]["reward"]>scores["incumbent"]["reward"] else "incumbent"


def verify_surfaces(receipt, bank, owners, semantic, weights):
    from .decisions import verify_costs, need
    refs = set()
    for owner, row in receipt.get("surfaces",{}).items():
        need(owner in owners,f"{owner}: unknown wrap owner")
        if semantic is not None:
            spec = semantic[owner]
            need(spec["topology"]["type"]=="solid" and not (spec.get("assembly") or {}).get("parts")
                 and spec["connectivity"]=="continuous",
                 f"{owner}: whole wrap changed protected topology")
            need(set(row["cameras"])==set(spec.get("views",WRISTS)),f"{owner}: missing wrap projection")
        ref = "surface/"+owner+"/"
        refs.update(ref+key for key in ("points","faces","added"))
        need(all(k in bank for k in refs),f"{owner}: missing whole wrap geometry")
        mesh = Surface(bank[ref+"points"],bank[ref+"faces"])
        need(mesh_digest(mesh)==row["mesh_sha256"] and row["groups"]==shell_groups(mesh),
             f"{owner}: changed wrap mesh")
        verify_costs(row["candidates"],weights,owner)
        need(row["selected"]==winner(row),f"{owner}: inconsistent whole wrap choice")
        if row["selected"]=="wrap":
            need(not np.setdiff1d(bank[ref+"added"],bank[owner+"/inferred"]).size,
                 f"{owner}: lost selected wrap cells")
    need(refs=={k for k in bank if k.startswith("surface/")},"Undeclared whole wrap geometry")
