"""Offer rigid compositions through the same topology admission and two-wrist material export."""
import numpy as np
from .composition import reconstruct
from .evidence import grade_surface, loss
from .material import compound_material, shell_groups
from wrist_reconstruction.settings import settings


def try_composition(name, assembly, spec, views, eyes, cloud, row, selected, prepared, *, continuous=False, candidates=None):
    if any(edge["type"] != "fixed" for edge in assembly.get("joints", [])):
        return None
    if "parts" in assembly and spec["type"] == "hollow":
        # Separate walls and a solid handle can share an instance. A whole-object
        # shell would change the cavity owner. Keep its explicit part material.
        return None
    cfg = settings()
    comp = {}
    row["composition"] = comp
    try:
        mesh, _, detail = reconstruct(eyes, cloud, cfg.composition, cfg.worker_pool.concurrency, continuous=continuous)
        comp.update(detail)
        material,count = compound_material(mesh,spec,views,{k:v for k,v in cfg.topology.items() if v is not None})
        scores, panels = grade_surface(eyes, material.surface)
        if candidates is not None:
            candidates["composition"]=material.surface
        previous = prepared.get(name)
        if previous is not None and continuous and assembly.get("joints"):
            comp["selection"]="retained_annotated_interfaces"
            return None
        if previous is not None:
            old_scores,_ = grade_surface(eyes,previous.surface)
            if candidates is not None:
                candidates["incumbent"]=previous.surface
            def rank(mesh, grades):
                return (shell_groups(mesh) if continuous else 0, loss(grades,cfg.composition))
            old=rank(previous.surface,old_scores)
            new=rank(material.surface,scores)
            comp["ranks"]={"incumbent":old,"composition":new}
            if new>=old:
                comp["selection"]="retained_annotated_material"
                return None
        comp["connected_regions"] = int(count)
        comp["selection"] = "selected"
        # Semantic fixed links provide conditional connectivity. A new component
        # fit cannot claim that individual annotated interfaces have been localized.
        comp["localized_wrists"] = list(eyes)
        comp["unverified_attachment"] = bool(assembly.get("joints"))
        comp["material_wrists"] = scores
        selected[name],prepared[name]=mesh,material
        row.update(source="assembly/residual_compound",family="compound")
        row.pop("unresolved",None)
        return scores, panels
    except (ValueError,np.linalg.LinAlgError,RuntimeError) as exc:
        comp["selection"]="unavailable"
        comp["reason"]=str(exc)
        if name not in selected or not len(selected[name].faces):
            row["unresolved"]=str(exc)
        return None
