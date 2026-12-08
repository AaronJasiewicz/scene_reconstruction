"""Apply the instance's semantic topology to any candidate before admitting material geometry."""
from dataclasses import dataclass

from wrist_reconstruction.surfaces import Surface
from wrist_reconstruction.material.openings import Aperture
from wrist_reconstruction.material.shell import HollowMeshGenerator


@dataclass
class MaterialFit:
    surface: Surface
    apertures: list[Aperture]
    diagnostics: dict


def construct_material(exterior, spec, views, policy):
    """Build and verify the requested material from a candidate in the capture frame."""
    if spec["type"] == "solid":
        if spec.get("openings"):
            raise ValueError("A solid material decision conflicts with a declared cavity opening")
        poly, _ = HollowMeshGenerator.oriented_exterior(exterior)
        if not poly.volume > 0:
            raise ValueError("Solid exterior must enclose positive volume")
        return MaterialFit(exterior, [], {"geometry": "occupied_exterior", "cavity_access": False})
    if (spec["type"] != "hollow" or not isinstance(spec.get("openings"), list)
            or spec.get("wall_thickness_type", "approximately_uniform") != "approximately_uniform"):
        raise ValueError("A hollow candidate needs an explicit openings list and a supported wall model")
    bottom = spec.get("closed_bottom")
    if "closed_bottom" in spec and type(bottom) is not bool:
        raise ValueError("closed_bottom must be a boolean")
    generator = HollowMeshGenerator(policy)
    surface, apertures, info = generator.generate(exterior, spec["openings"], views, closed_bottom=bottom)
    info.update(geometry="uniform_shell", cavity_access=bool(apertures))
    info["openings"] = [dict(region=a.region, direction=a.normal.round(5).tolist(),
                             center_m=a.center.round(6).tolist(), patch_area_mm2=round(a.area*1e6, 2),
                             pixels=a.pixels, anchor_gap_px=a.errors,
                             **({} if a.pixels else {"localization": "unique_directional_cap_assumption"}))
                        for a in apertures]
    if bottom is not None:
        info["closed_bottom"] = bottom
    return MaterialFit(surface, apertures, info)
