"""Freeze physical identity, material and representation before numerical reconstruction."""
from wrist_reconstruction.semantics.connectivity import captured_pose_only, validate_connectivity
from wrist_reconstruction.semantics.instances import inputs
from wrist_reconstruction.semantics.landmarks import extract_ends
from wrist_reconstruction.semantics.topology import material_spec, topology_decisions
from .identity import expand

REPRESENTATIONS = ("single", "compound", "compound_articulated")


def attributes(row):
    validate_connectivity(row, required=True)
    assembly = row.get("assembly") or {}
    one_part = len(assembly.get("parts", [])) == 1 and not assembly.get("joints")
    if row["connectivity"] == "articulated":
        expected = "compound_articulated"
    elif one_part and row.get("representation") == "single":
        expected = "single"
    elif assembly:
        expected = "compound"
    elif row.get("visible_regions") or row.get("region_parts"):
        # A segmentation group describes shared image evidence, independently of
        # the representation selected for each of its physical owners.
        expected = "single" if row.get("representation")=="single" else "compound"
    else:
        expected = "single"
    if row.get("representation", expected) != expected:
        raise ValueError(f"Declared representation disagrees with the physical parts or joints ({expected})")
    if expected == "single" and not one_part and not row.get("families"):
        raise ValueError("A single-shape object needs ranked geometric families")
    topology = row["topology"]
    material_spec(topology, row["views"], legacy=False)
    return dict(design=topology["type"], representation=expected, connectivity=row["connectivity"],
                openings=len(topology.get("openings", [])))


def prepare(records, sizes, bands):
    """Run the same whole-inventory checks for fresh, cached and replayed proposals."""
    if not records:
        raise ValueError("A material reconstruction needs at least one identified object")
    def check(rows):
        numerical, _ = topology_decisions(rows)
        clean = {n:{k:v for k,v in row.items() if k != "relations"} for n,row in numerical.items()}
        localized, _, _, missing = inputs(extract_ends(clean, sizes)[0], sizes)
        if missing or set(localized) != set(rows):
            raise ValueError("Each physical object needs a localized observation in at least one wrist")
        for name, row in rows.items():
            try:
                design = attributes(row)
                assembly = row.get("assembly") or {}
                if assembly and "parts" in assembly:
                    assigned = [i for part in assembly["parts"] for i in part["opening_indices"]]
                    if sorted(assigned) != list(range(design["openings"])):
                        raise ValueError("Each declared opening must belong to exactly one physical part")
                    if design["design"] == "sealed_hollow" and not assembly.get("sealed_cavity_part"):
                        raise ValueError("A sealed assembly needs a cavity-bearing part")
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
    check(records)
    owners, groups = expand(records, sizes, bands)
    check(owners)
    contacts={name:row["relations"] for name,row in owners.items() if "relations" in row}
    if contacts:
        if any(row.get("visible_regions") and row.get("relations") for row in records.values()):
            raise ValueError("Contact requests must name individual physical owners")
        from wrist_reconstruction.skills.geometry.explain_physical_contact.tools._requests import physical_requests
        physical_requests(contacts,owners)
    return {n:dict(row, representation=attributes(row)["representation"]) for n,row in owners.items()}, groups


def needs_template(spec):
    return (spec["topology"]["type"] != "solid" or spec.get("representation") == "single"
            or bool((spec.get("assembly") or {}).get("parts")) or
            (spec.get("connectivity") == "articulated" and not captured_pose_only(spec)))
