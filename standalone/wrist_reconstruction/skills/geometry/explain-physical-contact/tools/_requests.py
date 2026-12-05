"""Select physically grounded hypotheses for the frozen task and capture.

The caller supplies the observation and its physical interpretation. This module
validates that decision before any material fit and never generates object pairs.
"""
import json
from pathlib import Path


def select_requests(path: Path, capture: dict, instruction: str, instances: dict) -> dict:
    """Return only the directed, task-relevant physical contacts requested for this capture.

    Inputs: reviewed JSON file, frozen capture identity, original instruction and named instances.
    Returns: subject IDs mapped to solver requests. Projection-only pairs contribute no requests.
    Raises: ValueError for incompatible provenance, missing physical evidence or malformed selections.
    """
    document = json.loads(path.read_text())
    if not isinstance(document, dict) or document.get("capture") != capture or document.get("instruction") != instruction:
        raise ValueError("Contact decision belongs to a different capture or instruction")
    subjects = document.get("subjects")
    return physical_requests(subjects, instances)


def _physical_request(row: dict) -> dict:
    """Check that the declared physical basis supports this relationship.

    Inputs: a named pair with a physical observation, task decision, relation and target region.
    Returns: a validated request with the minimum independent site count, defaulting to one.
    """
    kind = row.get("type")
    bases = {"supported_by": ("load_bearing",), "touches": ("observed_interface", "mechanical_engagement")}
    if not isinstance(kind, str) or kind not in bases or row.get("basis") not in bases[kind]:
        raise ValueError("Supply the physical basis: load_bearing for support, observed_interface or mechanical_engagement for touch")
    for field in ("region", "observation", "task_reason"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"Contact decision requires a nonempty {field}")
    sites = row.get("sites", 1)
    if type(sites) is not int or sites < 1:
        raise ValueError("Contact needs a positive integer site count")
    return {key: row[key] for key in ("target", "type", "region", "basis", "observation", "task_reason")} | {"sites": sites}


def physical_requests(subjects: dict, instances: dict) -> dict:
    """Select eligible pairs once for either a semantic response or a reviewed decision.

    Inputs: subject-keyed decision rows and the named instances in their capture.
    Returns: validated physical relations. Empty decisions and projection-only observations skip.
    """
    if not isinstance(subjects, dict) or subjects.keys() - instances.keys():
        raise ValueError("Contact subjects must be named instances in the reconstruction")
    selected = {}
    for subject, entries in subjects.items():
        if not isinstance(entries, list):
            raise ValueError(f"{subject}: expected a list of contacts")
        seen = set()
        for row in entries:
            if not isinstance(row, dict):
                raise ValueError(f"{subject}: expected a contact decision")
            target = row.get("target")
            if not isinstance(target, str) or target not in instances or target == subject:
                raise ValueError(f"{subject}: contact must name another reconstructed instance")
            if row.get("basis") == "projection_only":
                continue
            request = _physical_request(row)
            key = (target, request["region"])
            if key in seen:
                raise ValueError(f"{subject}: duplicate target region {key}")
            seen.add(key)
            selected.setdefault(subject, []).append(request)
    return selected

def scene_schema(base: dict) -> dict:
    """Extend the model response only for a caller who enabled contact reasoning.

    Inputs: ordinary scene response schema.
    Returns: a schema with one sparse scene-level list of physical relationships.
    """
    text = {"type": "string"}
    choices = []
    for kind, bases in (("supported_by", ["load_bearing"]),
                        ("touches", ["observed_interface", "mechanical_engagement"])):
        fields = dict(subject=text, target=text, region=text, observation=text, task_reason=text,
                      type={"type":"string", "enum":[kind]}, basis={"type":"string", "enum":bases},
                      sites={"type":"integer", "minimum":1})
        choices.append({"type":"object", "properties":fields, "required":list(fields), "additionalProperties":False})
    array = {"type":"array", "items":{"anyOf":choices}}
    return {**base, "properties":{**base["properties"], "contacts":array}, "required":[*base["required"], "contacts"]}


def attach_selections(raw: dict, objects: dict) -> None:
    """Validate instance references and persist only selected pairs in the visual decision cache.

    Inputs: scene-level response with contacts and its decoded object registry.
    Returns: None. Attaches physically grounded selections to the corresponding subjects.
    """
    groups = {}
    for entry in raw["contacts"]:
        groups.setdefault(entry["subject"], []).append({k:v for k,v in entry.items() if k != "subject"})
    for subject, rows in physical_requests(groups, objects).items():
        objects[subject]["relations"] = rows


def skill_guidance() -> str:
    """Load this bundle's reasoning instructions on selection.

    Inputs: installed skill package. Returns: guidance for the existing two-image model request.
    """
    skill = Path(__file__).resolve().parents[1] / "SKILL.md"
    method = skill.read_text().split("## When to use", 1)[1].split("## Tools", 1)[0]
    return ("For the scene-level contacts list apply this skill. Return [] when it does not apply. "
            "Use instance IDs from the objects list.\n" + method)
