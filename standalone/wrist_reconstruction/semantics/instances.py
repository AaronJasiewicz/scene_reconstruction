"""Translate one image-level decision into the existing segmentation and E6 family inputs."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from wrist_reconstruction.semantics.families import validate_ranks
from wrist_reconstruction.settings import settings
from wrist_reconstruction.capture import camera_roles


def capture_info(scene, cameras):
    """Bind a reusable decision to the frozen camera packets and obtain their native image sizes."""
    frames, sizes = {}, {}
    for side in camera_roles(scene["transforms"]):
        with Image.open(cameras / side / "rgb.png") as image:
            sizes[side] = list(image.size)
        frame = json.loads((cameras / side / "frame.json").read_text())
        frames[side] = [frame[key] for key in ("camera_serial", "frame_sequence", "sender_timestamp_s", "calibration_id")]
    return {"task": scene["task_id"], "context": scene["context_id"], "frames": frames}, sizes


def request_objects(cameras, sizes, instruction, model, timeout, *, guidance="", output_schema=None):
    """Use the original images once to associate instances, place SAM prompts and rank families."""
    sem = settings().semantics
    schema = output_schema or {}
    fields = schema.get("properties",{}).get("objects",{}).get("items",{}).get("properties",{})
    object_rows = ("Use one row per physical instance or one pooled row with visible_regions and distinct identity anchors."
                   if "visible_regions" in fields else "Give each task-relevant physical instance one row in the response schema.")
    bounds = ", ".join(f"{role} x=0..{w-1} y=0..{h-1}" for role, (w,h) in sizes.items())
    prompt = f"""Inspect the attached RGB images in this order: {", ".join(sizes)}.
Use the attached original images directly and return the structured observations. No terminal or external tools are needed.
The instruction for this scene is {json.dumps(instruction)}. Image sizes (width, height) are {json.dumps(sizes)}.
Use native integer [x,y] pixel centers with the origin at top left. Inclusive limits: {bounds}.
Do not normalize or use preview coordinates. Trace only the visible area. Where a part leaves the
image, terminate its outline on the last visible row or column. Each nonempty part or region
polygon needs at least three distinct points. Check each view against its own bounds.
{object_rows}
Identify the distinct physical items the task moves, uses as a destination, or needs for occlusion.
A material, marking, or region seen through or on another item does not establish a separate
graspable exterior. Give such a region its own hypothesis only if its independent geometry
is requested and its own boundaries are observable. Never assign it its carrier's inferred shape.
Give independently movable items distinct IDs, including items resting inside a common holder.
Choose connectivity once per ID. Use continuous when its material belongs to one fixed body,
including composite pieces and a visible stem attached to its own head. Use articulated for
physically joined links with relative motion. Explain this judgment in the existing reason.
An occluding object or a break in visible depth can interrupt evidence for a continuous body.
Preserve the same IDs in all views, including relevant occluders. Assign only the task roles that apply to that instance.
In each identifiable camera record {{"visibility":"visible" or "partly_occluded","box":[xmin,ymin,xmax,ymax],
"positive":[[x,y]],"negative":[[x,y]]}} in original pixels. Place positive points on the visible
object. Follow its visible extent: where the pixels are distinguishable, give {sem.positive_clicks[0]} to {sem.positive_clicks[1]} separated
positive points (along the length or across separate visible regions) and place negative points on
adjacent distractors or an occluder. For thin, partly hidden or translucent structures use only pixels
you can attribute to the instance, and let the box enclose its visible extent. For an invisible instance record "occluded" or "out_of_view" only when supported.
Each identified object needs at least one localized view. One ID binds the camera records. Include a visibility record for every camera.
For a whole-object family fit, rank {sem.minimum_families} to {sem.maximum_families} plausible exterior shapes from {sorted(sem.enabled_families)}. Cylinders and tapered cylinders
have a straight axis and planar ends; sweeps have curved axes and rounded ends (constant or variable radius).
For a single whole-object family, set assembly to null. For a literal box or ellipsoid use
one named primitive with its visible contours, an empty whole-object shortlist and no joints.
Give an owner with named primitive contours its own object row.
Keep one ID per rigid compound. For a localized cavity, first identify the continuous
exterior carrying the opening across all cameras. When that exterior needs additional
structural parts, use explicit parts/joints and assign each opening to its owning part.
Also use named parts for movable links or a distinct physical attachment. For continuous
variation without distinct interfaces use assembly {{"mode":"residual_compound"}}.
The latter derives metric parts from whole-object masks and depth. Describe named
distinguishable parts with cylinder, ellipsoid, box or bowl (half-ellipsoid with a flat rim).
For each part, trace its visible outer contour with an ordered polygon in each original camera;
give [] in an eye only when hidden. Preserve the whole instance's original prompts independently.
Assign each declared opening to the owning part using its zero-based index in topology.openings.
For a sealed hollow name its cavity owner in sealed_cavity_part, otherwise use null.
Connect all parts as a rooted tree using parent and child IDs. Use fixed for rigid connections;
use revolute or prismatic only with a visible mechanical basis, explained in reason. For each
movable joint give two corresponding points on its axis in each camera, origin first, ordered
in the same direction. If an axis cannot be localized, leave its pixels empty and retain the
captured link geometry. Fixed joints take empty axis pixel lists. Use [] for whole-object
families when only an assembly can represent the object. Select depth "raw" for reliable-looking opaque
surfaces or "masked_priorda" for visibly transparent/reflective or otherwise depth-unreliable surfaces.
Explain the visual cues behind this choice and the shape shortlist in reason. Use an empty objects list when no relevant object is identifiable. Supply no metric estimates, masks, seed/fit choices or code. Use only the images."""
    if guidance:
        prompt += "\n" + guidance
    with TemporaryDirectory() as tmp:
        response = Path(tmp) / "response.json"
        cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--model", model, "--sandbox", "read-only"]
        if sem.reasoning_effort != "inherit":
            cmd.extend(["-c", "model_reasoning_effort=" + json.dumps(sem.reasoning_effort)])
        if output_schema is not None:
            schema_path = Path(tmp) / "schema.json"
            schema_path.write_text(json.dumps(output_schema))
            cmd.extend(["--output-schema", str(schema_path)])
            prompt += ("\nUse the supplied response schema: return an objects list with an id in each row. "
                       "Use null for absent optional landmarks and empty lists for unmarked rim edges.")
        for side in sizes:
            cmd.extend(["-i", str((cameras / side / "rgb.png").resolve())])
        subprocess.run([*cmd, "-o", str(response), "-"], cwd=tmp, input=prompt, text=True,
                       check=True, timeout=timeout)
        return json.loads(response.read_text())


def _pixels(prompt, size):
    if not isinstance(prompt, dict) or set(prompt) - {"box","positive","negative","complete_silhouette","occlusion_mask"}:
        raise ValueError("Expected a pixel box and optional SAM point prompts")
    if "occlusion_mask" in prompt:
        name = prompt["occlusion_mask"]
        if not isinstance(name,str) or not name or Path(name).name != name or Path(name).suffix.lower() != ".png":
            raise ValueError("A labeled foreground mask must be a PNG in the captured wrist folder")
    width, height = size
    box = prompt.get("box")
    if (not isinstance(box, list) or len(box) != 4 or not all(type(x) is int for x in box)
            or not (0 <= box[0] < box[2] < width and 0 <= box[1] < box[3] < height)):
        raise ValueError(f"Invalid SAM box for a {width} x {height} image: {box}")
    for key in ("positive", "negative"):
        points = prompt.get(key, [])
        if not isinstance(points, list) or any(not isinstance(q, list) or len(q) != 2
                or not all(type(x) is int for x in q) or not (0 <= q[0] < width and 0 <= q[1] < height)
                for q in points):
            raise ValueError(f"Invalid SAM {key} point coordinates")


def inputs(objects, sizes):
    """Split semantic decisions into original per-wrist prompts, ranked families and depth policies."""
    if not isinstance(objects, dict):
        raise ValueError("Expected one semantic record per instance")
    prompts, ranks, corrected, unmatched = {}, {}, [], {}
    for name, row in objects.items():
        if (not isinstance(name, str) or not name.strip() or "/" in name or name == "capture_key" or not isinstance(row, dict)
                or set(row) - {"views", "families", "depth", "reason", "assembly"}):
            raise ValueError(f"Invalid semantic instance {name}")
        if row.get("assembly") is not None:
            from wrist_reconstruction.assembly.contract import validate
            try:
                validate(row["assembly"], sizes)
            except ValueError as exc:
                raise ValueError(f"{name}.{exc}") from exc
        families = row.get("families")
        if families != []:
            validate_ranks({name: families}, [name])
        if row.get("depth") not in ("raw", "masked_priorda"):
            raise ValueError(f"{name}: choose raw or masked_priorda depth")
        views = row.get("views")
        if not isinstance(views,dict) or set(views) != set(camera_roles(sizes)):
            raise ValueError(f"{name}: identify visibility in every camera")
        observed_views = {}
        for side, view in views.items():
            if view is None or view in ("occluded", "out_of_view"):
                continue
            if not isinstance(view, dict):
                raise ValueError(f"{name}/{side}: invalid wrist observation")
            prompt = dict(view)
            if prompt.pop("visibility", "visible") not in ("visible", "partly_occluded"):
                raise ValueError(f"{name}/{side}: invalid visibility for localized pixels")
            try:
                _pixels(prompt, sizes[side])
            except ValueError as exc:
                raise ValueError(f"{name}.views.{side}: {exc}") from exc
            observed_views[side] = prompt
        if not observed_views:
            unmatched[name] = {"unresolved": "No localized wrist observation", "identified_in": []}
            continue
        prompts[name], ranks[name] = observed_views, families
        if row["depth"] == "masked_priorda":
            corrected.append(name)
    return prompts, ranks, corrected, unmatched
