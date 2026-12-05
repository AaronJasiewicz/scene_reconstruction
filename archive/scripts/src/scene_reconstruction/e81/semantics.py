"""Translate one image-level decision into the existing segmentation and E6 family inputs."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ..ranked_shapes import validate_ranks
from .settings import settings
from ..silhouette import SIDES


def capture_info(scene, cameras):
    """Bind a reusable decision to the two frozen packets and obtain their native image sizes."""
    frames, sizes = {}, {}
    for side in SIDES:
        with Image.open(cameras / side / "rgb.png") as image:
            sizes[side] = list(image.size)
        frame = json.loads((cameras / side / "frame.json").read_text())
        frames[side] = [frame[key] for key in ("camera_serial", "frame_sequence", "sender_timestamp_s", "calibration_id")]
    return {"task": scene["task_id"], "context": scene["context_id"], "frames": frames}, sizes


def request_objects(cameras, sizes, instruction, model, timeout, *, guidance="", output_schema=None):
    """Use both original images once to associate instances, place SAM prompts and rank families."""
    sem = settings().semantics
    prompt = f"""Inspect the attached left and right wrist RGB images in that order.
The instruction for this scene is {json.dumps(instruction)}. Image sizes (width, height) are {json.dumps(sizes)}.
Return a JSON object mapping each task-relevant instance ID to {{"reason":"one short visual reason",
"families":["first","second"],"depth":"raw","views":{{"left_wrist":null,"right_wrist":null}}}}.
Identify the distinct physical items the task moves, uses as a destination, or needs for occlusion.
A material, marking, or region seen through or on another item does not establish a separate
graspable exterior. Give such a region its own hypothesis only if its independent geometry
is requested and its own boundaries are observable. Never assign it its carrier's inferred shape.
Use the same ID for the same physical object in both views, including relevant occluders.
In every view where the instance is identifiable replace null with {{"box":[xmin,ymin,xmax,ymax],
"positive":[[x,y]],"negative":[[x,y]]}} in original pixels. Place positive points on the visible
object. Follow its visible extent: where the pixels are distinguishable, give {sem.positive_clicks[0]} to {sem.positive_clicks[1]} separated
positive points (along the length or across separate visible regions) and place negative points on
adjacent distractors or an occluder. For thin, partly hidden or translucent structures use only pixels
you can attribute to the instance, and let the box enclose its visible extent. Leave a view null if
correspondence is unknown.
Rank {sem.minimum_families} to {sem.maximum_families} plausible exterior shape families from {sorted(sem.enabled_families)}. Cylinders and tapered cylinders
have a straight axis and planar ends; sweeps have curved axes and rounded ends (constant or variable radius).
Use [] when the available shapes cannot explain the object. Select depth "raw" for reliable-looking opaque
surfaces or "masked_priorda" for visibly transparent/reflective or otherwise depth-unreliable surfaces.
Explain the visual cues behind this choice and the shape shortlist in reason. Return {{}} when no relevant
object is identifiable. Supply no metric estimates, masks, seed/fit choices or code. Use only the images."""
    if guidance:
        prompt += "\n" + guidance
    with TemporaryDirectory() as tmp:
        response = Path(tmp) / "response.json"
        cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--model", model, "--sandbox", "read-only"]
        if output_schema is not None:
            schema_path = Path(tmp) / "schema.json"
            schema_path.write_text(json.dumps(output_schema))
            cmd.extend(["--output-schema", str(schema_path)])
            prompt += ("\nUse the supplied response schema: return an objects list with an id in each row. "
                       "Use null for absent optional landmarks and wrists, and empty lists for unmarked edges.")
        for side in SIDES:
            cmd.extend(["-i", str((cameras / side / "rgb.png").resolve())])
        subprocess.run([*cmd, "-o", str(response), "-"], cwd=tmp, input=prompt, text=True,
                       check=True, timeout=timeout)
        return json.loads(response.read_text())


def original_decisions(case, masked):
    """Adapt the saved image prompts and ranked families for a controlled reproduction."""
    prompts = json.loads((case / "prompts.json").read_text())
    ranks = json.loads((case / "shape_hypotheses.json").read_text())
    if set(ranks) != set(prompts) or set(masked) - set(prompts):
        raise ValueError("Recorded families, correction targets and prompts must refer to the same instances")
    return {name: {"families": ranks[name], "depth": "masked_priorda" if name in masked else "raw",
                   "views": views} for name, views in prompts.items()}


def _pixels(prompt, size):
    if not isinstance(prompt, dict) or set(prompt) - {"box","positive","negative","complete_silhouette"}:
        raise ValueError("Expected a pixel box and optional SAM point prompts")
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
                or set(row) - {"views", "families", "depth", "reason"}):
            raise ValueError(f"Invalid semantic instance {name}")
        families = row.get("families")
        if families != []:
            validate_ranks({name: families}, [name])
        if row.get("depth") not in ("raw", "masked_priorda"):
            raise ValueError(f"{name}: choose raw or masked_priorda depth")
        views = row.get("views")
        if not isinstance(views,dict) or set(views) != set(SIDES):
            raise ValueError(f"{name}: identify visibility in both wrists")
        for side in SIDES:
            if views[side] is not None:
                _pixels(views[side], sizes[side])
        observed_views = {side: prompt for side, prompt in views.items() if prompt is not None}
        if not observed_views:
            unmatched[name] = {"unresolved": "Unmatched stereo instance",
                               "identified_in": [s for s in SIDES if views[s] is not None]}
            continue
        prompts[name], ranks[name] = observed_views, families
        if row["depth"] == "masked_priorda":
            corrected.append(name)
    return prompts, ranks, corrected, unmatched
