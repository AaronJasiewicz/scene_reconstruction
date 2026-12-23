"""Preserve checked handoffs and a repair boundary on unexpected input or runtime failure."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import mkdtemp, TemporaryDirectory
from .handoff import write_json


def failure(root, exc):
    root.mkdir(exist_ok=True,parents=True)
    order=("00_input.json","01_parts_r1.json","02_objects_r1.json","01_parts_r2.json","02_objects_r2.json",
           "02_05_repair.json","03_scene.json","04_export.json")
    completed=[n for n in order if (root/"hierarchy"/n).is_file()]
    stage=completed[-1] if completed else "before_input"
    after={"00_input.json":"observations_or_parts","01_parts_r1.json":"object_association",
           "01_parts_r2.json":"local_association","02_objects_r1.json":"scene","02_objects_r2.json":"scene",
           "02_05_repair.json":"scene","03_scene.json":"material_export","04_export.json":"final_audit","before_input":"input"}
    action=after[stage]
    if stage in ("02_objects_r1.json", "02_objects_r2.json"):
        try:
            owner = json.loads((root/"hierarchy"/stage).read_text())
            if owner.get("next") == "assembly_repair":
                action = "assembly_repair"
            if owner["retry"]:
                action="local_parts"
        except (ValueError, KeyError):
            action="validate_object_handoff"
    record = dict(version=1,status="failed",last_completed=stage,failing_phase=action,
                  error_type=type(exc).__name__,reason=str(exc) or type(exc).__name__)
    from wrist_reconstruction.semantics.codex_reader import VisualReaderError
    if isinstance(exc, VisualReaderError):
        record["failing_phase"] = "visual_reader"
    rejected = getattr(exc, "rejected_observations", None)
    if rejected is not None:
        record["failing_phase"] = "visual_annotation"
        record["rejected_observations"] = "rejected_observations.json"
        write_json(root / record["rejected_observations"], rejected)
    write_json(root/"failure.json", record)


@contextmanager
def staging(output, enabled):
    with TemporaryDirectory(dir=output.parent,prefix=".reconstruction-") as tmp:
        try:
            yield tmp
        except Exception as exc:
            if enabled:
                folder=Path(mkdtemp(prefix=output.name+".failed-",dir=output.parent))
                root=Path(tmp)/"run"
                if root.is_dir():
                    root.rename(folder/"diagnostics")
                folder=folder/"diagnostics"
                # A failed run is one directory deeper than a published run. Keep
                # its shared numerical profile resolvable for independent replay.
                report=folder/"report.json"
                if report.is_file():
                    saved=json.loads(report.read_text())
                    ref=Path(saved.get("settings",""))
                    if ref.parent==Path("../profiles"):
                        saved["settings"]=(Path("..")/ref).as_posix()
                        write_json(report,saved)
                failure(folder,exc)
                exc.handoff_failure=folder
            raise


def interrupted_review(output, exc):
    """Retain a broken handoff under diagnostics. Never present it as a valid receipt chain."""
    source = getattr(exc, "handoff_failure", None)
    if source is None:
        output.parent.mkdir(exist_ok=True, parents=True)
        source = Path(mkdtemp(prefix=output.name+".failed-", dir=output.parent))/"diagnostics"
        failure(source, exc)
    info = json.loads((source/"failure.json").read_text())
    reviewable = ((source/"semantics.json").is_file() or
                  info["failing_phase"] in ("visual_annotation", "visual_reader"))
    if not reviewable:
        return source
    root = source.parent
    write_json(root/"scene.json", dict(status="partial", planning_ready=False,
                                       failure_ref="diagnostics/failure.json",
                                       entities=dict(columns=["entity_id","object_ref","result"],rows=[])))
    (root/"00_REVIEW.md").write_text(
        "# Interrupted reconstruction\n\nNo verified planning handoff. "
        "See the [stage error](diagnostics/failure.json) and [retained evidence](diagnostics/).\n")
    root.rename(output)
    return output/"diagnostics"
