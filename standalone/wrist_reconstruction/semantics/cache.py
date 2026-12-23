"""Freeze the original two-view annotations for repeatable numerical reconstruction."""
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from wrist_reconstruction.semantics.instances import request_objects
from wrist_reconstruction.settings import settings
from wrist_reconstruction.semantics.annotations import response_schema, unpack_response


def frozen_request(cameras, sizes, instruction, model, timeout, *, guidance, capture, scene, schema=None, annotate=None, validate=None):
    """Reuse the first completed response to the same images, camera poses, instruction and prompt."""
    cfg = settings().semantics
    schema = response_schema(roles=tuple(sizes)) if schema is None else schema
    identity = [schema, capture, scene["transforms"], sizes, instruction, model, cfg.reasoning_effort, cfg.model_catalog, guidance,
                inspect.getsource(request_objects), list(cfg.positive_clicks), cfg.minimum_families,
                cfg.maximum_families, sorted(cfg.enabled_families)]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for side in sorted(sizes):
        digest.update((cameras / side / "rgb.png").read_bytes())
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))/"wrist_reconstruction"/"two_view_decisions"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (digest.hexdigest() + ".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            try:
                candidate = json.loads(path.read_text())
                if validate is not None:
                    validate(candidate)
                return candidate, "cached_visual_request"
            except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                if validate is None:
                    raise
                # One fresh read under the same lock. An invalid reply is never installed.
                path.unlink()
        raw = request_objects(cameras, sizes, instruction, model, timeout, guidance=guidance, output_schema=schema)
        try:
            if validate is not None:
                import fastjsonschema
                fastjsonschema.compile(schema,use_default=False)(raw)
            objects = unpack_response(raw, require_connectivity=True, sizes=sizes)
            from wrist_reconstruction.semantics.topology import topology_decisions
            from wrist_reconstruction.semantics.landmarks import extract_ends
            from wrist_reconstruction.semantics.instances import inputs
            stripped, _ = topology_decisions(objects)
            inputs(extract_ends(stripped, sizes)[0], sizes)
            if annotate is not None:
                annotate(raw, objects)
            if validate is not None:
                validate(objects)
            payload = json.dumps(objects, allow_nan=False)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            # The transaction owns diagnostics. Only validated rows enter the shared cache.
            exc.rejected_observations = dict(capture=capture, instruction=instruction, model=model,
                                             sizes=sizes, response=raw)
            raise
        with NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                tmp.write(payload)
                tmp.flush()
                os.replace(name, path)
            finally:
                name.unlink(missing_ok=True)
        return objects, "visual_request"
