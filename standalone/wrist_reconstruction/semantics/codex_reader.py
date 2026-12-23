"""One bounded visual request. Model discovery and image inference are separate operations."""
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic


class VisualReaderError(RuntimeError):
    """The visual reader did not deliver an observation for schema validation."""


def local_catalog(directory, model, timeout):
    """Use only the installed CLI's own catalog, never another client's account cache."""
    try:
        result = subprocess.run(["codex", "debug", "models", "--bundled"], cwd=directory,
                                text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            return None
        entries = json.loads(result.stdout)["models"]
        available = any(item["slug"] == model and "image" in item.get("input_modalities", [])
                        for item in entries)
    except (ValueError, KeyError, TypeError, subprocess.TimeoutExpired):
        return None
    if not available:
        return None
    path = Path(directory) / "models.json"
    path.write_text(result.stdout)
    return path


def read(cmd, response, prompt, model, timeout, catalog):
    """Keep the CLI event stream separate from the schema-constrained response file."""
    start = monotonic()
    directory = response.parent
    cmd = [*cmd, "--json"]
    if catalog == "prefer_bundled":
        path = local_catalog(directory, model, timeout)
        if path:
            cmd.extend(["-c", "model_catalog_json=" + json.dumps(str(path.resolve()))])
            print(f"Using the Codex CLI's bundled model list for {model}.", flush=True)
        else:
            print(f"No bundled image entry for {model}. Using normal Codex discovery.", flush=True)
    print(f"Waiting for {model} to read the images (limit {timeout:g} s).", flush=True)
    try:
        result = subprocess.run([*cmd, "-o", str(response), "-"], cwd=directory, input=prompt,
                                text=True, capture_output=True, timeout=max(0., timeout-(monotonic()-start)))
    except subprocess.TimeoutExpired as exc:
        raise VisualReaderError(f"No completed visual response within {timeout:g} s for {model}. "
                                "The captured images are saved. Retry with --case.") from exc

    # A model-list timeout can precede a successful turn. Only an actual turn
    # failure, nonzero exit or invalid response prevents the handoff.
    failure = None
    last_error = None
    for line in result.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = event["usage"]
            inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
            if type(inputs) is int and type(outputs) is int:
                # Preserve the two-line counter understood by trials/profile_run.py.
                print(f"Visual reader input {inputs:,}, output {outputs:,}", flush=True)
                print(f"tokens used\n{inputs+outputs:,}", flush=True)
        if event.get("type") == "turn.failed":
            error = event.get("error")
            failure = error.get("message") if isinstance(error, dict) else error
            failure = failure or "Codex reported a failed turn"
        elif event.get("type") == "error":
            last_error = event.get("message")
    if result.returncode or failure:
        detail = failure or last_error or result.stderr.strip() or "No error details from Codex"
        raise VisualReaderError(f"Visual request for {model} failed (exit {result.returncode}). {detail}")
    for line in result.stderr.splitlines():
        if "failed to refresh available models" in line:
            print("Codex could not refresh the model list. Checking the returned observations.", file=sys.stderr)
        elif line.strip():
            print(line, file=sys.stderr)
    try:
        return json.loads(response.read_text())
    except (OSError, ValueError) as exc:
        raise VisualReaderError(f"Codex returned no readable observation JSON for {model}. "
                                "The captured images are saved. Retry with --case.") from exc
