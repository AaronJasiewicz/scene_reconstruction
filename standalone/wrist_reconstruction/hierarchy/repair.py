"""Stage 02.05. One immutable owner comparison, one decision, no return to Stage 02."""
from copy import deepcopy
from hashlib import sha256
import json
import numpy as np

from wrist_reconstruction.assembly.connectivity import material_groups
from wrist_reconstruction.assembly.repair import diagnosis, measure, piece, rebuild, written
from wrist_reconstruction.assembly.repair_fit import bounded
from wrist_reconstruction.settings import settings
from wrist_reconstruction.surfaces import load_surfaces, save_surfaces
from . import NUMERICAL_ERRORS, failure_note, handoff
from .decisions import need

RECEIPT = "hierarchy/02_05_repair.json"
STATE = "hierarchy/repair/state.json"
BANK = "hierarchy/repair/geometry.npz"
OBSTRUCTION = "opening_landmark_obstructed"


def metrics(row, policy):
    support = row["support"].values()
    part = [1-s["part_intersection"]/s["part_union"] for s in support if "part_union" in s]
    costs = [[g/(g+row["bands"][r]) for r, g in gaps.items()] for gaps in row["gaps"] if gaps]
    rays = sum(s["supported"] for s in support)
    samples = sum(s.get("depth_samples", 0) for s in support)
    terms = dict(object=row["object_loss"], part=float(np.mean(part)), opening=max(map(np.mean, costs)))
    if rays:
        terms["protection"] = sum(s["lost"]+s["lost_raw"] for s in support)/rays
    weights = policy["loss_weights"]
    total = sum(weights[k] for k in terms)
    value = sum(weights[k]*v for k, v in terms.items())/total
    if not np.isfinite(value):
        raise ValueError("Invalid local grade")
    return dict(loss=float(value), terms=terms, worst=max(map(max,costs)),
                depth=sum(s.get("depth_error", 0.) for s in support)/samples if samples else None)


def reasons(old, new):
    """Rewards rank candidates. Previously verified material and support cannot be traded away."""
    a, b = old["grade"], new["grade"]
    result = []
    if not new["direct"] or new["groups"] > old["groups"]:
        result.append("lost_contact")
    if any(v["beyond_band"] or v["lost_raw"] or v["new_conflicts"] for v in new["support"].values()):
        result.append("protected_evidence")
    if any(new["gaps"][i][r] > gap for i, gaps in enumerate(old["gaps"]) for r, gap in gaps.items()):
        result.append("worse_marker")
    targets = [(c["opening"], c["camera"]) for c in old["conflicts"]]
    if not targets or not all(new["gaps"][i][r] < old["gaps"][i][r] for i,r in targets):
        result.append("obstruction_not_reduced")
    changes = [b["terms"]["part"]-a["terms"]["part"]]
    if a["depth"] is not None:
        changes.append(b["depth"]-a["depth"])
    if max(changes) > 0 or min(changes) >= 0:
        result.append("no_independent_gain")
    if b["loss"] >= a["loss"]:
        result.append("no_reward_gain")
    return result


def decide(trials, scores, conflicts):
    choices = []
    for idx, trial in enumerate(trials, 1):
        if trial["status"] in ("timed_out", "worker_crash"):
            return 0, "resource_failure"
        if trial["status"] != "scored":
            continue
        row = scores[str(idx)]
        if not reasons(scores["0"], row):
            choices.append((len(row["conflicts"]), row["grade"]["loss"], row["grade"]["worst"], idx))
    if choices:
        return (0, "scene_conflict") if conflicts else (min(choices)[-1], "improved")
    if len(scores) == 1:
        return 0, "no_valid_trial"
    protected = any("protected_evidence" in reasons(scores["0"], v) for k,v in scores.items() if k != "0")
    return 0, "protected_evidence" if protected else "no_improvement"


def identity(pair):
    digest = sha256(handoff.json_bytes(pair[1].diagnostics["assembly"]))
    for mesh in (pair[0], pair[1].surface):
        digest.update(np.asarray(mesh.points, "<f4").tobytes())
        digest.update(np.asarray(mesh.faces, "<i8").tobytes())
    return digest.hexdigest()


def compare(name, pair, evidence, views, eyes, prepared, record, bank, figures):
    from dataclasses import replace
    from wrist_reconstruction.coverage.contours import ObservedContour
    cfg = settings().hierarchy
    policy = cfg.assembly_repair
    job, masks, part, parent = evidence
    # Keep the association evidence immutable. Apply the same structure loss as exterior ranking.
    if cfg.compare_retained_exterior:
        eyes = {r:replace(e, contour=ObservedContour(e.mask,e.view["K"],e.band),
                          boundary_weight=cfg.exterior_boundary_weight) for r,e in eyes.items()}
    scores, proposals, seen, contours = {}, {0:pair}, {identity(pair):0}, {}
    record.update(scores=scores, strategies=list(policy.strategies), scene_conflicts=[])
    base, ref, contours[0] = measure(pair, views, eyes, masks, part, parent)
    base["grade"] = metrics(base, policy)
    scores["0"] = base
    trials = []
    for idx, strategy in enumerate(policy.strategies, 1):
        trial = dict(strategy=strategy, calls=0)
        trials.append(trial)
        try:
            proposal = bounded(job, strategy, policy)
            trial["calls"] = proposal["calls"]
            if proposal["status"] != "proposed":
                trial.update(status=proposal["status"], reason=proposal["reason"])
                continue
            candidate = rebuild(*pair, part, job, proposal, views)
            key = identity(candidate)
            if key in seen:
                trial.update(status="duplicate", same_as=seen[key])
                continue
            score, _, contours[idx] = measure(candidate, views, eyes, masks, part, parent, ref)
            score.update(grade=metrics(score, policy), rank=proposal["rank"],
                         pose=proposal["pose"].tolist(), semiaxes_m=proposal["size"].tolist())
            score["reasons"] = reasons(base, score)
            scores[str(idx)], proposals[idx], seen[key] = score, candidate, idx
            trial.update(status="scored", loss=score["grade"]["loss"])
        except (OSError, MemoryError) as exc:
            trial.update(status="worker_crash", reason=failure_note(exc))
        except NUMERICAL_ERRORS as exc:
            trial.update(status="numerical_failure", reason=failure_note(exc))
    winner, _ = decide(trials, scores, [])
    if winner:
        new = written(piece(proposals[winner][1].surface, part))
        for other, fit in prepared.items():
            if other != name and fit is not None and material_groups([new, written(fit.surface)]) == 1:
                record["scene_conflicts"].append(other)
    active, decision = decide(trials, scores, record["scene_conflicts"])
    for slot, (ext, fit) in proposals.items():
        key = f"{name}/{slot}"
        bank[key+"/exterior"], bank[key+"/material"] = ext, fit.surface
        scores[str(slot)]["assembly"] = fit.diagnostics["assembly"]
    figures.append((name, record, masks, contours, active))
    receipt = dict(route="compare", incumbent_loss=base["grade"]["loss"], trials=trials, active=active,
                   decision=decision, issues=[OBSTRUCTION] if scores[str(active)]["conflicts"] else [])
    return receipt, proposals[active]


def route(name, row, selected, prepared, views, eyes, record, bank, figures):
    from .contract import needs_template
    fit = prepared.get(name)
    if fit is None:
        if not needs_template(row) and eyes:
            return dict(route="forward", source="scene_evidence"), None
        return dict(route="unavailable", reason="no_valid_template" if eyes else "no_metric_support"), None
    info = fit.diagnostics
    edges = info.get("assembly", {}).get("joints", [])
    issues = [OBSTRUCTION] if info.get("opening_conflicts") else []
    if any(e.get("axis_status") == "unlocalized" or e.get("attachment_status") == "unresolved" for e in edges):
        missing = [e["child"] for e in edges if e.get("axis_status") == "unlocalized"]
        record["unlocalized_axes"] = missing
        return dict(route="diagnostic", reason="insufficient_axis_evidence" if missing else "unsupported_edit",
                    issues=issues+["unsupported_joint"]), None
    if not issues:
        return dict(route="forward", source="prepared"), None
    if name not in selected or not info.get("assembly") or not (row.get("assembly") or {}).get("parts"):
        return dict(route="diagnostic", reason="unsupported_edit", issues=issues), None
    pair = selected[name], replace_diagnostics(fit)
    evidence = diagnosis(*pair, row, views, eyes, record)
    if isinstance(evidence, str):
        return dict(route="diagnostic", reason=evidence, issues=issues), None
    return compare(name, pair, evidence, views, eyes, prepared, record, bank, figures)


def replace_diagnostics(fit):
    from dataclasses import replace
    return replace(fit, diagnostics=deepcopy(fit.diagnostics))


def run(root, parent, instances, selected, prepared, views, eyes, report):
    previous = handoff.read(root, parent, "objects")
    need(previous["next"] == "assembly_repair" and not previous["retry"], "Pending local refinement")
    initial = handoff.read(root, "hierarchy/00_input.json", "input")
    owners, records, bank, figures = {}, {}, {}, []
    for name in initial["objects"]:
        record = records[name] = {}
        try:
            owner, pair = route(name, instances[name], selected, prepared, views, eyes.get(name,{}), record, bank, figures)
        except NUMERICAL_ERRORS + (MemoryError, OSError) as exc:
            record["failure"] = failure_note(exc)
            owner, pair = dict(route="diagnostic", reason="resource_failure", issues=[OBSTRUCTION]), None
        owners[name] = owner
        record["decision_sha256"] = sha256(handoff.json_bytes(owner)).hexdigest()
        if owner.get("active"):
            selected[name], prepared[name] = pair
            report["objects"][name]["active_repair"] = dict(receipt=RECEIPT, slot=owner["active"])
    folder = root/"hierarchy/repair"
    folder.mkdir()
    state = dict(owners=records, input_sha256=handoff.digest_file(root/"hierarchy/00_input.json"))
    if bank:
        save_surfaces(root/BANK, bank, initial["frame"], "assembly_repair")
        state["bank_sha256"] = handoff.digest_file(root/BANK)
    handoff.write_json(root/STATE, state)
    if figures:
        from .repair_review import render
        try:
            render(root/"assembly_repair.png", views, figures)
        except (OSError, ValueError, RuntimeError, MemoryError) as exc:
            report["repair_review_error"] = failure_note(exc)
    report["assembly_repair"] = dict(receipt=RECEIPT, proposals=sum(len(o.get("trials",[])) for o in owners.values()),
                                    replacements=sum(bool(o.get("active")) for o in owners.values()))
    return handoff.emit(root, "02_05_repair.json", "assembly_repair", parent=parent, owners=owners, next="scene",
                        parent_sha256=handoff.digest_file(root/parent), state_ref=STATE,
                        state_sha256=handoff.digest_file(root/STATE))


def verify(root, receipt, previous, inventory, policy):
    need(policy and policy["enabled"], "Missing repair policy")
    need(receipt["parent"] == previous and handoff.digest_file(handoff.location(root, previous)) == receipt["parent_sha256"],
         "Wrong repair parent")
    path = handoff.location(root, STATE)
    need(handoff.digest_file(path) == receipt["state_sha256"], "Modified repair state")
    state = json.loads(path.read_text())
    need(state["input_sha256"] == handoff.digest_file(root/"hierarchy/00_input.json"), "Different repair input")
    need(list(receipt["owners"]) == list(state["owners"]) == inventory, "Repair inventory mismatch")
    expected = set()
    for name, owner in receipt["owners"].items():
        need(sha256(handoff.json_bytes(owner)).hexdigest() == state["owners"][name]["decision_sha256"],
             "Inconsistent repair record")
        if owner["route"] != "compare":
            continue
        detail = state["owners"][name]
        trials, scores = owner["trials"], detail["scores"]
        need([t["strategy"] for t in trials] == list(policy["strategies"]), "Wrong repair strategies")
        need(owner["incumbent_loss"] == scores["0"]["grade"]["loss"], "Wrong incumbent")
        for i,t in enumerate(trials,1):
            need(t["calls"] <= policy["max_objective_calls"], "Repair budget exceeded")
            need((t["status"] == "scored") == (str(i) in scores), "Missing repair candidate")
            if t["status"] == "scored":
                need(t["loss"] == scores[str(i)]["grade"]["loss"], "Wrong candidate loss")
        for slot, score in scores.items():
            need(score["grade"] == metrics(score, policy), "Repair grade mismatch")
            expected.update(f"{name}/{slot}/{key}" for key in ("material","exterior"))
        active, decision = decide(trials, scores, detail["scene_conflicts"])
        need((owner["active"],owner["decision"]) == (active, decision), "Incorrect assembly repair choice")
        need(owner["issues"] == ([OBSTRUCTION] if scores[str(active)]["conflicts"] else []), "Incorrect remaining issues")
    if expected:
        path = handoff.location(root, BANK)
        need(handoff.digest_file(path) == state["bank_sha256"], "Modified assembly repair geometry")
        bank = load_surfaces(path)[0]
        need(set(bank) == expected, "Incomplete paired geometry")
        for name, owner in receipt["owners"].items():
            if owner["route"] != "compare":
                continue
            active = str(owner["active"])
            for mesh_key in ("exterior", "material"):
                before = bank[f"{name}/0/{mesh_key}"]
                for slot, score in state["owners"][name]["scores"].items():
                    mesh = bank[f"{name}/{slot}/{mesh_key}"]
                    need(np.array_equal(before.faces, mesh.faces) and np.isfinite(mesh.points).all(),
                         "Invalid repair mesh structure")
                    part = next(p for p in score["assembly"]["parts"] if p["id"] == state["owners"][name]["part"])
                    fixed = np.ones(len(before.points), bool)
                    fixed[before.faces[slice(*part[mesh_key+"_faces"])]] = False
                    need(np.array_equal(mesh.points[fixed], before.points[fixed]), "Protected component changed")
            # A supported fixed leaf needs no later inferred join. Detect stale
            # or mismatched geometry on the export side of Stage 03.
            if (root/"hierarchy/04_export.json").is_file() and owner["active"]:
                for key, archive in (("material", "topology/selected.npz"), ("exterior", "selected.npz")):
                    final = load_surfaces(handoff.location(root, archive))[0][name]
                    chosen = bank[f"{name}/{active}/{key}"]
                    need(np.array_equal(final.faces, chosen.faces) and np.array_equal(final.points, chosen.points),
                         f"{name}: accepted {key} differs from Stage 02.05")
