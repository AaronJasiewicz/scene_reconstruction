# Stage 02.05 · Local assembly repair

**Opt-in implementation.** Use the standalone command with `--assembly-repair`. The default stays on v3. To compare the exact same camera observations, use a previously recorded case and its matching visual proposal.

```bash
scene-reconstruct --case "$CASE" --semantics "$ORIGINAL/hierarchy/proposals.json" --assembly-repair
wrist-audit "$TRIAL" --case "$CASE" --inspection
```

Set `CASE` to the input directory, `ORIGINAL` to the earlier output directory and `TRIAL` to the new output path printed by the command. The first command repeats segmentation, depth and geometric fitting with the original visual interpretation. It makes no new model request for annotations. The second verifies capture identity and reprojects the exported PLY files. Check `planning_ready` separately. Inspection mode also audits partial runs.

### What runs today

* The [handoff](../../wrist_reconstruction/hierarchy/repair.schema.json) sits between the final object round and scene completion. Both ordinary and empty inventories advance once. No model reread, recapture or return to an earlier stage occurs. Earlier receipts retain the original exterior winner. The Stage 02.05 receipt records the active slot and the report links the replacement.
* [Diagnosis](../../wrist_reconstruction/assembly/repair.py) checks for an existing assembled opening conflict. It requires a first hit on a single directly attached solid leaf in front of the virtual mouth and independent disagreement with its original outline beyond the observation band. The opening owner, other parts, attachments and joints stay fixed. A missing hinge axis remains inspection-only. Sealed, healthy and unlocalized owners have explicit routes.
* [Two independent proposals](../../wrist_reconstruction/assembly/repair_fit.py) start from the winning assembly. The pose trial pivots around the principal line of the material contact samples. The extent trial currently supports a box with an explicit contact-side anchoring rule. It changes only semiaxes that can retract the blocking edge. It limits corner displacements using the camera resolution, range and registration band. Both strategies use localized part contours. The box solver also uses corroborated depth. The material grader checks every localized view, including views without a marker.
* [Reduction](../../wrist_reconstruction/hierarchy/repair.py) grades the incumbent and challengers using the same four losses. Each proposal must improve the target and at least one of part silhouette or depth with no deterioration in the other, averaged over the supported samples. A specific view can get worse. The comparison records marginal shifts separately from support lost outside the native registration or depth band. Any new measured conflict, lost fixed contact or protected evidence prevents promotion. A peer-material intersection check can veto the winner. Ties with the original preserve it.
* The [profile](../../wrist_reconstruction/parameters.yaml) controls the strategy order, evaluation budget, worker timeout and outer weights. The two proposals run sequentially in isolated solver processes. Each may consume up to 60 calls including finite differences and 45 seconds of child runtime. A finite best iterate can be evaluated at the cap. A crash or timeout retains the original assembly. Full geometric grading, rendering and audit are outside that solver timer. There is no global wall-clock guarantee.
* Review `02_05_assembly_repair.png` when a comparison occurred. White traces the annotated part clipped to its owner mask. Orange and green show the competing projections. Pink marks the disputed ray. `hierarchy/repair/state.json` stores the camera evidence, measured gaps, loss terms and protection checks. `hierarchy/repair/geometry.npz` stores the paired comparison meshes. `hierarchy/search.json` records the additional duration inside scene search. The trial adds no language model tokens.
* The auditor checks receipt order and hashes, grades, budget, selection, protected vertices and promoted mesh archives. The final wrist check measures the exported material in scene order. It does not rerun the nonlinear solver. Independent replay of every raw local measurement, multi-blocker repair, transfer to unseen scenes, full batch memory limits and hardware validation remain open. The trial checks prepared neighbors. Later scene-wide failures still go to inspection.

### Design record and further verification

The following is the original pre-implementation design, including proposed extensions and test targets. Use the implementation scope above for current behavior. The pre-trial runtime checkpoint is `135b74f`.

**Decision.** Add one forward pass after a complete assembly has been tested and before Stage 03 fixes its geometry. A worker gets the offending part, original observations, a small set of permitted parameters and a finite budget. Its output competes against the best existing assembly. The winning exterior, material, joints, opening measurements and provenance travel together. Every owner advances exactly once.

[Evidence](#1-evidence-and-scope) · [Insertion point](#2-one-way-control-flow) · [Handoffs](#3-data-contract) · [Diagnosis](#4-what-a-worker-may-change) · [Grading](#5-comparison-and-selection) · [Termination](#6-termination-and-failure-containment) · [Verification](#7-integration-and-verification)

## 1. Evidence and scope

The December 22 replays demonstrate two different failures. Both produced PLY files. Both passed capture identity and reprojection checks in inspection mode. Reproducing a projection only verifies that the logged measurement corresponds to the saved mesh.

| Local replay, UTC output ID suffix | Observed condition | Appropriate action |
|---|---|---|
| `055503_259359Z` | Two declared revolute joints, no axis endpoints in any camera. The opening itself passed. | Preserve captured link poses, keep `unsupported_joint`, record that no axis can be verified. No geometry change can supply the missing measurements. |
| `055838_776616Z` | A fixed assembly's opening matched both marked views before the other parts were added. After assembly the left gap stayed 0 px and the head gap became 6.403 px. | Identify the blocking part, fit local alternatives and recheck all views. Keep the existing mesh if there is no defensible improvement. |

In the second replay the head ray at `[397,308]` hit the upper flap at 299.26 mm optical depth. The virtual opening plane was at 360.79 mm. The marked point lay 9.84 px outside the reader's flap outline. These are measurements of the **model and annotations**. Neither annotation is physical ground truth. The camera images, masks and supported depth must arbitrate. The right view has no entrance marker and still constrains the part silhouette and depth.

Nine assembly trials produced five scored meshes, three unsuccessful opening localizations and one grid-budget failure. The five head gaps were 17.26, 14.14, 12.17, 13.34 and 6.40 px. [Current assembly selection](../../wrist_reconstruction/assembly/workflow.py) encodes the conflict as a Boolean before comparing other evidence. The 6.40 px mesh happened to win on those other terms. Its gap magnitude did not determine the rank. The six part policies, six association policies and eight scene policies are distinct numerical hypotheses. None has the job of refining a blocking link after assembly.

**First implementation scope.** Handle partially obstructed, visibly marked entrances in explicitly named assemblies with a built material candidate. Handle other cases through explicit routes. Keep semantic identity, part count, material design, opening owners, shape families, connectivity and joint types fixed. No object names, category tests, extra visual model calls, additional captures or motion commands. Changing a primitive family, inferring an unobserved hinge or moving a different physical owner would require a separately authorized upstream hypothesis. They are outside this first experiment.

### Worked routing example

For the second replay, freeze the body and its valid opening, the lower flap and every other physical item. Identify the upper flap from the nearest triangle on the head ray. Try the two local strategies only if their interface constraints leave measurable freedom. Reject a cosmetic fix that covers the left marker, worsens the other views or breaks attachment. Record the original 6.40 px gap if both alternatives lose. A gap of 5 px would still require inspection. A gap of 3 px would clear only this check. These last two values illustrate decisions, not observed results.

## 2. One-way control flow

```text
00  freeze capture, semantic inventory, camera roles, calibration and profile
   → 01 parts R1 → 02 objects R1
       → if requested once, 01 parts R2 → 02 objects R2
   → exterior ranking → named assembly fit → existing template recovery
   → 02.05 freeze → diagnose → propose in parallel → grade → reduce → seal
   → 03 scene allocation → owner completion → eligible local CGAL bridges
   → material construction / reuse → optional task contact → 04 export → audit
```

The apparent retry above is the existing unrolled second round. `max_rounds` is already restricted to 1 or 2. No edge from 02.05, 03 or 04 leads to an earlier node. The solver may iterate within a job. It cannot change the job list or call an earlier stage. An explicit replay creates a new run.

| Existing location | Proposed change and invariant |
|---|---|
| [pipeline.run](../../wrist_reconstruction/pipeline.py), [run_visible](../../wrist_reconstruction/hierarchy/workflow.py) | Keep segmentation, alternate-mask retry, ownership, exterior ranking and their rewards unchanged. Use the last verified object receipt, even when only round one ran. A pending `retry` forbids entry. |
| [fit_annotated and apply_assemblies](../../wrist_reconstruction/assembly/workflow.py) | Capture the exact parameters of the winning scaled variant while `part_fits` still exists. Keep the old scores, alternatives and winner. A material triangle soup alone cannot reconstruct the scaled local frames. |
| [hierarchy.finish](../../wrist_reconstruction/hierarchy/workflow.py) | Split immediately **before** `layers={}` and the lattice branch. First run the existing single and hollow template recovery, then call `repair.resolve` once, then use its verified result for `scene_search`. Inserting a call in `pipeline.run` between `apply_assemblies` and `finish` would miss recovered geometry. |
| [scene_search](../../wrist_reconstruction/hierarchy/scene.py) | Keep `work.selected` as 02 ownership and cell evidence. Supply the selected exterior and `MaterialFit` as the geometry Stage 03 uses to construct its fixed anchors. Recompute depth buffers, obstacle surfaces and exclusions from that same pair. |
| [wrap_bridges.refine](../../wrist_reconstruction/hierarchy/wrap_bridges.py) | Keep the 6× policy where enabled. It can address eligible fixed gaps. It must never weld movable links or cover an entrance. Preserve the pre-bridge winner. A later operation that introduces a protected contradiction loses to its own input without invoking 02.05 again. |
| [material.workflow](../../wrist_reconstruction/material/workflow.py), [scene_export](../../wrist_reconstruction/scene_export.py), [verification](../../wrist_reconstruction/hierarchy/verification.py) | Reuse the selected shell once. Apply the same non-regression check to any optional contact modification. Verify actual written PLYs against original camera packets. Only final export sets planning eligibility. |

**Versioning.** With repair disabled, preserve the current v3 graph, profile hashing and comparison behavior, including old profile replays. With repair enabled, `00_input.json` declares v4 and the ordered strategy plan. Stage 02 writes `next=local_refinement` only for the existing R1 retry, otherwise `next=assembly_repair`. Stage 02.05 writes `next=scene`. Stage 03 references `hierarchy/02_05_repair.json` as its sole immediate parent. Resolve ownership through that receipt's final 02 parent. Stage 04 still references 03. Apply the same chain to `empty_inventory` if reached. Existing invalid or empty reader replies remain input failures.

Keep the v1–v3 readers and verifier branches. Update [handoff.py](../../wrist_reconstruction/hierarchy/handoff.py), [handoff.schema.json](../../wrist_reconstruction/hierarchy/handoff.schema.json), [audit.py](../../wrist_reconstruction/hierarchy/audit.py), [transaction.py](../../wrist_reconstruction/hierarchy/transaction.py) and [verification.py](../../wrist_reconstruction/hierarchy/verification.py) together. In particular `pass_scene` currently reads an `objects` parent, `emit` hardcodes version 3 and the audit expects the old adjacency. V4 must never pass through those branches by accident. Keep the proposal outside `hierarchy/WORKFLOW.md` because the reader consumes its first section as a prompt.

## 3. Data contract

### Inputs and ownership

Proposed module `wrist_reconstruction/hierarchy/repair.py` owns scheduling and reduction. Put geometry proposals in `assembly/repair.py`. Reuse the current fit, shell, visibility and grading functions. Keep the following interface internal to the standalone package.

```python
freeze(root, object_ref, work, instances, specs, observations,
       selected, prepared, assembly_states, profile) -> RepairInput

diagnose(snapshot, owner_id) -> Evidence
propose(snapshot, evidence, job) -> Proposal | WorkerFailure
evaluate(snapshot, proposal) -> ScoredCandidate | WorkerFailure
reduce_once(snapshot, results) -> RepairSelection
pass_repair(root, snapshot, selection) -> VerifiedRepair
```

`VerifiedRepair` returns the receipt path, selected exteriors, prepared materials and per-owner active IDs. Only the coordinator writes files. Workers receive read-only data, no writable root, no pipeline callbacks and no permission to update other owners. Arrays must be read-only or private copies. Copy nested diagnostics and joint records, since `attach` and `assemble_material` can mutate them.

| Required data | Source | Check before proposing |
|---|---|---|
| Capture, inventory, frame, profile and semantic declarations | `00_input.json`, `semantics.json`, `hierarchy/proposals.json` | Verify hashes, units in metres, native camera names, serials, frame IDs and transforms. Match owner IDs and declared part IDs exactly. Use the same frozen profile and depth mode throughout. |
| Ownership and observations per part | Last `02_objects_rN.json`, both relevant `01_parts_rN.json` and banks, `VisibleFit.assembly_inputs` | Bind each `part_key/rN/method` to the winning mask and envelope from **that** round. A final R2 object can still use R1 parts. Never replace every mask with the latest crop. |
| Per-camera evidence | `work.views`, `work.eyes`, `work.sightlines`, native masks, original RGB-D and calibrated uncertainty in `obs` | Match native dimensions and each role. Use the camera-to-platform transform already recorded. Never apply shoulder or wrist calibration again. Bind stored visibility margins and any uncertainty profile. |
| Best material and exterior so far | Local `selected` and `prepared` after template recovery, `assembly_states` from assembly fitting | Verify pairing, frame, finite vertices, indices, per-part ranges, joint tree, aperture owners and indices. The exterior includes virtual caps for access tests. The material contains actual walls for collision and depth checks. |
| Fixed neighborhood | Other prepared materials and visible evidence for owners awaiting scene completion | Rebuild camera depth order and declared attachment exclusions from the same immutable snapshot. Absence of a mesh gives no free-space evidence. |

**State currently unavailable after fitting.** For each named candidate that becomes the incumbent, retain the actual scaled `(Surface, T_platform_from_part, semiaxes_m)` tuples in declaration order. Record exact per-part source references, effective opening directions including any sign correction, attachment transforms, bridge ranges, real and virtual face ranges, and the original winner label. Scale dimensions exactly once. Copy the winning `MaterialFit(surface, apertures, diagnostics)` with aperture triangle indices relative to the matching exterior. Reconstruct the stored local shape and compare it with its saved exterior before any edits. A legacy run lacking these values must replay from its capture and proposals to exercise repair.

### Frozen state and computed result

| Proposed type | Minimum contents | Sole writer |
|---|---|---|
| `RepairInput` | Immutable references to the table above, frozen owner order, explicit camera roles and the resolved settings | Coordinator |
| `Evidence` | Owner ID, affected part IDs, protected interfaces, reason, isolated and assembled per-camera measurements, first-hit mapping and independent supporting rays | Diagnoser |
| `Proposal` | Owner and slot, parent state digest, parameter deltas, changed part IDs, solver status and evaluation count | One strategy |
| `ScoredCandidate` | Validated paired geometry reference, rederived articulation and aperture data, score components, issues, protected-ray changes and per-view deltas | Evaluator |
| `WorkerFailure` | Owner, slot, terminal status, reason and consumed calls. No fabricated loss or mesh | Supervisor |
| `RepairSelection` | One decision per owner, chosen references, local and scene comparison results and issues | Serial reducer |

A successful proposal alone never changes geometry. The evaluator rebuilds a private candidate from the frozen state plus the submitted deltas. The reducer is the only publisher. No worker reads another worker's score. Perform the existing assembly grading and any fallback construction first, even when no visual reader ran during a replay.

### Persistent boundary

[Proposed receipt schema](handoff.proposed.schema.json) · [Illustrative receipt](example.receipt.json). These are documentation fixtures. The example uses synthetic identifiers, digests and costs, and makes no measurement claim. Draft 7 checks structure. Referential and numerical checks below belong to the future producer and independent auditor.

- `hierarchy/02_05_repair.json` carries the version, parent and its digest, immutable snapshot reference, per-owner route, terminal decision, ordered attempted alternatives and selected ID. One row per frozen physical owner, including owners that require no repair.
- `hierarchy/repair/state.json` indexes the capture/profile hashes from 00, winning 02 part references, camera evidence hashes and saved candidate states. Each geometry entry binds owner, candidate ID, parent state digest, edited part IDs, part poses, dimensions, face ranges, calibrated observations used, score components per view, admission issues and array references. Original masks, prompts and transforms remain at their existing locations. Persist any transient winning crop masks needed for replay once, keyed by part and camera.
- `hierarchy/repair/geometry.npz` holds distinct vertices, faces, aperture indices and necessary observation arrays. Use stable numeric slots, numeric arrays only, `allow_pickle=False`, declared dtype/shape and a digest over canonical array data. Store each scored geometry once, reference duplicates. For an unchanged owner use an existing immutable reference when available. Never reference a mutable `selected.npz` as the only copy of the pre-repair state.
- The receipt pins the state index, which pins its arrays. The state index never hashes the receipt. Write dependencies to the staging directory, verify them, publish the receipt last via `handoff.write_json` and read it back before Stage 03. No dependency on `report.json`, `03_scene.json`, `04_export.json` or PLY files that do not exist yet.
- Keep `report.objects[id].source`, `assembly_trials` and `candidate_meshes_ref` as the original competition. Today's audit recomputes that winner. Add a separate `repair_ref` to the owner decision. Stage 03 records the consumed geometry digest and any later replacement. Distinguish upstream, repaired and final geometry in reviews. Never overwrite the original rank or silently relabel a repaired mesh as the initial winner.

| Receipt route | Payload and consequence |
|---|---|
| `forward` | Healthy or out-of-scope prepared owner references its frozen state. A residual owner awaiting Stage 03 references its 02 evidence. Its normal scene search remains enabled. |
| `compare` | At least one admissible input mesh exists. Candidate 0 is the incumbent. All finite alternatives compete under the same grader. Selecting 0 is a valid result. `issues` describes the selected state, including any remaining limits. |
| `diagnostic` | A material candidate exists, but no eligible adjustment can address the missing evidence. Return the same geometry and a concrete issue. A missing hinge axis never becomes a fixed joint. |
| `unavailable` | Existing recovery produced no valid template for a required owner. Retain the identity, evidence reference and cause. Process other owners, emit the existing missing-material failure with diagnostics and withhold a complete handoff. No empty PLY, invented solid or false planning success. |

Before the solve, represent every editable part by its existing primitive, original transform, dimensions and attachment references. For each frozen state the index must resolve `owner_id → candidate_slot → exterior, material, parts, joints, apertures, evidence`. The slot 0 entry is mandatory for every `compare` and `diagnostic` record. For a deferred owner resolve `owner_id → 02 ownership and visible cells` instead. A failure slot has only the corresponding receipt and no dangling geometry reference.

An owner without an entry, two owners claiming a part, a hash mismatch or an invalid mesh index is a broken contract. Stop at this boundary. A worker failing on valid input is a contained alternative failure. No worker may encode either condition as a null mesh, an ambiguous string or an empty success record.

## 4. What a worker may change

### Diagnosis before search

1. Recompute the signed camera-facing check and isolated versus assembled opening gaps from the paired geometry. Reuse [aperture_fit](../../wrist_reconstruction/assembly/aperture_fit.py) and [first_hits](../../wrist_reconstruction/material/evidence.py). Record the aperture owner, nearest visible entrance pixel, first-hit face, hit depth and blocking part or bridge via the **exterior** face table. For each bridge retain its exterior range at assembly time. Material face indices cannot index the virtual cap mesh.
2. Trigger the initial experiment only on an existing `opening_conflicts` entry with a localized isolated entrance, a still-visible assembled entrance and an attributable local blocker. All annotated views contribute. A conflict with another physical owner belongs to Stage 03 visibility reasoning. An occluded view supplies no positive evidence for adding volume.
3. Independently validate the proposed blocking part against its original part mask or polygon, native object mask and corroborated depth. A click overlapping its own supposed blocker annotation is competing evidence. Do not treat either annotation as exact. Without independent evidence of a local discrepancy, keep the current mesh for inspection. A wholly lost opening with no constructed incumbent is a separate upstream localization problem.
4. Form one owner-local edit set for all attributable conflicts. Use stable part IDs and incident fixed interfaces. Lock the aperture owner when its isolated projection already passes. Lock all other validated parts and owners. Where an edit would move a protected endpoint, allow only a transformation that preserves the interface or skip it. Never optimize a movable joint with no supported axis. Multiple openings are checked together.
5. Freeze this diagnosis. A candidate cannot create further jobs. Healthy owners, single primitives without a separate blocker, sealed interiors and residual shapes without named interfaces incur no repair solve.

### Proposed experiments and operators

Start with two complementary strategies using **one fixed batch**. This tests whether local repair helps before paying for six alternatives. Each begins from the same winning assembly with different allowable parameters. Do not count duplicate seeds, scoring threads or scene policies as new hypotheses.

| Strategy | Local variables and evidence | Conditions |
|---|---|---|
| `interface_pose` | Fit a small rigid correction in the owning part frame using projected contour residuals, corroborated depth and the obstructed rays. Preserve an observed attachment line or contact patch. A fixed link corrects estimation error at capture only. | Use only identifiable degrees of freedom from the projected Jacobian. Freeze unsupported directions. The fit cannot turn a fixed connection into a hinge. |
| `anchored_extent` | Change supported local semiaxes in log space and shift the center by the corresponding amount so the observed attaching face stays fixed. Use the part's existing primitive and observed sections. | Enable only for parameterizations with an explicit anchoring rule. Preserve positive dimensions, orientation, opening owner and untouched joints. |

Parameterize in metres and radians, using the local camera projection Jacobian, registration band, metric depth uncertainty and observed span for residual scales. Fit analytic silhouette samples or a signed-distance field during the solve. Use the full native first-hit renderer for final scoring. Each strategy starts from an immutable state, rebuilds only the affected material and incident fixed links, then reassembles and checks the **entire** owner. Reuse `describe_joints`, `attach`, `assemble_material` and `assembly_groups`. Snapshot unaffected geometry and assert equality after remapping faces.

For `interface_pose`, express a candidate rigid motion about a measured attachment point `a` as `p′ = a + R(ω)(p − a) + t`. Solve in the null space of the attachment constraints. A locked point removes translation. A locked line leaves only rotation around that line. A fully locked frame leaves no pose proposal. Use a rotation vector via SciPy, then recheck the full nonlinear attachment geometry. For `anchored_extent` on a supported symmetric axis `u`, an attaching plane lies at `c + s r u` with `s` equal to ±1. Changing the half-size to `r′` requires `c′ = c + s(r − r′)u`. Keep the physical attachment patch inside that plane. Skip shapes without a defined local rule.

Within a job use a bounded constrained optimizer with fixed sample order. Linearize the camera projections on the incumbent. Scale displacements by the lateral uncertainty `Z b / f` along each observed axis and by the local optical depth uncertainty where measured. Use the existing robust loss profile for contour distances and depth. Penalize the blocking silhouette's signed interior distance at each measured entrance ray only while the link is in front of the cap. A marker alone cannot move a component. Include its own observed contours and supported surface samples. Discard numerically unobservable parameter directions using the linear algebra library's rank criterion and log the rank. Keep the best finite feasible iterate under the surrogate, then run the exact full comparison once. Never move a hidden part solely to fill an unsupported image region.

Later ablations may add an alternate already-saved part fit or a joint solve over two implicated fixed components. An obstruction from an existing bridge remains diagnostic. Stage 03 may only attempt a new bridge where an eligible fixed gap remains. Do not change part identity or family to make a score look better. No control flow depends on the carton fixture.

## 5. Comparison and selection

### Score every constructed alternative against the same evidence

Build one evidence table per owner from the unchanged capture. For each camera store its visibility, mask and depth support counts, applicable terms and explicit omission reasons. Freeze denominators and sampling locations before launching jobs. A candidate cannot improve its score by losing a view, shrinking the evaluated region or hiding a formerly visible entrance. Use the complete view list from the capture, including the head when present. Never require a fictitious right-view opening marker.

| Loss | Definition and units |
|---|---|
| `E_object` | Existing [assembly evidence loss](../../wrist_reconstruction/assembly/evidence.py) on the material. Reuse its missing and excess mask area, free-space and foreign-surface contradictions, corroborated optical depth and enabled structure term. Keep raw counters per view. |
| `E_part` | For each implicated part and localized view, `1 − IoU` against its frozen observed region. Intersect the part annotation with the owner mask and account for verified foreground occlusion. Average views within each part, then parts. A missing predicted mask with observed support costs 1. |
| `E_open` | For every marked opening and camera, measure nearest visible cap distance `g` after all links are assembled. Use `g / (g + b)` with `b` the capture's positive registration margin in native pixels. Use the camera sampling interval if a reported margin is zero. Average per entrance and use the worst entrance. Log raw gaps. Full blockage carries maximal loss and fails open-material eligibility. An omitted or unmarked camera never contributes a zero gap. |
| `E_protect` | Fraction of previously supported rays on the frozen reference that lose their expected owner or depth agreement. Protect unchanged components and neighboring objects. Evaluate newly exposed verified free-space and penetration evidence as conflicts. Missing depth is neutral. |

Use the same fixed set of available terms for the incumbent and challengers. Combine the active terms by `L = Σ(w_i E_i) / Σ(w_i)`. Start with equal outer weights as a documented experiment. The existing inner depth and conflict weights still apply. Keep these outer weights in the proposed profile, require nonnegative finite values and positive active weight. A tie favors the smaller change described below. An unobservable quantity has no reward. If no comparable evidence exists, keep the incumbent.

The active 4 px `topology.anchor_tolerance_px` still governs admission. It is an engineering choice, separate from the continuous score and the 3 px registration margin recorded for these two captures. With `b = 3`, gaps of 6.40 and 17.26 px cost about 0.681 and 0.852. Keep both finite scores. Do not silently relax the threshold or claim it defines calibrated physical accuracy. Convert pixel discrepancies to local metric estimates with the camera Jacobian when reporting them. Preserve the observed pixel value.

### Deterministic reduction

1. Score candidate 0 under the very same objective. Carry its exact geometry and issue set into the comparison. Never reset to the seed. Compare a challenger only against that owner’s incumbent. Scores from part search, object association and scene search are on different scales.
2. Keep every candidate's record. A non-finite result, broken mesh, lost owner, changed design, invalid part tree or invalid shell cannot replace material. Record the offending invariant. Existing operational memory and grid limits still apply. They cannot silently remove the incumbent.
3. Re-evaluate the **written precision** of both material meshes and the matched exterior. Compare contracts, joint support, opening IDs, fixed connectivity, verified free-space and inter-object conflicts. Do not introduce any new admission issue, disconnect an owner, degrade known fixed contact or sacrifice a previously supported view beyond its measured uncertainty. Record the lost rays and marginally changed rays separately. Preserve the original material if the proposed benefit is merely a contested click with no independent local improvement.
4. For this first experiment, a replacement must reduce `L` strictly, reduce the targeted obstruction, and improve the affected part's silhouette or corroborated depth without worsening the other supported term. Compute each difference against the same reference. Keep an improved candidate with a remaining obstruction inspection-only. Never resolve a tie by elapsed time, worker completion order, random sampling or object name.
5. Among qualifying challengers use ascending `(remaining issue count, L, maximum normalized marker gap, changed part count, configured strategy index, candidate ID)`. Prefer the incumbent for equal loss. Compute metrics in fixed camera and part order using unrounded float64. Pin numerical library versions and threading for reproducibility. If converted meshes are identical, score once and log aliases. Deduplicate only when poses, joint evidence, aperture mapping and material attributes also agree.
6. Simultaneous proposals can conflict even if each was better against the snapshot. Reduce owners once in the frozen 00 order. Check each local winner in the scene containing already accepted winners and the remaining incumbents. Include every affected neighbor in the validation. Reject any newly introduced intersection or loss of a previously verified relation. On conflict keep that owner's incumbent and log `scene_conflict`. Never reopen an accepted owner. This deterministic order has a priority bias and gives no guarantee of a global optimum.
7. Atomically replace paired `selected[id]`, `prepared[id]`, part state, recomputed joint descriptions, opening diagnostics and active source. Rebuild stale per-view and neighbor caches. Keep the 02 part masks, worker scores, ownership and raw observations immutable. Never select by the appearance of an oblique render.

**Camera evidence versus geometry.** Diagnose the virtual opening plane against the owning exterior and assembled exterior. Measure material support with the proper first-hit material depth buffer. A virtual cap must never be treated as solid occupancy. Empty or hidden parts do not turn unobserved space into verified free space. A predicted entrance visible through an unrelated foreground object is a scene-level conflict, separate from an internal link obstruction.

## 6. Termination and failure containment

Proposed settings for a controlled trial in [parameters.yaml](../../wrist_reconstruction/parameters.yaml). These keys do not exist yet. The initial setting is off. Validate keys, strategy uniqueness and bounds in [settings.py](../../wrist_reconstruction/settings.py). Use a separate opt-in overlay for the trial. Preserve the exact old effective profile and hash in v3 mode, including when loading a saved historical profile.

```yaml
hierarchy:
  assembly_repair:
    enabled: false
    strategies: [interface_pose, anchored_extent]
    loss_weights: {object: 1.0, part: 1.0, opening: 1.0, protection: 1.0}
    max_objective_calls: 60
    worker_timeout_s: 45.0
```

The call budget initially borrows the current `assembly.max_evaluations` value. Its new meaning is a counter at the residual boundary, **including** finite differences. The proposed watchdog borrows the current wrap worker's time budget. These are resource choices to benchmark, with no geometric meaning. Topology, minimum dimensions, joint reprojection, axis span, shell grid limits and bridge parameters remain sourced from the frozen profile. Record their effective values or profile reference at run start.

- For `N` eligible owners, `K` configured strategies and `B` objective calls per strategy, schedule at most `N × K` jobs, `N × K × B` objective calls, `N × (K + 1)` distinct owner grades including incumbents and `N` final scene comparisons. For one eligible owner with these defaults that is two proposals, at most 120 calls, three grades and one final check. Final comparison uses the cached incumbent and winner where the neighborhood is unchanged. The final check may observe a different neighborhood, but can only veto the winner. No parameter grid, implicit restart, random mutation, iterative winner chaining or second correction round.
- Build the worklist once. Each job has a unique owner and strategy slot and returns at most one final proposal. On exhaustion, a finite best iterate may enter normal evaluation with its convergence flag recorded. It has no automatic precedence. Imported solvers must stop through the outer budget counter even if they internally count evaluations differently.
- The existing `WorkerPool` is thread-based. A timeout on a thread future cannot safely kill a blocked native solver. Use a supervised isolated process per active repair job, at most `worker_pool.concurrency` processes, no nested process pools. Include fitting, shell generation and local scoring in the watchdog. Pass the frozen settings explicitly to child processes. Each job may use private scratch space. It cannot write to the run directory. Reject late results, terminate and reap overdue children, and never retry them. Supervise native incumbent grading and the final scene check with the same bound. Cache per-capture evidence and constrain peak concurrent grid memory before starting work.
- A timed-out job is a logged resource failure. If any scheduled job for an owner times out or crashes, retain that owner's incumbent and mark the comparison incomplete. A candidate-local resource limit such as an excessive shell grid is recorded once and leaves other scored alternatives eligible. A crash or watchdog expiry instead invalidates that owner’s comparison. A single ordinary geometric rejection still leaves its siblings in competition. Never use "first job wins". A resource failure cannot certify a new planning-ready object. A timed-out run is not evidence of deterministic numerical equivalence.
- The count bound proves finite **repair scheduling**. It does not impose a real-time guarantee on camera acquisition, the visual reader, filesystem I/O, native process termination or the rest of the reconstruction. In these frozen replays, total times were 212.7 and 232.8 s, including 65.5 and 117.6 s for assembly fitting. A two-minute end-to-end guarantee would already fail at baseline. Track CPU time, wall time, peak memory, attempted jobs, distinct candidates and exit reasons separately. Model requests and model tokens added by this stage must both be zero.

### Exhaustive routing at the stage boundary

| Condition, checked in order | Action | Downstream effect |
|---|---|---|
| Feature off or legacy audit | Use v3 or the saved legacy path | No artificial repair receipt or extra fitting |
| Broken hash, owner mismatch, malformed proposal, pending retry, unsafe path, corrupt referenced bank, programming exception or I/O failure | Stop transaction, write precise failing phase and last valid parent where storage allows | No new scene publication. Prior completed runs remain untouched |
| Owner is legitimately deferred to 03 or has healthy material | `forward` | Normal scene processing, no repair call |
| Required template absent after existing fallbacks | `unavailable` with reason and evidence | Continue diagnostics for other owners, preserve missing-material failure at export |
| Missing axis, unobservable motion, contradictory evidence, external obstruction or unsupported edit | `diagnostic` with reason | Preserve the actual captured material and existing restrictions. Only 03 can address eligible fixed gaps |
| At least one eligible local conflict | `compare` once | Every configured slot ends as scored, duplicate, inapplicable, numerical failure, resource limit or timed out |
| No improvement, tie, failed cross-owner check or exhausted worklist | Select 0 | Exact original state, issues and eligibility preserved |
| Better geometry with remaining limitations | Select candidate and retain its issues | Inspection only unless a subsequent **permitted** operation independently resolves and verifies them |
| Better fully supported geometry | Select candidate with no local issue | Still subject to scene, material, connectivity and final PLY checks |

Keep the current inspection exit code 2 and hard failure exit code 1. A local success does not make an entire scene usable. Any later unresolved conflict ends in a diagnostic, never a request to regenerate observations in the same execution. The strongest honest guarantee is one recorded result per frozen owner on valid input and preservation of every valid incumbent. No algorithm can promise a measured hinge or valid material from absent evidence.

## 7. Integration and verification

### Producer and consumer checks

The [draft receipt](handoff.proposed.schema.json) is deliberately small. `owners` is keyed by the frozen physical IDs. Candidate 0 always denotes the incumbent. A positive integer denotes the one-based index of a configured strategy in `trials`. `calls` counts observed objective calls, a lower bound for a forcibly killed process. A duplicate may reference only slot 0 or an earlier scored slot. Diagnostic and unavailable routes carry a reason. No route accepts `null`.

For each receipt the producer and auditor must independently perform the following cross-file checks. Validating JSON shape alone is insufficient.

1. Reject duplicate keys at decode time, non-finite numbers, path traversal, symlink escape and mismatching hashes. Use `handoff.location`, `digest_file` and canonical `json_bytes`. File hashes protect the actual bytes. For logical comparisons hash canonical array content and metadata, excluding ZIP timestamps, timings and temporary paths.
2. Resolve and verify `02_objects_rN`. Require no pending part, the expected version, matching parent hash and exactly the original owner set. Verify strategy order, unique names, count, call budget, every status and every earlier-slot reference. Missing slots are corruption, never a skipped job.
3. For each eligible owner verify every candidate's shape, pose, face ranges, edited part IDs, provenance and material. Store per-camera `support_count`, mask area, missing and excess pixels, verified conflicts, depth loss, isolated and assembled gap by opening, blocking part ID when observed, and affected protected rays. Store absence with a reason where a term is inapplicable. Require all configured cameras to be accounted for. Independent replay recomputes these quantities from the frozen geometry and original camera data.
4. Recompute the rank and the serial scene arbitration. Require that a nonzero `active` points to a scored, strictly improved, contract-compatible candidate. A timeout, crash or unverified final check cannot promote one. Verify that `issues` matches the selected geometry. A recovered source can be an incumbent. An unavailable template cannot be passed off as a deferred residual owner.
5. Check `03_scene.json` against the verified selected state, then verify every recorded downstream delta, including wrap and optional contacts. Hash the repaired decision into the numerical comparison. Update the versioned schema for `04_export.json.evaluations`, `hierarchy/search.json` and `audit.totals` together. Count a repair attempt when a strategy ran, a distinct grade only when graded. Keep existing part, object and scene counts separate.
6. Reproject written material with `wrist_measurements`. Verify all IDs and PLY hashes. Recheck each opening using its saved, transformed virtual patch and first hits against actual material. A point on a virtual cap does not fill the cavity. Retain inspection flags if visibility degrades. A read-back mismatch must never update the upstream evidence or trigger search.
7. Record `02_05_repair.json` between the last object receipt and `03_scene.json` in the transaction order. Failure after 02 but before that receipt reports the exact subphase (template recovery, diagnosis, proposal, scoring or publication). After that receipt, record Stage 03 as the next phase. Stage 04 audit failures retain the diagnostics folder. Never resume from an unverified partial bank.

### User-visible results

Keep the existing numbered sequence. Add a conditional `02_05_assembly_repair.png` after the assembly candidates and before the scene results. For each attempted owner show the incumbent, proposed and selected projections in each original camera. Label the actual occluding part, entrance pixel, nearest visible entrance point, gap before and after, loss components and decision. Mark views without an entrance annotation explicitly. The final reference remains `09_exported_scene.png`, `10_exported_meshes.png` and `11_scene_wrist_check.png`. A bridge or task modification must be visible as a later change.

Expose `report.step_seconds.assembly_repair` separately from current scene timing. Track per-strategy wall time, failed evaluations, cache hits, memory high-water mark, score components and exact terminal reason. Keep timestamps out of the decision digest. Add links from `00_REVIEW.md` to the receipt and its active candidates. A review-only artifact never becomes executable robot input by changing a report field.

### Experiment order and release gates

| Pass | What changes | Required evidence before the next pass |
|---|---|---|
| A · control | Replay `135b74f` with each matching capture and original `hierarchy/proposals.json`. | Save native camera overlays, masks, verified handoffs, PLY hashes, timings and admission issues. Do not compare a fresh reader response against a frozen one. |
| B · observe | Add the v4 receipt and blocker diagnostics in a temporary observation-only build. No geometry edits. | Identical effective geometry, status and 01/02 decisions to A. Verify the two diagnoses independently. Compare payloads and metrics since v3/v4 receipt bytes intentionally differ. |
| C · single strategy | Enable `interface_pose` alone and then `anchored_extent` alone in separate runs. | Record every proposal and every reason for retaining the incumbent. Repeat with one and multiple CPU workers. |
| D · combined | Enable the two strategies using the same fixed inputs. | No loss of protected material, unchanged healthy owners, an independently verified improvement over A on repairable cases, exact deterministic decisions on successful repeated runs. Report runtime and memory overhead. |
| E · held out | Use unseen multi-part geometries, rotated viewpoints, different distances and image sizes, weak and absent depth, missing markers, moving links and occlusions. | Review both local and scene-wide changes. Keep opt-in until improvements transfer. A better fit for one capture alone is insufficient. |

The old recorded examples predate the final checkout's change to floating-point handling at coincident edges. Recompute pass A before drawing quantitative conclusions. The fixture numbers above guide diagnosis. They must never be embedded as algorithm inputs or acceptance thresholds.

### Required automated tests

| Test family | Cases and assertions |
|---|---|
| Handoff | R1 final, R2 final with mixed sources, v3 replay, disabled repair, no lattice, empty inventory if reached. Exactly one v4 repair receipt, correct chain and per-owner coverage. |
| Structural rejection | Wrong frame, stale mask, altered camera transform, missing part, changed ownership, incorrect topology, invalid bank reference, unknown field, null decision, duplicate key, back-edge, future duplicate or fabricated winner. Fail before Stage 03. |
| Evidence | Left, right and head each serve as sole conflicting view in separate fixtures. Use a known tilted occluder, hidden view, maskless depth-only camera, inconsistent click, virtual cap and thin wall. Verify first-hit ownership and preserved free space. |
| Articulation | Two valid axis observations, missing endpoints, degenerate triangulation, mixed fixed and movable graph. Preserve unsupported motion flags. Never infer a hinge from an attractive render. |
| Selection | Exact tie, reordered completions, duplicate mesh, missing observability, already healthy incumbent, one failed solver, budget exhaustion, all invalid, process timeout, partial shell and float32 topology loss. Retain the incumbent whenever required. |
| Scene | Two local winners intersect each other, a bridge covers a protected entrance, a contact edit invalidates a verified surface. Validate once in stable order, reject the offending change and never cycle. |
| Publication | Crash between bank and receipt, tampered PLY, contradictory planning metadata, absent required template. No success marker on an incomplete transaction. Re-run the audit on both ordinary and inspection outputs. |

### Review commands available today

From `standalone/`, supply a saved capture and its matching result. The first command checks source identity and reprojects the exported meshes. Inspection mode permits inspection records to be examined. It does not change planning authorization.

```bash
.venv/bin/wrist-audit "$RUN" --case "$CASE_DIR" --inspection
.venv/bin/scene-reconstruct --case "$CASE_DIR" --semantics "$RUN/hierarchy/proposals.json"
.venv/bin/python -m unittest discover -s tests
```

To validate the illustrative receipt without invoking the pipeline, run the following in the same directory.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import fastjsonschema

directory = Path("docs/stage_02_05")
schema = json.loads((directory / "handoff.proposed.schema.json").read_text())
example = json.loads((directory / "example.receipt.json").read_text())
fastjsonschema.compile(schema, use_default=False)(example)
print("Illustrative receipt structure is valid")
PY
```

No experiment flag, new workflow stage or repair worker is installed by these documents.
