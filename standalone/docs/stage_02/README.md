# Stage 02 · Named parts and material selection

This search applies to declared part assemblies with fixed or moving joints. It uses the existing camera calibration, owner IDs, part families, joint tree, material type and opening assignments. It makes no new model request. The single-shape and residual-compound workflows retain their own selection rules.

## Data flow

```text
Final Stage 02 ownership and original camera evidence
    → independent fit proposals
    → scaled parts with verified material and per-camera grades
    → bounded complete combinations
    → attachments and whole-object material grading
    → one exterior and material pair
    → optional Stage 02.05 → Stage 03 → export and audit
```

A downstream score cannot change the visual record, segmentation, depth or ownership. The original observation and retained worker are separate proposal sources. Both are evaluated against the original polygon intersected with the parent mask. An absent part outline contributes no local IoU. The complete owner still uses every localized view.

### 1. Visibility

`assembly/projection.py` derives a directional extent from observed pixels. When the observed contour reaches the frame edge or another instance within the camera registration band, that extent establishes a lower bound. On a clear boundary it also supplies an upper bound. The shape has to cover the observed extent. Hidden samples cannot incur an excess penalty. A foreign label alone does not exempt any projected sample from the parent exterior penalty.

Fitting uses the same `WristEvidence.rays` foreground and depth uncertainty as material grading. A sample behind a reliable nearer surface is hidden. Missing depth does not confirm occlusion. The solver works on projected primitive samples. The final grade uses the first triangle intersection at native pixel centers, so a hidden surface cannot earn visible mask overlap.

### 2. Cavity feasibility

The ordinary orientation, depth, envelope and stereo starts remain candidates where available. Each hollow source also supplies one independent fit with the configured optimizer budget. It includes the opening direction, projected entrance and outer lip observations when a planar rim exists, and a soft penalty for insufficient interior clearance.

The wall guide uses the median transverse outer-to-inner pixel separation converted with focal length and estimated depth per camera. Each camera contributes one median per opening. Without pairs the configured wall prior or the existing imaging and grid resolution assumption applies. The optimization reserves one projected sample inside the estimated wall. This is a soft dimension guide. Actual construction remeasures the fitted rim plane and verifies the requested material. Sealed parts retain their explicit owner. No solid substitute is created for a failed shell.

### 3. Selection, bounds and failure handling

`assembly/part_bank.py` evaluates each distinct part proposal at each configured `assembly.candidate_scales` factor once. A failed build stays in the ledger with its reason. Exact duplicates reuse a direct reference. Each successful build carries the actual material, scaled pose and dimensions, and per-camera visible IoU. The local cost is one minus the lowest available IoU. A part with no local witness has no local vote.

The existing source, equal-scale mixed and axial joint proposals remain available. An additional shortlist combines independently scaled parts by summed local cost. Its width is `assembly.material_shortlist` (default 3). This bounds additional whole-object work. It does not impose an acceptance threshold. With part pool sizes Nᵢ and shortlist width K, at most K × Σ Nᵢ prefix extensions are compared. Stable input order breaks ties. The shortlist is approximate for global interactions, so a strong local choice can still obstruct another opening.

Every complete combination uses the same fixed interfaces and movable joint observations. The existing final rank compares opening conflicts, required connectivity, unresolved joints and whole-material loss combined with the local evidence. Equal rank retains the earlier candidate. Assembly checks copy per-opening diagnostics before measuring obstruction so candidates cannot change one another.

A failed numerical start cannot erase sibling starts. The existing single raw-depth retry applies only if the part fitter returns no estimate. An optional rim correction cannot send a job back to fitting. Exhausting the finite pool records the failed part and its evidence. A missing required part prevents full admission of that owner. Independent owners can still publish. After primary export, [terminal recovery](../terminal_recovery.md) may attempt separate inspection geometry for missing owners once. It cannot change the primary ranking or confer planning eligibility.

### Review

1. Inspect `02a_part_crops.png` and `02c_visible_composition.png` for the original part observations and retained surfaces.
2. Open `report.json` under `objects.<id>.assembly_trials`. The `part_candidates` entries record construction failures, direct duplicate references or material grades. Each ranked assembly references one built candidate per declared part. The audit checks these links and the saved candidate mesh bank.
3. Inspect `02_parts_candidates.png`, `06_openings.png`, `07_sections.png` and `10_exported_meshes.png`. Use `hierarchy/04_export.json` and the individual object records for admission status. Image agreement alone cannot verify wall thickness or grasp success.
