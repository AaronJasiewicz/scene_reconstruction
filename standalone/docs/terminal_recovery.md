# Terminal recovery

The standalone CLI closes the primary transaction first. It invokes one agent for the whole run only when an object cannot be constructed. All regular candidate scores, winning meshes, tie breaks, object ownership, calibration and receipts remain unchanged. The primary audit keeps its original authority over planning.

## Which failures reach the agent

| Condition | Handling |
|---|---|
| Invalid camera state, mismatched capture identity or untrusted calibration | Stop before fitting. No model can establish that the pixels are from the intended pose. |
| Visual reader failure with a valid capture | Preserve the failure. A fresh run can request the inventory once more. |
| Invalid object, pixels, assembly, ownership or contact contract | Keep independent verified records where possible. Retain the rejected evidence. Only a validated owner can be fitted. |
| Missing view, bad depth completion or triangulation failure | Keep usable cameras and raw depth where possible. Log the lost observations. |
| Local fit, part budget or association failure | Existing workers and alternate proposals finish. No agent per rejected candidate. |
| Exhausted families, failed material, joins or shell | Wait for ordinary completion and export. A remaining missing mesh is eligible. |
| Stage 02.05 or 03 rejects a correction | An existing mesh remains the result. An inspection flag alone does not request another model call. |
| Preview image failure | Keep numerical evidence and record the missing review image. |
| Object PLY write or read-back failure | Isolate its unverified file and publish its peers. |
| Interrupted numerical stage or failed audit | Keep evidence under `diagnostics/`. Never regenerate existing readable PLYs to evade verification. |
| Recovery fails | Retain the original results and record the cause. No resubmission. |

These are failure categories. The number of rejected candidate tests has no connection to the number of agent calls.

## One-way handoff

1. Read the capture-bound inventory and the final primary object rows. Only IDs without a usable material export and withheld IDs enter the request. A failed visual reader before inventory is the sole reason to request a new inventory. A camera mismatch never authorizes recovery.
2. On fresh runs the reader can return one batch of native-pixel prompts, contours and part or joint annotations. The numerical worker validates the response. A repair cannot change an established material class, opening count, part tree, joint type, owner ID or representation. The reader has no interface for arbitrary code, direct mesh coordinates, camera poses, score weights or global settings. Offline proposal replay skips the model. A reader failure leaves the existing valid evidence available.
3. Preserve original masks. Segment absent observations only. An existing named part plan receives its winning visible masks and metric cells when the primary handoff completed. It uses the ordinary part bank, attachment checks and scorer. A compatible single family may use a contour derived from the observed mask, and a residual owner may try the existing composition solver. The agent can supply an explicit part plan through the validated visual response. Each missing ID gets one construction pass. An unsupported plan or insufficient evidence can still leave an ID without geometry.
4. Save the inferred PLY separately. Read it back, then reproject it with the unchanged peers and full depth ordering in the original views. Check `recovery/scene.json` for the cause, chosen plan, changes, scores and outstanding issues. Its mesh paths are relative to the run folder. Its `planning_ready` is always false.

## Local defaults and limits

The `recovery` section in [parameters.yaml](../wrist_reconstruction/parameters.yaml) controls the branch. An explicit `--no-recovery-agent` disables it. The model and request deadline use the existing semantic settings. Worker budgets and the material grid cap remain in force. There is no recursive agent call or global retry. The model timeout is separate from the duration of the numerical pass.

For annotated openings the repair triangulates the original markers and computes their maximum reprojection discrepancy in pixels. The search tolerance is the larger of the ordinary tolerance and that discrepancy, capped at the ordinary tolerance plus the smallest configured registration margin multiplied by `max_extra_registration_bands`. With no stereo estimate it keeps the default. This changes only the missing owner's aperture search. Final reprojection uses the original uncertainty profile.

If a world-aligned shell exceeds the grid budget, the agent can align the grid with principal axes and transform the result back. It retains the wall resolution and rejects a second over-budget grid before allocation. If an RGB rim estimate collapses a uniform cavity, `allow_resolution_wall` permits one smaller wall based on the configured prior or camera sampling and minimum grid resolution. The selected alternative retains the rejected width in its evidence. Such a wall is inferred. A visible lip alone cannot establish wall and floor dimensions or an unobserved exit hole.

A missing executable, inaccessible input, invalid settings, cancellation, lost process, full disk or failed storage transaction can still prevent an output. A review is never authorization to move the robot.
