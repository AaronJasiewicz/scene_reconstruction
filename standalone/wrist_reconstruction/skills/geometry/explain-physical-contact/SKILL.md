---
name: explain-physical-contact
description: Explain where two reconstructed material surfaces meet when an observed interface, load path or mechanical engagement matters to the task.
metadata:
  tags: [support, surface-contact, occlusion, grasping]
gap:
  exit_conditions:
    skipped: The task needs no contact explanation, or projection and proximity are the only evidence.
    explained: The exported material has the requested separated surface pairs within the configured tolerance and passes the applicable material checks.
    retained: The nominal material is available with the unexplained contact and the reason a correction could not be admitted.
---

## When to use

Select this skill when a decision depends on an existing physical interface, such as lifting something that rests across an opening or separating engaged parts. Identify the observation or mechanical requirement that locates the interface. An overlap in either or both images can occur between objects at different depths. Follow the [geometry guidelines](../Guidelines.md).

## Good practice

1. State which decision changes if the bodies touch. Compare both wrist views, gravity, observed motion if available, and any supplied physical facts. For a stationary object, trace a plausible load path to its support. Check for a separate support, suspension, or a gap seen from the other wrist. Leave the pair unselected when image overlap or closeness is the only cue.
2. Select the subject whose hidden geometry needs explanation and the target whose material is better constrained. Use `supported_by` with `load_bearing` when the target carries the subject. Use `touches` for an observed interface or mechanical engagement that requires contact. Name the supporting surface or localized rim. An enclosed cavity, the liquid level, and the space inside a bounding volume can all be empty of supporting material.
3. Record the physical cue in `observation` and the affected decision in `task_reason`. Request the fewest independent sites the evidence supports. One supported object can rest at a single site or over a patch. A rigid object bridging two distinct edges can justify two separated sites when its span and support arrangement require both. A site represents a possible contact patch; its exact point can remain hidden.
4. Test the hypothesis against the saved meshes. Inspect the nearest point on each material and their gap. Keep a correction only when the surface observations, silhouette and nonpenetration checks admit it. If the gap persists, carry it forward with the fixed-reference assumption and the failed check. A rejected proposal is diagnostic.

## Tools

- [refine_contact.py](tools/refine_contact.py) reads the original calibrated case, a completed nominal reconstruction and a capture-bound decision containing the selected subject, target, region, physical basis and observation. It returns per-subject outcomes and writes the admitted material, paired sites in scene metres, gaps in millimetres and matching views to a new directory. Empty or projection-only selections skip the solve and write no output. Astra can select pairs in its existing scene read with `--infer-contacts`. A saved decision can select them during reconstruction with `--relations`. Record each target point and its nearest subject point in the same scene frame.

## Boundaries

The semantic caller owns the physical premise. The tool tests whether modeled material can explain it. Separated point pairs within tolerance describe possible contact; load distribution, friction and stability remain unmeasured. Support normals use the configured gravity direction. Each solve holds its reference material fixed. Consistency with the observations can therefore fail because either object's geometry or their relative registration is inaccurate.
