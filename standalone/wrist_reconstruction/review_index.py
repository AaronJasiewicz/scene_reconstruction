"""Publish visual stages in reconstruction order and preserve existing diagnostic links."""
import os

# Producer path, public filename, interpretation. Optional stages keep their number.
VISUALS = (
    ("cross_wrist.png", "01_cross_wrist.png", "Retained camera points reprojected into the original instance masks."),
    ("part_crops.png", "02a_part_crops.png", "Native RGB crops, original part prompts (white) and local MobileSAM masks (green)."),
    ("object_associations.png", "02b_object_associations.png", "Exclusive part assignments projected into the original camera images."),
    ("visible_composition.png", "02c_visible_composition.png", "Visible part composition before scene completion."),
    ("hierarchical_scores.png", "02d_hierarchical_scores.png", "Part, object and scene worker rewards in execution order."),
    ("candidates.png", "02_candidates.png", "Candidate exterior grades against the localized views."),
    ("coverage.png", "02_coverage.png", "Single-fit coverage against the selected stereo pair."),
    ("assembly_candidates.png", "02_parts_candidates.png", "Combined part projections graded against the whole instance."),
    ("compound_depth.png", "02_compound_depth.png", "Compound material against the observed masks, measured depth occlusion and contradicted rays."),
    ("assembly_repair.png", "02_05_assembly_repair.png", "Blocking part before and after repair against its observed outline and opening markers."),
    ("wrists.png", "03_exterior_wrist_fit.png", "Selected exterior projected onto each RGB observation."),
    ("wrap_bridges.png", "03a_local_wrap_bridges.png", "Compare incumbent and CGAL surfaces, local connectors where needed and the selected material."),
    ("scene.png", "04_exterior_scene.png", "Fitted exteriors before construction of cavities."),
    ("meshes.png", "05_exterior_meshes.png", "Individual exterior envelopes before shelling."),
    ("topology/openings.png", "06_openings.png", "Localized opening patches on the camera images."),
    ("topology/sections.png", "07_sections.png", "Sections through the exterior and constructed material."),
    ("topology/contacts.png", "08_contacts.png", "Requested physical contact refinement."),
    ("diagnostic_scene.png", "09_exported_scene.png", "Final scene rendered from the material PLYs read back from disk."),
    ("exported_meshes.png", "10_exported_meshes.png", "Four views of each exported object's material."),
    ("final_wrist_check.png", "11_scene_wrist_check.png", "Reprojection of the exported material with scene-wide depth ordering in each original camera."),
    ("reconstruction_audit.png", "11_reconstruction_audit.png", "Additional inspection of this run."),
)


def write_review_index(root, status):
    lines = ["# Reconstruction review", "", f"Material export status: **{status}**.", "",
             "The [scene manifest](scene.json) links the identified entities to their object records and material meshes.", "",
             "| File in stage order | What it shows |", "|---|---|"]
    for source, name, description in VISUALS:
        old, numbered = root/source, root/name
        if old.is_file() and not old.is_symlink():
            if numbered.exists():
                raise FileExistsError(numbered)
            old.rename(numbered)
        if numbered.is_file():
            if source not in ("scene.png", "meshes.png", "exported_meshes.png") and not old.exists():
                old.symlink_to(os.path.relpath(numbered,old.parent))
            lines.append(f"| [{name}]({name}) | {description} |")
    for alias, final in (("scene.png","09_exported_scene.png"),("meshes.png","10_exported_meshes.png")):
        if (root/final).is_file() and not (root/alias).exists():
            (root/alias).symlink_to(final)
    lines += ["", "[Numerical grades](report.json) · [Material checks](topology/report.json) · [Semantic observations](semantics.json)", ""]
    if (root/"hierarchy/02_05_repair.json").is_file():
        lines += ["[02.05 decisions](hierarchy/02_05_repair.json) · [Local comparison](hierarchy/repair/state.json)", ""]
    if (root/"hierarchy/04_export.json").is_file():
        lines += ["[Input identity](hierarchy/00_input.json) · [Worker evaluations](hierarchy/search.json) · [Verified export](hierarchy/04_export.json) · [Per-camera errors](hierarchy/wrist_check.json)", ""]
    (root/"00_REVIEW.md").write_text("\n".join(lines))
