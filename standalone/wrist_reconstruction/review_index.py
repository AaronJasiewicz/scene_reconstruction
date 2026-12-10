"""Publish visual stages in reconstruction order and preserve existing diagnostic links."""
import os

# Producer path, public filename, interpretation. Optional stages keep their number.
VISUALS = (
    ("cross_wrist.png", "01_cross_wrist.png", "Retained wrist points reprojected into the original instance masks."),
    ("candidates.png", "02_candidates.png", "Candidate exterior grades against both wrists."),
    ("coverage.png", "02_coverage.png", "Single-fit coverage against the wrist silhouettes."),
    ("assembly_candidates.png", "02_parts_candidates.png", "Combined part projections graded against the whole instance."),
    ("wrists.png", "03_exterior_wrist_fit.png", "Selected exterior projected onto both RGB observations."),
    ("scene.png", "04_exterior_scene.png", "Fitted exteriors before construction of cavities."),
    ("meshes.png", "05_exterior_meshes.png", "Individual exterior envelopes before shelling."),
    ("topology/openings.png", "06_openings.png", "Localized opening patches on the wrist images."),
    ("topology/sections.png", "07_sections.png", "Sections through the exterior and constructed material."),
    ("topology/contacts.png", "08_contacts.png", "Requested physical contact refinement."),
    ("diagnostic_scene.png", "09_exported_scene.png", "Final scene rendered from the material PLYs read back from disk."),
    ("exported_meshes.png", "10_exported_meshes.png", "Four views of each exported object's material."),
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
    (root/"00_REVIEW.md").write_text("\n".join(lines))
