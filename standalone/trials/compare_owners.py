"""Compare physical owners across two published reconstructions of the same capture."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def owners(root):
    scene = read(root / "scene.json")
    material = read(root / "topology/report.json")["objects"]
    verification = root / "hierarchy/wrist_check.json"
    wrists = read(verification) if verification.exists() else {}
    result = {}
    for name, ref, status in scene["entities"]["rows"]:
        row = read(root / ref)
        mesh = row.get("mesh_ref")
        checks = wrists.get(name, {})
        result[name] = dict(
            topology=row["design"], openings=material.get(name, {}).get("through_openings",0),
            groups=row.get("connectivity",{}).get("material_groups"), status=status,
            digest=hashlib.sha256((root / mesh).read_bytes()).hexdigest() if mesh else None,
            iou=[checks.get(side,{}).get("iou") for side in ("left_wrist","right_wrist")],
            conflicts=sum(c.get("free_px",0)+c.get("foreign_px",0) for c in checks.values()) if checks else None)
    return scene, result


def compare(before, after):
    left, old = owners(before)
    right, new = owners(after)
    if (left["task_id"],left["context_id"],left["frame"],left["transforms"]) != (
            right["task_id"],right["context_id"],right["frame"],right["transforms"]):
        raise ValueError("Compare the same capture, coordinate frame and calibration")
    def value(x):
        if x is None:
            return "—"
        return f"{x:.3f}" if isinstance(x,float) else str(x)
    def change(a,b):
        return value(a) if a==b else f"{value(a)} → {value(b)}"
    lines = ["# Per-owner reconstruction comparison", "",
             f"Compared `{before.name}` to `{after.name}` on the same captured scene. "
             "Entries show reference → current. Wrist IoU is measured on the exported material. "
             "Conflicts count free-space and foreign-depth pixels across the two views. A dash means the run did not record that measurement.", "",
             "| Physical owner | Material design | Openings | Connected groups | Left IoU | Right IoU | Conflicts | Same PLY bytes |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for name in dict.fromkeys([*old,*new]):
        a,b = old.get(name,{}),new.get(name,{})
        cells=[name,*(change(a.get(k),b.get(k)) for k in ("topology","openings","groups")),
               *(change(a.get("iou",[None,None])[i],b.get("iou",[None,None])[i]) for i in range(2)),
               change(a.get("conflicts"),b.get("conflicts")),
               ("yes" if a["digest"]==b["digest"] else "no") if a.get("digest") and b.get("digest") else "—"]
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("current",type=Path)
    args=parser.parse_args()
    print(compare(args.reference,args.current),end="")
