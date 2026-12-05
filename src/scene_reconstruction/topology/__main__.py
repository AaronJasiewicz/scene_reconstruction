"""Reconstruct material topology from a saved exterior fit and matching RGB observations."""
import argparse
from pathlib import Path
from .workflow import shell_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("exterior",type=Path,help="Existing trial with selected.npz and semantics.json")
    parser.add_argument("output",type=Path,help="New material scene directory")
    parser.add_argument("--hypotheses",type=Path,help="Capture-bound topology decisions, overriding saved semantics")
    parser.add_argument("--config",type=Path,help="Topology numerical policy YAML")
    args=parser.parse_args()
    report=shell_scene(args.case,args.exterior,args.output,hypotheses=args.hypotheses,config=args.config)
    for name,entry in report["objects"].items():
        print(f"{name}: {entry['type']} / {entry['geometry']}")
    print(args.output)


if __name__=="__main__":
    main()
