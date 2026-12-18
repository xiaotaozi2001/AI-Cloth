"""Inspect Solver readiness in the target GPU Python environment."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_cloth.solver.backend import describe, checkout
from ai_cloth.solver.reference import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nedo", type=Path, default=checkout())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke", action="store_true", help="Run a short official contact case"
    )
    mode.add_argument(
        "--reference",
        type=Path,
        help="Run the full upstream sphere.yaml into a new directory",
    )
    args = parser.parse_args()
    root = args.nedo.resolve()
    report = describe(root)
    report["stage"] = "environment"
    if not report["issues"] and (args.smoke or args.reference):
        report["stage"] = "sphere" if args.reference else "contact"
        try:
            report.update(run(root, args.reference))
        except Exception as exc:
            report["issues"].append(f"{type(exc).__name__}: {exc}")
    print(json.dumps(report, indent=2))
    return int(bool(report["issues"]))


if __name__ == "__main__":
    sys.exit(main())
