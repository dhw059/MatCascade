from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import audit_release
from .io import read_json, records_by_id, write_json
from .screening import split_final


def _audit(args: argparse.Namespace) -> int:
    result = audit_release(args.repo)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["ok"] else 1


def _select_final(args: argparse.Namespace) -> int:
    records = records_by_id(read_json(args.input))
    passed, failed = split_final(records, args.threshold, args.field)
    write_json(passed, args.output)
    if args.failed_output:
        write_json(failed, args.failed_output)
    print(f"input={len(records)} pass={len(passed)} fail={len(failed)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="matcascade")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="Verify the frozen submission snapshot")
    audit.add_argument("--repo", type=Path, default=Path.cwd())
    audit.set_defaults(func=_audit)

    final = sub.add_parser("select-final", help="Apply the strict final conductivity rule")
    final.add_argument("input", type=Path)
    final.add_argument("output", type=Path)
    final.add_argument("--failed-output", type=Path)
    final.add_argument("--field", default="conductivity_300K_mS_cm")
    final.add_argument("--threshold", type=float, default=0.1)
    final.set_defaults(func=_select_final)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
