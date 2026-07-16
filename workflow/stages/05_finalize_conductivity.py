#!/usr/bin/env python3
"""Apply the frozen strict >0.1 mS/cm final-selection rule."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from matcascade.io import read_json, records_by_id, write_json  # noqa: E402
from matcascade.screening import split_final  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("passed", type=Path)
    parser.add_argument("failed", type=Path)
    parser.add_argument("--threshold", type=float, default=0.1)
    args = parser.parse_args()
    passed, failed = split_final(records_by_id(read_json(args.input)), args.threshold)
    write_json(passed, args.passed)
    write_json(failed, args.failed)
    print(f"pass={len(passed)} fail={len(failed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
