#!/usr/bin/env python3
"""Stream the first composition-model filter over a JSON-lines prediction file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL records with formation_energy_eV_atom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=1.0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen = kept = 0
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            seen += 1
            record = json.loads(line)
            value = float(record["formation_energy_eV_atom"])
            if value < args.threshold:
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1
    print(f"seen={seen} kept={kept} threshold={args.threshold}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
