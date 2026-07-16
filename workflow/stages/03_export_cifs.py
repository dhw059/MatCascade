#!/usr/bin/env python3
"""Export embedded CIF strings from a candidate JSON."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    records = json.loads(args.input.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for material_id, record in records.items():
        formula = re.sub(r"[^A-Za-z0-9().+-]+", "", str(record.get("formula", "unknown")))
        cif = record.get("cif")
        if not isinstance(cif, str) or not cif.strip():
            raise ValueError(f"{material_id}: missing CIF")
        (args.output_dir / f"{material_id}_{formula}.cif").write_text(cif.rstrip() + "\n", encoding="utf-8")
    print(f"exported={len(records)} directory={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
