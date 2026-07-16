#!/usr/bin/env python3
"""Generate substituted crystal candidates from user-supplied prototype CIFs.

This is the portable candidate-generation entry point. The submission's
licensed Alexandria/ICSD prototypes are not distributed; users provide their
own prototype directory and a JSON list of chemically allowed substitutions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prototypes", type=Path, help="Directory containing prototype CIF files")
    parser.add_argument(
        "substitutions",
        type=Path,
        help='JSON list such as [{"name":"Na_to_Li","mapping":{"Na":"Li"}}]',
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--ltol", type=float, default=0.2)
    parser.add_argument("--stol", type=float, default=0.3)
    parser.add_argument("--angle-tol", type=float, default=5.0)
    return parser.parse_args()


def stable_id(source: str, rule: str, structure_dict: dict[str, Any]) -> str:
    payload = json.dumps(
        {"source": source, "rule": rule, "structure": structure_dict},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return "gen" + hashlib.sha256(payload).hexdigest()[:16]


def main() -> int:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    args = arguments()
    rules = json.loads(args.substitutions.read_text(encoding="utf-8"))
    if not isinstance(rules, list):
        raise TypeError("substitutions must contain a JSON list")
    matcher = StructureMatcher(ltol=args.ltol, stol=args.stol, angle_tol=args.angle_tol)
    groups: dict[tuple[str, int], list[Structure]] = defaultdict(list)
    records: dict[str, dict[str, Any]] = {}
    generated = duplicates = failed = 0

    for cif_path in sorted(args.prototypes.glob("*.cif")):
        prototype = Structure.from_file(cif_path)
        for index, rule in enumerate(rules):
            name = str(rule.get("name", f"rule_{index:04d}"))
            mapping = rule.get("mapping")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f"{name}: mapping must be a non-empty object")
            if not set(mapping).issubset({str(element) for element in prototype.composition.elements}):
                continue
            candidate = prototype.copy()
            try:
                candidate.replace_species(mapping)
                candidate.sort()
                space_group = int(SpacegroupAnalyzer(candidate, symprec=0.1).get_space_group_number())
            except Exception:
                failed += 1
                continue
            generated += 1
            key = (candidate.composition.reduced_formula, space_group)
            if any(matcher.fit(candidate, previous) for previous in groups[key]):
                duplicates += 1
                continue
            groups[key].append(candidate)
            structure_dict = candidate.as_dict()
            material_id = stable_id(cif_path.name, name, structure_dict)
            records[material_id] = {
                "formula": candidate.composition.reduced_formula,
                "composition": candidate.composition.get_el_amt_dict(),
                "spg": space_group,
                "cif": candidate.to(fmt="cif"),
                "generation_provenance": {
                    "prototype": cif_path.name,
                    "substitution_rule": name,
                    "mapping": mapping,
                },
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"prototypes={len(list(args.prototypes.glob('*.cif')))} "
        f"generated={generated} unique={len(records)} duplicates={duplicates} failed={failed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
