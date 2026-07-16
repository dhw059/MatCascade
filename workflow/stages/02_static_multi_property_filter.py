#!/usr/bin/env python3
"""Apply the manuscript static-property thresholds to a prediction JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from matcascade.io import read_json, records_by_id, write_json  # noqa: E402
from matcascade.screening import StaticThresholds, filter_static  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rejections", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/submission_workflow.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    values = config["thresholds"]
    thresholds = StaticThresholds(
        formation_energy_max_eV_atom=values["formation_energy_max_eV_atom"],
        energy_above_hull_max_eV_atom=values["energy_above_hull_max_eV_atom"],
        li_atomic_fraction_min=values["li_atomic_fraction_min"],
        band_gap_min_eV=values["band_gap_min_eV"],
        reduction_potential_max_V=values["reduction_potential_max_V"],
        oxidation_potential_min_V=values["oxidation_potential_min_V"],
        bulk_modulus_max_GPa=values["bulk_modulus_max_GPa"],
        shear_modulus_max_GPa=values["shear_modulus_max_GPa"],
        excluded_elements=frozenset(config["excluded_elements"]),
    )
    accepted, rejected = filter_static(records_by_id(read_json(args.input)), thresholds)
    write_json(accepted, args.output)
    if args.rejections:
        write_json(rejected, args.rejections)
    print(f"input={len(accepted) + len(rejected)} accepted={len(accepted)} rejected={len(rejected)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
