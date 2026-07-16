#!/usr/bin/env python3
"""Aggregate MatCascade conductivity summaries into CSV and JSON tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = REPO_ROOT / "runs" / "mattersim_300K"
FINAL_MSD_METHOD = "crisp_windowed_multi_origin"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args()


def read_summary(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def quality_flags_text(value: Any) -> str:
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    if value is None:
        return ""
    return str(value)


def flatten(payload: dict[str, Any]) -> dict[str, Any]:
    temps = payload.get("temperature_summaries", [])
    direct_300 = next((row for row in temps if int(row.get("temperature_K", -1)) == 300), {})
    arr = payload.get("arrhenius") or {}
    msd_method = direct_300.get("msd_method")
    valid_direct = msd_method == FINAL_MSD_METHOD
    flags = direct_300.get("msd_quality_flags", [])
    status = "complete"
    if not valid_direct:
        status = "legacy_reanalyze_required"
    elif flags:
        status = "complete_windowed_flagged"
    return {
        "id": payload.get("id"),
        "formula": payload.get("formula"),
        "n_atoms_unit": payload.get("n_atoms_unit"),
        "supercell": "x".join(str(v) for v in payload.get("supercell", [])),
        "n_atoms_supercell": payload.get("n_atoms_supercell"),
        "temperatures_K": " ".join(str(v) for v in payload.get("temperatures_K", [])),
        "source_e_above_hull": payload.get("source_e_above_hull"),
        "source_band_gap_ind": payload.get("source_band_gap_ind"),
        "source_window": payload.get("source_window"),
        "source_shear_modulus": payload.get("source_shear_modulus"),
        "direct_300K_conductivity_mS_cm": direct_300.get("conductivity_mS_per_cm") if valid_direct else None,
        "direct_300K_diffusion_cm2_s": direct_300.get("diffusion_cm2_per_s") if valid_direct else None,
        "direct_300K_msd_r2": direct_300.get("msd_fit_r2") if valid_direct else None,
        "direct_300K_msd_method": msd_method,
        "direct_300K_msd_backend": direct_300.get("msd_backend"),
        "direct_300K_postprocess_status": direct_300.get("postprocess_status"),
        "direct_300K_msd_quality_flags": quality_flags_text(flags),
        "arrhenius_300K_conductivity_mS_cm": arr.get("conductivity_300K_mS_per_cm") if valid_direct else None,
        "activation_energy_eV": arr.get("activation_energy_eV") if valid_direct else None,
        "arrhenius_r2": arr.get("arrhenius_r2") if valid_direct else None,
        "status": status,
    }


def main() -> int:
    args = parse_args()
    csv_path = args.csv or (args.out_root / "conductivity_summary.csv")
    json_path = args.json or (args.out_root / "conductivity_summary.json")
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for material_dir in sorted(p for p in args.out_root.iterdir() if p.is_dir()):
        summary_path = material_dir / "summary.json"
        if summary_path.exists():
            payload = read_summary(summary_path)
            if payload:
                rows.append(flatten(payload))
                continue
        failed_path = material_dir / "failed.json"
        if failed_path.exists():
            payload = read_summary(failed_path) or {}
            failed.append(
                {
                    "id": payload.get("id", material_dir.name),
                    "formula": None,
                    "status": "failed",
                    "error_type": payload.get("error_type"),
                    "error": payload.get("error"),
                }
            )

    rows.sort(key=lambda row: (str(row.get("formula")), str(row.get("id"))))
    fields = [
        "id",
        "formula",
        "n_atoms_unit",
        "supercell",
        "n_atoms_supercell",
        "temperatures_K",
        "source_e_above_hull",
        "source_band_gap_ind",
        "source_window",
        "source_shear_modulus",
        "direct_300K_conductivity_mS_cm",
        "direct_300K_diffusion_cm2_s",
        "direct_300K_msd_r2",
        "direct_300K_msd_method",
        "direct_300K_msd_backend",
        "direct_300K_postprocess_status",
        "direct_300K_msd_quality_flags",
        "arrhenius_300K_conductivity_mS_cm",
        "activation_energy_eV",
        "arrhenius_r2",
        "status",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(
        json.dumps({"n_complete": len(rows), "n_failed": len(failed), "rows": rows, "failed": failed}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    print(f"complete={len(rows)} failed={len(failed)}")
    print(f"csv={csv_path}")
    print(f"json={json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
