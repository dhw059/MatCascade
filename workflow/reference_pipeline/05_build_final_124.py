from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from workflow_utils import cfg_path, load_config, material_class, read_json, safe_formula_for_filename, write_json


def build_table(data: dict, conductivity_csv: Path) -> pd.DataFrame:
    cond = pd.read_csv(conductivity_csv)
    rows = []
    missing = []
    for _, row in cond.iterrows():
        mid = row["ids"]
        if mid not in data:
            missing.append(mid)
            continue
        entry = data[mid]
        formula = entry.get("formula", row.get("formula", ""))
        rows.append(
            {
                "ID": mid,
                "Composition": formula,
                "Space group": entry.get("spg"),
                "Ehull": entry.get("e_above_hull"),
                "Band gap (eV)": entry.get("band_gap_ind"),
                "Ered": entry.get("reduction_potential"),
                "Eox": entry.get("oxidation_potential"),
                "Electrochemical window (V)": entry.get("electrochemical_stability_window"),
                "Bulk modulus (GPa)": entry.get("bulk_modulus"),
                "Shear modulus (GPa)": entry.get("shear_modulus"),
                "temperature": row.get("temperature"),
                "conductivity_300K": row.get("conductivity"),
                "class": material_class(formula),
            }
        )
    if missing:
        print(f"missing IDs in structural JSON: {len(missing)}")
        print(", ".join(missing[:20]))
    return pd.DataFrame(rows)


def export_final_cifs(data: dict, output_dir: Path, source_cif_dir: Path | None = None) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    if source_cif_dir and source_cif_dir.exists():
        ids = set(data)
        for path in source_cif_dir.glob("*.cif"):
            mid = path.name.split("_", 1)[0]
            if mid in ids:
                shutil.copy2(path, output_dir / path.name)
                n += 1
        if n == len(data):
            return n

    for mid, entry in data.items():
        cif = entry.get("cif")
        if not cif:
            continue
        formula = safe_formula_for_filename(entry.get("formula", "unknown"))
        (output_dir / f"{mid}_{formula}.cif").write_text(cif, encoding="utf-8")
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the final 124-hit dataset from the DFT/DeePMD-aligned conductivity CSV.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--source-json", default=None, help="Defaults to filtered_6, falling back to existing final_filter_json.")
    parser.add_argument("--conductivity-csv", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-xlsx", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--export-cifs", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    conductivity_csv = Path(args.conductivity_csv) if args.conductivity_csv else cfg_path(cfg, "final_conductivity_csv")
    source_json = Path(args.source_json) if args.source_json else cfg_path(cfg, "filtered_6_elastic")
    if not source_json.exists():
        source_json = cfg_path(cfg, "final_filter_json")
    output_json = Path(args.output_json) if args.output_json else cfg_path(cfg, "final_filter_json")
    output_xlsx = Path(args.output_xlsx) if args.output_xlsx else cfg_path(cfg, "final_filter_xlsx")
    output_csv = Path(args.output_csv) if args.output_csv else output_xlsx.with_suffix(".csv")

    data = read_json(source_json)
    cond = pd.read_csv(conductivity_csv)
    ids = cond["ids"].tolist()
    final_data = {mid: data[mid] for mid in ids if mid in data}
    write_json(final_data, output_json)

    table = build_table(data, conductivity_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)
    try:
        table.to_excel(output_xlsx, index=False)
    except Exception as exc:
        print(f"could not write xlsx ({exc}); csv was written")

    print(f"final records: {len(final_data)} -> {output_json}")
    print(f"final table rows: {len(table)} -> {output_csv}")

    if args.export_cifs:
        n = export_final_cifs(final_data, cfg_path(cfg, "final_cifs"), cfg_path(cfg, "candidate_cifs_1251"))
        print(f"final CIFs: {n} -> {cfg_path(cfg, 'final_cifs')}")


if __name__ == "__main__":
    main()
