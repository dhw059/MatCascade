from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from pymatgen.core import Structure

from workflow_utils import cfg_path, load_config, material_class, read_json, safe_formula_for_filename, write_json


def export_cifs(data: dict, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for mid, entry in data.items():
        formula = safe_formula_for_filename(entry.get("formula", "unknown"))
        cif = entry.get("cif")
        if not cif:
            continue
        (output_dir / f"{mid}_{formula}.cif").write_text(cif, encoding="utf-8")
        n += 1
    return n


def export_matrix(data: dict, output_path: Path) -> None:
    material_ids = list(data.keys())
    matrix = {
        "index": material_ids,
        "columns": [
            "structure",
            "electrochemical_stability_window",
            "band_gap_ind",
            "bulk_modulus",
            "shear_modulus",
        ],
        "data": [],
    }
    for mid in material_ids:
        entry = data[mid]
        structure_dict = None
        if entry.get("cif"):
            structure_dict = Structure.from_str(entry["cif"], fmt="cif").as_dict()
        matrix["data"].append(
            [
                structure_dict,
                entry.get("electrochemical_stability_window"),
                entry.get("band_gap_ind"),
                entry.get("bulk_modulus"),
                entry.get("shear_modulus"),
            ]
        )
    write_json(matrix, output_path)


def final_table(data: dict, conductivity_csv: Path) -> pd.DataFrame:
    cond = pd.read_csv(conductivity_csv)
    rows = []
    for _, crow in cond.iterrows():
        mid = crow["ids"]
        if mid not in data:
            continue
        entry = data[mid]
        formula = entry.get("formula", crow.get("formula", ""))
        rows.append(
            {
                "ID": mid,
                "Composition": formula,
                "Space group": entry.get("spg"),
                "Ehull": entry.get("e_above_hull"),
                "Band gap (eV)": entry.get("band_gap_ind"),
                "Ered": entry.get("reduction_potential"),
                "Eox": entry.get("oxidation_potential"),
                "Bulk modulus (GPa)": entry.get("bulk_modulus"),
                "Shear modulus (GPa)": entry.get("shear_modulus"),
                "temperature": crow.get("temperature"),
                "conductivity_300K": crow.get("conductivity"),
                "class": material_class(formula),
            }
        )
    return pd.DataFrame(rows)


def copy_matching_cifs(source_dir: Path, target_dir: Path, ids: set[str]) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for path in source_dir.glob("*.cif"):
        mid = path.name.split("_", 1)[0]
        if mid in ids:
            shutil.copy2(path, target_dir / path.name)
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Export candidate CIFs, matrix JSON, and final tables.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-json", default=None)
    parser.add_argument("--cif-dir", default=None)
    parser.add_argument("--matrix-json", default=None)
    parser.add_argument("--conductivity-csv", default=None)
    parser.add_argument("--table-xlsx", default=None)
    parser.add_argument("--table-csv", default=None)
    parser.add_argument("--final-ids-from", choices=["none", "current"], default="none")
    args = parser.parse_args()

    cfg = load_config(args.config)
    input_json = Path(args.input_json) if args.input_json else cfg_path(cfg, "filtered_6_elastic")
    data = read_json(input_json)

    cif_dir = Path(args.cif_dir) if args.cif_dir else cfg_path(cfg, "candidate_cifs_1251")
    n_cif = export_cifs(data, cif_dir)
    print(f"exported CIFs: {n_cif} -> {cif_dir}")

    matrix_json = Path(args.matrix_json) if args.matrix_json else cfg_path(cfg, "candidate_matrix_1251")
    export_matrix(data, matrix_json)
    print(f"wrote matrix JSON -> {matrix_json}")

    conductivity_csv = Path(args.conductivity_csv) if args.conductivity_csv else cfg_path(cfg, "final_conductivity_csv")
    if conductivity_csv.exists():
        table = final_table(data, conductivity_csv)
        xlsx = Path(args.table_xlsx) if args.table_xlsx else cfg_path(cfg, "final_filter_xlsx")
        csv = Path(args.table_csv) if args.table_csv else xlsx.with_suffix(".csv")
        table.to_csv(csv, index=False)
        try:
            table.to_excel(xlsx, index=False)
        except Exception as exc:
            print(f"could not write xlsx ({exc}); csv was written")
        print(f"wrote table rows={len(table)} -> {csv}")

        final_json = {mid: data[mid] for mid in table["ID"].tolist() if mid in data}
        write_json(final_json, cfg_path(cfg, "final_filter_json"))
        print(f"wrote final JSON rows={len(final_json)} -> {cfg_path(cfg, 'final_filter_json')}")

        if args.final_ids_from == "current":
            copied = copy_matching_cifs(cif_dir, cfg_path(cfg, "final_cifs"), set(table["ID"].tolist()))
            print(f"copied final CIFs: {copied} -> {cfg_path(cfg, 'final_cifs')}")
    else:
        print(f"skip final table; missing conductivity CSV {conductivity_csv}")


if __name__ == "__main__":
    main()
