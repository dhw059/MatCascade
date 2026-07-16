from __future__ import annotations

import argparse
import bz2
import glob
import json
from pathlib import Path

from pymatgen.core import Structure
from tqdm import tqdm

from workflow_utils import is_single_element_formula, load_config, write_json


def extract_record(raw_entry: dict) -> tuple[str, dict] | None:
    data = raw_entry.get("data", {})
    material_id = data.get("mat_id")
    formula = data.get("formula")
    if not material_id or not formula:
        return None

    structure = Structure.from_dict(raw_entry["structure"])
    record = {
        "energy_total": data.get("energy_total"),
        "cif": structure.to(fmt="cif"),
        "e_above_hull": data.get("e_above_hull"),
        "spg": data.get("spg"),
        "band_gap_ind": data.get("band_gap_ind"),
        "band_gap_dir": data.get("band_gap_dir"),
        "correction": raw_entry.get("correction"),
        "formula": formula,
        "total_mag": data.get("total_mag"),
        "dos_ef": data.get("dos_ef"),
        "energy_corrected": data.get("energy_corrected"),
        "e_form": data.get("e_form"),
        "composition": raw_entry.get("composition", {}),
    }
    return material_id, record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Alexandria-PBE records and optionally apply the first hull filter."
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--chunks", default=None, help="Glob for Alexandria .json.bz2 chunks.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--all-records", action="store_true", help="Keep all records instead of applying the hull filter.")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--json-indent", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    thresholds = cfg["thresholds"]
    chunk_glob = args.chunks or cfg["alexandria_chunk_glob"]
    chunks = sorted(glob.glob(chunk_glob))
    if args.max_chunks is not None:
        chunks = chunks[: args.max_chunks]
    if not chunks:
        raise FileNotFoundError(f"No Alexandria chunks matched: {chunk_glob}")

    if args.output:
        output_path = Path(args.output)
    else:
        filename = cfg["files"]["all_extracted"] if args.all_records else cfg["files"]["filtered_1_hull"]
        output_path = Path(cfg["outputs_root"]) / filename

    kept: dict[str, dict] = {}
    processed = 0
    skipped = 0
    ehull_max = thresholds["energy_above_hull_max_eV_atom"]

    for chunk in chunks:
        with bz2.open(chunk, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        for raw_entry in tqdm(data.get("entries", []), desc=Path(chunk).name):
            processed += 1
            try:
                extracted = extract_record(raw_entry)
                if extracted is None:
                    skipped += 1
                    continue
                material_id, record = extracted
                if not args.all_records:
                    ehull = record.get("e_above_hull")
                    formula = record.get("formula", "")
                    if ehull is None or ehull > ehull_max or is_single_element_formula(formula):
                        continue
                kept[material_id] = record
            except Exception as exc:
                skipped += 1
                print(f"Skipping entry in {chunk}: {exc}")

    write_json(kept, output_path, indent=args.json_indent)
    print(f"processed={processed} kept={len(kept)} skipped={skipped}")
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
