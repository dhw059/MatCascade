#!/usr/bin/env python3
"""Build the sanitized GitHub data snapshot from the internal paper8 tree."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping


REPO = Path(__file__).resolve().parents[1]
ABSOLUTE_PATH_FIELDS = {
    "md_source_trajectory",
    "vasp_pbe_source_run",
    "vasp_pbe_source_summary",
    "workdir",
    "path_summary_file",
    "labels",
    "out_dir",
    "checkpoint_path",
    "device",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper8",
        type=Path,
        default=REPO.parent / "paper8",
        help="Internal paper8 project root (defaults to the sibling paper8 directory).",
    )
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument(
        "--efs-source",
        type=Path,
        help="Processed E/F/S package; auto-discovered under manuscripts/SI when omitted.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def dump_csv(rows: Iterable[Mapping[str, Any]], path: Path, fields: list[str] | None = None) -> None:
    materialized = list(rows)
    if fields is None:
        fields = list(materialized[0]) if materialized else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(materialized)


def sanitized(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {
            key: sanitized(value)
            for key, value in payload.items()
            if key not in ABSOLUTE_PATH_FIELDS
        }
    if isinstance(payload, list):
        return [sanitized(value) for value in payload]
    if isinstance(payload, str):
        normalized = payload.replace("\\", "/")
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:/", normalized):
            return "not_distributed"
    return payload


def replace_identifier_token(payload: Any, source_token: str) -> Any:
    """Replace an internal model token in keys and values with a public alias."""
    pattern = re.compile(re.escape(source_token), flags=re.IGNORECASE)
    if isinstance(payload, dict):
        return {
            pattern.sub("mlp", str(key)): replace_identifier_token(value, source_token)
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [replace_identifier_token(value, source_token) for value in payload]
    if isinstance(payload, str):
        return pattern.sub("mlp", payload)
    return payload


def safe_formula(formula: str) -> str:
    return re.sub(r"[^A-Za-z0-9().+-]+", "", formula) or "unknown"


def candidate_csv_rows(records: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    excluded = {"cif", "composition"} | ABSOLUTE_PATH_FIELDS
    preferred = [
        "ids",
        "formula",
        "spg",
        "e_above_hull",
        "e_form",
        "band_gap_ind",
        "vasp_pbe_band_gap_eV",
        "reduction_potential",
        "oxidation_potential",
        "electrochemical_stability_window",
        "bulk_modulus",
        "shear_modulus",
        "conductivity_300K_mS_cm",
        "conductivity_300K_pass_0p1",
        "conductivity_300K_status",
        "conductivity_300K_quality_flags",
        "li_msd_1ns_A2",
        "charge_msd_1ns_A2",
        "md_mean_temperature_K",
    ]
    rows: list[dict[str, Any]] = []
    for material_id, record in records.items():
        row = {"ids": material_id}
        for key in preferred[1:]:
            if key in record and key not in excluded:
                value = record[key]
                row[key] = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
        rows.append(row)
    return rows


def export_cifs(records: Mapping[str, Mapping[str, Any]], target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for material_id, record in records.items():
        cif = record.get("cif")
        if not isinstance(cif, str) or not cif.strip():
            raise ValueError(f"{material_id}: CIF is missing")
        formula = safe_formula(str(record.get("formula", "unknown")))
        (target / f"{material_id}_{formula}.cif").write_text(cif.rstrip() + "\n", encoding="utf-8")


def build_1251_manifest(paper8: Path, repo: Path) -> None:
    source = paper8 / "paper8_ht_screening_workflow/docs/source_files_manifest.csv"
    rows = []
    for row in load_csv(source):
        relative = row["RelativePath"].replace("\\", "/")
        if not relative.lower().startswith("filter_cifs_1251/") or not relative.lower().endswith(".cif"):
            continue
        name = Path(relative).name
        stem = name[:-4]
        material_id, formula = stem.split("_", 1)
        rows.append(
            {
                "ids": material_id,
                "formula": formula,
                "inventory_filename": name,
                "size_bytes": row["Length"],
                "source_last_write_time": row["LastWriteTime"],
            }
        )
    rows.sort(key=lambda row: row["ids"])
    if len(rows) != 1251 or len({row["ids"] for row in rows}) != 1251:
        raise ValueError(f"Expected 1,251 unique inventory records, found {len(rows)}")
    dump_csv(rows, repo / "data/candidates/node_1251_manifest.csv")


def build_candidates(paper8: Path, repo: Path) -> dict[str, dict[str, Any]]:
    source = load_json(paper8 / "filter_124.json")
    records = {material_id: sanitized(record) for material_id, record in source.items()}
    if len(records) != 124:
        raise ValueError(f"Expected 124 candidate records, found {len(records)}")

    passed = {
        material_id: record
        for material_id, record in records.items()
        if float(record["conductivity_300K_mS_cm"]) > 0.1
    }
    failed = {material_id: record for material_id, record in records.items() if material_id not in passed}
    if (len(passed), len(failed)) != (97, 27):
        raise ValueError(f"Expected a 97/27 split, found {len(passed)}/{len(failed)}")

    dump_json(records, repo / "data/candidates/candidates_124.json")
    dump_json(passed, repo / "data/candidates/final_97.json")
    dump_json(failed, repo / "data/candidates/below_threshold_27.json")
    dump_csv(candidate_csv_rows(records), repo / "data/candidates/candidates_124.csv")
    dump_csv(candidate_csv_rows(passed), repo / "data/candidates/final_97.csv")
    dump_csv(candidate_csv_rows(failed), repo / "data/candidates/below_threshold_27.csv")
    export_cifs(records, repo / "data/structures/candidates_124")
    export_cifs(passed, repo / "data/structures/final_97")

    transport = [sanitized(row) for row in load_csv(paper8 / "conductivity124.csv")]
    dump_csv(transport, repo / "data/validation/transport/conductivity124_diagnostics.csv")
    return records


def build_funnel(repo: Path) -> None:
    stages = [
        ("generated_space", 30364908, "Alex/ICSD-derived prototype expansion"),
        ("formation_energy_screen", 5068744, "predicted formation energy < 1 eV/atom"),
        ("static_property_screen", 14596, "Ehull <= 0.1 eV/atom; Li fraction > 0.1; band gap > 2 eV"),
        ("electrochemical_mechanical_screen", 1251, "reduction < 1 V; oxidation > 3 V; availability/cost; KVRH and GVRH < 100 GPa"),
        ("transport_prescreen", 124, "300 K MLP-MD transport pre-screen and trajectory checks"),
        ("final_conductivity_consensus", 97, "conductivity_300K_mS_cm > 0.1"),
    ]
    rows = [
        {"order": index, "stage": stage, "candidate_count": count, "criterion": criterion}
        for index, (stage, count, criterion) in enumerate(stages, start=1)
    ]
    dump_csv(rows, repo / "data/funnel/screening_funnel.csv")
    dump_json({"stages": rows, "final_below_threshold": 27}, repo / "data/funnel/screening_funnel.json")


def clean_tabular(
    source: Path,
    target: Path,
    source_model_token: str | None = None,
) -> None:
    rows = load_csv(source)
    cleaned = []
    for row in rows:
        item = {
            key: sanitized(value)
            for key, value in row.items()
            if key not in ABSOLUTE_PATH_FIELDS
        }
        if source_model_token:
            item = replace_identifier_token(item, source_model_token)
        cleaned.append(item)
    dump_csv(cleaned, target)


def build_bvse(paper8: Path, repo: Path) -> None:
    source = paper8 / "manuscripts/SI/bvse_cross_validation"
    target = repo / "data/validation/bvse"
    clean_tabular(source / "final97_bvse_status_and_results.csv", target / "final97_status_and_results.csv")
    clean_tabular(source / "bvse_3d_conductivity_correlations.csv", target / "conductivity_correlations.csv")
    clean_tabular(source / "bvse_3d_topk_overlap.csv", target / "topk_overlap.csv")
    broad_source = paper8 / "validation/cavd_bvse_book_aligned_final"
    broad_rows = load_csv(broad_source / "book_aligned_path_results_res0.2.csv")
    broad_fields = [key for key in broad_rows[0] if key not in ABSOLUTE_PATH_FIELDS]
    completions = {
        str(row["ids"]): row
        for row in load_json(broad_source / "bvse_only_completions.json")
    }
    for row in broad_rows:
        completion = completions.get(str(row.get("ids")))
        if completion:
            for key, value in completion.items():
                if key in row:
                    row[key] = value
    clean_rows = [
        {key: sanitized(value) for key, value in row.items() if key in broad_fields}
        for row in broad_rows
    ]
    dump_csv(clean_rows, target / "broad_pool_results_123.csv", fields=broad_fields)
    shutil.copy2(
        source / "Figure_S_BVSE_DeepMD_cross_validation.png",
        repo / "figures/validation/bvse_conductivity_cross_validation.png",
    )


def unique_match(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {pattern!r} under {folder}, found {len(matches)}"
        )
    return matches[0]


def discover_efs_source(paper8: Path) -> Path:
    si_root = paper8 / "manuscripts/SI"
    candidates = [
        path
        for path in si_root.iterdir()
        if path.is_dir()
        and len(list(path.glob("*_efs_metrics.json"))) == 1
        and len(list(path.glob("*_efs_arrays.npz"))) == 1
        and len(list(path.glob("*_efs_prediction_manifest.csv"))) == 1
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely discover the processed E/F/S package; "
            "pass --efs-source explicitly"
        )
    return candidates[0]


def build_efs(
    paper8: Path,
    repo: Path,
    efs_source: Path | None = None,
) -> None:
    import numpy as np

    source = efs_source.resolve() if efs_source else discover_efs_source(paper8)
    target = repo / "data/validation/efs"
    metrics_path = unique_match(source, "*_efs_metrics.json")
    source_token = metrics_path.name.removesuffix("_efs_metrics.json")
    metrics = replace_identifier_token(sanitized(load_json(metrics_path)), source_token)
    metrics["model_label"] = "manuscript_transport_mlp"
    dump_json(metrics, target / "metrics.json")
    for source_pattern, target_name in [
        ("*_efs_prediction_manifest.csv", "prediction_manifest.csv"),
        ("*_efs_group_by_level.csv", "group_by_level.csv"),
        ("*_efs_group_by_parent.csv", "group_by_parent.csv"),
        ("*_efs_group_by_strategy.csv", "group_by_strategy.csv"),
    ]:
        clean_tabular(
            unique_match(source, source_pattern),
            target / target_name,
            source_model_token=source_token,
        )

    with np.load(unique_match(source, "*_efs_arrays.npz")) as arrays:
        renamed = {
            replace_identifier_token(key, source_token): arrays[key]
            for key in arrays.files
        }
        np.savez_compressed(target / "efs_arrays.npz", **renamed)

    for path in sorted(source.glob("*.png")):
        name = replace_identifier_token(path.name, source_token)
        shutil.copy2(path, repo / "figures/validation" / name)


def build_figures(paper8: Path, repo: Path) -> None:
    source_main = paper8 / "manuscripts/main"
    target_main = repo / "figures/main"
    if target_main.exists():
        shutil.rmtree(target_main)
    target_main.mkdir(parents=True)
    shutil.copy2(
        source_main / "1.jpg",
        target_main / "Figure_1_hierarchical_screening_framework.jpg",
    )
    for path in sorted(source_main.glob("Figure_[2-8]_*.png")):
        shutil.copy2(path, target_main / path.name)

    reliability_support = source_main / "Figure_1_MP_accuracy_reliability.original_main.png"
    if reliability_support.exists():
        shutil.copy2(
            reliability_support,
            repo / "figures/validation/framework_reliability_benchmark.png",
        )
    for source, name in [
        (paper8 / "manuscripts/SI/Figure_S_final97_Li_MSD_curves.png", "final97_li_msd_curves.png"),
        (paper8 / "manuscripts/SI/Figure_S_final97_jump_network_connectivity.png", "final97_jump_network_connectivity.png"),
    ]:
        shutil.copy2(source, repo / "figures/validation" / name)
    fig8_data = paper8 / "manuscripts/main_source/Fig8_support/Figure_7_Li3BO3_derived_completed_results_data.csv"
    if fig8_data.exists():
        clean_tabular(
            fig8_data,
            repo / "data/validation/transport/li3bo3_derived_results.csv",
        )


def write_checksums(repo: Path) -> None:
    paths = sorted(
        path
        for folder in (repo / "data", repo / "figures")
        for path in folder.rglob("*")
        if path.is_file()
    )
    lines = []
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(repo).as_posix()}")
    (repo / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = arguments()
    paper8 = args.paper8.resolve()
    repo = args.repo.resolve()
    if not (paper8 / "filter_124.json").exists():
        raise FileNotFoundError(f"Not a paper8 project root: {paper8}")
    build_1251_manifest(paper8, repo)
    build_candidates(paper8, repo)
    build_funnel(repo)
    build_bvse(paper8, repo)
    build_efs(paper8, repo, args.efs_source)
    build_figures(paper8, repo)
    write_checksums(repo)
    print(f"Built submission snapshot in {repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
