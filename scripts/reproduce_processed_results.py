#!/usr/bin/env python3
"""Verify the deterministic paper results reproducible from public artifacts."""

from __future__ import annotations

import csv
import importlib.util
import json
import platform
import sys
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Structure


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from matcascade.audit import audit_release  # noqa: E402


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_bvse_module() -> Any:
    path = ROOT / "workflow/validation/recompute_bvse_statistics.py"
    spec = importlib.util.spec_from_file_location("matcascade_bvse_recompute", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_close(actual: float, expected: float, name: str) -> None:
    if not np.isclose(actual, expected, rtol=1.0e-13, atol=1.0e-15):
        raise AssertionError(f"{name}: recomputed={actual!r}, stored={expected!r}")


def verify_efs() -> dict[str, Any]:
    metrics = json.loads(
        (ROOT / "data/validation/efs/metrics.json").read_text(encoding="utf-8")
    )
    with np.load(ROOT / "data/validation/efs/efs_arrays.npz") as arrays:
        errors = {
            "energy": arrays["mlp_energy_eV_atom"] - arrays["dft_energy_eV_atom"],
            "force_component": arrays["mlp_force_eV_A"] - arrays["dft_force_eV_A"],
            "stress_component": arrays["mlp_stress_eV_A3"] - arrays["dft_stress_eV_A3"],
        }
    result: dict[str, Any] = {}
    metric_keys = {
        "energy": ("energy_mae_eV_atom", "energy_rmse_eV_atom"),
        "force_component": ("force_component_mae_eV_A", "force_component_rmse_eV_A"),
        "stress_component": ("stress_component_mae_eV_A3", "stress_component_rmse_eV_A3"),
    }
    for label, error in errors.items():
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error * error)))
        mae_key, rmse_key = metric_keys[label]
        assert_close(mae, float(metrics[mae_key]), f"{label} MAE")
        assert_close(rmse, float(metrics[rmse_key]), f"{label} RMSE")
        result[f"{label}_mae"] = mae
        result[f"{label}_rmse"] = rmse

    manifest = csv_rows(ROOT / "data/validation/efs/prediction_manifest.csv")
    with np.load(ROOT / "data/validation/efs/efs_arrays.npz") as arrays:
        if sum(int(row["n_atoms"]) * 3 for row in manifest) != len(arrays["dft_force_eV_A"]):
            raise AssertionError("EFS manifest does not reconstruct force-array boundaries")
        if len(manifest) * 6 != len(arrays["dft_stress_eV_A3"]):
            raise AssertionError("EFS manifest does not reconstruct stress-array boundaries")
    result["n_structures"] = len(manifest)
    return result


def verify_bvse() -> dict[str, Any]:
    module = load_bvse_module()
    broad = pd.read_csv(ROOT / "data/validation/bvse/broad_pool_results_123.csv")
    final = pd.read_csv(ROOT / "data/validation/bvse/final97_status_and_results.csv")
    broad_ok = broad[broad["status"].isin(["ok", "bvse_only_ok"])]
    final_ok = final[final["status"].isin(["ok", "bvse_only_ok"])]
    actual_correlations = [
        module.correlation_row(broad_ok, "all_successful_candidates"),
        module.correlation_row(final_ok, "final97_successful_subset"),
    ]
    expected_correlations = csv_rows(
        ROOT / "data/validation/bvse/conductivity_correlations.csv"
    )
    for actual, expected in zip(actual_correlations, expected_correlations, strict=True):
        if actual["cohort"] != expected["cohort"] or actual["n"] != int(expected["n"]):
            raise AssertionError("BVSE correlation cohort/count mismatch")
        for key in (
            "spearman_r",
            "spearman_p",
            "kendall_tau",
            "kendall_p",
            "pearson_r",
            "pearson_p",
        ):
            assert_close(float(actual[key]), float(expected[key]), f"BVSE {actual['cohort']} {key}")

    actual_topk = module.topk_overlap(broad_ok, [5, 10, 20, 30, 40, 50])
    expected_topk = csv_rows(ROOT / "data/validation/bvse/topk_overlap.csv")
    for actual, expected in zip(actual_topk, expected_topk, strict=True):
        if actual["top_k"] != int(expected["top_k"]) or actual["overlap_count"] != int(expected["overlap_count"]):
            raise AssertionError(f"BVSE top-k mismatch at k={actual['top_k']}")
        assert_close(float(actual["overlap_fraction"]), float(expected["overlap_fraction"]), f"BVSE top-{actual['top_k']} fraction")
    return {
        "broad_spearman_r": actual_correlations[0]["spearman_r"],
        "final_spearman_r": actual_correlations[1]["spearman_r"],
        "topk_overlap_counts": {
            str(row["top_k"]): row["overlap_count"] for row in actual_topk
        },
    }


def verify_structures() -> dict[str, int]:
    records = json.loads(
        (ROOT / "data/candidates/candidates_124.json").read_text(encoding="utf-8")
    )
    paths = sorted((ROOT / "data/structures/candidates_124").glob("*.cif"))
    for path in paths:
        material_id = path.name.split("_", 1)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            structure = Structure.from_file(path)
        expected = Composition(records[material_id]["composition"])
        if structure.composition.reduced_composition != expected.reduced_composition:
            raise AssertionError(f"CIF composition mismatch: {material_id}")
    return {"parsed_candidate_cifs": len(paths)}


def main() -> int:
    audit = audit_release(ROOT)
    if not audit["ok"]:
        raise AssertionError(f"release audit failed: {audit['errors']}")
    report = {
        "ok": True,
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scipy": version("scipy"),
            "pymatgen": version("pymatgen"),
        },
        "release_audit": audit["counts"],
        "efs": verify_efs(),
        "bvse": verify_bvse(),
        "structures": verify_structures(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
