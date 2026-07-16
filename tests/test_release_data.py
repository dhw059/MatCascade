from __future__ import annotations

from pathlib import Path

import json
import csv

import numpy as np

from matcascade.audit import audit_release


def test_frozen_release_snapshot() -> None:
    root = Path(__file__).resolve().parents[1]
    result = audit_release(root)
    assert result["ok"], result["errors"]
    assert result["counts"]["final_pass"] == 97
    assert result["counts"]["final_fail"] == 27


def test_released_efs_arrays_reproduce_metrics() -> None:
    root = Path(__file__).resolve().parents[1]
    metrics = json.loads((root / "data/validation/efs/metrics.json").read_text(encoding="utf-8"))
    with np.load(root / "data/validation/efs/efs_arrays.npz") as arrays:
        energy_error = arrays["mlp_energy_eV_atom"] - arrays["dft_energy_eV_atom"]
        force_error = arrays["mlp_force_eV_A"] - arrays["dft_force_eV_A"]
        stress_error = arrays["mlp_stress_eV_A3"] - arrays["dft_stress_eV_A3"]
    assert len(energy_error) == 916
    assert np.isclose(np.mean(np.abs(energy_error)), metrics["energy_mae_eV_atom"])
    assert np.isclose(np.sqrt(np.mean(energy_error**2)), metrics["energy_rmse_eV_atom"])
    assert np.isclose(np.mean(np.abs(force_error)), metrics["force_component_mae_eV_A"])
    assert np.isclose(np.sqrt(np.mean(force_error**2)), metrics["force_component_rmse_eV_A"])
    assert np.isclose(np.mean(np.abs(stress_error)), metrics["stress_component_mae_eV_A3"])
    assert np.isclose(np.sqrt(np.mean(stress_error**2)), metrics["stress_component_rmse_eV_A3"])


def test_efs_manifest_reconstructs_component_boundaries() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "data/validation/efs/prediction_manifest.csv").open(
        newline="", encoding="utf-8-sig"
    ) as handle:
        rows = list(csv.DictReader(handle))
    with np.load(root / "data/validation/efs/efs_arrays.npz") as arrays:
        assert sum(int(row["n_atoms"]) * 3 for row in rows) == len(arrays["dft_force_eV_A"])
        assert len(rows) * 6 == len(arrays["dft_stress_eV_A3"])
        energy_error = arrays["mlp_energy_eV_atom"] - arrays["dft_energy_eV_atom"]
    stored_error = np.asarray([float(row["energy_error_eV_atom"]) for row in rows])
    assert np.allclose(energy_error, stored_error, rtol=0.0, atol=1.0e-14)


def test_candidate_csv_and_json_are_order_aligned() -> None:
    root = Path(__file__).resolve().parents[1]
    for stem in ("candidates_124", "final_97", "below_threshold_27"):
        records = json.loads((root / f"data/candidates/{stem}.json").read_text(encoding="utf-8"))
        with (root / f"data/candidates/{stem}.csv").open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        assert list(records) == [row["ids"] for row in rows]
        assert [record["formula"] for record in records.values()] == [row["formula"] for row in rows]
