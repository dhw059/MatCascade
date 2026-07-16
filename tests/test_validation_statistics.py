from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def test_bvse_script_reproduces_correlations_and_topk() -> None:
    completed = subprocess.run(
        [sys.executable, "workflow/validation/recompute_bvse_statistics.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    expected_correlations = _csv(ROOT / "data/validation/bvse/conductivity_correlations.csv")
    for actual, expected in zip(result["correlations"], expected_correlations, strict=True):
        assert actual["cohort"] == expected["cohort"]
        assert actual["n"] == int(expected["n"])
        for field in ("spearman_r", "spearman_p", "kendall_tau", "kendall_p", "pearson_r", "pearson_p"):
            assert np.isclose(actual[field], float(expected[field]), rtol=1.0e-13, atol=1.0e-15)

    expected_topk = _csv(ROOT / "data/validation/bvse/topk_overlap.csv")
    for actual, expected in zip(result["topk_overlap"], expected_topk, strict=True):
        assert actual["top_k"] == int(expected["top_k"])
        assert actual["overlap_count"] == int(expected["overlap_count"])
        assert np.isclose(actual["overlap_fraction"], float(expected["overlap_fraction"]))
        assert np.isclose(
            actual["random_expectation_fraction"],
            float(expected["random_expectation_fraction"]),
        )


def test_audit_stage_is_a_working_entry_point() -> None:
    completed = subprocess.run(
        [sys.executable, "workflow/stages/06_audit_validation.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["ok"] is True
