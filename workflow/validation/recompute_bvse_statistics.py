#!/usr/bin/env python3
"""Recompute BVSE/conductivity correlations and ranking overlap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr


def correlation_row(frame: pd.DataFrame, cohort: str) -> dict[str, float | int | str]:
    barrier = pd.to_numeric(frame["bvse_3d_eV"], errors="coerce").to_numpy(float)
    conductivity = pd.to_numeric(frame["conductivity_300K_mS_cm"], errors="coerce").to_numpy(float)
    mask = np.isfinite(barrier) & np.isfinite(conductivity) & (conductivity > 0)
    x = barrier[mask]
    y = np.log10(conductivity[mask])
    spearman = spearmanr(x, y)
    kendall = kendalltau(x, y)
    pearson = pearsonr(x, y)
    return {
        "cohort": cohort,
        "n": int(mask.sum()),
        "spearman_r": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "kendall_tau": float(kendall.statistic),
        "kendall_p": float(kendall.pvalue),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
    }


def topk_overlap(frame: pd.DataFrame, ks: list[int]) -> list[dict[str, float | int]]:
    """Compute deterministic ranking overlap with material ID as tie-breaker."""
    high_sigma = frame.sort_values(
        ["conductivity_300K_mS_cm", "ids"],
        ascending=[False, True],
        kind="stable",
    )
    low_barrier = frame.sort_values(
        ["bvse_3d_eV", "ids"],
        ascending=[True, True],
        kind="stable",
    )
    rows: list[dict[str, float | int]] = []
    for k in ks:
        if k > len(frame):
            raise ValueError(f"top-k={k} exceeds cohort size {len(frame)}")
        conductivity_ids = set(high_sigma.head(k)["ids"].astype(str))
        barrier_ids = set(low_barrier.head(k)["ids"].astype(str))
        overlap = len(conductivity_ids & barrier_ids)
        rows.append(
            {
                "top_k": int(k),
                "overlap_count": int(overlap),
                "overlap_fraction": float(overlap / k),
                "random_expectation_fraction": float(k / len(frame)),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--broad",
        type=Path,
        default=Path("data/validation/bvse/broad_pool_results_123.csv"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--final",
        type=Path,
        default=Path("data/validation/bvse/final97_status_and_results.csv"),
    )
    args = parser.parse_args()
    broad = pd.read_csv(args.broad)
    final = pd.read_csv(args.final)
    broad_ok = broad[broad["status"].isin(["ok", "bvse_only_ok"])]
    final_ok = final[final["status"].isin(["ok", "bvse_only_ok"])]
    result = {
        "correlations": [
            correlation_row(broad_ok, "all_successful_candidates"),
            correlation_row(final_ok, "final97_successful_subset"),
        ],
        "topk_overlap": topk_overlap(broad_ok, [5, 10, 20, 30, 40, 50]),
        "final_status_counts": final["status"].value_counts().to_dict(),
    }
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
