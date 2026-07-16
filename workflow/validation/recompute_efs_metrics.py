#!/usr/bin/env python3
"""Recompute global DFT-versus-MLP E/F/S metrics from released arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def error_metrics(reference: np.ndarray, prediction: np.ndarray) -> tuple[float, float]:
    reference = np.asarray(reference, dtype=float).reshape(-1)
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    if reference.shape != prediction.shape:
        raise ValueError(f"shape mismatch: {reference.shape} versus {prediction.shape}")
    mask = np.isfinite(reference) & np.isfinite(prediction)
    if not np.any(mask):
        raise ValueError("no finite pairs")
    error = prediction[mask] - reference[mask]
    return float(np.mean(np.abs(error))), float(np.sqrt(np.mean(error * error)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arrays",
        type=Path,
        nargs="?",
        default=Path("data/validation/efs/efs_arrays.npz"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with np.load(args.arrays) as arrays:
        energy = error_metrics(arrays["dft_energy_eV_atom"], arrays["mlp_energy_eV_atom"])
        force = error_metrics(arrays["dft_force_eV_A"], arrays["mlp_force_eV_A"])
        stress = error_metrics(arrays["dft_stress_eV_A3"], arrays["mlp_stress_eV_A3"])
        result = {
            "n_structures": int(len(arrays["dft_energy_eV_atom"])),
            "n_force_components": int(len(arrays["dft_force_eV_A"])),
            "n_stress_components": int(len(arrays["dft_stress_eV_A3"])),
            "energy_mae_eV_atom": energy[0],
            "energy_rmse_eV_atom": energy[1],
            "force_component_mae_eV_A": force[0],
            "force_component_rmse_eV_A": force[1],
            "stress_component_mae_eV_A3": stress[0],
            "stress_component_rmse_eV_A3": stress[1],
        }
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
