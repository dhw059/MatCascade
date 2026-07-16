from __future__ import annotations

import math
from typing import Any

import numpy as np


ELEMENTARY_CHARGE_C = 1.602176634e-19
BOLTZMANN_J_K = 1.380649e-23


def unwrap_positions(positions_A: np.ndarray, cells_A: np.ndarray) -> np.ndarray:
    """Unwrap a periodic trajectory expressed as Cartesian coordinates."""
    positions = np.asarray(positions_A, dtype=float)
    cells = np.asarray(cells_A, dtype=float)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (frames, atoms, 3)")
    if cells.shape != (positions.shape[0], 3, 3):
        raise ValueError("cells must have shape (frames, 3, 3)")
    frac = np.einsum("tni,tij->tnj", positions, np.linalg.inv(cells))
    if len(frac) == 1:
        return positions.copy()
    delta = np.diff(frac, axis=0)
    delta -= np.round(delta)
    unwrapped = np.empty_like(frac)
    unwrapped[0] = frac[0]
    unwrapped[1:] = frac[0] + np.cumsum(delta, axis=0)
    return np.einsum("tni,tij->tnj", unwrapped, cells)


def multi_origin_msd(unwrapped_A: np.ndarray, atom_indices: np.ndarray | list[int], max_lag: int | None = None) -> np.ndarray:
    positions = np.asarray(unwrapped_A, dtype=float)
    indices = np.asarray(atom_indices, dtype=int)
    if len(indices) == 0:
        raise ValueError("atom_indices is empty")
    if max_lag is None:
        max_lag = len(positions) - 1
    max_lag = min(int(max_lag), len(positions) - 1)
    if max_lag < 1:
        raise ValueError("trajectory needs at least two frames")
    selected = positions[:, indices, :]
    out = np.empty(max_lag, dtype=float)
    for lag in range(1, max_lag + 1):
        displacement = selected[lag:] - selected[:-lag]
        out[lag - 1] = np.mean(np.sum(displacement * displacement, axis=-1))
    return out


def linear_fit(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or len(x) != len(y):
        raise ValueError("linear fit requires at least three paired points")
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    ss_res = float(np.sum((y - predicted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else math.nan
    return {"slope": float(slope), "intercept": float(intercept), "r2": r2}


def nernst_einstein_from_msd_slope(
    slope_A2_per_ps: float,
    n_mobile: int,
    volume_A3: float,
    temperature_K: float,
) -> dict[str, Any]:
    """Convert a 3-D MSD slope into self diffusivity and NE conductivity."""
    if n_mobile <= 0 or volume_A3 <= 0 or temperature_K <= 0:
        raise ValueError("n_mobile, volume_A3, and temperature_K must be positive")
    diffusion_A2_ps = max(float(slope_A2_per_ps) / 6.0, 0.0)
    diffusion_m2_s = diffusion_A2_ps * 1.0e-8
    number_density_m3 = n_mobile / (volume_A3 * 1.0e-30)
    sigma_S_m = (
        number_density_m3
        * ELEMENTARY_CHARGE_C**2
        * diffusion_m2_s
        / (BOLTZMANN_J_K * temperature_K)
    )
    return {
        "diffusion_A2_per_ps": diffusion_A2_ps,
        "diffusion_cm2_per_s": diffusion_A2_ps * 1.0e-4,
        "conductivity_S_per_m": float(sigma_S_m),
        "conductivity_mS_per_cm": float(sigma_S_m * 10.0),
    }
