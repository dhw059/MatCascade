#!/usr/bin/env python3
"""Run MatterSim MD and Li-ion conductivity post-processing for candidates."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms, units
from ase.io import Trajectory, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


REPO_ROOT = Path(__file__).resolve().parents[2]
CRISP_ROOT = Path(os.environ.get("CRISP_ROOT", REPO_ROOT / "external" / "CRISP"))
DEFAULT_FILTER_JSON = REPO_ROOT / "data" / "candidates" / "candidates_124.json"
DEFAULT_OUT_ROOT = REPO_ROOT / "runs" / "mattersim_300K"
DEFAULT_MATTERSIM_CKPT = Path(
    os.environ.get(
        "MATTERSIM_CHECKPOINT",
        REPO_ROOT / "checkpoints" / "mattersim-v1.0.0-5M.pth",
    )
)

ELEMENTARY_CHARGE_C = 1.602176634e-19
BOLTZMANN_J_K = 1.380649e-23
BOLTZMANN_EV_K = 8.617333262145e-5
_CRISP_MSD_CACHE: dict[Path, Any] = {}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class MDTrace:
    steps: list[int]
    positions: list[np.ndarray]
    cells: list[np.ndarray]
    potential_energies: list[float]
    kinetic_energies: list[float]
    temperatures: list[float]


class Recorder:
    def __init__(self, atoms: Any, trace: MDTrace) -> None:
        self.atoms = atoms
        self.trace = trace
        self.dyn: Any = None

    def __call__(self) -> None:
        self.trace.steps.append(int(self.dyn.nsteps))
        self.trace.positions.append(np.array(self.atoms.get_positions(), dtype=float))
        self.trace.cells.append(np.array(self.atoms.get_cell().array, dtype=float))
        try:
            epot = float(self.atoms.get_potential_energy())
        except Exception:
            epot = float("nan")
        ekin = float(self.atoms.get_kinetic_energy())
        self.trace.potential_energies.append(epot)
        self.trace.kinetic_energies.append(ekin)
        self.trace.temperatures.append(float(self.atoms.get_temperature()))


def write_trace_arrays(
    out_dir: Path,
    symbols: np.ndarray,
    trace: MDTrace,
    timestep_fs: float,
    filename: str,
) -> Path:
    recorded_steps = np.asarray(trace.steps, dtype=int)
    if len(recorded_steps) == 0:
        raise RuntimeError("No MD frames were recorded")
    times_fs = recorded_steps.astype(float) * float(timestep_fs)
    path = out_dir / filename
    tmp_path = out_dir / f".{filename}.tmp"
    with tmp_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            steps=recorded_steps,
            time_fs=times_fs,
            positions_A=np.asarray(trace.positions, dtype=float),
            cells_A=np.asarray(trace.cells, dtype=float),
            symbols=symbols,
            potential_energy_eV=np.asarray(trace.potential_energies, dtype=float),
            kinetic_energy_eV=np.asarray(trace.kinetic_energies, dtype=float),
            temperature_K=np.asarray(trace.temperatures, dtype=float),
            partial=filename != "trajectory_arrays.npz",
        )
    tmp_path.replace(path)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter-json", type=Path, default=DEFAULT_FILTER_JSON)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--ids", nargs="*", help="Material ids to run. Defaults to all ids in the filter JSON.")
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--mobile-element", default="Li")
    parser.add_argument("--temperatures", type=int, nargs="+", default=[300])
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument(
        "--steps-by-temperature",
        default="",
        help='Optional JSON mapping such as {"300":1000000,"400":1000000,"600":50000}.',
    )
    parser.add_argument("--timestep-fs", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--min-atoms", type=int, default=512)
    parser.add_argument("--max-replication", type=int, default=8)
    parser.add_argument("--fit-start-fraction", type=float, default=0.30)
    parser.add_argument("--fit-stop-fraction", type=float, default=0.80)
    parser.add_argument(
        "--msd-method",
        choices=["crisp-windowed", "windowed"],
        default="crisp-windowed",
        help="MSD post-processing method. Only CRISP-style windowed multi-origin MSD is allowed.",
    )
    parser.add_argument("--windowed-fit-start-ps", type=float, default=50.0)
    parser.add_argument("--windowed-fit-stop-ps", type=float, default=500.0)
    parser.add_argument("--windowed-max-lag-ps", type=float, default=500.0)
    parser.add_argument("--crisp-root", type=Path, default=CRISP_ROOT)
    parser.add_argument("--crisp-n-jobs", type=int, default=1)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda:0"))
    parser.add_argument("--matterism-checkpoint", "--mattersim-checkpoint", dest="mattersim_checkpoint", type=Path, default=DEFAULT_MATTERSIM_CKPT)
    parser.add_argument("--friction", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--force", action="store_true", help="Recompute even if summary.json exists.")
    parser.add_argument("--allow-failures", action="store_true", help="Return success when some materials fail.")
    parser.add_argument("--write-trajectory", action="store_true", help="Also write ASE .traj files.")
    parser.add_argument(
        "--checkpoint-interval-frames",
        type=int,
        default=25,
        help="Write trajectory_arrays.partial.npz and latest.xyz every N recorded frames; 0 disables checkpointing.",
    )
    return parser.parse_args()


def load_calculator(checkpoint: Path, device: str) -> Any:
    from mattersim.forcefield import MatterSimCalculator

    if not checkpoint.exists():
        raise FileNotFoundError(f"MatterSim checkpoint not found: {checkpoint}")
    return MatterSimCalculator(load_path=str(checkpoint), device=device)


def load_entries(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict in {path}, got {type(payload).__name__}")
    return payload


def select_ids(entries: dict[str, dict[str, Any]], args: argparse.Namespace) -> list[str]:
    ids = list(entries)
    if args.ids:
        missing = [mid for mid in args.ids if mid not in entries]
        if missing:
            raise KeyError(f"Unknown ids: {missing[:10]}")
        ids = list(args.ids)
    start = 0 if args.start_index is None else args.start_index
    end = len(ids) - 1 if args.end_index is None else args.end_index
    if start < 0 or end < start:
        raise ValueError(f"Invalid index range: start={start}, end={end}")
    return ids[start : end + 1]


def structure_from_entry(entry: dict[str, Any]) -> Structure:
    cif = entry.get("cif")
    if not isinstance(cif, str) or not cif.strip():
        raise ValueError("Entry does not contain a non-empty CIF string")
    return Structure.from_str(cif, fmt="cif")


def choose_supercell(structure: Structure, min_atoms: int, max_rep: int) -> tuple[int, int, int]:
    n0 = len(structure)
    if n0 >= min_atoms:
        return (1, 1, 1)
    best: tuple[int, int, int] | None = None
    best_key: tuple[int, int, int] | None = None
    lengths = np.array(structure.lattice.abc, dtype=float)
    for a in range(1, max_rep + 1):
        for b in range(1, max_rep + 1):
            for c in range(1, max_rep + 1):
                natoms = n0 * a * b * c
                if natoms < min_atoms:
                    continue
                scaled = lengths * np.array([a, b, c], dtype=float)
                anisotropy = int(round(1000 * float(scaled.max() / max(scaled.min(), 1.0e-12))))
                key = (natoms, anisotropy, a + b + c)
                if best_key is None or key < best_key:
                    best = (a, b, c)
                    best_key = key
    if best is None:
        return (max_rep, max_rep, max_rep)
    return best


def make_atoms(structure: Structure, min_atoms: int, max_replication: int) -> tuple[Any, tuple[int, int, int]]:
    work = structure.copy()
    reps = choose_supercell(work, min_atoms=min_atoms, max_rep=max_replication)
    work.make_supercell(reps)
    atoms = AseAtomsAdaptor.get_atoms(work)
    atoms.pbc = True
    return atoms, reps


def unwrap_positions(positions: np.ndarray, cells: np.ndarray) -> np.ndarray:
    if len(positions) == 0:
        return positions
    inv_cells = np.linalg.inv(cells)
    frac = np.einsum("tni,tij->tnj", positions, inv_cells)
    if len(frac) == 1:
        return positions.copy()
    dfrac = np.diff(frac, axis=0)
    dfrac -= np.round(dfrac)
    unwrapped_frac = np.empty_like(frac)
    unwrapped_frac[0] = frac[0]
    unwrapped_frac[1:] = frac[0] + np.cumsum(dfrac, axis=0)
    return np.einsum("tni,tij->tnj", unwrapped_frac, cells)


def linear_msd_fit(times_fs: np.ndarray, msd: np.ndarray) -> dict[str, Any]:
    slope, intercept = np.polyfit(times_fs, msd, 1)
    pred = slope * times_fs + intercept
    ss_res = float(np.sum((msd - pred) ** 2))
    ss_tot = float(np.sum((msd - np.mean(msd)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"msd_slope_A2_per_fs": float(slope), "msd_intercept_A2": float(intercept), "msd_fit_r2": r2}


def conductivity_from_slope(slope_a2_per_fs: float, n_mobile: int, volume_a3: float, temperature: float) -> dict[str, Any]:
    diffusion_a2_fs = float(slope_a2_per_fs / 6.0)
    diffusion_m2_s = max(diffusion_a2_fs, 0.0) * 1.0e-5
    mobile_density_m3 = float(n_mobile / (volume_a3 * 1.0e-30))
    sigma_s_m = mobile_density_m3 * ELEMENTARY_CHARGE_C**2 * diffusion_m2_s / (BOLTZMANN_J_K * temperature)
    return {
        "diffusion_A2_per_fs": diffusion_a2_fs,
        "diffusion_cm2_per_s": max(diffusion_a2_fs, 0.0) * 0.1,
        "conductivity_S_per_m": float(sigma_s_m),
        "conductivity_mS_per_cm": float(sigma_s_m * 10.0),
    }


def load_crisp_msd_module(crisp_root: Path) -> Any:
    msd_path = crisp_root / "CRISP" / "data_analysis" / "msd.py"
    if not msd_path.exists():
        raise FileNotFoundError(f"CRISP msd.py not found: {msd_path}")
    cache_key = msd_path.resolve()
    if cache_key in _CRISP_MSD_CACHE:
        return _CRISP_MSD_CACHE[cache_key]

    spec = importlib.util.spec_from_file_location("matcascade_crisp_msd", msd_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load CRISP msd.py from {msd_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _CRISP_MSD_CACHE[cache_key] = module
    return module


def crisp_windowed_msd(
    *,
    unwrapped: np.ndarray,
    cells: np.ndarray,
    symbols: np.ndarray,
    mobile: np.ndarray,
    dt_fs: float,
    max_lag_frames: int,
    crisp_root: Path,
    crisp_n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    max_lag = min(max(1, int(max_lag_frames)), len(unwrapped) - 1)
    lag_times_fs = [float(lag * dt_fs) for lag in range(1, max_lag + 1)]
    frames = [
        Atoms(symbols=symbols.tolist(), positions=np.array(pos, copy=True), cell=cell, pbc=True)
        for pos, cell in zip(unwrapped, cells, strict=True)
    ]
    crisp_msd = load_crisp_msd_module(crisp_root)
    msd_values, msd_times_fs = crisp_msd.calculate_msd_windowed(
        traj=frames,
        timestep=float(dt_fs) * units.fs,
        atom_indices=mobile.tolist(),
        ignore_n_images=0,
        n_jobs=int(crisp_n_jobs),
        msd_direction=False,
        lag_times_fs=lag_times_fs,
    )
    return np.asarray(msd_times_fs, dtype=float), np.asarray(msd_values, dtype=float)


def choose_fit_mask(
    times_fs: np.ndarray,
    *,
    start_ps: float,
    stop_ps: float,
    start_fraction: float,
    stop_fraction: float,
) -> tuple[np.ndarray, float, float]:
    tmax = float(times_fs[-1])
    start = float(start_ps) * 1000.0
    stop = min(float(stop_ps) * 1000.0, tmax)
    mask = (times_fs >= start) & (times_fs <= stop)
    if int(mask.sum()) >= 3:
        return mask, start, stop

    # Short smoke tests cannot reach the production 50-500 ps window.
    start = max(0.0, min(1.0, start_fraction)) * tmax
    stop = max(start_fraction, min(1.0, stop_fraction)) * tmax
    mask = (times_fs >= start) & (times_fs <= stop)
    if int(mask.sum()) < 3:
        mask = np.arange(len(times_fs)) >= max(0, len(times_fs) // 2)
        start = float(times_fs[mask][0])
        stop = float(times_fs[mask][-1])
    return mask, start, stop


def loglog_msd_beta_fit(times_fs: np.ndarray, msd: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    valid = mask & np.isfinite(times_fs) & np.isfinite(msd) & (times_fs > 0.0) & (msd > 0.0)
    if int(valid.sum()) < 3:
        return {"msd_beta": None, "msd_beta_r2": None, "msd_beta_fit_points": int(valid.sum())}
    x = np.log(times_fs[valid])
    y = np.log(msd[valid])
    beta, intercept = np.polyfit(x, y, 1)
    pred = beta * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {
        "msd_beta": float(beta),
        "msd_beta_intercept": float(intercept),
        "msd_beta_r2": r2,
        "msd_beta_fit_points": int(valid.sum()),
    }


def msd_quality_flags(windowed_msd: np.ndarray, windowed_fit: dict[str, Any], beta_fit: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if float(np.nanmax(windowed_msd)) < 0.3:
        flags.append("very_small_li_displacement")
    if len(windowed_msd) >= 500 and windowed_msd[499] > 0:
        growth_ratio = float((windowed_msd[499] - windowed_msd[299]) / windowed_msd[499])
        if growth_ratio < 0.15:
            flags.append("windowed_msd_plateau_like")
    if float(windowed_fit.get("msd_fit_r2", 0.0)) < 0.7:
        flags.append("windowed_primary_low_r2")
    if float(windowed_fit.get("msd_slope_A2_per_fs", 0.0)) <= 0:
        flags.append("windowed_primary_nonpositive_slope")
    beta = beta_fit.get("msd_beta")
    if beta is not None and math.isfinite(float(beta)):
        if float(beta) < 0.8:
            flags.append("windowed_beta_subdiffusive")
        elif float(beta) > 1.2:
            flags.append("windowed_beta_superdiffusive")
    return flags


def fit_msd(
    times_fs: np.ndarray,
    positions: np.ndarray,
    cells: np.ndarray,
    symbols: np.ndarray,
    mobile_element: str,
    temperature: float,
    start_fraction: float,
    stop_fraction: float,
    msd_method: str,
    windowed_fit_start_ps: float,
    windowed_fit_stop_ps: float,
    windowed_max_lag_ps: float,
    crisp_root: Path,
    crisp_n_jobs: int,
) -> dict[str, Any]:
    if msd_method not in {"crisp-windowed", "windowed"}:
        raise ValueError(f"Unsupported MSD method: {msd_method}")
    mobile = np.flatnonzero(symbols == mobile_element)
    if len(mobile) == 0:
        raise ValueError(f"No {mobile_element} atoms found")
    if len(times_fs) < 3:
        raise ValueError("Need at least three recorded frames for MSD fitting")

    unwrapped = unwrap_positions(positions, cells)
    rel_time = times_fs - times_fs[0]
    tmax = float(rel_time[-1])
    if tmax <= 0:
        raise ValueError("Recorded trajectory has zero time span")
    dt_fs = float(np.median(np.diff(rel_time)))
    if dt_fs <= 0:
        raise ValueError("Recorded trajectory has non-positive frame spacing")

    volume_a3 = float(abs(np.linalg.det(cells[0])))
    max_lag_frames = int(round(float(windowed_max_lag_ps) * 1000.0 / dt_fs))
    lag_time_fs, msd = crisp_windowed_msd(
        unwrapped=unwrapped,
        cells=cells,
        symbols=symbols,
        mobile=mobile,
        dt_fs=dt_fs,
        max_lag_frames=max_lag_frames,
        crisp_root=crisp_root,
        crisp_n_jobs=crisp_n_jobs,
    )
    mask, start, stop = choose_fit_mask(
        lag_time_fs,
        start_ps=windowed_fit_start_ps,
        stop_ps=windowed_fit_stop_ps,
        start_fraction=start_fraction,
        stop_fraction=stop_fraction,
    )
    fit = linear_msd_fit(lag_time_fs[mask], msd[mask])
    beta_fit = loglog_msd_beta_fit(lag_time_fs, msd, mask)
    cond = conductivity_from_slope(fit["msd_slope_A2_per_fs"], int(len(mobile)), volume_a3, temperature)

    return {
        "msd_method": "crisp_windowed_multi_origin",
        "msd_backend": "CRISP.data_analysis.msd.calculate_msd_windowed",
        "msd_position_preprocessing": "pbc_unwrapped_before_crisp_windowed",
        "crisp_root": str(crisp_root),
        "crisp_n_jobs": int(crisp_n_jobs),
        "mobile_element": mobile_element,
        "n_mobile": int(len(mobile)),
        "volume_A3": volume_a3,
        "fit_start_fs": float(start),
        "fit_stop_fs": float(stop),
        "fit_points": int(mask.sum()),
        "windowed_max_lag_ps": float(lag_time_fs[-1] / 1000.0),
        "windowed_fit_start_ps": float(start / 1000.0),
        "windowed_fit_stop_ps": float(stop / 1000.0),
        **fit,
        **beta_fit,
        **cond,
        "time_fs": lag_time_fs.tolist(),
        "msd_A2": msd.tolist(),
        "msd_quality_flags": msd_quality_flags(msd, fit, beta_fit),
    }


def steps_for_temperature(args: argparse.Namespace, temperature: int) -> int:
    if not args.steps_by_temperature:
        return int(args.steps)
    mapping = json.loads(args.steps_by_temperature)
    value = mapping.get(str(temperature), mapping.get(int(temperature), args.steps))
    return int(value)


def run_temperature(
    *,
    atoms_in: Any,
    calc: Any,
    out_dir: Path,
    temperature: int,
    steps: int,
    timestep_fs: float,
    log_interval: int,
    friction: float,
    seed: int,
    mobile_element: str,
    fit_start_fraction: float,
    fit_stop_fraction: float,
    msd_method: str,
    windowed_fit_start_ps: float,
    windowed_fit_stop_ps: float,
    windowed_max_lag_ps: float,
    crisp_root: Path,
    crisp_n_jobs: int,
    write_trajectory: bool,
    checkpoint_interval_frames: int,
) -> dict[str, Any]:
    if getattr(calc, "_matcascade_md_engine", "") == "torchsim":
        return run_temperature_torchsim(
            atoms_in=atoms_in,
            model=calc,
            out_dir=out_dir,
            temperature=temperature,
            steps=steps,
            timestep_fs=timestep_fs,
            log_interval=log_interval,
            friction=friction,
            seed=seed,
            mobile_element=mobile_element,
            fit_start_fraction=fit_start_fraction,
            fit_stop_fraction=fit_stop_fraction,
            msd_method=msd_method,
            windowed_fit_start_ps=windowed_fit_start_ps,
            windowed_fit_stop_ps=windowed_fit_stop_ps,
            windowed_max_lag_ps=windowed_max_lag_ps,
            crisp_root=crisp_root,
            crisp_n_jobs=crisp_n_jobs,
            write_trajectory=write_trajectory,
            checkpoint_interval_frames=checkpoint_interval_frames,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    atoms = atoms_in.copy()
    symbols = np.array(atoms.get_chemical_symbols())
    atoms.calc = calc
    rng = np.random.default_rng(seed + int(temperature))
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)
    Stationary(atoms)
    ZeroRotation(atoms)

    interval = max(1, min(int(log_interval), int(steps)))
    trace = MDTrace([], [], [], [], [], [])
    recorder = Recorder(atoms, trace)
    dyn = Langevin(
        atoms,
        timestep_fs * units.fs,
        temperature_K=temperature,
        friction=friction,
        logfile=str(out_dir / "md.log"),
        loginterval=interval,
        rng=rng,
    )
    recorder.dyn = dyn  # type: ignore[attr-defined]
    dyn.attach(recorder, interval=interval)

    checkpoint_frames = int(checkpoint_interval_frames)
    if checkpoint_frames > 0:
        def checkpoint() -> None:
            if len(trace.steps) == 0 or len(trace.steps) % checkpoint_frames != 0:
                return
            write_trace_arrays(out_dir, symbols, trace, timestep_fs, "trajectory_arrays.partial.npz")
            write(out_dir / "latest.xyz", atoms)

        dyn.attach(checkpoint, interval=interval)

    traj = None
    if write_trajectory:
        traj = Trajectory(str(out_dir / "md.traj"), "w", atoms)
        dyn.attach(traj.write, interval=interval)

    dyn.run(int(steps))
    if traj is not None:
        traj.close()

    positions = np.asarray(trace.positions, dtype=float)
    cells = np.asarray(trace.cells, dtype=float)
    recorded_steps = np.asarray(trace.steps, dtype=int)
    times_fs = recorded_steps.astype(float) * float(timestep_fs)
    if len(recorded_steps) == 0:
        raise RuntimeError("No MD frames were recorded")

    write_trace_arrays(out_dir, symbols, trace, timestep_fs, "trajectory_arrays.npz")
    write(out_dir / "final.xyz", atoms)

    fit = fit_msd(
        times_fs=times_fs,
        positions=positions,
        cells=cells,
        symbols=symbols,
        mobile_element=mobile_element,
        temperature=float(temperature),
        start_fraction=fit_start_fraction,
        stop_fraction=fit_stop_fraction,
        msd_method=msd_method,
        windowed_fit_start_ps=windowed_fit_start_ps,
        windowed_fit_stop_ps=windowed_fit_stop_ps,
        windowed_max_lag_ps=windowed_max_lag_ps,
        crisp_root=crisp_root,
        crisp_n_jobs=crisp_n_jobs,
    )
    summary = {
        "temperature_K": int(temperature),
        "steps": int(steps),
        "timestep_fs": float(timestep_fs),
        "log_interval": int(interval),
        "n_frames": int(len(recorded_steps)),
        "mean_temperature_K": float(np.nanmean(np.asarray(trace.temperatures, dtype=float))),
        "mean_potential_energy_eV": float(np.nanmean(np.asarray(trace.potential_energies, dtype=float))),
        "mean_kinetic_energy_eV": float(np.nanmean(np.asarray(trace.kinetic_energies, dtype=float))),
        "postprocess_status": "crisp_windowed_flagged" if fit["msd_quality_flags"] else "crisp_windowed_ok",
        **fit,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def run_temperature_torchsim(
    *,
    atoms_in: Any,
    model: Any,
    out_dir: Path,
    temperature: int,
    steps: int,
    timestep_fs: float,
    log_interval: int,
    friction: float,
    seed: int,
    mobile_element: str,
    fit_start_fraction: float,
    fit_stop_fraction: float,
    msd_method: str,
    windowed_fit_start_ps: float,
    windowed_fit_stop_ps: float,
    windowed_max_lag_ps: float,
    crisp_root: Path,
    crisp_n_jobs: int,
    write_trajectory: bool,
    checkpoint_interval_frames: int,
) -> dict[str, Any]:
    """Run SevenNet through TorchSim while preserving the ASE pipeline outputs."""

    import torch
    import torch_sim as ts
    from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
    from torch_sim.units import MetalUnits

    out_dir.mkdir(parents=True, exist_ok=True)
    symbols = np.array(atoms_in.get_chemical_symbols())
    interval = max(1, min(int(log_interval), int(steps)))

    state = ts.initialize_state(atoms_in, model.device, model.dtype)
    state.rng = seed + int(temperature)
    kT = float(temperature) * MetalUnits.temperature
    dt = float(timestep_fs) * 1.0e-3 * MetalUnits.time
    state = nvt_langevin_init(state, model, kT=kT)

    trace = MDTrace([], [], [], [], [], [])
    traj = Trajectory(str(out_dir / "md.traj"), "w", atoms_in) if write_trajectory else None
    snapshot = atoms_in.copy()

    def record(step: int) -> None:
        if state.device.type == "cuda":
            torch.cuda.synchronize(state.device)
        positions = state.positions.detach().cpu().numpy()
        cell = state.row_vector_cell[0].detach().cpu().numpy()
        epot = float(state.energy.detach().sum().cpu())
        ekin_tensor = ts.calc_kinetic_energy(
            masses=state.masses,
            momenta=state.momenta,
            system_idx=state.system_idx,
        )
        ekin = float(ekin_tensor.detach().sum().cpu())
        temp_tensor = state.calc_temperature()
        temp = float(temp_tensor.detach().mean().cpu())

        trace.steps.append(int(step))
        trace.positions.append(np.array(positions, dtype=float, copy=True))
        trace.cells.append(np.array(cell, dtype=float, copy=True))
        trace.potential_energies.append(epot)
        trace.kinetic_energies.append(ekin)
        trace.temperatures.append(temp)

        if traj is not None:
            snapshot.set_positions(positions)
            snapshot.set_cell(cell)
            traj.write(snapshot)
        if int(checkpoint_interval_frames) > 0 and len(trace.steps) % int(checkpoint_interval_frames) == 0:
            write_trace_arrays(out_dir, symbols, trace, timestep_fs, "trajectory_arrays.partial.npz")
            snapshot.set_positions(positions)
            snapshot.set_cell(cell)
            write(out_dir / "latest.xyz", snapshot)

    md_log = out_dir / "md.log"
    start_time = None
    with md_log.open("w", encoding="utf-8") as handle:
        handle.write("# TorchSim SevenNet NVT Langevin\n")
        handle.write("# step time_fs potential_energy_eV kinetic_energy_eV temperature_K ps_per_h\n")
        for step in range(1, int(steps) + 1):
            if start_time is None:
                import time

                start_time = time.perf_counter()
            state = nvt_langevin_step(state, model, dt=dt, kT=kT, gamma=friction)
            if step % interval == 0 or step == int(steps):
                record(step)
                import time

                elapsed = max(time.perf_counter() - start_time, 1.0e-12)
                ps_per_h = (step * float(timestep_fs) * 1.0e-3) / elapsed * 3600.0
                handle.write(
                    f"{step:d} {step * float(timestep_fs):.6f} "
                    f"{trace.potential_energies[-1]:.10g} {trace.kinetic_energies[-1]:.10g} "
                    f"{trace.temperatures[-1]:.6f} {ps_per_h:.6f}\n"
                )
                handle.flush()

    if traj is not None:
        traj.close()

    positions = np.asarray(trace.positions, dtype=float)
    cells = np.asarray(trace.cells, dtype=float)
    recorded_steps = np.asarray(trace.steps, dtype=int)
    times_fs = recorded_steps.astype(float) * float(timestep_fs)
    if len(recorded_steps) == 0:
        raise RuntimeError("No MD frames were recorded")

    write_trace_arrays(out_dir, symbols, trace, timestep_fs, "trajectory_arrays.npz")
    final_atoms = atoms_in.copy()
    final_atoms.set_positions(positions[-1])
    final_atoms.set_cell(cells[-1])
    write(out_dir / "final.xyz", final_atoms)

    fit = fit_msd(
        times_fs=times_fs,
        positions=positions,
        cells=cells,
        symbols=symbols,
        mobile_element=mobile_element,
        temperature=float(temperature),
        start_fraction=fit_start_fraction,
        stop_fraction=fit_stop_fraction,
        msd_method=msd_method,
        windowed_fit_start_ps=windowed_fit_start_ps,
        windowed_fit_stop_ps=windowed_fit_stop_ps,
        windowed_max_lag_ps=windowed_max_lag_ps,
        crisp_root=crisp_root,
        crisp_n_jobs=crisp_n_jobs,
    )
    summary = {
        "temperature_K": int(temperature),
        "steps": int(steps),
        "timestep_fs": float(timestep_fs),
        "log_interval": int(interval),
        "n_frames": int(len(recorded_steps)),
        "md_engine": "torchsim",
        "md_backend": getattr(model, "_matcascade_md_backend", None),
        "mean_temperature_K": float(np.nanmean(np.asarray(trace.temperatures, dtype=float))),
        "mean_potential_energy_eV": float(np.nanmean(np.asarray(trace.potential_energies, dtype=float))),
        "mean_kinetic_energy_eV": float(np.nanmean(np.asarray(trace.kinetic_energies, dtype=float))),
        "postprocess_status": "crisp_windowed_flagged" if fit["msd_quality_flags"] else "crisp_windowed_ok",
        **fit,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def arrhenius_summary(temperature_summaries: list[dict[str, Any]]) -> dict[str, Any] | None:
    good = [
        row
        for row in temperature_summaries
        if row.get("diffusion_A2_per_fs", 0.0) is not None and float(row.get("diffusion_A2_per_fs", 0.0)) > 0
    ]
    if len(good) < 3:
        return None
    temps = np.array([float(row["temperature_K"]) for row in good], dtype=float)
    diffusivities = np.array([float(row["diffusion_A2_per_fs"]) * 1.0e-5 for row in good], dtype=float)
    x = 1.0 / temps
    y = np.log(diffusivities)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    ea_ev = float(-slope * BOLTZMANN_EV_K)
    d300_m2_s = float(math.exp(intercept + slope / 300.0))
    reference = min(good, key=lambda row: abs(float(row["temperature_K"]) - 300.0))
    volume_a3 = float(reference["volume_A3"])
    n_mobile = int(reference["n_mobile"])
    density_m3 = n_mobile / (volume_a3 * 1.0e-30)
    sigma_300_s_m = density_m3 * ELEMENTARY_CHARGE_C**2 * d300_m2_s / (BOLTZMANN_J_K * 300.0)
    return {
        "n_temperatures_fit": int(len(good)),
        "activation_energy_eV": ea_ev,
        "ln_D0_m2_per_s": float(intercept),
        "arrhenius_r2": r2,
        "D_300K_m2_per_s": d300_m2_s,
        "conductivity_300K_mS_per_cm": float(sigma_300_s_m * 10.0),
        "temperatures_used_K": [int(t) for t in temps.tolist()],
    }


def material_done(material_dir: Path, temperatures: list[int]) -> bool:
    summary_path = material_dir / "summary.json"
    if not summary_path.exists():
        return False
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    rows = {
        int(row["temperature_K"]): row
        for row in payload.get("temperature_summaries", [])
        if "temperature_K" in row
    }
    return all(is_crisp_windowed_summary(rows.get(int(t), {})) for t in temperatures)


def is_crisp_windowed_summary(summary: dict[str, Any]) -> bool:
    return str(summary.get("msd_method", "")) == "crisp_windowed_multi_origin"


def reprocess_temperature_from_arrays(
    *,
    out_dir: Path,
    temperature: int,
    old_summary: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    trajectory_path = out_dir / "trajectory_arrays.npz"
    partial_trajectory = False
    if not trajectory_path.exists():
        partial_path = out_dir / "trajectory_arrays.partial.npz"
        if not partial_path.exists():
            raise FileNotFoundError(f"Missing trajectory arrays for CRISP/windowed reprocessing: {trajectory_path}")
        trajectory_path = partial_path
        partial_trajectory = True

    with np.load(trajectory_path, allow_pickle=False) as arr:
        recorded_steps = np.asarray(arr["steps"], dtype=int)
        times_fs = np.asarray(arr["time_fs"], dtype=float)
        positions = np.asarray(arr["positions_A"], dtype=float)
        cells = np.asarray(arr["cells_A"], dtype=float)
        symbols = np.asarray(arr["symbols"]).astype(str)
        potential = np.asarray(arr["potential_energy_eV"], dtype=float) if "potential_energy_eV" in arr.files else np.array([])
        kinetic = np.asarray(arr["kinetic_energy_eV"], dtype=float) if "kinetic_energy_eV" in arr.files else np.array([])
        temp_trace = np.asarray(arr["temperature_K"], dtype=float) if "temperature_K" in arr.files else np.array([])

    fit = fit_msd(
        times_fs=times_fs,
        positions=positions,
        cells=cells,
        symbols=symbols,
        mobile_element=args.mobile_element,
        temperature=float(temperature),
        start_fraction=args.fit_start_fraction,
        stop_fraction=args.fit_stop_fraction,
        msd_method=args.msd_method,
        windowed_fit_start_ps=args.windowed_fit_start_ps,
        windowed_fit_stop_ps=args.windowed_fit_stop_ps,
        windowed_max_lag_ps=args.windowed_max_lag_ps,
        crisp_root=args.crisp_root,
        crisp_n_jobs=args.crisp_n_jobs,
    )
    summary: dict[str, Any] = {
        "temperature_K": int(temperature),
        "steps": int(old_summary.get("steps", int(recorded_steps[-1]) if len(recorded_steps) else 0)),
        "timestep_fs": float(old_summary.get("timestep_fs", args.timestep_fs)),
        "log_interval": int(old_summary.get("log_interval", args.log_interval)),
        "n_frames": int(len(times_fs)),
        "mean_temperature_K": float(np.nanmean(temp_trace)) if len(temp_trace) else None,
        "mean_potential_energy_eV": float(np.nanmean(potential)) if len(potential) else None,
        "mean_kinetic_energy_eV": float(np.nanmean(kinetic)) if len(kinetic) else None,
        "postprocess_status": "crisp_windowed_flagged" if fit["msd_quality_flags"] else "crisp_windowed_ok",
        "reprocessed_from_trajectory": True,
        "partial_trajectory": partial_trajectory,
        "trajectory_path": str(trajectory_path),
        "legacy_summary_replaced": not is_crisp_windowed_summary(old_summary),
        **fit,
    }
    for key in ("md_engine", "md_backend"):
        if key in old_summary:
            summary[key] = old_summary[key]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def run_material(mid: str, entry: dict[str, Any], calc: Any, args: argparse.Namespace) -> dict[str, Any]:
    formula = str(entry.get("formula", mid))
    material_dir = args.out_root / mid
    material_dir.mkdir(parents=True, exist_ok=True)
    if not args.force and material_done(material_dir, [int(t) for t in args.temperatures]):
        return json.loads((material_dir / "summary.json").read_text(encoding="utf-8"))

    structure = structure_from_entry(entry)
    atoms, reps = make_atoms(structure, min_atoms=args.min_atoms, max_replication=args.max_replication)
    (material_dir / "input.cif").write_text(entry["cif"], encoding="utf-8")
    write(material_dir / "supercell.xyz", atoms)

    temperature_summaries: list[dict[str, Any]] = []
    for temp in args.temperatures:
        temp = int(temp)
        temp_dir = material_dir / f"{temp}K"
        temp_summary = temp_dir / "summary.json"
        if not args.force and temp_summary.exists():
            existing = json.loads(temp_summary.read_text(encoding="utf-8"))
            if is_crisp_windowed_summary(existing):
                temperature_summaries.append(existing)
                continue
            if (temp_dir / "trajectory_arrays.npz").exists() or (temp_dir / "trajectory_arrays.partial.npz").exists():
                temperature_summaries.append(
                    reprocess_temperature_from_arrays(
                        out_dir=temp_dir,
                        temperature=temp,
                        old_summary=existing,
                        args=args,
                    )
                )
                continue
        temperature_summaries.append(
            run_temperature(
                atoms_in=atoms,
                calc=calc,
                out_dir=temp_dir,
                temperature=temp,
                steps=steps_for_temperature(args, temp),
                timestep_fs=args.timestep_fs,
                log_interval=args.log_interval,
                friction=args.friction,
                seed=args.seed,
                mobile_element=args.mobile_element,
                fit_start_fraction=args.fit_start_fraction,
                fit_stop_fraction=args.fit_stop_fraction,
                msd_method=args.msd_method,
                windowed_fit_start_ps=args.windowed_fit_start_ps,
                windowed_fit_stop_ps=args.windowed_fit_stop_ps,
                windowed_max_lag_ps=args.windowed_max_lag_ps,
                crisp_root=args.crisp_root,
                crisp_n_jobs=args.crisp_n_jobs,
                write_trajectory=args.write_trajectory,
                checkpoint_interval_frames=args.checkpoint_interval_frames,
            )
        )

    direct_300 = next((row for row in temperature_summaries if int(row["temperature_K"]) == 300), None)
    summary = {
        "id": mid,
        "formula": formula,
        "source_e_above_hull": entry.get("e_above_hull"),
        "source_band_gap_ind": entry.get("band_gap_ind"),
        "source_reduction_potential": entry.get("reduction_potential"),
        "source_oxidation_potential": entry.get("oxidation_potential"),
        "source_window": entry.get("electrochemical_stability_window"),
        "source_bulk_modulus": entry.get("bulk_modulus"),
        "source_shear_modulus": entry.get("shear_modulus"),
        "n_atoms_unit": len(structure),
        "supercell": list(reps),
        "n_atoms_supercell": len(atoms),
        "mobile_element": args.mobile_element,
        "temperatures_K": [int(t) for t in args.temperatures],
        "direct_300K_conductivity_mS_per_cm": None
        if direct_300 is None
        else direct_300.get("conductivity_mS_per_cm"),
        "direct_300K_msd_method": None if direct_300 is None else direct_300.get("msd_method"),
        "direct_300K_msd_backend": None if direct_300 is None else direct_300.get("msd_backend"),
        "direct_300K_postprocess_status": None if direct_300 is None else direct_300.get("postprocess_status"),
        "direct_300K_msd_quality_flags": [] if direct_300 is None else direct_300.get("msd_quality_flags", []),
        "temperature_summaries": temperature_summaries,
        "arrhenius": arrhenius_summary(temperature_summaries),
    }
    (material_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def write_failure(out_root: Path, mid: str, exc: BaseException) -> None:
    material_dir = out_root / mid
    material_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": mid,
        "status": "failed",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    (material_dir / "failed.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    entries = load_entries(args.filter_json)
    ids = select_ids(entries, args)
    run_meta = {
        "schema_version": 1,
        "python_version": platform.python_version(),
        "filter_json": str(args.filter_json),
        "out_root": str(args.out_root),
        "ids": ids,
        "temperatures_K": [int(t) for t in args.temperatures],
        "steps": int(args.steps),
        "steps_by_temperature": args.steps_by_temperature,
        "timestep_fs": float(args.timestep_fs),
        "log_interval": int(args.log_interval),
        "min_atoms": int(args.min_atoms),
        "max_replication": int(args.max_replication),
        "device": args.device,
        "mattersim_checkpoint": str(args.mattersim_checkpoint),
        "mattersim_checkpoint_sha256": file_sha256(args.mattersim_checkpoint),
        "mattersim_checkpoint_size_bytes": args.mattersim_checkpoint.stat().st_size,
        "mobile_element": args.mobile_element,
        "random_seed": int(args.seed),
        "langevin_friction": float(args.friction),
        "msd_method": args.msd_method,
        "windowed_fit_start_ps": float(args.windowed_fit_start_ps),
        "windowed_fit_stop_ps": float(args.windowed_fit_stop_ps),
        "windowed_max_lag_ps": float(args.windowed_max_lag_ps),
        "crisp_root": str(args.crisp_root),
        "crisp_n_jobs": int(args.crisp_n_jobs),
    }
    (args.out_root / "run_metadata.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    calc = load_calculator(args.mattersim_checkpoint, args.device)
    failures: list[str] = []
    for index, mid in enumerate(ids, start=1):
        print(f"[{index}/{len(ids)}] {mid} {entries[mid].get('formula', '')}", flush=True)
        try:
            run_material(mid, entries[mid], calc, args)
        except Exception as exc:  # noqa: BLE001
            failures.append(mid)
            print(f"FAILED {mid}: {exc}", file=sys.stderr, flush=True)
            write_failure(args.out_root, mid, exc)
            if not args.allow_failures:
                break

    status = {"n_requested": len(ids), "n_failed": len(failures), "failed_ids": failures}
    (args.out_root / "run_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if failures and not args.allow_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
