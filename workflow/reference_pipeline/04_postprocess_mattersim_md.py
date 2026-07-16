from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read

from workflow_utils import cfg_path, load_config, parse_material_dir


ANGSTROM_TO_M = 1e-10
A3_TO_M3 = 1e-30
E_CHARGE = 1.60e-19
KB = 1.380649e-23


def calculate_element_msd(images, element: str, time_step_fs: float, dump_frequency: int) -> tuple[np.ndarray, np.ndarray]:
    symbols = images[0].get_chemical_symbols()
    indices = [i for i, symbol in enumerate(symbols) if symbol == element]
    if not indices:
        return np.array([]), np.array([])

    initial = images[0].get_positions(wrap=False)[indices]
    times = []
    msds = []
    dt_seconds = time_step_fs * 1e-15 * dump_frequency
    for frame_idx in range(1, len(images)):
        current = images[frame_idx].get_positions(wrap=False)[indices]
        displacement = current - initial
        msd = np.mean(np.sum(displacement**2, axis=1))
        times.append(frame_idx * dt_seconds)
        msds.append(msd)
    return np.asarray(times), np.asarray(msds)


def fit_diffusion(times: np.ndarray, msds: np.ndarray, fit_start: float, fit_stop: float, scale: float) -> float:
    if len(times) < 5:
        return math.nan
    i0 = max(0, int(fit_start * len(times)))
    i1 = min(len(times), int(fit_stop * len(times)))
    if i1 <= i0 + 2:
        return math.nan
    slope, _ = np.polyfit(times[i0:i1], msds[i0:i1], 1)
    diffusion = slope * ANGSTROM_TO_M**2 / 6.0
    return float(diffusion / scale)


def conductivity_from_diffusion(n_li: int, volume_a3: float, temperature: float, diffusivity_m2_s: float, unit_factor: float) -> float:
    sigma_s_m = n_li * E_CHARGE**2 / (volume_a3 * A3_TO_M3 * KB * temperature) * diffusivity_m2_s
    return float(sigma_s_m * unit_factor)


def analyze_traj(path: Path, md_cfg: dict, plot_dir: Path | None = None) -> tuple[dict, dict] | None:
    parsed = parse_material_dir(path)
    if parsed is None:
        print(f"skip unrecognized path: {path}")
        return None
    material_id, formula, temperature = parsed

    images = read(path, index=":")
    if len(images) < 2:
        print(f"skip short trajectory: {path}")
        return None

    unique_elements = sorted(set(images[0].get_chemical_symbols()))
    diffusion = {}
    msd_curves = {}
    for element in unique_elements:
        times, msds = calculate_element_msd(
            images,
            element,
            md_cfg["time_step_fs"],
            md_cfg["dump_frequency_steps"],
        )
        diffusion[element] = fit_diffusion(
            times,
            msds,
            md_cfg["fit_start_fraction"],
            md_cfg["fit_stop_fraction"],
            md_cfg["legacy_diffusion_scale"],
        )
        msd_curves[element] = (times, msds)

    if plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        for element, (times, msds) in msd_curves.items():
            if len(times):
                ax.plot(times * 1e12, msds, label=element)
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("MSD (A^2)")
        ax.set_title(f"{material_id} {formula} {temperature} K")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{material_id}_{formula}_{temperature}_msd.png", dpi=300)
        plt.close(fig)

    li_diff = abs(diffusion.get("Li", math.nan))
    n_li = sum(atom.symbol == "Li" for atom in images[0])
    volume = images[0].get_volume()
    conductivity = conductivity_from_diffusion(
        n_li,
        volume,
        temperature,
        li_diff,
        md_cfg["conductivity_unit_factor"],
    )
    diff_row = {
        "ids": material_id,
        "formula": formula,
        "temperature": temperature,
        "Li_diffusion_coefficient": li_diff,
    }
    cond_row = {
        "ids": material_id,
        "formula": formula,
        "temperature": temperature,
        "conductivity": conductivity,
    }
    return diff_row, cond_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Postprocess MatterSim NVT trajectories into Li diffusivity and conductivity.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--md-root", default="current", help="Use 'current' for config path or provide a directory.")
    parser.add_argument("--diffusion-csv", default=None)
    parser.add_argument("--conductivity-csv", default=None)
    parser.add_argument("--plot-msd", action="store_true")
    parser.add_argument("--plot-dir", default=None)
    parser.add_argument("--glob", default="**/*nvt.traj")
    args = parser.parse_args()

    cfg = load_config(args.config)
    md_cfg = dict(cfg["md"])
    md_root = cfg_path(cfg, "mattersim_md_root") if args.md_root == "current" else Path(args.md_root)
    diffusion_csv = Path(args.diffusion_csv) if args.diffusion_csv else cfg_path(cfg, "mattersim_diffusion_csv")
    conductivity_csv = Path(args.conductivity_csv) if args.conductivity_csv else cfg_path(cfg, "mattersim_conductivity_csv")
    plot_dir = Path(args.plot_dir) if args.plot_msd and args.plot_dir else (md_root / "msd_plots" if args.plot_msd else None)

    trajs = sorted(md_root.glob(args.glob))
    if not trajs:
        raise FileNotFoundError(f"No trajectories found under {md_root} with glob {args.glob}")

    diffusion_rows = []
    conductivity_rows = []
    for traj in trajs:
        result = analyze_traj(traj, md_cfg, plot_dir=plot_dir)
        if result is None:
            continue
        diff_row, cond_row = result
        diffusion_rows.append(diff_row)
        conductivity_rows.append(cond_row)

    diffusion_df = pd.DataFrame(diffusion_rows).sort_values(["ids", "temperature"])
    conductivity_df = pd.DataFrame(conductivity_rows).sort_values(["ids", "temperature"])
    diffusion_csv.parent.mkdir(parents=True, exist_ok=True)
    conductivity_csv.parent.mkdir(parents=True, exist_ok=True)
    diffusion_df.to_csv(diffusion_csv, index=False)
    conductivity_df.to_csv(conductivity_csv, index=False)
    print(f"wrote {len(diffusion_df)} diffusion rows -> {diffusion_csv}")
    print(f"wrote {len(conductivity_df)} conductivity rows -> {conductivity_csv}")


if __name__ == "__main__":
    main()
