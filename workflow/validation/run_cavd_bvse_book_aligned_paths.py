#!/usr/bin/env python3
"""Run book-aligned CAVD+BVSE path analysis for MatCascade candidates.

The workflow follows the CAVD+BVSE path-level chain used by the downloaded
`materials-discovery/cavd_bvse` implementation:
1. decorate oxidation states and write an oxidized CIF;
2. run CAVD Voronoi channel analysis;
3. compute the BVSE landscape;
4. merge nearby CAVD void clusters;
5. select low-BVSE voids/channels;
6. map Li crystallographic sites to CAVD void nodes;
7. enumerate non-equivalent migration paths and evaluate path-energy profiles.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("CAVD_BVSE_ROOT", REPO_ROOT / "external" / "CAVD_BVSE_sources"))
CAVD_SRC = SRC / "cavd"
MD_SRC = SRC / "materials-discovery"

sys.path.insert(0, str(CAVD_SRC))
sys.path.insert(0, str(MD_SRC))

import cavd  # noqa: E402
import bvse_cal  # noqa: E402
from cavd_bvse.non_equivalent_paths import non_equivalent_paths  # noqa: E402
from pymatgen.analysis.bond_valence import BVAnalyzer  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from pymatgen.io.cif import CifWriter  # noqa: E402
from scipy.stats import kendalltau, pearsonr, spearmanr  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(REPO_ROOT / "data/candidates/candidates_124.json"),
        help="Input filter_124.json file.",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "runs/cavd_bvse_book_aligned_paths"),
        help="Output directory for non-PNG data and intermediate files.",
    )
    parser.add_argument(
        "--validation-png-dir",
        default=str(REPO_ROOT / "runs/cavd_bvse_book_aligned_paths/figures"),
        help="Directory that should contain PNG-only validation figures.",
    )
    parser.add_argument("--resolution", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--timeout-s",
        type=int,
        default=900,
        help="Per-structure wall-time limit. Use 0 or a negative value to disable.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-formula", action="append", default=["Li(BH)6"])
    return parser.parse_args()


def safe_float(value: Any) -> float:
    try:
        if value is None:
            return math.nan
        return float(value)
    except Exception:
        return math.nan


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def load_candidates(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text())
    rows = []
    for ids, item in raw.items():
        row = dict(item)
        row["ids"] = ids
        rows.append(row)
    return rows


def decorate_oxidation(raw_cif: str, out_cif: Path) -> Structure:
    structure = Structure.from_str(raw_cif, fmt="cif")
    decorated = BVAnalyzer().get_oxi_state_decorated_structure(structure)
    CifWriter(decorated, symprec=None).write_file(str(out_cif))
    return decorated


def as_bool_list(values: Any) -> list[bool | None]:
    if values is None:
        return [None, None, None]
    out = []
    for value in list(values)[:3]:
        out.append(bool(value))
    while len(out) < 3:
        out.append(None)
    return out


def as_float_list(values: Any) -> list[float]:
    if values is None:
        return [math.nan, math.nan, math.nan]
    out = []
    for value in list(values)[:3]:
        out.append(safe_float(value))
    while len(out) < 3:
        out.append(math.nan)
    return out


def summarize_paths(mp: Any) -> list[dict[str, Any]]:
    initpoints = list(getattr(mp, "initpoints_path", {}).values())
    summaries: list[dict[str, Any]] = []
    paths = list(mp.paths or [])
    energies = list(mp.pathsenergy or [])
    for idx, energy_profile in enumerate(energies):
        arr = np.asarray(energy_profile, dtype=float)
        if arr.size == 0 or arr.ndim != 2 or arr.shape[1] < 2:
            continue
        x = arr[:, 0]
        e = arr[:, 1]
        finite = np.isfinite(e)
        if not finite.any():
            continue
        e_valid = e[finite]
        x_valid = x[finite]
        saddle_i = int(np.nanargmax(e))
        min_i = int(np.nanargmin(e))
        path = np.asarray(paths[idx], dtype=float) if idx < len(paths) else np.empty((0, 3))
        meta = initpoints[idx] if idx < len(initpoints) else {}
        summaries.append(
            {
                "path_id": idx,
                "n_images": int(len(e)),
                "path_length_A": safe_float(x_valid[-1]) if len(x_valid) else math.nan,
                "energy_min_eV": safe_float(np.nanmin(e_valid)),
                "energy_max_eV": safe_float(np.nanmax(e_valid)),
                "barrier_from_path_min_eV": safe_float(np.nanmax(e_valid) - np.nanmin(e_valid)),
                "barrier_from_start_eV": safe_float(np.nanmax(e_valid) - e[0]),
                "barrier_from_lower_endpoint_eV": safe_float(np.nanmax(e_valid) - min(e[0], e[-1])),
                "start_energy_eV": safe_float(e[0]),
                "end_energy_eV": safe_float(e[-1]),
                "saddle_distance_A": safe_float(x[saddle_i]),
                "min_distance_A": safe_float(x[min_i]),
                "start_frac": path[0].tolist() if len(path) else None,
                "end_frac": path[-1].tolist() if len(path) else None,
                "path_voidid": meta.get("path_voidid"),
                "phase": meta.get("phase"),
            }
        )
    return summaries


def run_one(row: dict[str, Any], args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    ids = row["ids"]
    formula = row.get("formula", "")
    workdir = outdir / "structures" / ids
    workdir.mkdir(parents=True, exist_ok=True)
    done = workdir / "done.json"
    if done.exists() and not args.overwrite:
        return json.loads(done.read_text())

    raw_cif = workdir / "input_raw.cif"
    oxi_cif = workdir / "input_oxidized.cif"
    log_file = workdir / "run.log"
    raw_cif.write_text(row["cif"])

    result: dict[str, Any] = {
        "ids": ids,
        "formula": formula,
        "conductivity_300K_mS_cm": safe_float(row.get("conductivity_300K_mS_cm")),
        "log10_conductivity_300K": (
            math.log10(safe_float(row.get("conductivity_300K_mS_cm")))
            if safe_float(row.get("conductivity_300K_mS_cm")) > 0
            else math.nan
        ),
        "resolution_A": args.resolution,
        "status": "failed",
        "error": None,
        "workdir": str(workdir),
    }

    try:
        decorate_oxidation(row["cif"], oxi_cif)
        with log_file.open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            (
                radii,
                min_rad,
                conn_val,
                connect,
                dim_network,
                dims_channel,
                migrate_mindis,
            ) = cavd.bmd_com(
                str(oxi_cif),
                "Li",
                True,
                lower=None,
                upper=10.0,
                rad_dict=None,
                symprec=0.01,
            )

            bvse_params = {
                "transport_ion": "Li",
                "valence": 1,
                "resolution": args.resolution,
            }
            ea, bvse_prefix = bvse_cal.bv_calculation(bvse_params, str(oxi_cif))
            bvse_npy = Path(bvse_prefix + "_BVSE.npy")
            cavd_net = oxi_cif.with_suffix(".net")
            if not cavd_net.exists():
                origin_net = oxi_cif.with_name(oxi_cif.stem + "_origin.net")
                cavd_net = origin_net
            if not cavd_net.exists():
                raise FileNotFoundError(f"CAVD net file not found for {ids}")

            mp = non_equivalent_paths(str(oxi_cif), str(bvse_npy), str(cavd_net), ea["BVSE"], moveion="Li")

        conn = as_float_list(conn_val)
        conn_bool = as_bool_list(connect)
        bvse_ea = as_float_list(ea.get("BVSE"))
        bvel_ea = as_float_list(ea.get("BVEL"))
        bvs_ea = as_float_list(ea.get("BVS"))
        path_summaries = summarize_paths(mp)
        write_json(workdir / "paths_summary.json", path_summaries)
        if path_summaries:
            pd.DataFrame(path_summaries).to_csv(workdir / "paths_summary.csv", index=False)

        barriers = [p["barrier_from_path_min_eV"] for p in path_summaries]
        saddle_barriers = [p["energy_max_eV"] for p in path_summaries]
        result.update(
            {
                "status": "ok",
                "cavd_minRad_A": safe_float(min_rad),
                "cavd_conn_a_A": conn[0],
                "cavd_conn_b_A": conn[1],
                "cavd_conn_c_A": conn[2],
                "cavd_connect_a": conn_bool[0],
                "cavd_connect_b": conn_bool[1],
                "cavd_connect_c": conn_bool[2],
                "cavd_dim_network": safe_float(dim_network),
                "cavd_channel_dims": json.dumps(dims_channel),
                "migrate_mindis": json.dumps(migrate_mindis, default=str),
                "bvse_1d_eV": bvse_ea[0],
                "bvse_2d_eV": bvse_ea[1],
                "bvse_3d_eV": bvse_ea[2],
                "bvel_1d_eV": bvel_ea[0],
                "bvel_2d_eV": bvel_ea[1],
                "bvel_3d_eV": bvel_ea[2],
                "bvs_1d": bvs_ea[0],
                "bvs_2d": bvs_ea[1],
                "bvs_3d": bvs_ea[2],
                "n_nonequivalent_paths": len(path_summaries),
                "path_barrier_min_eV": safe_float(np.nanmin(barriers)) if barriers else math.nan,
                "path_barrier_median_eV": safe_float(np.nanmedian(barriers)) if barriers else math.nan,
                "path_barrier_max_eV": safe_float(np.nanmax(barriers)) if barriers else math.nan,
                "path_saddle_min_vs_global_min_eV": safe_float(np.nanmin(saddle_barriers)) if saddle_barriers else math.nan,
                "path_summary_file": str(workdir / "paths_summary.csv") if path_summaries else None,
            }
        )
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{exc.__class__.__name__}: {exc}"
        (workdir / "traceback.txt").write_text(traceback.format_exc())

    write_json(done, result)
    return result


def _run_one_worker(
    row: dict[str, Any],
    args_dict: dict[str, Any],
    outdir: str,
    queue: mp.Queue,
) -> None:
    try:
        res = run_one(row, argparse.Namespace(**args_dict), Path(outdir))
        queue.put(res)
    except Exception as exc:
        queue.put(
            {
                "ids": row.get("ids"),
                "formula": row.get("formula"),
                "status": "failed",
                "error": f"{exc.__class__.__name__}: {exc}",
                "workdir": str(Path(outdir) / "structures" / str(row.get("ids"))),
            }
        )


def run_one_with_timeout(row: dict[str, Any], args: argparse.Namespace, outdir: Path) -> dict[str, Any]:
    ids = row["ids"]
    formula = row.get("formula", "")
    workdir = outdir / "structures" / ids
    done = workdir / "done.json"
    if done.exists() and not args.overwrite:
        return json.loads(done.read_text())
    if args.timeout_s <= 0:
        return run_one(row, args, outdir)

    queue: mp.Queue = mp.Queue(maxsize=1)
    proc = mp.Process(target=_run_one_worker, args=(row, vars(args), str(outdir), queue))
    proc.start()
    proc.join(args.timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join()
        workdir.mkdir(parents=True, exist_ok=True)
        result = {
            "ids": ids,
            "formula": formula,
            "conductivity_300K_mS_cm": safe_float(row.get("conductivity_300K_mS_cm")),
            "log10_conductivity_300K": (
                math.log10(safe_float(row.get("conductivity_300K_mS_cm")))
                if safe_float(row.get("conductivity_300K_mS_cm")) > 0
                else math.nan
            ),
            "resolution_A": args.resolution,
            "status": "failed",
            "error": f"TimeoutError: exceeded {args.timeout_s} s",
            "workdir": str(workdir),
        }
        write_json(workdir / "done.json", result)
        return result

    if not queue.empty():
        return queue.get()

    workdir.mkdir(parents=True, exist_ok=True)
    result = {
        "ids": ids,
        "formula": formula,
        "conductivity_300K_mS_cm": safe_float(row.get("conductivity_300K_mS_cm")),
        "log10_conductivity_300K": (
            math.log10(safe_float(row.get("conductivity_300K_mS_cm")))
            if safe_float(row.get("conductivity_300K_mS_cm")) > 0
            else math.nan
        ),
        "resolution_A": args.resolution,
        "status": "failed",
        "error": f"RuntimeError: worker exited with code {proc.exitcode}",
        "workdir": str(workdir),
    }
    write_json(workdir / "done.json", result)
    return result


def compute_correlations(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    ok = df[df["status"].eq("ok")].copy()
    y = ok["log10_conductivity_300K"].astype(float)
    metrics = [
        "path_barrier_min_eV",
        "path_barrier_median_eV",
        "path_saddle_min_vs_global_min_eV",
        "bvse_1d_eV",
        "bvse_2d_eV",
        "bvse_3d_eV",
        "cavd_minRad_A",
        "cavd_conn_a_A",
        "cavd_conn_b_A",
        "cavd_conn_c_A",
    ]
    rows = []
    for metric in metrics:
        if metric not in ok:
            continue
        x = ok[metric].astype(float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            continue
        sr, sp = spearmanr(x[mask], y[mask])
        kt, kp = kendalltau(x[mask], y[mask])
        pr, pp = pearsonr(x[mask], y[mask])
        rows.append(
            {
                "metric": metric,
                "n": int(mask.sum()),
                "spearman_r": sr,
                "spearman_p": sp,
                "kendall_tau": kt,
                "kendall_p": kp,
                "pearson_r": pr,
                "pearson_p": pp,
            }
        )
    stat = pd.DataFrame(rows)
    stat.to_csv(outdir / "book_aligned_path_correlations.csv", index=False)
    return stat


def plot_summary(df: pd.DataFrame, png_dir: Path, resolution: float) -> None:
    import matplotlib.pyplot as plt

    png_dir.mkdir(parents=True, exist_ok=True)
    ok = df[df["status"].eq("ok")].copy()
    if ok.empty:
        return
    x = ok["path_barrier_min_eV"].astype(float)
    y = ok["conductivity_300K_mS_cm"].astype(float)
    mask = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if not mask.any():
        return
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=220)
    ax.scatter(x[mask], y[mask], s=28, alpha=0.75, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xlabel("Minimum non-equivalent CAVD+BVSE path barrier (eV)")
    ax.set_ylabel("DeepMD 300 K Li$^+$ conductivity (mS cm$^{-1}$)")
    ax.set_title(f"Book-aligned CAVD+BVSE path validation, resolution={resolution:g} A")
    ax.grid(True, which="both", alpha=0.22)
    fig.tight_layout()
    fig.savefig(png_dir / "cavd_bvse_book_aligned_path_barrier_vs_conductivity.png")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = load_candidates(Path(args.input))
    skip_formula = set(args.skip_formula or [])
    rows = [row for row in rows if row.get("formula") not in skip_formula]
    if args.limit:
        rows = rows[: args.limit]

    results = []
    aggregate = outdir / f"book_aligned_path_results_res{args.resolution:g}.csv"
    fields_seen: set[str] = set()
    for i, row in enumerate(rows, 1):
        res = run_one_with_timeout(row, args, outdir)
        results.append(res)
        fields_seen.update(res.keys())
        print(f"[{i}/{len(rows)}] {res['ids']} {res.get('formula')} {res['status']} {res.get('error') or ''}", flush=True)
        # Incremental aggregate with stable field order where possible.
        fieldnames = [
            "ids",
            "formula",
            "status",
            "error",
            "conductivity_300K_mS_cm",
            "log10_conductivity_300K",
            "resolution_A",
            "n_nonequivalent_paths",
            "path_barrier_min_eV",
            "path_barrier_median_eV",
            "path_barrier_max_eV",
            "path_saddle_min_vs_global_min_eV",
            "bvse_1d_eV",
            "bvse_2d_eV",
            "bvse_3d_eV",
            "cavd_minRad_A",
            "cavd_conn_a_A",
            "cavd_conn_b_A",
            "cavd_conn_c_A",
            "cavd_dim_network",
            "cavd_channel_dims",
            "path_summary_file",
            "workdir",
        ]
        extras = sorted(fields_seen - set(fieldnames))
        with aggregate.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames + extras, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)

    df = pd.DataFrame(results)
    df.to_csv(aggregate, index=False)
    stat = compute_correlations(df, outdir)
    plot_summary(df, Path(args.validation_png_dir), args.resolution)

    summary = {
        "input": str(Path(args.input)),
        "output": str(outdir),
        "resolution_A": args.resolution,
        "n_total_requested": len(rows),
        "n_ok": int(df["status"].eq("ok").sum()),
        "n_failed": int((~df["status"].eq("ok")).sum()),
        "skip_formula": sorted(skip_formula),
        "failed": df[~df["status"].eq("ok")][["ids", "formula", "error"]].to_dict("records"),
        "correlations": stat.to_dict("records"),
    }
    write_json(outdir / "book_aligned_path_summary.json", summary)


if __name__ == "__main__":
    main()
