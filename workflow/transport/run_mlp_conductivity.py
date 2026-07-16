#!/usr/bin/env python3
"""Run MLP-MD and Li-ion conductivity post-processing for selected candidates."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

from run_mattersim_conductivity import (
    DEFAULT_FILTER_JSON,
    DEFAULT_MATTERSIM_CKPT,
    DEFAULT_OUT_ROOT,
    CRISP_ROOT,
    file_sha256,
    load_entries,
    run_material,
    select_ids,
    write_failure,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_BENCH = Path(
    os.environ.get("PAPER_BENCH_ROOT", REPO_ROOT / "external" / "paper_bench")
)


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
    parser.add_argument("--steps-by-temperature", default="")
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
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-label", default="")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--model-kwargs", default="{}", help="JSON kwargs passed to the calculator loader.")
    parser.add_argument("--md-engine", choices=["ase", "torchsim"], default="ase")
    parser.add_argument("--sevennet-accelerator", choices=["", "cueq", "flash", "oeq"], default="")
    parser.add_argument("--friction", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument("--write-trajectory", action="store_true")
    parser.add_argument(
        "--checkpoint-interval-frames",
        type=int,
        default=25,
        help="Write trajectory_arrays.partial.npz and latest.xyz every N recorded frames; 0 disables checkpointing.",
    )
    return parser.parse_args()


def effective_checkpoint(args: argparse.Namespace) -> tuple[Path | None, str]:
    """Return the checkpoint actually selected by this driver and its source."""
    model_key = str(args.model_id).removeprefix("top10:").lower()
    if args.checkpoint_path is not None:
        if model_key in {"grace-2l-oam-l", "grace_2l_oam_l"}:
            raise ValueError(
                "GRACE is selected by its loader model name; --checkpoint-path "
                "would not be consumed and is therefore rejected"
            )
        return args.checkpoint_path.resolve(), "explicit_argument"
    if args.md_engine == "torchsim" and model_key in {
        "sevennet-omni-i12",
        "sevennet_omni_i12",
    }:
        return (PAPER_BENCH / "models" / "checkpoint_sevennet_omni_i12.pth").resolve(), "driver_default"
    if model_key in {"mattersim", "mattersim-v1.0.0-5m", "mattersim-v1-5m"}:
        return DEFAULT_MATTERSIM_CKPT.resolve(), "driver_default"
    return None, "loader_managed_unverified"


def load_mlp_calculator(args: argparse.Namespace) -> Any:
    model_id = str(args.model_id)
    model_key = model_id.removeprefix("top10:").lower()
    kwargs = json.loads(args.model_kwargs or "{}")
    if not isinstance(kwargs, dict):
        raise TypeError("--model-kwargs must decode to a JSON object")
    kwargs["device"] = args.device

    if args.md_engine == "torchsim":
        if model_key not in {"sevennet-omni-i12", "sevennet_omni_i12"}:
            raise ValueError("--md-engine torchsim is currently supported only for SevenNet-Omni-i12")
        from sevenn.torchsim import SevenNetModel

        checkpoint, _ = effective_checkpoint(args)
        if checkpoint is None:
            raise RuntimeError("SevenNet checkpoint resolution failed")
        if not checkpoint.exists():
            raise FileNotFoundError(f"SevenNet checkpoint not found: {checkpoint}")
        accelerator = args.sevennet_accelerator
        if not accelerator:
            if os.environ.get("SEVENNET_ENABLE_OEQ"):
                accelerator = "oeq"
            elif os.environ.get("SEVENNET_ENABLE_FLASH"):
                accelerator = "flash"
            elif os.environ.get("SEVENNET_ENABLE_CUEQ"):
                accelerator = "cueq"
        model = SevenNetModel(
            checkpoint,
            modal=str(kwargs.pop("modal", "mpa")),
            enable_cueq=(accelerator == "cueq"),
            enable_flash=(accelerator == "flash"),
            enable_oeq=(accelerator == "oeq"),
            device=args.device,
        )
        model._matcascade_md_engine = "torchsim"
        model._matcascade_md_backend = accelerator or "eager"
        return model

    if model_key in {"mattersim", "mattersim-v1.0.0-5m", "mattersim-v1-5m"}:
        from mattersim.forcefield import MatterSimCalculator

        checkpoint, _ = effective_checkpoint(args)
        if checkpoint is None:
            raise RuntimeError("MatterSim checkpoint resolution failed")
        if not checkpoint.exists():
            raise FileNotFoundError(f"MatterSim checkpoint not found: {checkpoint}")
        return MatterSimCalculator(load_path=str(checkpoint), device=args.device)

    bench_scripts = str(PAPER_BENCH / "scripts")
    if bench_scripts not in sys.path:
        sys.path.insert(0, bench_scripts)
    from top10_calculators import load_calculator

    if args.checkpoint_path is not None and model_key not in {"grace-2l-oam-l", "grace_2l_oam_l"}:
        kwargs.setdefault("checkpoint_path", str(args.checkpoint_path))
    if model_key in {"grace-2l-oam-l", "grace_2l_oam_l"}:
        kwargs.setdefault("model", "GRACE-2L-OMAT-large-ft-AM")
    return load_calculator(model_id, **kwargs)


def main() -> int:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    entries = load_entries(args.filter_json)
    ids = select_ids(entries, args)
    checkpoint, checkpoint_resolution = effective_checkpoint(args)
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    run_meta = {
        "schema_version": 1,
        "python_version": platform.python_version(),
        "filter_json": str(args.filter_json),
        "out_root": str(args.out_root),
        "ids": ids,
        "model_id": args.model_id,
        "model_label": args.model_label,
        "checkpoint_path": None if checkpoint is None else str(checkpoint),
        "checkpoint_resolution": checkpoint_resolution,
        "checkpoint_sha256": (
            None if checkpoint is None else file_sha256(checkpoint)
        ),
        "checkpoint_size_bytes": (
            None if checkpoint is None else checkpoint.stat().st_size
        ),
        "model_kwargs": json.loads(args.model_kwargs or "{}"),
        "temperatures_K": [int(t) for t in args.temperatures],
        "steps": int(args.steps),
        "steps_by_temperature": args.steps_by_temperature,
        "timestep_fs": float(args.timestep_fs),
        "log_interval": int(args.log_interval),
        "min_atoms": int(args.min_atoms),
        "max_replication": int(args.max_replication),
        "device": args.device,
        "md_engine": args.md_engine,
        "sevennet_accelerator": args.sevennet_accelerator,
        "mobile_element": args.mobile_element,
        "random_seed": int(args.seed),
        "langevin_friction": float(args.friction),
        "msd_method": args.msd_method,
        "windowed_fit_start_ps": float(args.windowed_fit_start_ps),
        "windowed_fit_stop_ps": float(args.windowed_fit_stop_ps),
        "windowed_max_lag_ps": float(args.windowed_max_lag_ps),
        "crisp_root": str(args.crisp_root),
        "crisp_n_jobs": int(args.crisp_n_jobs),
        "checkpoint_interval_frames": int(args.checkpoint_interval_frames),
    }
    (args.out_root / "run_metadata.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    calc = load_mlp_calculator(args)
    failures: list[str] = []
    for index, mid in enumerate(ids, start=1):
        print(f"[{index}/{len(ids)}] {args.model_label or args.model_id} {mid} {entries[mid].get('formula', '')}", flush=True)
        try:
            summary = run_material(mid, entries[mid], calc, args)
            summary["model_id"] = args.model_id
            summary["model_label"] = args.model_label
            (args.out_root / mid / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            failures.append(mid)
            print(f"FAILED {mid}: {exc}", file=sys.stderr, flush=True)
            write_failure(args.out_root, mid, exc)
            if not args.allow_failures:
                break

    status = {"model_id": args.model_id, "n_requested": len(ids), "n_failed": len(failures), "failed_ids": failures}
    (args.out_root / "run_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if failures and not args.allow_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
