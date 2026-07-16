from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.core import Element, Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry
from tqdm import tqdm

from workflow_utils import cfg_path, load_config, read_json, write_json


EV_PER_A3_TO_GPA = 160.21766208


def chemsys_from_structure(struct: Structure) -> str:
    return "-".join(sorted(el.symbol for el in struct.composition.elements))


def get_mp_entries(rester, chemsys: str, cache_dir: Path) -> list:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{chemsys}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)
    entries = rester.get_entries_in_chemsys(chemsys)
    with cache_path.open("wb") as fh:
        pickle.dump(entries, fh)
    return entries


def electrochemical_window(pd: PhaseDiagram, entry: ComputedStructureEntry, entries: list) -> tuple[float, float, float]:
    li_entries = [e for e in entries if e.composition.reduced_formula == "Li"]
    if not li_entries:
        return np.nan, np.nan, np.nan
    uli0 = min(li_entries, key=lambda e: e.energy_per_atom).energy_per_atom

    profile = pd.get_element_profile(Element("Li"), entry.composition)
    voltages = []
    evolutions = []
    for item in profile:
        voltages.append(-(item["chempot"] - uli0))
        evolutions.append(item["evolution"])
    if not voltages:
        return np.nan, np.nan, np.nan

    reduction = min(voltages, key=lambda v: abs(evolutions[voltages.index(v)]))
    oxidation = next((v for v, e in zip(voltages, evolutions) if e < -0.2), np.nan)
    window = oxidation - reduction if np.isfinite(oxidation) and np.isfinite(reduction) else np.nan
    return float(reduction), float(oxidation), float(window)


def get_relaxed_entry(record: dict, model_name: str | None, fmax: float, relax_cell: bool) -> ComputedStructureEntry:
    struct = Structure.from_str(record["cif"], fmt="cif")
    correction = float(record.get("correction") or 0.0)

    if model_name:
        from matcalc import PESCalculator, RelaxCalc

        calculator = PESCalculator.load_universal(model_name)
        relax_calc = RelaxCalc(calculator, fmax=fmax, relax_cell=relax_cell, relax_atoms=True)
        result = relax_calc.calc(struct)
        struct = result["final_structure"]
        energy = float(result["energy"])
    else:
        energy = record.get("energy_corrected", record.get("energy_total"))
        if energy is None:
            raise ValueError("record has no energy_corrected or energy_total")
        energy = float(energy)
    return ComputedStructureEntry(struct, energy, correction=correction)


def run_redox(args: argparse.Namespace) -> None:
    from mp_api.client import MPRester

    data = read_json(args.input)
    out = {}
    api_key = args.mp_api_key or os.environ.get("MP_API_KEY")
    if not api_key:
        raise RuntimeError("Set --mp-api-key or MP_API_KEY for electrochemical window calculations.")

    cache_dir = Path(args.cache_dir)
    with MPRester(api_key) as rester:
        for mid, record in tqdm(data.items(), desc="redox"):
            item = dict(record)
            try:
                entry = get_relaxed_entry(record, args.model, args.fmax, args.relax_cell)
                chemsys = chemsys_from_structure(entry.structure)
                entries = get_mp_entries(rester, chemsys, cache_dir)
                pd = PhaseDiagram(entries + [entry])
                ered, eox, window = electrochemical_window(pd, entry, entries)
                item["reduction_potential"] = ered
                item["oxidation_potential"] = eox
                item["electrochemical_stability_window"] = window
            except Exception as exc:
                item["redox_error"] = str(exc)
            out[mid] = item
    write_json(out, args.output)
    print(f"wrote {args.output}")


def run_elastic(args: argparse.Namespace) -> None:
    from matcalc import ElasticityCalc, PESCalculator

    data = read_json(args.input)
    calculator = PESCalculator.load_universal(args.model)
    elasticity = ElasticityCalc(calculator, relax_structure=args.relax_structure)

    out = {}
    for mid, record in tqdm(data.items(), desc="elastic"):
        item = dict(record)
        try:
            struct = Structure.from_str(record["cif"], fmt="cif")
            result = elasticity.calc(struct)
            item["bulk_modulus"] = float(result["bulk_modulus_vrh"]) * EV_PER_A3_TO_GPA
            item["shear_modulus"] = float(result["shear_modulus_vrh"]) * EV_PER_A3_TO_GPA
        except Exception as exc:
            item["elastic_error"] = str(exc)
        out[mid] = item
    write_json(out, args.output)
    print(f"wrote {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional static property recomputation using matcalc/MP.")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    redox = sub.add_parser("redox")
    redox.add_argument("--input", default=None)
    redox.add_argument("--output", default=None)
    redox.add_argument("--model", default=None, help="matcalc universal model name; omit to use stored energies.")
    redox.add_argument("--mp-api-key", default=None)
    redox.add_argument("--cache-dir", default="mp_chemsys_cache")
    redox.add_argument("--fmax", type=float, default=1e20)
    redox.add_argument("--relax-cell", action="store_true")

    elastic = sub.add_parser("elastic")
    elastic.add_argument("--input", default=None)
    elastic.add_argument("--output", default=None)
    elastic.add_argument("--model", default="chgnet")
    elastic.add_argument("--relax-structure", action="store_true")

    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "redox":
        if args.input is None:
            args.input = str(cfg_path(cfg, "filtered_2_band_gap"))
        if args.output is None:
            args.output = str(cfg_path(cfg, "filtered_3_redox"))
        run_redox(args)
    elif args.command == "elastic":
        if args.input is None:
            args.input = str(cfg_path(cfg, "filtered_3_redox"))
        if args.output is None:
            args.output = str(cfg_path(cfg, "filtered_3_redox_elastic"))
        run_elastic(args)


if __name__ == "__main__":
    main()
