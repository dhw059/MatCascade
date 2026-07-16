from __future__ import annotations

import argparse

from workflow_utils import actinides, cfg_path, load_config, read_json, write_json


def filter_band_gap_and_li(data: dict, band_gap_min: float) -> dict:
    return {
        mid: entry
        for mid, entry in data.items()
        if entry.get("band_gap_ind") is not None
        and float(entry.get("band_gap_ind")) > band_gap_min
        and "Li" in entry.get("composition", {})
    }


def merge_elastic(data: dict, bulk_data: dict, shear_data: dict) -> dict:
    merged = {}
    for mid, entry in data.items():
        item = dict(entry)
        if mid in bulk_data and item.get("bulk_modulus") is None:
            item["bulk_modulus"] = bulk_data[mid]
        if mid in shear_data and item.get("shear_modulus") is None:
            item["shear_modulus"] = shear_data[mid]
        merged[mid] = item
    return merged


def filter_redox(data: dict, ered_max: float, eox_min: float) -> dict:
    return {
        mid: entry
        for mid, entry in data.items()
        if entry.get("reduction_potential") is not None
        and entry.get("oxidation_potential") is not None
        and float(entry["reduction_potential"]) < ered_max
        and float(entry["oxidation_potential"]) > eox_min
    }


def filter_excluded_elements(data: dict, excluded: set[str]) -> dict:
    return {
        mid: entry
        for mid, entry in data.items()
        if not (excluded & set(entry.get("composition", {}).keys()))
    }


def filter_elastic(data: dict, bulk_max: float, shear_max: float) -> dict:
    return {
        mid: entry
        for mid, entry in data.items()
        if entry.get("bulk_modulus") is not None
        and entry.get("shear_modulus") is not None
        and float(entry["bulk_modulus"]) < bulk_max
        and float(entry["shear_modulus"]) < shear_max
    }


def run_all(cfg: dict) -> None:
    t = cfg["thresholds"]

    f1 = cfg_path(cfg, "filtered_1_hull")
    f2 = cfg_path(cfg, "filtered_2_band_gap")
    f3 = cfg_path(cfg, "filtered_3_redox")
    f3e = cfg_path(cfg, "filtered_3_redox_elastic")
    f4 = cfg_path(cfg, "filtered_4_redox_rigorous")
    f5 = cfg_path(cfg, "filtered_5_elements")
    f6 = cfg_path(cfg, "filtered_6_elastic")

    if f1.exists():
        data1 = read_json(f1)
        data2 = filter_band_gap_and_li(data1, t["band_gap_ind_min_eV"])
        write_json(data2, f2)
        print(f"{f2.name}: {len(data2)}")
    else:
        print(f"skip band-gap filter; missing {f1}")

    if f3.exists():
        bulk_path = cfg_path(cfg, "bulk_predictions")
        shear_path = cfg_path(cfg, "shear_predictions")
        if bulk_path.exists() and shear_path.exists():
            merged = merge_elastic(read_json(f3), read_json(bulk_path), read_json(shear_path))
            write_json(merged, f3e)
            print(f"{f3e.name}: {len(merged)}")
        else:
            print("skip elastic merge; bulk/shear prediction JSON missing")
    else:
        print(f"skip elastic merge; missing {f3}")

    redox_input = f3e if f3e.exists() else f3
    if redox_input.exists():
        data4 = filter_redox(
            read_json(redox_input),
            t["reduction_potential_max_V"],
            t["oxidation_potential_min_V"],
        )
        write_json(data4, f4)
        print(f"{f4.name}: {len(data4)}")
    else:
        print(f"skip redox filter; missing {redox_input}")

    if f4.exists():
        excluded = set(cfg.get("excluded_elements", [])) | actinides()
        data5 = filter_excluded_elements(read_json(f4), excluded)
        write_json(data5, f5)
        print(f"{f5.name}: {len(data5)}")
    else:
        print(f"skip element filter; missing {f4}")

    if f5.exists():
        data6 = filter_elastic(
            read_json(f5),
            t["bulk_modulus_max_GPa"],
            t["shear_modulus_max_GPa"],
        )
        write_json(data6, f6)
        print(f"{f6.name}: {len(data6)}")
    else:
        print(f"skip elastic filter; missing {f5}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply static Alexandria-PBE screening filters.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--all", action="store_true", help="Run all filters that have available inputs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.all:
        run_all(cfg)
    else:
        raise SystemExit("Use --all for the configured paper workflow.")


if __name__ == "__main__":
    main()
