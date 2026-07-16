from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure

from workflow_utils import cfg_path, load_config, read_json


HALOGENS = {"F", "Cl", "Br", "I"}
ANIONS = HALOGENS | {"O", "S", "Se", "N", "B", "H"}
TRIVALENT_HALIDE_METALS = {"Sc", "Y", "La", "Ce", "Pr", "Nd", "In", "Er", "Yb", "Lu"}
KNOWN_HALIDE_FAMILY_FORMULAS = {
    "Li3YCl6",
    "Li3YBr6",
    "Li3ScCl6",
    "Li3ScBr6",
    "Li3LaCl6",
    "Li3LaBr6",
    "Li3PrCl6",
    "Li3PrBr6",
    "Li3NdCl6",
    "Li3NdBr6",
    "Li2ScCl5",
    "Li2ScBr5",
    "LiScCl4",
    "LiScBr4",
    "LiPrCl4",
    "LiPrBr4",
    "LiLaBr4",
}


def crystal_system(spg: int | float | None) -> str:
    if spg is None or pd.isna(spg):
        return "unknown"
    spg = int(spg)
    if 1 <= spg <= 2:
        return "triclinic"
    if 3 <= spg <= 15:
        return "monoclinic"
    if 16 <= spg <= 74:
        return "orthorhombic"
    if 75 <= spg <= 142:
        return "tetragonal"
    if 143 <= spg <= 167:
        return "trigonal"
    if 168 <= spg <= 194:
        return "hexagonal"
    if 195 <= spg <= 230:
        return "cubic"
    return "unknown"


def periodic_distance(struct: Structure, frac_a, frac_b) -> float:
    diff = np.asarray(frac_b) - np.asarray(frac_a)
    diff -= np.round(diff)
    return float(np.linalg.norm(struct.lattice.get_cartesian_coords(diff)))


def li_network_dimension(struct: Structure, cutoff: float = 4.0) -> int:
    li_fracs = [site.frac_coords for site in struct if site.specie.symbol == "Li"]
    if not li_fracs:
        return 0

    cells = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    nodes = [(li_idx, cell) for cell in cells for li_idx in range(len(li_fracs))]
    parent = {node: node for node in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cart = {
        (li_idx, cell): struct.lattice.get_cartesian_coords(li_fracs[li_idx] + np.asarray(cell))
        for li_idx, cell in nodes
    }
    for idx_a, node_a in enumerate(nodes):
        li_a, cell_a = node_a
        ca = cart[node_a]
        for node_b in nodes[idx_a + 1 :]:
            li_b, cell_b = node_b
            if li_a == li_b and cell_a == cell_b:
                continue
            if float(np.linalg.norm(cart[node_b] - ca)) <= cutoff:
                union(node_a, node_b)

    best_rank = 0
    for li_idx in range(len(li_fracs)):
        root = find((li_idx, (0, 0, 0)))
        translations = [np.asarray(node[1], dtype=float) for node in nodes if find(node) == root]
        if translations:
            diffs = np.unique(np.asarray(translations), axis=0)
            best_rank = max(best_rank, int(np.linalg.matrix_rank(diffs)))
    return best_rank


def local_li_environment(struct: Structure, anion_symbols: set[str]) -> dict[str, float]:
    li_sites = [site for site in struct if site.specie.symbol == "Li"]
    anion_sites = [site for site in struct if site.specie.symbol in anion_symbols]
    if not li_sites or not anion_sites:
        return {
            "mean_li_li_nn_A": math.nan,
            "mean_li_li_coord_4A": math.nan,
            "mean_li_anion_nn_A": math.nan,
            "mean_li_anion_coord_shell": math.nan,
            "mean_li_anion_shell_cv": math.nan,
        }

    li_li_nn = []
    li_li_coord_4a = []
    for i, site_i in enumerate(li_sites):
        dists = [
            periodic_distance(struct, site_i.frac_coords, site_j.frac_coords)
            for j, site_j in enumerate(li_sites)
            if i != j
        ]
        if dists:
            arr = np.asarray(dists)
            li_li_nn.append(float(arr.min()))
            li_li_coord_4a.append(int(np.sum(arr <= 4.0)))

    li_anion_nn = []
    li_anion_coord = []
    li_anion_cv = []
    for li in li_sites:
        dists = np.asarray([periodic_distance(struct, li.frac_coords, an.frac_coords) for an in anion_sites])
        if not len(dists):
            continue
        dmin = float(dists.min())
        shell = dists[dists <= dmin + 0.45]
        li_anion_nn.append(dmin)
        li_anion_coord.append(len(shell))
        li_anion_cv.append(float(shell.std() / shell.mean()) if len(shell) > 1 else 0.0)

    return {
        "mean_li_li_nn_A": float(np.mean(li_li_nn)) if li_li_nn else math.nan,
        "mean_li_li_coord_4A": float(np.mean(li_li_coord_4a)) if li_li_coord_4a else math.nan,
        "mean_li_anion_nn_A": float(np.mean(li_anion_nn)) if li_anion_nn else math.nan,
        "mean_li_anion_coord_shell": float(np.mean(li_anion_coord)) if li_anion_coord else math.nan,
        "mean_li_anion_shell_cv": float(np.mean(li_anion_cv)) if li_anion_cv else math.nan,
    }


def youngs_modulus(k: float, g: float) -> float:
    return 9 * k * g / (3 * k + g) if k and g and (3 * k + g) else math.nan


def poisson_ratio(k: float, g: float) -> float:
    return (3 * k - 2 * g) / (2 * (3 * k + g)) if k and g and (3 * k + g) else math.nan


def build_dataframe(final_json: Path, conductivity_csv: Path) -> pd.DataFrame:
    data = read_json(final_json)
    cond = pd.read_csv(conductivity_csv).rename(columns={"ids": "material_id", "conductivity": "conductivity_300K_mScm"})
    rows = []
    for mid, entry in data.items():
        struct = Structure.from_str(entry["cif"], fmt="cif")
        comp = {str(k): float(v) for k, v in entry["composition"].items()}
        anion_symbols = {el for el, amt in comp.items() if amt > 0 and el in ANIONS}
        halogen_symbols = {el for el, amt in comp.items() if amt > 0 and el in HALOGENS}
        halogen_count = sum(comp.get(x, 0.0) for x in HALOGENS)
        li_count = comp.get("Li", 0.0)
        non_li_cations = {el for el, amt in comp.items() if amt > 0 and el not in anion_symbols and el != "Li"}

        li_per_x6 = li_count / halogen_count * 6.0 if halogen_count else math.nan
        non_li_cat_per_x6 = (
            sum(comp.get(el, 0.0) for el in non_li_cations) / halogen_count * 6.0 if halogen_count else math.nan
        )
        k = float(entry.get("bulk_modulus") or math.nan)
        g = float(entry.get("shear_modulus") or math.nan)
        row = {
            "material_id": mid,
            "formula": entry["formula"],
            "spg": entry["spg"],
            "crystal_system": crystal_system(entry["spg"]),
            "e_above_hull_eV_atom": entry["e_above_hull"],
            "band_gap_ind_eV": entry["band_gap_ind"],
            "reduction_potential_V": entry["reduction_potential"],
            "oxidation_potential_V": entry["oxidation_potential"],
            "ec_window_V": entry["electrochemical_stability_window"],
            "bulk_modulus_GPa": k,
            "shear_modulus_GPa": g,
            "youngs_modulus_GPa": youngs_modulus(k, g),
            "poisson_ratio": poisson_ratio(k, g),
            "pugh_K_over_G": k / g if g else math.nan,
            "anion_symbols": ";".join(sorted(anion_symbols)),
            "halogen_symbols": ";".join(sorted(halogen_symbols)),
            "is_halide_or_mixed_halide": bool(halogen_count > 0),
            "is_pure_halide": bool(halogen_count > 0 and anion_symbols <= HALOGENS),
            "li_per_X6": li_per_x6,
            "non_li_cation_per_X6": non_li_cat_per_x6,
            "non_li_cations": ";".join(sorted(non_li_cations)),
            "n_halogens": len(halogen_symbols),
            "n_non_li_cations": len(non_li_cations),
            "volume_per_halogen_A3": struct.volume / halogen_count if halogen_count else math.nan,
            "li_network_dim_cutoff_4A": li_network_dimension(struct, cutoff=4.0),
            "li3_mx6_like": bool(
                halogen_count > 0
                and abs(li_per_x6 - 3.0) <= 0.35
                and abs(non_li_cat_per_x6 - 1.0) <= 0.35
                and bool(non_li_cations & TRIVALENT_HALIDE_METALS)
            ),
            "known_halide_family_overlap": entry["formula"] in KNOWN_HALIDE_FAMILY_FORMULAS,
            "complex_halide_design_space": bool(halogen_count > 0 and (len(non_li_cations) >= 2 or len(halogen_symbols) >= 2)),
        }
        row.update(local_li_environment(struct, anion_symbols))
        rows.append(row)

    df = pd.DataFrame(rows).merge(cond[["material_id", "temperature", "conductivity_300K_mScm"]], on="material_id", how="left")
    return df


def write_summary(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "halide_validation_124.csv", index=False)

    hal = df[df["is_halide_or_mixed_halide"]]
    pure_hal = df[df["is_pure_halide"]]
    known_family = df[df["known_halide_family_overlap"]]
    top20 = df.sort_values("conductivity_300K_mScm", ascending=False).head(20)

    lines = []
    lines.append("Halide literature-guided validation of the 124 Alex/ICSD hits")
    lines.append(f"n_total = {len(df)}")
    lines.append(f"halide_or_mixed_halide = {len(hal)}")
    lines.append(f"pure_halide = {len(pure_hal)}")
    lines.append(f"Li3M(III)X6-like candidates = {int(df['li3_mx6_like'].sum())}")
    lines.append(f"known Li3MX6/Li2MX5/LiMX4 family overlaps = {len(known_family)}")
    lines.append(
        "complex halides with >=2 non-Li cations or >=2 halogens = "
        f"{int(hal['complex_halide_design_space'].sum())}/{len(hal)}"
    )
    lines.append("")
    lines.append("Anion family counts:")
    lines.append(df["anion_symbols"].value_counts().to_string())
    lines.append("")
    lines.append("Crystal system counts:")
    lines.append(df["crystal_system"].value_counts().to_string())
    lines.append("")
    lines.append("300 K conductivity (mS cm-1):")
    lines.append(df["conductivity_300K_mScm"].describe(percentiles=[0.25, 0.5, 0.75]).to_string())
    lines.append("")
    lines.append("Elastic descriptors:")
    for col in ["bulk_modulus_GPa", "shear_modulus_GPa", "youngs_modulus_GPa", "poisson_ratio", "pugh_K_over_G"]:
        lines.append(f"{col}:")
        lines.append(df[col].describe(percentiles=[0.25, 0.5, 0.75]).to_string())
    lines.append("")
    lines.append("Halide structural descriptors:")
    for col in [
        "li_per_X6",
        "volume_per_halogen_A3",
        "mean_li_li_nn_A",
        "mean_li_li_coord_4A",
        "mean_li_anion_nn_A",
        "mean_li_anion_coord_shell",
        "mean_li_anion_shell_cv",
        "li_network_dim_cutoff_4A",
    ]:
        lines.append(f"{col}:")
        lines.append(hal[col].describe(percentiles=[0.25, 0.5, 0.75]).to_string())
    lines.append("")
    cols = [
        "material_id",
        "formula",
        "conductivity_300K_mScm",
        "crystal_system",
        "li_per_X6",
        "volume_per_halogen_A3",
        "mean_li_li_coord_4A",
        "li_network_dim_cutoff_4A",
        "bulk_modulus_GPa",
        "shear_modulus_GPa",
        "ec_window_V",
    ]
    lines.append("Known halide family overlaps:")
    lines.append(known_family.sort_values("conductivity_300K_mScm", ascending=False)[cols].to_string(index=False))
    lines.append("")
    lines.append("Top-20 conductivity candidates:")
    lines.append(top20[cols].to_string(index=False))
    (output_dir / "halide_validation_124_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the final 124 hits with halide-SSE structural descriptors.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--final-json", default=None)
    parser.add_argument("--conductivity-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    final_json = Path(args.final_json) if args.final_json else cfg_path(cfg, "final_filter_json")
    conductivity_csv = Path(args.conductivity_csv) if args.conductivity_csv else cfg_path(cfg, "final_conductivity_csv")
    output_dir = Path(args.output_dir) if args.output_dir else cfg_path(cfg, "validation_dir")
    df = build_dataframe(final_json, conductivity_csv)
    write_summary(df, output_dir)
    print((output_dir / "halide_validation_124_summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
