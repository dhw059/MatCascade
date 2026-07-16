from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from workflow_utils import WORKFLOW_ROOT, cfg_path, load_config, material_class, read_json


CLASS_COLORS = {
    "Halides": "#2A9D8F",
    "Oxides": "#457B9D",
    "Sulfides": "#E76F51",
    "Others": "#B08968",
}


def load_final_dataframe(cfg: dict) -> pd.DataFrame:
    final_json = read_json(cfg_path(cfg, "final_filter_json"))
    cond = pd.read_csv(cfg_path(cfg, "final_conductivity_csv"))
    rows = []
    for _, crow in cond.iterrows():
        mid = crow["ids"]
        if mid not in final_json:
            continue
        entry = final_json[mid]
        formula = entry.get("formula", crow.get("formula", ""))
        rows.append(
            {
                "ID": mid,
                "Composition": formula,
                "Ehull": entry.get("e_above_hull"),
                "Band gap (eV)": entry.get("band_gap_ind"),
                "Ered": entry.get("reduction_potential"),
                "Eox": entry.get("oxidation_potential"),
                "Electrochemical window (V)": entry.get("electrochemical_stability_window"),
                "Bulk modulus (GPa)": entry.get("bulk_modulus"),
                "Shear modulus (GPa)": entry.get("shear_modulus"),
                "conductivity_300K": crow.get("conductivity"),
                "class": material_class(formula),
            }
        )
    return pd.DataFrame(rows)


def scatter(df: pd.DataFrame, x: str, y: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    for cls, color in CLASS_COLORS.items():
        sub = df[df["class"] == cls]
        if len(sub):
            ax.scatter(sub[x], sub[y], s=55, alpha=0.82, edgecolor="white", linewidth=0.5, label=cls, color=color)
    ax.set_xlabel(x)
    ax.set_ylabel("300 K conductivity (mS/cm)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def histogram(df: pd.DataFrame, col: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.hist(df[col].dropna(), bins=28, color="#4C78A8", alpha=0.85)
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot cleaned screening summary figures for the final hit set.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.output_dir) if args.output_dir else WORKFLOW_ROOT / "plots"
    out.mkdir(parents=True, exist_ok=True)
    df = load_final_dataframe(cfg)
    df.to_csv(out / "final_124_screening_summary.csv", index=False)

    for x in ["Ered", "Eox", "Band gap (eV)", "Ehull", "Bulk modulus (GPa)", "Shear modulus (GPa)"]:
        scatter(df, x, "conductivity_300K", out / f"{x.replace(' ', '_').replace('/', '_')}_vs_conductivity.png")
    for col in ["conductivity_300K", "Electrochemical window (V)", "Band gap (eV)", "Ehull"]:
        histogram(df, col, out / f"{col.replace(' ', '_').replace('/', '_')}_hist.png")
    print(f"wrote plots and summary CSV -> {out}")


if __name__ == "__main__":
    main()
