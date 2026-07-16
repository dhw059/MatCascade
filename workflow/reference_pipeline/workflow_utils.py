from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


WORKFLOW_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "reference_pipeline_template.json"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    return cfg


def source_root(cfg: dict[str, Any]) -> Path:
    return Path(cfg["source_root"]).resolve()


def outputs_root(cfg: dict[str, Any]) -> Path:
    return Path(cfg.get("outputs_root", cfg["source_root"])).resolve()


def cfg_path(cfg: dict[str, Any], key: str, root_key: str = "outputs_root") -> Path:
    """Resolve a configured artifact path under the output root by default."""
    root = Path(cfg[root_key]).resolve()
    value = cfg["files"][key]
    path = Path(value)
    return path if path.is_absolute() else root / path


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(data: Any, path: str | Path, *, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False)


def is_single_element_formula(formula: str) -> bool:
    try:
        from pymatgen.core import Composition

        return len(Composition(formula).elements) == 1
    except Exception:
        tokens = re.findall(r"[A-Z][a-z]?", formula or "")
        return len(set(tokens)) == 1 and bool(tokens)


def material_class(formula: str) -> str:
    tokens = set(re.findall(r"[A-Z][a-z]?", formula or ""))
    if tokens & {"F", "Cl", "Br", "I"}:
        return "Halides"
    if "O" in tokens:
        return "Oxides"
    if tokens & {"S", "Se"}:
        return "Sulfides"
    return "Others"


def safe_formula_for_filename(formula: str) -> str:
    return re.sub(r"[^A-Za-z0-9().+-]+", "", formula or "unknown")


def parse_material_formula_temp_from_name(name: str) -> tuple[str, str, int] | None:
    match = re.match(r"(?P<mid>agm\d+|mp-\d+)_(?P<formula>.+)_(?P<temp>\d+)", name)
    if not match:
        return None
    return match.group("mid"), match.group("formula"), int(match.group("temp"))


def parse_material_dir(path: str | Path) -> tuple[str, str, int] | None:
    path = Path(path)
    temp_part = path.parent.name
    material_part = path.parent.parent.name
    if not temp_part.isdigit():
        return None
    match = re.match(r"(?P<mid>agm\d+|mp-\d+)_(?P<formula>.+)$", material_part)
    if not match:
        return None
    return match.group("mid"), match.group("formula"), int(temp_part)


def actinides() -> set[str]:
    try:
        from pymatgen.core.periodic_table import Element

        return {Element.from_Z(i).symbol for i in range(89, 104)}
    except Exception:
        return {
            "Ac",
            "Th",
            "Pa",
            "U",
            "Np",
            "Pu",
            "Am",
            "Cm",
            "Bk",
            "Cf",
            "Es",
            "Fm",
            "Md",
            "No",
            "Lr",
        }


def selected_fields(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "formula": entry.get("formula") or entry.get("formula_pretty"),
        "spg": entry.get("spg"),
        "e_above_hull": entry.get("e_above_hull") or entry.get("energy_above_hull"),
        "band_gap_ind": entry.get("band_gap_ind") or entry.get("band_gap"),
        "reduction_potential": entry.get("reduction_potential"),
        "oxidation_potential": entry.get("oxidation_potential"),
        "electrochemical_stability_window": entry.get("electrochemical_stability_window"),
        "bulk_modulus": entry.get("bulk_modulus"),
        "shear_modulus": entry.get("shear_modulus"),
    }
