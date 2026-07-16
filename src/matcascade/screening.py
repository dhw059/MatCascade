from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


ELEMENT_RE = re.compile(r"[A-Z][a-z]?")


@dataclass(frozen=True)
class StaticThresholds:
    formation_energy_max_eV_atom: float = 1.0
    energy_above_hull_max_eV_atom: float = 0.1
    li_atomic_fraction_min: float = 0.1
    band_gap_min_eV: float = 2.0
    reduction_potential_max_V: float = 1.0
    oxidation_potential_min_V: float = 3.0
    bulk_modulus_max_GPa: float = 100.0
    shear_modulus_max_GPa: float = 100.0
    excluded_elements: frozenset[str] = field(default_factory=frozenset)


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def element_symbols(record: Mapping[str, Any]) -> set[str]:
    composition = record.get("composition")
    if isinstance(composition, Mapping):
        return {str(key) for key in composition}
    formula = str(record.get("formula") or record.get("formula_pretty") or "")
    return set(ELEMENT_RE.findall(formula))


def li_atomic_fraction(record: Mapping[str, Any]) -> float | None:
    composition = record.get("composition")
    if not isinstance(composition, Mapping):
        return finite_number(record.get("li_atomic_fraction"))
    values: dict[str, float] = {}
    for key, value in composition.items():
        number = finite_number(value)
        if number is not None and number >= 0:
            values[str(key)] = number
    total = sum(values.values())
    return values.get("Li", 0.0) / total if total > 0 else None


def _get(record: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = finite_number(record.get(key))
        if value is not None:
            return value
    return None


def static_failure_reasons(record: Mapping[str, Any], thresholds: StaticThresholds) -> list[str]:
    reasons: list[str] = []
    formation = _get(record, "formation_energy_eV_atom", "e_form")
    if formation is None or formation >= thresholds.formation_energy_max_eV_atom:
        reasons.append("formation_energy")

    hull = _get(record, "energy_above_hull_eV_atom", "e_above_hull", "energy_above_hull")
    if hull is None or hull > thresholds.energy_above_hull_max_eV_atom:
        reasons.append("energy_above_hull")

    li_fraction = li_atomic_fraction(record)
    if li_fraction is None or li_fraction <= thresholds.li_atomic_fraction_min:
        reasons.append("li_atomic_fraction")

    gap = _get(record, "band_gap_eV", "band_gap_ind", "band_gap")
    if gap is None or gap <= thresholds.band_gap_min_eV:
        reasons.append("band_gap")

    reduction = _get(record, "reduction_potential_V", "reduction_potential")
    if reduction is None or reduction >= thresholds.reduction_potential_max_V:
        reasons.append("reduction_potential")

    oxidation = _get(record, "oxidation_potential_V", "oxidation_potential")
    if oxidation is None or oxidation <= thresholds.oxidation_potential_min_V:
        reasons.append("oxidation_potential")

    bulk = _get(record, "bulk_modulus_GPa", "bulk_modulus")
    if bulk is None or bulk >= thresholds.bulk_modulus_max_GPa:
        reasons.append("bulk_modulus")

    shear = _get(record, "shear_modulus_GPa", "shear_modulus")
    if shear is None or shear >= thresholds.shear_modulus_max_GPa:
        reasons.append("shear_modulus")

    if element_symbols(record) & set(thresholds.excluded_elements):
        reasons.append("excluded_element")
    return reasons


def filter_static(records: Mapping[str, Mapping[str, Any]], thresholds: StaticThresholds) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    accepted: dict[str, dict[str, Any]] = {}
    rejected: dict[str, list[str]] = {}
    for material_id, record in records.items():
        reasons = static_failure_reasons(record, thresholds)
        if reasons:
            rejected[str(material_id)] = reasons
        else:
            accepted[str(material_id)] = dict(record)
    return accepted, rejected


def split_final(
    records: Mapping[str, Mapping[str, Any]],
    threshold_mS_cm: float = 0.1,
    field: str = "conductivity_300K_mS_cm",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Split with the manuscript's strict rule: conductivity > threshold."""
    passed: dict[str, dict[str, Any]] = {}
    failed: dict[str, dict[str, Any]] = {}
    for material_id, record in records.items():
        conductivity = finite_number(record.get(field))
        if conductivity is None:
            raise ValueError(f"{material_id}: missing or non-finite {field}")
        target = passed if conductivity > threshold_mS_cm else failed
        target[str(material_id)] = dict(record)
    return passed, failed


def classify_formula(formula: str) -> str:
    elements = set(ELEMENT_RE.findall(formula or ""))
    if elements & {"F", "Cl", "Br", "I"}:
        return "halide"
    if "O" in elements:
        return "oxide"
    if "B" in elements and "H" in elements:
        return "borohydride"
    if elements & {"S", "Se"}:
        return "chalcogenide"
    return "other"


def class_counts(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        key = classify_formula(str(record.get("formula", "")))
        counts[key] = counts.get(key, 0) + 1
    return counts
