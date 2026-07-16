from __future__ import annotations

import pytest

from matcascade.screening import StaticThresholds, filter_static, split_final, static_failure_reasons


def good_record(conductivity: float = 1.0) -> dict:
    return {
        "formula": "Li3ScCl6",
        "composition": {"Li": 3, "Sc": 1, "Cl": 6},
        "e_form": -1.0,
        "e_above_hull": 0.05,
        "band_gap_ind": 3.0,
        "reduction_potential": 0.5,
        "oxidation_potential": 4.0,
        "bulk_modulus": 40.0,
        "shear_modulus": 30.0,
        "conductivity_300K_mS_cm": conductivity,
    }


def test_static_filter_reports_failed_criterion() -> None:
    good = good_record()
    bad = good_record()
    bad["band_gap_ind"] = 1.9
    accepted, rejected = filter_static({"good": good, "bad": bad}, StaticThresholds())
    assert set(accepted) == {"good"}
    assert rejected == {"bad": ["band_gap"]}


def test_final_rule_is_strictly_greater_than() -> None:
    records = {
        "above": good_record(0.1000001),
        "equal": good_record(0.1),
        "below": good_record(0.01),
    }
    passed, failed = split_final(records)
    assert set(passed) == {"above"}
    assert set(failed) == {"equal", "below"}


@pytest.mark.parametrize(
    ("field", "boundary", "reason"),
    [
        ("e_form", 1.0, "formation_energy"),
        ("e_above_hull", 0.1000001, "energy_above_hull"),
        ("band_gap_ind", 2.0, "band_gap"),
        ("reduction_potential", 1.0, "reduction_potential"),
        ("oxidation_potential", 3.0, "oxidation_potential"),
        ("bulk_modulus", 100.0, "bulk_modulus"),
        ("shear_modulus", 100.0, "shear_modulus"),
    ],
)
def test_static_boundaries(field: str, boundary: float, reason: str) -> None:
    record = good_record()
    record[field] = boundary
    assert reason in static_failure_reasons(record, StaticThresholds())


def test_missing_formation_energy_is_not_silently_accepted() -> None:
    record = good_record()
    del record["e_form"]
    assert "formation_energy" in static_failure_reasons(record, StaticThresholds())


def test_excluded_element_is_reported() -> None:
    record = good_record()
    record["composition"] = {"Li": 3, "U": 1, "Cl": 6}
    thresholds = StaticThresholds(excluded_elements=frozenset({"U"}))
    assert "excluded_element" in static_failure_reasons(record, thresholds)


def test_non_finite_conductivity_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        split_final({"bad": good_record(float("nan"))})
