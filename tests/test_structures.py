from __future__ import annotations

import json
import warnings
from pathlib import Path

from pymatgen.core import Composition, Structure


def test_all_candidate_cifs_parse_and_match_composition() -> None:
    root = Path(__file__).resolve().parents[1]
    records = json.loads(
        (root / "data/candidates/candidates_124.json").read_text(encoding="utf-8")
    )
    paths = sorted((root / "data/structures/candidates_124").glob("*.cif"))
    assert len(paths) == 124
    for path in paths:
        material_id = path.name.split("_", 1)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            structure = Structure.from_file(path)
        expected = Composition(records[material_id]["composition"])
        assert structure.composition.reduced_composition == expected.reduced_composition


def test_final_cifs_are_byte_identical_subset() -> None:
    root = Path(__file__).resolve().parents[1]
    candidate = {
        path.name.split("_", 1)[0]: path
        for path in (root / "data/structures/candidates_124").glob("*.cif")
    }
    final = list((root / "data/structures/final_97").glob("*.cif"))
    assert len(final) == 97
    for path in final:
        material_id = path.name.split("_", 1)[0]
        assert path.read_bytes() == candidate[material_id].read_bytes()
