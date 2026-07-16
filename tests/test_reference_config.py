from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workflow/reference_pipeline"))

from workflow_utils import cfg_path  # noqa: E402


def test_reference_artifacts_default_to_outputs_root(tmp_path: Path) -> None:
    cfg = {
        "source_root": str(tmp_path / "source"),
        "outputs_root": str(tmp_path / "outputs"),
        "files": {"filtered": "stage/filtered.json"},
    }
    assert cfg_path(cfg, "filtered") == (tmp_path / "outputs/stage/filtered.json").resolve()
