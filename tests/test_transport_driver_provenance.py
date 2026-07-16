from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_driver():
    transport_dir = ROOT / "workflow/transport"
    sys.path.insert(0, str(transport_dir))
    path = transport_dir / "run_mlp_conductivity.py"
    spec = importlib.util.spec_from_file_location("matcascade_mlp_driver", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_mattersim_checkpoint_is_recordable() -> None:
    driver = load_driver()
    args = argparse.Namespace(
        checkpoint_path=None,
        model_id="mattersim-v1.0.0-5M",
        md_engine="ase",
    )
    checkpoint, source = driver.effective_checkpoint(args)
    assert checkpoint is not None
    assert checkpoint.name == "mattersim-v1.0.0-5M.pth"
    assert source == "driver_default"


def test_explicit_checkpoint_is_recordable(tmp_path: Path) -> None:
    driver = load_driver()
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.write_bytes(b"test artifact")
    args = argparse.Namespace(
        checkpoint_path=checkpoint,
        model_id="manuscript_transport_mlp",
        md_engine="ase",
    )
    actual, source = driver.effective_checkpoint(args)
    assert actual == checkpoint.resolve()
    assert source == "explicit_argument"


def test_rejects_checkpoint_that_loader_would_ignore(tmp_path: Path) -> None:
    driver = load_driver()
    args = argparse.Namespace(
        checkpoint_path=tmp_path / "unused.ckpt",
        model_id="grace-2l-oam-l",
        md_engine="ase",
    )
    with pytest.raises(ValueError, match="would not be consumed"):
        driver.effective_checkpoint(args)
