#!/usr/bin/env python3
"""Verify the submitted candidate split and validation coverage."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from matcascade.audit import audit_release  # noqa: E402


def main() -> int:
    import json

    result = audit_release(ROOT)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
