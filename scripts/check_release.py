#!/usr/bin/env python3
"""Run the release audit without requiring package installation."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from matcascade.audit import audit_release  # noqa: E402


def main() -> int:
    result = audit_release(ROOT)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
