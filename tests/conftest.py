"""Pytest configuration for Cross-Modal Recipe Retrieval."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_SRC = REPO_ROOT / "ui" / "src"

for path in (str(REPO_ROOT), str(UI_SRC)):
    if path not in sys.path:
        sys.path.insert(0, path)
