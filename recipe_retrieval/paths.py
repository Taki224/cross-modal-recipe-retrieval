"""Repository path resolution helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


def get_project_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking up to ``pyproject.toml``."""
    origin = (start or Path(__file__)).resolve()
    candidates = [origin] if origin.is_dir() else [origin.parent]
    candidates.extend(candidates[0].parents)

    for directory in candidates:
        if (directory / "pyproject.toml").exists():
            return directory

    return Path(__file__).resolve().parent.parent


def resolve_image_path(image_path: str | Path, project_root: Path | None = None) -> Path:
    """Resolve dataset image paths, normalizing legacy relative prefixes."""
    root = project_root or get_project_root()
    cleaned = str(image_path)
    while cleaned.startswith("../"):
        cleaned = cleaned[3:]

    candidate = Path(cleaned)
    if candidate.is_absolute():
        return candidate

    resolved = (root / candidate).resolve()
    if resolved.exists():
        return resolved

    # Fall back to the original path if it exists relative to the caller's cwd.
    raw_path = Path(image_path)
    return raw_path.resolve() if raw_path.exists() else resolved


def find_first_existing(paths: Sequence[Path]) -> Path | None:
    """Return the first path in ``paths`` that exists on disk, or ``None``."""
    for path in paths:
        if path.exists():
            return path
    return None
