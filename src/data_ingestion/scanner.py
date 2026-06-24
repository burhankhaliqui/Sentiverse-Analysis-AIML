from __future__ import annotations

from pathlib import Path

from ..utils.paths import DATA_EXTENSIONS, PROJECT_ROOT


def scan_datasets(search_root: Path | None = None) -> list[Path]:
    root = search_root or PROJECT_ROOT.parent
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in DATA_EXTENSIONS:
            continue
        if "SentiVerse-AI" in path.parts and "datasets" not in path.parts:
            continue
        if any(part in {".venv", "node_modules", "__pycache__"} for part in path.parts):
            continue
        files.append(path)
    return sorted(files)
