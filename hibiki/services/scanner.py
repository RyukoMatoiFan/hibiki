"""Audio file discovery."""

import os
from pathlib import Path

from hibiki.services.audio import SUPPORTED_EXTENSIONS

EXCLUDED = {".git", ".venv", "venv", "node_modules", "__pycache__", "models", ".private", ".claude"}


def scan_for_audio(path: Path, recursive: bool = True) -> list[Path]:
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported audio extension {path.suffix or '(none)'} for {path}")
        return [path]

    files = []
    for root, dirs, names in os.walk(path):
        dirs[:] = [d for d in dirs if d.casefold() not in EXCLUDED] if recursive else []
        for name in names:
            entry = Path(root) / name
            if entry.suffix.lower() in SUPPORTED_EXTENSIONS and entry.is_file():
                files.append(entry)
    return sorted(files, key=lambda p: (str(p).casefold(), str(p)))
