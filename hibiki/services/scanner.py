"""Directory scanning for audio files"""

from pathlib import Path

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".aiff"}


def scan_for_audio(path: Path, recursive: bool = True) -> list[Path]:
    """Scan a path for audio files.

    If path is a file, returns it as a single-element list (if supported).
    If path is a directory, scans for all supported audio files.

    Args:
        path: File or directory path.
        recursive: Whether to scan subdirectories.

    Returns:
        Sorted list of audio file Paths.
    """
    path = Path(path)

    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [path]
        return []

    if not path.is_dir():
        return []

    files: list[Path] = []
    pattern = "**/*" if recursive else "*"

    for entry in path.glob(pattern):
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(entry)

    return sorted(files)
