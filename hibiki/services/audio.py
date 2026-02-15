"""Audio metadata extraction"""

from pathlib import Path

from mutagen import File as MutagenFile

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".aiff"}


def get_metadata(path: Path) -> dict:
    """Extract metadata from an audio file.

    Returns:
        Dict with keys: duration, format, sample_rate, channels, title, artist, album.
    """
    path = Path(path)
    meta = {
        "duration": None,
        "format": path.suffix.lower().lstrip("."),
        "sample_rate": None,
        "channels": None,
        "title": None,
        "artist": None,
        "album": None,
    }

    try:
        audio = MutagenFile(str(path))
        if audio is None:
            return meta

        if hasattr(audio, "info"):
            info = audio.info
            if hasattr(info, "length"):
                meta["duration"] = info.length
            if hasattr(info, "sample_rate"):
                meta["sample_rate"] = info.sample_rate
            if hasattr(info, "channels"):
                meta["channels"] = info.channels

        if audio.tags:
            tag_map = {
                "title": ["TIT2", "title", "TITLE", "\xa9nam"],
                "artist": ["TPE1", "artist", "ARTIST", "\xa9ART"],
                "album": ["TALB", "album", "ALBUM", "\xa9alb"],
            }
            for field, keys in tag_map.items():
                for key in keys:
                    if key in audio.tags:
                        val = audio.tags[key]
                        meta[field] = str(val[0]) if isinstance(val, list) else str(val)
                        break
    except Exception:
        pass

    return meta


def format_duration(seconds: float | None) -> str:
    """Format seconds to MM:SS or HH:MM:SS."""
    if seconds is None:
        return "--:--"

    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
