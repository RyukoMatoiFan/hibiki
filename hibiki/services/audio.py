"""Audio metadata extraction"""

import logging
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from mutagen import File as MutagenFile

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".aiff", ".aif", ".opus", ".webm"}
DIRECT = {".wav", ".flac", ".ogg", ".aif", ".aiff"}
logger = logging.getLogger(__name__)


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
            raise ValueError("unrecognized metadata format")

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
                "title": ["TIT2", "Title", "title", "TITLE", "\xa9nam"],
                "artist": ["TPE1", "Author", "artist", "ARTIST", "\xa9ART"],
                "album": ["TALB", "WM/AlbumTitle", "album", "ALBUM", "\xa9alb"],
            }
            for field, keys in tag_map.items():
                for key in keys:
                    if key in audio.tags:
                        val = audio.tags[key]
                        meta[field] = str(val[0]) if isinstance(val, list) else str(val)
                        break
    except Exception as exc:
        logger.warning("Cannot read metadata for %s (%s)", path, exc)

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


def check_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def require_decoder(path: Path) -> None:
    if path.suffix.lower() not in DIRECT and not check_ffmpeg():
        raise RuntimeError(f"Install ffmpeg and add it to PATH to decode {path.suffix} audio.")


def _decode(path: Path, target: Path) -> None:
    require_decoder(path)
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path.resolve()),
         "-vn", "-ac", "1", "-ar", "16000", str(target)],
        capture_output=True, encoding="utf-8", errors="replace",
    )
    if result.returncode:
        raise ValueError(f"ffmpeg could not decode {path} ({result.stderr.strip()})")


@contextmanager
def audio_chunks(path: Path, seconds: int = 300, overlap: int = 10, metadata=None):
    """Keep decoded audio and slices alive only while inference consumes them."""
    import soundfile as sf

    if seconds < 0 or overlap < 0 or (seconds and overlap >= seconds):
        raise ValueError("Chunk overlap must be smaller than the positive chunk length")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = path
        if path.suffix.lower() not in DIRECT:
            source = root / "decoded.wav"
            _decode(path, source)

        with sf.SoundFile(source) as stream:
            rate = stream.samplerate
            duration = len(stream) / rate
            if metadata is not None:
                metadata["duration"] = duration
                if source == path:
                    metadata.update(sample_rate=rate, channels=stream.channels)
            if duration > 300 and (not seconds or seconds > 300):
                logger.warning("%s exceeds 300s and will be truncated within each oversized window", path)
            if not seconds or duration <= seconds:
                yield [source]
                return

            chunks = []
            for start in range(0, len(stream), (seconds - overlap) * rate):
                stream.seek(start)
                chunk = root / f"{len(chunks)}.wav"
                sf.write(chunk, stream.read(seconds * rate, dtype="float32"), rate, subtype="FLOAT")
                chunks.append(chunk)
                if stream.tell() >= len(stream):
                    break
            yield chunks
