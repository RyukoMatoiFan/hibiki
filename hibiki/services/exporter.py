"""Multi-format caption/transcript export"""

import csv
import json
from datetime import datetime
from pathlib import Path


MODE_LABELS = {
    "caption": "caption",
    "transcribe": "transcript",
}


def _output_path_for(
    audio_path: Path,
    mode: str,
    fmt: str,
    output_dir: Path | None = None,
) -> Path:
    """Build the output file path.

    Args:
        audio_path: Source audio file.
        mode: "caption" or "transcribe".
        fmt: Output format extension (txt, json, srt, csv).
        output_dir: Optional override directory. If None, uses audio_path's parent.

    Returns:
        Path like ``song.caption.txt`` or ``out/song.transcript.json``.
    """
    stem = audio_path.stem
    label = MODE_LABELS.get(mode, mode)
    filename = f"{stem}.{label}.{fmt}"

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / filename
    return audio_path.parent / filename


def export(
    text: str,
    audio_path: Path,
    mode: str,
    fmt: str = "txt",
    output_dir: Path | None = None,
    metadata: dict | None = None,
) -> Path:
    """Export generated text to a file.

    Args:
        text: The caption or transcript text.
        audio_path: Source audio file path.
        mode: "caption" or "transcript".
        fmt: Output format — txt, json, srt, csv.
        output_dir: Optional output directory override.
        metadata: Optional audio metadata dict.

    Returns:
        Path to the written file.
    """
    out = _output_path_for(audio_path, mode, fmt, output_dir)

    if fmt == "txt":
        _export_txt(out, text)
    elif fmt == "json":
        _export_json(out, text, audio_path, metadata)
    elif fmt == "srt":
        _export_srt(out, text, metadata)
    elif fmt == "csv":
        _export_csv(out, text, audio_path, metadata)

    return out


def _export_txt(out: Path, text: str) -> None:
    out.write_text(text, encoding="utf-8")


def _export_json(out: Path, text: str, audio_path: Path, metadata: dict | None) -> None:
    data = {
        "audio_file": audio_path.name,
        "audio_path": str(audio_path),
        "text": text,
        "generated_at": datetime.now().isoformat(),
    }
    if metadata:
        data["metadata"] = metadata

    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _export_srt(out: Path, text: str, metadata: dict | None) -> None:
    duration = (metadata or {}).get("duration") or 5.0

    def fmt_time(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    srt = f"1\n{fmt_time(0)} --> {fmt_time(duration)}\n{text}\n"
    out.write_text(srt, encoding="utf-8")


def _export_csv(out: Path, text: str, audio_path: Path, metadata: dict | None) -> None:
    file_exists = out.exists()
    meta = metadata or {}

    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["audio_file", "text", "duration", "title", "artist", "album"])
        writer.writerow([
            audio_path.name,
            text,
            meta.get("duration", ""),
            meta.get("title", ""),
            meta.get("artist", ""),
            meta.get("album", ""),
        ])
