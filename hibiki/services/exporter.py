"""Atomic per-track exports and dataset manifests."""

import csv
import json
import os
import re
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from hibiki.services.audio import SUPPORTED_EXTENSIONS

MODE_LABELS = {"caption": "caption", "transcribe": "transcript"}
FIELDS = ("file", "mode", "model", "duration", "sample_rate", "channels", "format",
          "metadata", "text", "languages", "sections", "lyrics", "audio_file",
          "title", "artist", "album")


def _stems(parent):
    files = sorted(p for p in parent.iterdir()
                   if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file())
    counts = Counter(p.stem.casefold() for p in files)
    reserved = set(counts)
    names = {}
    for path in files:
        stem = path.stem
        if counts[stem.casefold()] > 1:
            stem += "_" + path.suffix[1:].lower()
            while stem.casefold() in reserved:
                stem += "_"
            reserved.add(stem.casefold())
        names[path] = stem
    return names


def _output_path_for(audio_path: Path, mode: str, fmt: str, output_dir=None,
                     input_root=None, cache=None) -> Path:
    parent = audio_path.parent
    if cache is None:
        cache = {}
    if parent not in cache:
        cache[parent] = _stems(parent)
    stem = cache[parent].get(audio_path, audio_path.stem)
    folder = output_dir or parent
    if output_dir and input_root:
        folder /= parent.relative_to(input_root)
    return folder / f"{stem}.{MODE_LABELS[mode]}.{fmt}"


@contextmanager
def _atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False)
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _structured(text):
    result = {}
    parts = re.split(r"(?im)^#[ \t]*(languages|lyrics|segment \d+)\b[ \t]*:?[ \t]*", text)
    languages, lyrics = [], []
    for header, body in zip(parts[1::2], parts[2::2]):
        if header.lower() == "languages":
            languages.extend(s.strip(" \t-*") for s in re.split(r"[,;\n]+", body.strip()) if s.strip())
        elif header.lower() == "lyrics":
            lyrics.append(body.strip())
    if languages:
        result["languages"] = list(dict.fromkeys(languages))
    if lyrics:
        result["lyrics"] = "\n\n".join(lyrics)
    blocks = re.split(r"(?m)^[ \t]*\[([^\]\n]+)\]", result.get("lyrics", text))
    if len(blocks) > 1:
        result["sections"] = [{"name": name, "text": body.strip()}
                              for name, body in zip(blocks[1::2], blocks[2::2])]
    return result


def make_record(text, path, mode, model, metadata):
    row = dict(file=str(path.resolve()), audio_file=path.name, audio_path=str(path),
               mode=mode, model=model, text=text, metadata=metadata,
               generated_at=datetime.now().isoformat())
    for field in ("duration", "sample_rate", "channels", "title", "artist", "album"):
        row[field] = metadata.get(field)
    row["format"] = metadata.get("format") or path.suffix[1:].lower()
    if mode == "transcribe":
        row.update(_structured(text))
    return row


def write_records(path, rows):
    with _atomic(path) as stream:
        if path.suffix.lower() == ".csv":
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                                 for k, v in row.items()})
        else:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_manifest(path):
    if not path or not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        if path.suffix.lower() == ".csv":
            rows = csv.DictReader(stream)
            if rows.fieldnames and not {"file", "mode", "text"}.issubset(rows.fieldnames):
                raise ValueError(f"Unrecognized manifest columns in {path}")
        else:
            rows = (json.loads(line) for line in stream if line.strip())
        return {(row["file"], row["mode"]): row for row in rows}


def recover_record(path, fmt, audio_path, mode):
    """Rebuild missing manifest entries without attributing old text to a new model."""
    from hibiki.services.audio import get_metadata

    model = None
    with path.open(encoding="utf-8", newline="") as stream:
        if fmt == "csv":
            row = next(csv.DictReader(stream))
            text, model = row["text"], row.get("model")
        elif fmt in ("json", "jsonl"):
            row = json.load(stream)
            text, model = row["text"], row.get("model")
        else:
            text = stream.read()
            if fmt == "srt":
                text = "\n".join(text.splitlines()[2:]).strip()
    return make_record(text, audio_path, mode, model, get_metadata(audio_path))


def _subtitle(text, duration):
    milliseconds = max(1, round((duration or 5) * 1000))
    seconds, ms = divmod(milliseconds, 1000)
    minutes, s = divmod(seconds, 60)
    h, m = divmod(minutes, 60)
    body = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not body:
        raise ValueError("Empty subtitle")
    return f"1\n00:00:00,000 --> {h:02d}:{m:02d}:{s:02d},{ms:03d}\n{body}\n\n"


def export(text: str, audio_path: Path, mode: str, fmt="txt", output_dir=None,
           metadata=None, model=None, input_root=None, *, target=None, record=None) -> Path:
    out = target or _output_path_for(audio_path, mode, fmt, output_dir, input_root)
    row = record or make_record(text, audio_path, mode, model, metadata or {})
    if fmt in ("csv", "jsonl"):
        write_records(out, [row])
    else:
        with _atomic(out) as stream:
            if fmt == "txt":
                stream.write(text)
            elif fmt == "json":
                json.dump(row, stream, indent=2, ensure_ascii=False)
            elif fmt == "srt":
                stream.write(_subtitle(text, row["duration"]))
            else:
                raise ValueError(f"Unknown format {fmt}")
    return out
