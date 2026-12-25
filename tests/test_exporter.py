import csv
import json

import pytest

from hibiki.services import exporter as e

TEXT = "# Languages\nru, en\n\n# Lyrics\n[Verse]\nПривет\n\n[Chorus]\nHello"


@pytest.mark.parametrize("fmt", ["json", "jsonl"])
def test_structured(tmp_path, fmt):
    out = e.export(TEXT, tmp_path / "песня.wav", "transcribe", fmt, model="model")
    row = json.loads(out.read_text("utf-8"))
    assert row["text"] == TEXT and row["languages"] == ["ru", "en"]
    assert row["lyrics"].startswith("[Verse]")
    assert row["sections"][1] == {"name": "Chorus", "text": "Hello"}
    assert row["mode"] == "transcribe" and row["model"] == "model"
    assert "Привет" in out.read_text("utf-8")
    if fmt == "jsonl":
        assert len(out.read_text("utf-8").splitlines()) == 1


def test_multiple_segments(tmp_path):
    text = f"# Segment 1\n{TEXT}\n\n# Segment 2\n{TEXT}"
    row = e.make_record(text, tmp_path / "long.wav", "transcribe", "model", {})
    assert row["text"] == text
    assert row["languages"] == ["ru", "en"]
    assert len(row["sections"]) == 4
    assert row["lyrics"].count("Привет") == 2
    assert "# Segment" not in row["lyrics"]


def test_overwrite(tmp_path):
    path = tmp_path / "song.wav"
    for text in ("old", TEXT):
        out = e.export(text, path, "caption", "csv")
    with out.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["text"] == TEXT
    cue = e.export(TEXT, path, "transcribe", "srt", metadata={"duration": 3650.125})
    body = cue.read_text("utf-8").strip()
    assert "01:00:50,125" in body and "\n\n" not in body


def test_atomic(tmp_path, monkeypatch):
    path = tmp_path / "song.wav"
    out = e.export("old", path, "caption")

    def fail(src, dest):
        assert dest == out
        raise OSError("interrupted")

    monkeypatch.setattr(e.os, "replace", fail)
    with pytest.raises(OSError):
        e.export("new", path, "caption")
    assert out.read_text() == "old"
    assert list(tmp_path.iterdir()) == [out]


def test_collisions(tmp_path):
    sources = []
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        for name in ("song.wav", "song.mp3", "song_mp3.flac"):
            path = tmp_path / folder / name
            path.touch()
            sources.append(path)
    out = tmp_path / "out"
    paths = {e.export("ok", p, "caption", output_dir=out, input_root=tmp_path) for p in sources}
    assert len(paths) == 6 and out / "two/song_wav.caption.txt" in paths


@pytest.mark.parametrize("fmt", ["csv", "jsonl"])
def test_manifest(tmp_path, fmt):
    path = tmp_path / f"set.{fmt}"
    rows = [e.make_record(TEXT, tmp_path / "x.wav", mode, "model", {})
            for mode in ("caption", "transcribe")]
    e.write_records(path, rows)
    restored = e.read_manifest(path)
    assert len(restored) == 2
    assert restored[(rows[0]["file"], "caption")]["text"] == TEXT
