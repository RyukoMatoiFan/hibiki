import pytest

from hibiki.services.scanner import scan_for_audio


def test_single(tmp_path):
    path = tmp_path / "Песня.MP3"
    path.touch()
    assert scan_for_audio(path) == [path]
    bad = tmp_path / "track.pdf"
    bad.touch()
    with pytest.raises(ValueError, match="Unsupported.*pdf"):
        scan_for_audio(bad)


def test_scan(tmp_path):
    for folder in (".git", ".venv", "venv", "models", ".private", "__pycache__", "node_modules", "album"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "x.OPUS").touch()
    for name in ("Я.WAV", "z.webm", "notes.md", "B.aif"):
        (tmp_path / name).touch()
    root = [tmp_path / name for name in ("B.aif", "z.webm", "Я.WAV")]
    assert scan_for_audio(tmp_path, False) == root
    assert scan_for_audio(tmp_path) == [tmp_path / "album/x.OPUS", *root]
