from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from hibiki.services import audio


@pytest.mark.parametrize("ext,keys", [
    ("mp3", ("TIT2", "TPE1", "TALB")), ("flac", ("title", "artist", "album")),
    ("m4a", ("©nam", "©ART", "©alb")), ("wma", ("Title", "Author", "WM/AlbumTitle")),
])
def test_tags(tmp_path, monkeypatch, ext, keys):
    info = SimpleNamespace(length=123, sample_rate=44100, channels=2)
    tags = dict(zip(keys, [["Песня"], ["Artist"], "Album"]))
    monkeypatch.setattr(audio, "MutagenFile", lambda p: SimpleNamespace(info=info, tags=tags))
    assert audio.get_metadata(tmp_path / f"x.{ext}") == dict(
        title="Песня", artist="Artist", album="Album", duration=123,
        sample_rate=44100, channels=2, format=ext)


def test_fallback(tmp_path, monkeypatch, caplog):
    def corrupt(path):
        raise ValueError("corrupt")

    monkeypatch.setattr(audio, "MutagenFile", corrupt)
    assert audio.get_metadata(tmp_path / "bad.mp3")["duration"] is None
    assert "corrupt" in caplog.text
    assert [audio.format_duration(t) for t in (None, 65.9, 3723)] == ["--:--", "1:05", "1:02:03"]


def test_decoder(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.shutil, "which", lambda cmd: None)
    assert not audio.check_ffmpeg()
    audio.require_decoder(tmp_path / "a.flac")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        audio.require_decoder(tmp_path / "a.webm")
    monkeypatch.setattr(audio.shutil, "which", lambda cmd: cmd)
    assert audio.check_ffmpeg()


def test_windows(tmp_path, caplog):
    path = tmp_path / "Музыка.wav"
    sf.write(path, np.arange(550, dtype="int16"), 100)
    with pytest.raises(RuntimeError):
        with audio.audio_chunks(path, 3, 1) as parts:
            assert [sf.info(p).frames for p in parts] == [300, 300, 150]
            np.testing.assert_array_equal(sf.read(parts[0])[0][-100:], sf.read(parts[1])[0][:100])
            raise RuntimeError
    assert not parts[0].parent.exists()
    sf.write(path, np.zeros(30100), 100)
    with audio.audio_chunks(path, 0) as parts:
        assert parts == [path]
    assert "truncated" in caplog.text
    with audio.audio_chunks(path) as parts:
        assert [sf.info(p).frames for p in parts] == [30000, 1100]
    assert not parts[0].parent.exists()
