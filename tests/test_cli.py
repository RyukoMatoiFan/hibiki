from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

import hibiki.cli as app
from hibiki.services.exporter import read_manifest


@pytest.fixture
def track(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "Песня.wav"
    sf.write(path, np.zeros(4000), 1000)
    return path


@pytest.fixture
def factory(monkeypatch):
    provider = Mock()
    provider.return_value.run.return_value = "hello"
    monkeypatch.setattr(app, "ACEStepProvider", provider)
    monkeypatch.setattr(app, "clear_cuda_cache", Mock())
    return provider


def invoke(*args):
    return CliRunner().invoke(app.cli, ["-i", ".", *args])


@pytest.mark.parametrize("args", [[], ["-c", "--max-tokens", "0"], ["-c", "--chunk-seconds", "-1"],
                                  ["-t", "--chunk-overlap", "-1"], ["-t", "--chunk-seconds", "10"]])
def test_bad_args(track, args):
    assert invoke(*args).exit_code == 2


def test_dry_run(track, factory):
    result = invoke("-c", "--dry-run", "-o", "out")
    assert result.exit_code == 0 and "process" in result.output
    assert "Песня.caption.txt" in result.output and not (track.parent / "out").exists()
    track.with_suffix(".caption.txt").touch()
    assert "skip" in invoke("-c", "--dry-run").output
    assert invoke("-c").exit_code == 0
    factory.assert_not_called()


@pytest.mark.parametrize("fmt", ["jsonl", "csv"])
def test_resume(track, factory, fmt):
    manifest = track.parent / f"data.{fmt}"
    args = ["-c", "-t", "--model", "org/name", "--manifest", manifest.name, "-f", "csv"]
    result = invoke(*args)
    assert result.exit_code == 0, result.output
    factory.assert_called_once()
    provider = factory.return_value
    provider.set_mode.assert_called_once_with("transcribe")
    provider.load.assert_called_once()
    provider.unload.assert_called_once()
    assert len(read_manifest(manifest)) == 2
    assert invoke(*args).exit_code == 0
    assert provider.run.call_count == 2
    provider.run.return_value = "updated"
    assert invoke(*args, "--overwrite").exit_code == 0
    rows = read_manifest(manifest)
    assert len(rows) == 2 and all(r["text"] == "updated" for r in rows.values())


def test_recover_manifest(track, factory):
    assert invoke("-c", "-f", "json", "-m", "original").exit_code == 0
    result = invoke("-c", "-f", "json", "-m", "other", "--manifest", "data.jsonl")
    assert result.exit_code == 0
    factory.assert_called_once()
    rows = read_manifest(track.parent / "data.jsonl")
    assert rows[(str(track.resolve()), "caption")]["model"] == "original"


def test_error(track, factory):
    factory.return_value.run.side_effect = ValueError("[WinError 2] [1, 128] [red]oops[/red]")
    result = invoke("-t")
    assert result.exit_code == 1
    assert "[WinError 2] [1, 128] [red]oops[/red]" in result.output
    factory.return_value.unload.assert_called_once()


def test_chunking(track, factory):
    result = invoke("-t", "--chunk-seconds", "3", "--chunk-overlap", "1")
    assert result.exit_code == 0, result.output
    assert factory.return_value.run.call_count == 2
    assert "Segment 2" in track.with_suffix(".transcript.txt").read_text("utf-8")
    assert not factory.return_value.run.call_args.args[0].exists()
