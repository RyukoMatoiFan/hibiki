import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from hibiki import tui


@pytest.mark.parametrize("quote", ["'", '"'])
def test_input(tmp_path, monkeypatch, quote):
    path = tmp_path / "Музыка 1.mp3"
    path.touch()
    monkeypatch.setattr(tui.Prompt, "ask", lambda *a, **k: f"{quote}{path}{quote}")
    assert tui.get_input_path() == str(path)


@pytest.mark.parametrize("caption,transcribe", [(True, False), (False, True), (True, True)])
def test_model(monkeypatch, capsys, caption, transcribe):
    monkeypatch.setattr(tui.Prompt, "ask", Mock(side_effect=["", "org/custom", '"my model"']))
    assert tui.get_model(caption, transcribe) is None
    output = capsys.readouterr().out
    assert ("acestep-captioner" in output) == caption
    assert ("acestep-transcriber" in output) == transcribe
    assert tui.get_model(caption, transcribe) == "org/custom"
    assert tui.get_model(caption, transcribe) == "my model"


def test_forward(monkeypatch):
    monkeypatch.setenv("HIBIKI_NO_PAUSE", "1")
    monkeypatch.setattr(tui.Prompt, "ask", Mock(side_effect=[".", "2", "org/custom", "5"]))
    monkeypatch.setattr(tui.Confirm, "ask", lambda *a, **k: k["default"])
    main = Mock()
    monkeypatch.setattr(tui.cli, "main", main)
    original = sys.argv
    tui.run_tui()
    assert sys.argv is original
    main.assert_called_once_with(args=["--input", ".", "--format", "jsonl", "--transcribe",
                                       "--model", "org/custom"], standalone_mode=False)


def test_launcher():
    text = (Path(__file__).parents[1] / "launch.bat").read_text("utf-8")
    for marker in ("chcp 65001", "PYTHONUTF8=1", "-m hibiki %*", "HIBIKI_NO_PAUSE=1",
                   "version('hibiki')", 'if "%~1"=="" goto interactive'):
        assert marker in text
