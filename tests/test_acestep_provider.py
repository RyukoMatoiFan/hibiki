import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hibiki.providers import acestep as ace


@pytest.fixture
def provider(tmp_path, monkeypatch):
    monkeypatch.setenv("HIBIKI_MODELS_DIR", str(tmp_path))
    return ace.ACEStepProvider("transcribe", "org/name")


def test_paths(provider, tmp_path, monkeypatch):
    assert provider._model_dir() == tmp_path / "org--name"
    provider.models_dir = tmp_path / "other"
    assert provider._model_dir() == tmp_path / "other/org--name"
    provider.repo_id = str(tmp_path)
    assert provider._model_dir() == tmp_path
    with pytest.raises(FileNotFoundError, match="Incomplete"):
        provider.ensure_model()
    for name in ("./missing", str(tmp_path / "absent"), tmp_path.drive + "missing-model" if tmp_path.drive else "~/missing-model"):
        provider.repo_id = name
        with pytest.raises(FileNotFoundError):
            provider._model_dir()


def test_default_cache(provider, tmp_path, monkeypatch):
    provider.models_dir = None
    monkeypatch.setattr(ace, "__file__", str(tmp_path / "hibiki/providers/acestep.py"))
    monkeypatch.setattr(ace.Path, "home", lambda: tmp_path)
    assert provider._model_dir() == tmp_path / ".cache/hibiki/models/org--name"
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "models").mkdir()
    assert provider._model_dir() == tmp_path / "models/org--name"


@pytest.mark.parametrize("ext", ["bin", "safetensors"])
def test_single_weight(provider, ext):
    root = provider._model_dir()
    root.mkdir()
    (root / "config.json").touch()
    file = root / f"model.{ext}"
    file.touch()
    assert not provider._is_downloaded()
    file.write_bytes(b"weights")
    assert provider._is_downloaded()


def test_download(provider, monkeypatch):
    root = provider._model_dir()
    root.mkdir()
    (root / "config.json").touch()
    assert not provider._is_downloaded()
    index = root / "model.safetensors.index.json"
    index.write_text("{")
    assert not provider._is_downloaded()
    index.write_text(json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
    (root / "a.safetensors").write_bytes(b"a")
    assert not provider._is_downloaded()
    (root / "b.safetensors").touch()
    assert not provider._is_downloaded()

    def download(*, repo_id, local_dir):
        assert repo_id == "org/name" and local_dir == str(root)
        (root / "b.safetensors").write_bytes(b"b")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    provider.ensure_model()
    assert provider._is_downloaded()


@pytest.fixture
def backend(monkeypatch):
    module = SimpleNamespace(Qwen2_5OmniProcessor=Mock(),
                             Qwen2_5OmniForConditionalGeneration=Mock(),
                             BitsAndBytesConfig=dict)
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module.Qwen2_5OmniForConditionalGeneration.from_pretrained


@pytest.mark.parametrize("bf16", [True, False])
def test_cuda(provider, backend, monkeypatch, bf16):
    provider.quantize = True
    provider.attn_implementation = "sdpa"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16)
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        provider.load()
    monkeypatch.setitem(sys.modules, "bitsandbytes", Mock())
    provider.load()
    kwargs = backend.call_args.kwargs
    assert kwargs["attn_implementation"] == "sdpa"
    config = kwargs["quantization_config"]
    assert config["bnb_4bit_compute_dtype"] == (torch.bfloat16 if bf16 else torch.float16)
    backend.return_value.disable_talker.assert_called_once_with()


def test_cpu(provider, backend, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    provider.quantize = True
    with pytest.warns(UserWarning, match="CUDA"):
        provider.load()
    assert backend.call_args.kwargs["torch_dtype"] == torch.float32
    assert backend.call_args.kwargs["device_map"] == "cpu"
    assert "quantization_config" not in backend.call_args.kwargs


@pytest.mark.parametrize("custom", [True, False])
def test_generate(provider, monkeypatch, tmp_path, custom):
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", SimpleNamespace(
        process_mm_info=lambda *a, **kw: ([], None, None)))
    processor = provider._processor = Mock()
    processor.return_value = dict(input_ids=torch.tensor([[1, 2]]),
                                  attention_mask=torch.ones(1, 2, dtype=torch.long),
                                  input_features=torch.ones(1, 2))
    processor.batch_decode.return_value = [" result "]
    output = torch.tensor([[1, 2, 3]])
    provider.max_tokens = 13

    def generate(max_new_tokens, do_sample, **kwargs):
        assert max_new_tokens == 13 and not do_sample
        return output

    if custom:
        provider.prompt_override = "Describe <audio>"
        provider.set_mode("caption")
    model = provider._model = SimpleNamespace(device="cpu", dtype=torch.bfloat16,
                                              generate=generate if custom else Mock(return_value=(output, None)))
    assert provider.run(tmp_path / "x.wav") == "result"
    content = processor.apply_chat_template.call_args.args[0][0]["content"]
    assert [entry["type"] for entry in content] == ["audio", "text"]
    assert content[1]["text"] == ("Describe" if custom else "*Task* Transcribe this audio in detail")
    assert processor.batch_decode.call_args.args[0].tolist() == [[3]]
    if not custom:
        args = model.generate.call_args.kwargs
        assert args["thinker_max_new_tokens"] == 13 and args["thinker_do_sample"] is False
        assert args["input_features"].dtype == torch.bfloat16
        assert args["input_ids"].dtype == args["attention_mask"].dtype == torch.long


def test_partial_unload(provider, monkeypatch):
    events = []
    provider._processor = object()
    monkeypatch.setattr(ace.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("cuda"))
    provider.unload()
    assert provider._processor is provider._model is None
    assert events == ["gc", "cuda"]
