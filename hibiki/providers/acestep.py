"""ACE-Step captioning and transcription with Qwen2.5-Omni."""

import gc
import inspect
import json
import os
import warnings
from pathlib import Path, PureWindowsPath

from rich.console import Console
from rich.markup import escape

console = Console()
DEFAULT_REPOS = {
    "caption": "ACE-Step/acestep-captioner",
    "transcribe": "ACE-Step/acestep-transcriber",
}
DEFAULT_PROMPTS = {
    "caption": "*Task* Describe this audio in detail",
    "transcribe": "*Task* Transcribe this audio in detail",
}


def clear_cuda_cache():
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _has_weights(path: Path) -> bool:
    def valid(file):
        return file.is_file() and file.stat().st_size > 0

    if not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.exists():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            return bool(shards) and all(
                isinstance(name, str) and (path / name).resolve().is_relative_to(path.resolve())
                and valid(path / name) for name in shards
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    return any(valid(file) for ext in ("*.safetensors", "*.bin") for file in path.glob(ext))


class ACEStepProvider:
    def __init__(
        self, mode: str, model_override: str | None = None,
        prompt_override: str | None = None, max_tokens: int = 512,
        quantize: bool = False, device: str = "auto", dtype: str = "auto",
        attn_implementation: str = "auto", models_dir: Path | None = None,
    ):
        self.prompt_override = prompt_override
        self.set_mode(mode)
        self.repo_id = model_override or DEFAULT_REPOS[mode]
        self.max_tokens = max_tokens
        self.quantize = quantize
        self.device = device
        self.dtype = dtype
        self.attn_implementation = attn_implementation
        self.models_dir = models_dir or os.getenv("HIBIKI_MODELS_DIR")
        self._model = self._processor = None

    def set_mode(self, mode):
        if mode not in DEFAULT_REPOS:
            raise ValueError(f"Invalid mode {mode!r}")
        self.mode = mode
        self.prompt = (self.prompt_override or DEFAULT_PROMPTS[mode]).replace("<audio>", "").strip()

    def _model_dir(self) -> Path:
        name = str(self.repo_id)
        local = Path(name).expanduser()
        if local.is_dir():
            return local
        if local.exists() or name.startswith((".", "/", "~", "\\")) or PureWindowsPath(name).drive:
            raise FileNotFoundError(f"Local model directory not found: {name}")
        if self.models_dir:
            root = Path(self.models_dir).expanduser()
        else:
            repo = Path(__file__).resolve().parents[2]
            root = repo / "models"
            if not (repo / "pyproject.toml").is_file() or not root.is_dir():
                root = Path.home() / ".cache" / "hibiki" / "models"
        return root / name.replace("/", "--")

    def _is_downloaded(self) -> bool:
        return _has_weights(self._model_dir())

    def ensure_model(self) -> None:
        target = self._model_dir()
        if self._is_downloaded():
            return
        if Path(self.repo_id).expanduser().is_dir():
            raise FileNotFoundError(f"Incomplete local model in {target}")

        from huggingface_hub import snapshot_download

        console.print(f"Downloading [bold]{escape(str(self.repo_id))}[/bold] → {escape(str(target))}")
        snapshot_download(repo_id=self.repo_id, local_dir=str(target))
        if not self._is_downloaded():
            raise RuntimeError(f"Incomplete model download in {target}")

    def load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniForConditionalGeneration

        cuda = self.device != "cpu" and torch.cuda.is_available()
        if self.device == "cuda" and not cuda:
            raise RuntimeError("CUDA requested but unavailable")
        dtype = "auto" if cuda else torch.float32
        kwargs = {
            "torch_dtype": dtype if self.dtype == "auto" else getattr(torch, self.dtype),
            "device_map": self.device if cuda else "cpu",
            "local_files_only": True,
        }
        if self.attn_implementation != "auto":
            kwargs["attn_implementation"] = self.attn_implementation
        if self.quantize:
            if not cuda:
                warnings.warn("4-bit quantization requires CUDA. Loading without quantization.")
            else:
                try:
                    import bitsandbytes  # noqa: F401
                except ImportError as exc:
                    raise RuntimeError("Install hibiki[quant] for bitsandbytes support") from exc
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                    bnb_4bit_quant_type="nf4",
                )

        path = str(self._model_dir())
        self._processor = Qwen2_5OmniProcessor.from_pretrained(path, local_files_only=True)
        self._model = Qwen2_5OmniForConditionalGeneration.from_pretrained(path, **kwargs)
        if hasattr(self._model, "disable_talker"):
            self._model.disable_talker()

    def unload(self) -> None:
        self._model = self._processor = None
        gc.collect()
        clear_cuda_cache()

    def run(self, audio_path: Path) -> str:
        """Generate text for one audio window."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        import torch
        from qwen_omni_utils import process_mm_info

        conversation = [{
            "role": "user",
            "content": [
                {"type": "audio", "audio": str(audio_path)},
                {"type": "text", "text": self.prompt},
            ],
        }]
        text = self._processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False,
        )
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)
        inputs = self._processor(
            text=text, audio=audios, images=images, videos=videos,
            return_tensors="pt", padding=True,
        )
        for key, value in inputs.items():
            if torch.is_tensor(value):
                dtype = self._model.dtype if value.is_floating_point() else value.dtype
                inputs[key] = value.to(device=self._model.device, dtype=dtype)

        params = inspect.signature(self._model.generate).parameters
        flexible = any(p.kind == p.VAR_KEYWORD for p in params.values())
        prefix = "" if "max_new_tokens" in params and "thinker_max_new_tokens" not in params else "thinker_"
        options = {prefix + "max_new_tokens": self.max_tokens}
        if flexible or prefix + "do_sample" in params:
            options[prefix + "do_sample"] = False
        if flexible or "return_audio" in params:
            options["return_audio"] = False
        with torch.no_grad():
            output = self._model.generate(**inputs, **options)
        ids = output[0] if isinstance(output, tuple) else output
        ids = ids[:, inputs["input_ids"].shape[1]:]
        return self._processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
