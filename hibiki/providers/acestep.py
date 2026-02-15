"""ACE-Step provider — captioner and transcriber using Qwen2.5-Omni"""

import gc
from pathlib import Path
from typing import Any

from rich.console import Console

console = Console()

# Default HuggingFace repos per mode
DEFAULT_REPOS = {
    "caption": "ACE-Step/acestep-captioner",
    "transcribe": "ACE-Step/acestep-transcriber",
}

# Default prompts per mode
DEFAULT_PROMPTS = {
    "caption": "*Task* Describe this audio in detail\n<audio>",
    "transcribe": "*Task* Transcribe the lyrics and structure of this audio\n<audio>",
}


class ACEStepProvider:
    """Loads a Qwen2.5-Omni-based ACE-Step model for caption or transcription."""

    def __init__(
        self,
        mode: str,
        model_override: str | None = None,
        prompt_override: str | None = None,
        max_tokens: int = 512,
        quantize: bool = False,
    ):
        if mode not in ("caption", "transcribe"):
            raise ValueError(f"Invalid mode: {mode!r}. Must be 'caption' or 'transcribe'.")

        self.mode = mode
        self.repo_id = model_override or DEFAULT_REPOS[mode]
        self.prompt = prompt_override or DEFAULT_PROMPTS[mode]
        self.max_tokens = max_tokens
        self.quantize = quantize

        self._model: Any = None
        self._processor: Any = None

    # ------------------------------------------------------------------
    # Model path helpers
    # ------------------------------------------------------------------

    def _model_dir(self) -> Path:
        """Return ``<project>/models/<repo-name>/``."""
        # repo_id can be "org/name" or a local path
        repo_path = Path(self.repo_id)
        if repo_path.is_absolute() or repo_path.exists():
            return repo_path

        folder_name = self.repo_id.replace("/", "--")
        return Path(__file__).resolve().parent.parent.parent / "models" / folder_name

    def _is_downloaded(self) -> bool:
        d = self._model_dir()
        return d.exists() and (d / "config.json").exists()

    # ------------------------------------------------------------------
    # Download
    # ------------------------------------------------------------------

    def ensure_model(self) -> None:
        """Download the model from HuggingFace if not already present."""
        if self._is_downloaded():
            console.print(f"[green]Model already downloaded:[/green] {self._model_dir()}")
            return

        from huggingface_hub import snapshot_download

        target = self._model_dir()
        console.print(f"[yellow]Downloading model[/yellow] [bold]{self.repo_id}[/bold] → {target}")

        snapshot_download(
            repo_id=self.repo_id,
            local_dir=str(target),
            local_dir_use_symlinks=False,
        )

        console.print(f"[green]Download complete:[/green] {target}")

    # ------------------------------------------------------------------
    # Load / unload
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load model and processor into memory."""
        if self._model is not None:
            return

        import torch
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniForConditionalGeneration

        model_path = str(self._model_dir())

        if torch.cuda.is_available():
            device_map = "auto"
        else:
            device_map = "cpu"

        self._processor = Qwen2_5OmniProcessor.from_pretrained(
            model_path,
            local_files_only=True,
        )

        load_kwargs = {
            "torch_dtype": "auto",
            "device_map": device_map,
            "local_files_only": True,
        }

        if self.quantize and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            console.print("[cyan]Loading with 4-bit quantization (bnb)[/cyan]")

        self._model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_path,
            **load_kwargs,
        )

    def unload(self) -> None:
        """Free model from memory."""
        if self._model is None:
            return

        import torch

        del self._model
        del self._processor
        self._model = None
        self._processor = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def run(self, audio_path: Path) -> str:
        """Run inference on a single audio file.

        Returns:
            Generated text (caption or transcript).
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        import torch
        from qwen_omni_utils import process_mm_info

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": str(audio_path)},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

        text = self._processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False,
        )

        audios, images, videos = process_mm_info(conversation, use_audio_in_video=True)

        inputs = self._processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(self._model.device)

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                return_audio=False,
            )

        # return_audio=False → single tensor; otherwise tuple (text, audio)
        text_ids = output[0] if isinstance(output, tuple) else output
        text_ids = text_ids[:, inputs["input_ids"].shape[1]:]
        generated = self._processor.batch_decode(text_ids, skip_special_tokens=True)[0]
        return generated.strip()
