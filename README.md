# Hibiki

Caption music and transcribe lyrics with [ACE-Step](https://huggingface.co/ACE-Step) and Qwen2.5-Omni. Python 3.10+ is required. Allow roughly 22 GB per default model for first-use downloads.

## Install

Create and activate a virtual environment. For NVIDIA GPUs, install matching CUDA builds of **torch and torchvision** using the [PyTorch installer](https://pytorch.org/get-started/locally/) in that environment before installing Hibiki. Check GPU availability with `python -c "import torch; print(torch.cuda.is_available())"`. CPU inference uses float32 by default and can be slow.

```bash
pip install -e .
# Optional 4-bit NF4 support for lower VRAM on CUDA
pip install -e ".[quant]"
```

Hibiki reads WAV, FLAC, OGG, AIF and AIFF with SoundFile. Install **ffmpeg** on PATH for MP3, M4A, AAC, WMA, OPUS and WEBM.

On Windows, double-click `launch.bat` for the interactive menu. The launcher creates or reuses `.venv` in the checkout and installs Hibiki if missing. To change dependencies, rerun the install command inside that environment. Arguments go directly to the CLI, for example `launch.bat -i song.mp3 -c`.

## Usage

```bash
hibiki -i song.mp3 -c
hibiki -i music -t --dry-run -o output
hibiki -i music -c -t -o output --format jsonl --manifest dataset.jsonl
hibiki -i concert.flac -t --chunk-seconds 240 --chunk-overlap 8
hibiki -i music -c --device cuda --dtype bfloat16 --quantize
```

| Option | Behavior |
|---|---|
| `-i`, `--input` | Required file or directory |
| `-c`, `--caption` | Describe music with ACE-Step/acestep-captioner |
| `-t`, `--transcribe` | Extract lyrics and structure with ACE-Step/acestep-transcriber. Select either or both modes |
| `-r`, `--recursive`, `--no-recursive` | Scan subdirectories by default |
| `-o`, `--output` | Preserve subdirectories here or write beside the audio by default |
| `-f`, `--format` | txt (default), json, jsonl, csv or srt |
| `--manifest` | Combined .jsonl or .csv file, updated by absolute source path and mode |
| `--dry-run` | List planned paths and skip decisions without downloads or writes |
| `--overwrite` | Replace existing outputs and refresh manifest entries |
| `-m`, `--model` | Shared Hugging Face repository or local model directory |
| `--models-dir` | Override HIBIKI_MODELS_DIR, existing checkout models directory or ~/.cache/hibiki/models |
| `-p`, `--prompt` | Custom instruction. Audio is attached automatically |
| `--max-tokens` | Positive generation limit per window, default 512 |
| `--device` | auto (default), cuda or cpu |
| `--dtype` | auto (default), bfloat16, float16 or float32 |
| `--attn-implementation` | auto (default), sdpa, flash_attention_2 or eager. Flash attention needs compatible hardware and installation |
| `-q`, `--quantize` | Enable 4-bit NF4 with bitsandbytes |
| `--chunk-seconds` | Split long tracks into labeled segments, default 300. Use 0 to disable and risk truncation beyond 300 seconds |
| `--chunk-overlap` | Shared seconds between windows, default 10. Choose less than the window length |

## Outputs and resume

Hibiki skips existing files such as `song.caption.txt` and `song.transcript.txt`. Same-stem siblings use names like `song_mp3.caption.txt` and `song_wav.caption.txt`. SRT uses one cue for the entire track. Overlapping segments may repeat lyrics.

JSON and JSONL retain raw text, mode, model, file, audio properties and metadata. Structured transcripts can also supply languages, lyrics and named sections. CSV stores nested values as JSON. For training datasets, keep the manifest separate from per-track files. Missing manifest entries can be rebuilt from existing outputs. Use `--overwrite` when changing models or prompts.

## Offline tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

## License

MIT
