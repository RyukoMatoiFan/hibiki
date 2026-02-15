# Hibiki

CLI tool for captioning and transcribing audio files. Currently uses [ACE-Step](https://huggingface.co/ACE-Step) (Qwen2.5-Omni based), more providers can be added.

## Quick Start

**Windows — double-click `launch.bat`** (creates venv, installs deps, opens interactive menu).

Or use the CLI directly:

```bash
pip install -e .
hibiki -i song.mp3 --caption
```

Models auto-download from HuggingFace on first run (~22 GB each).

## Usage

```bash
# Caption a single file
hibiki -i song.mp3 -c

# Transcribe lyrics for a folder
hibiki -i ./music/ -t -r

# Both modes, JSON output, custom directory
hibiki -i ./music/ -c -t -f json -o ./output/

# 4-bit quantization (faster, less VRAM)
hibiki -i song.mp3 -c -q

# Overwrite existing outputs
hibiki -i song.mp3 -c --overwrite
```

### Flags

| Flag | Short | Description | Default |
|------|-------|-------------|---------|
| `--input` | `-i` | Audio file or folder path | required |
| `--caption` | `-c` | Generate music descriptions | off |
| `--transcribe` | `-t` | Generate lyrics + structure | off |
| `--recursive` | `-r` | Scan subdirectories | on |
| `--format` | `-f` | Output format: txt/json/srt/csv | txt |
| `--output` | `-o` | Output directory | same as audio |
| `--overwrite` | | Overwrite existing files | skip |
| `--quantize` | `-q` | 4-bit quantization (bnb) | off |
| `--model` | `-m` | Custom HF model repo or local path | default |
| `--prompt` | `-p` | Custom prompt template | model default |
| `--max-tokens` | | Max generation tokens | 512 |

### Output Files

- Caption: `song.caption.txt`
- Transcript: `song.transcript.txt`

## Supported Formats

MP3, WAV, FLAC, OGG, M4A, AAC, WMA, AIFF

## Requirements

- Python 3.10+
- ~22 GB disk per model
- GPU recommended (works on CPU, but slow)
- For GPU: install CUDA-enabled PyTorch separately

## License

MIT
