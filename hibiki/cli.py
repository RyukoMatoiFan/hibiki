"""Click-based CLI for Hibiki — captioning and transcribing audio files."""

import time
from pathlib import Path

import click
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from hibiki import __version__
from hibiki.providers.acestep import ACEStepProvider, DEFAULT_REPOS, clear_cuda_cache
from hibiki.services.audio import audio_chunks, get_metadata, require_decoder
from hibiki.services.exporter import (
    _output_path_for, export, make_record, read_manifest, recover_record, write_records,
)
from hibiki.services.scanner import scan_for_audio

console = Console()

VALID_FORMATS = ("txt", "json", "jsonl", "srt", "csv")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True), help="Audio file or folder path.")
@click.option("-c", "--caption", is_flag=True, default=False, help="Run captioner (music descriptions).")
@click.option("-t", "--transcribe", is_flag=True, default=False, help="Run transcriber (lyrics + structure).")
@click.option("-r", "--recursive/--no-recursive", default=True, show_default=True, help="Scan subdirectories.")
@click.option("-f", "--format", "fmt", type=click.Choice(VALID_FORMATS, case_sensitive=False), default="txt", show_default=True, help="Output format.")
@click.option("-o", "--output", "output_dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Output directory (default: same as audio).")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing output files.")
@click.option("-m", "--model", "model_override", default=None, help="Custom HF model repo or local path.")
@click.option("-p", "--prompt", "prompt_override", default=None, help="Custom prompt template.")
@click.option("--max-tokens", type=click.IntRange(min=1), default=512, show_default=True, help="Max generation tokens.")
@click.option("-q", "--quantize", is_flag=True, default=False, help="Load model in 4-bit (bnb) for lower VRAM.")
@click.option("--device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto")
@click.option("--dtype", type=click.Choice(["auto", "bfloat16", "float16", "float32"]), default="auto")
@click.option("--attn-implementation", type=click.Choice(["auto", "sdpa", "flash_attention_2", "eager"]), default="auto")
@click.option("--models-dir", envvar="HIBIKI_MODELS_DIR", type=click.Path(file_okay=False, path_type=Path))
@click.option("--chunk-seconds", type=click.IntRange(min=0), default=300, show_default=True, help="Window length, 0 disables splitting.")
@click.option("--chunk-overlap", type=click.IntRange(min=0), default=10, show_default=True, help="Overlap in seconds.")
@click.option("--manifest", type=click.Path(dir_okay=False, path_type=Path), help="Combined .jsonl or .csv dataset.")
@click.option("--dry-run", is_flag=True, help="Show planned outputs without loading models.")
@click.version_option(__version__, prog_name="hibiki")
def cli(input_path, caption, transcribe, recursive, fmt, output_dir, overwrite,
        chunk_seconds, chunk_overlap, manifest, dry_run, **options):
    """Hibiki — caption and transcribe audio files using ACE-Step models."""
    modes = [name for name, enabled in (("caption", caption), ("transcribe", transcribe)) if enabled]
    if not modes:
        raise click.UsageError("At least one of --caption / --transcribe is required.")
    if chunk_seconds and chunk_overlap >= chunk_seconds:
        raise click.UsageError("--chunk-overlap must be smaller than --chunk-seconds")
    if manifest and manifest.suffix.lower() not in (".csv", ".jsonl"):
        raise click.UsageError("--manifest requires a .csv or .jsonl path")

    source = Path(input_path)
    root = source if source.is_dir() else None
    try:
        files = scan_for_audio(source, recursive)
        cache = {}
        plans = {mode: [(p, _output_path_for(p, mode, fmt, output_dir, root, cache))
                        for p in files] for mode in modes}
        if manifest and any(out.resolve() == manifest.resolve()
                            for plan in plans.values() for _, out in plan):
            raise click.UsageError("Manifest path conflicts with per-track output")
        if not files:
            raise click.ClickException("No audio files found.")
        if dry_run:
            for plan in plans.values():
                for path, out in plan:
                    action = "skip" if out.is_file() and not overwrite else "process"
                    console.print(escape(f"{action} {path} -> {out.resolve()}"), soft_wrap=True)
            return
        rows = read_manifest(manifest)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc

    results = {}
    provider = None
    try:
        for mode, plan in plans.items():
            model = options["model_override"] or DEFAULT_REPOS[mode]
            if provider is not None:
                provider.set_mode(mode)
            processed = skipped = failed = 0
            start = time.monotonic()
            for index, (path, out) in enumerate(plan, 1):
                key = (str(path.resolve()), mode)
                skip = out.is_file() and not overwrite
                if skip and (not manifest or key in rows):
                    skipped += 1
                    continue
                console.print(escape(f"{mode} {index}/{len(plan)} {path}"))
                try:
                    if skip:
                        row = recover_record(out, fmt, path, mode)
                        skipped += 1
                    else:
                        require_decoder(path)
                        metadata = get_metadata(path)
                        if provider is None:
                            provider = ACEStepProvider(mode=mode, **options)
                            try:
                                provider.ensure_model()
                                provider.load()
                            except Exception as exc:
                                raise click.ClickException(str(exc)) from exc
                        text = _run_track(provider, path, chunk_seconds, chunk_overlap, metadata)
                        row = make_record(text, path, mode, model, metadata)
                        export(text, path, mode, fmt, target=out, record=row)
                        processed += 1
                    if manifest:
                        rows[key] = row
                except click.ClickException:
                    raise
                except Exception as exc:
                    failed += 1
                    console.print(f"[red]Error[/red] {escape(str(path))} {escape(str(exc))}")
                finally:
                    if provider is not None and not skip:
                        clear_cuda_cache()
            results[mode] = dict(processed=processed, skipped=skipped, failed=failed,
                                 time=time.monotonic() - start)
            if provider is not None and not options["model_override"]:
                provider.unload()
                provider = None
    finally:
        if provider is not None:
            provider.unload()
        if manifest and rows:
            try:
                write_records(manifest, rows.values())
            except OSError as exc:
                raise click.ClickException(str(exc)) from exc

    _print_summary(results)
    if any(stats["failed"] for stats in results.values()):
        raise SystemExit(1)


def _run_track(provider, path, seconds, overlap, metadata):
    with audio_chunks(path, seconds, overlap, metadata) as chunks:
        if len(chunks) == 1:
            return provider.run(chunks[0])
        return "\n\n".join(
            f"# Segment {i}\n{provider.run(chunk)}" for i, chunk in enumerate(chunks, 1)
        )


def _print_summary(results: dict[str, dict]) -> None:
    """Print a summary table after all modes complete."""
    table = Table(title="Summary", show_header=True, header_style="bold magenta")
    table.add_column("Mode")
    table.add_column("Processed", justify="right")
    table.add_column("Skipped", justify="right")
    table.add_column("Failed", justify="right")
    table.add_column("Time", justify="right")

    for mode, stats in results.items():
        elapsed = stats["time"]
        mins, secs = divmod(int(elapsed), 60)
        time_str = f"{mins}m {secs}s" if mins else f"{secs}s"

        failed_str = (
            f"[red]{stats['failed']}[/red]" if stats["failed"] else str(stats["failed"])
        )
        table.add_row(
            mode,
            str(stats["processed"]),
            str(stats["skipped"]),
            failed_str,
            time_str,
        )

    console.print()
    console.print(table)
    console.print()
