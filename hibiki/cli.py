"""Click-based CLI for Hibiki — captioning and transcribing audio files."""

import time
from pathlib import Path

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from hibiki import __version__
from hibiki.providers.acestep import ACEStepProvider
from hibiki.services.audio import get_metadata, format_duration
from hibiki.services.exporter import export, MODE_LABELS
from hibiki.services.scanner import scan_for_audio

console = Console()

VALID_FORMATS = ("txt", "json", "srt", "csv")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True), help="Audio file or folder path.")
@click.option("-c", "--caption", is_flag=True, default=False, help="Run captioner (music descriptions).")
@click.option("-t", "--transcribe", is_flag=True, default=False, help="Run transcriber (lyrics + structure).")
@click.option("-r", "--recursive/--no-recursive", default=True, show_default=True, help="Scan subdirectories.")
@click.option("-f", "--format", "fmt", type=click.Choice(VALID_FORMATS, case_sensitive=False), default="txt", show_default=True, help="Output format.")
@click.option("-o", "--output", "output_dir", type=click.Path(), default=None, help="Output directory (default: same as audio).")
@click.option("--overwrite", is_flag=True, default=False, help="Overwrite existing output files.")
@click.option("-m", "--model", "model_override", default=None, help="Custom HF model repo or local path.")
@click.option("-p", "--prompt", "prompt_override", default=None, help="Custom prompt template.")
@click.option("--max-tokens", type=int, default=512, show_default=True, help="Max generation tokens.")
@click.option("-q", "--quantize", is_flag=True, default=False, help="Load model in 4-bit (bnb) for faster inference and lower VRAM.")
@click.version_option(__version__, prog_name="hibiki")
def cli(
    input_path: str,
    caption: bool,
    transcribe: bool,
    recursive: bool,
    fmt: str,
    output_dir: str | None,
    overwrite: bool,
    model_override: str | None,
    prompt_override: str | None,
    max_tokens: int,
    quantize: bool,
) -> None:
    """Hibiki — caption and transcribe audio files using ACE-Step models."""

    if not caption and not transcribe:
        raise click.UsageError("At least one of --caption / --transcribe is required.")

    input_path_obj = Path(input_path)
    output_dir_obj = Path(output_dir) if output_dir else None

    # --- Scan for audio files ---
    console.print(f"\n[bold]Scanning[/bold] {input_path_obj} …")
    files = scan_for_audio(input_path_obj, recursive=recursive)

    if not files:
        console.print("[red]No audio files found.[/red]")
        raise SystemExit(1)

    console.print(f"Found [cyan]{len(files)}[/cyan] audio file(s).\n")

    # --- Run modes sequentially ---
    modes: list[str] = []
    if caption:
        modes.append("caption")
    if transcribe:
        modes.append("transcribe")

    all_results: dict[str, dict] = {}  # mode -> {processed, skipped, failed, time}

    for mode in modes:
        results = _run_mode(
            mode=mode,
            files=files,
            fmt=fmt,
            output_dir=output_dir_obj,
            overwrite=overwrite,
            model_override=model_override,
            prompt_override=prompt_override,
            max_tokens=max_tokens,
            quantize=quantize,
        )
        all_results[mode] = results

    # --- Summary table ---
    _print_summary(all_results)


def _run_mode(
    mode: str,
    files: list[Path],
    fmt: str,
    output_dir: Path | None,
    overwrite: bool,
    model_override: str | None,
    prompt_override: str | None,
    max_tokens: int,
    quantize: bool = False,
) -> dict:
    """Run a single mode (caption or transcribe) across all files."""
    label = "Captioning" if mode == "caption" else "Transcribing"
    console.rule(f"[bold blue]{label}[/bold blue]")

    provider = ACEStepProvider(
        mode=mode,
        model_override=model_override,
        prompt_override=prompt_override,
        max_tokens=max_tokens,
        quantize=quantize,
    )

    # Ensure model is downloaded
    provider.ensure_model()

    # Load model
    console.print(f"[yellow]Loading model…[/yellow]")
    t0 = time.time()
    provider.load()
    load_time = time.time() - t0
    console.print(f"[green]Model loaded[/green] in {load_time:.1f}s\n")

    processed = 0
    skipped = 0
    failed = 0
    start = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[cyan]{task.completed}/{task.total}[/cyan]"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(label, total=len(files))

        for audio_path in files:
            progress.update(task, description=f"{label} [dim]{audio_path.name}[/dim]")

            # Check if output already exists
            out_stem = audio_path.stem
            out_label = MODE_LABELS.get(mode, mode)
            out_name = f"{out_stem}.{out_label}.{fmt}"
            if output_dir is not None:
                out_file = output_dir / out_name
            else:
                out_file = audio_path.parent / out_name

            if out_file.exists() and not overwrite:
                skipped += 1
                progress.advance(task)
                continue

            try:
                text = provider.run(audio_path)
                metadata = get_metadata(audio_path)
                export(
                    text=text,
                    audio_path=audio_path,
                    mode=mode,
                    fmt=fmt,
                    output_dir=output_dir,
                    metadata=metadata,
                )
                processed += 1
            except Exception as exc:
                failed += 1
                console.print(f"  [red]Error[/red] {audio_path.name}: {exc}")

            progress.advance(task)

    elapsed = time.time() - start

    # Unload model
    console.print(f"[yellow]Unloading model…[/yellow]")
    provider.unload()
    console.print()

    return {"processed": processed, "skipped": skipped, "failed": failed, "time": elapsed}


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
