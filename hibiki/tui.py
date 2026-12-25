"""Simple TUI for Hibiki using rich prompts"""

import os
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.prompt import Prompt, Confirm
from rich.table import Table

from hibiki import __version__
from hibiki.cli import cli
from hibiki.providers.acestep import DEFAULT_REPOS

console = Console()


def show_banner():
    """Display welcome banner."""
    console.rule(f"[bold cyan]Hibiki v{__version__} · Audio Captioning & Transcription[/bold cyan]")


def _unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def get_input_path() -> str:
    """Prompt for input path."""
    while True:
        path = _unquote(Prompt.ask("\n[bold]Input path[/bold] (file or folder)"))
        if Path(path).exists():
            return path
        console.print(f"[red]Path does not exist:[/red] {escape(path)}")


def get_mode() -> tuple[bool, bool]:
    """Prompt for processing mode."""
    console.print("\n[bold]Processing mode:[/bold]")
    table = Table(show_header=False, box=None)
    table.add_row("1.", "Caption only (music descriptions)")
    table.add_row("2.", "Transcribe only (lyrics + structure)")
    table.add_row("3.", "Both")
    console.print(table)

    choice = Prompt.ask("Select mode", choices=["1", "2", "3"], default="1")

    if choice == "1":
        return (True, False)
    elif choice == "2":
        return (False, True)
    else:
        return (True, True)


def get_format() -> str:
    """Prompt for output format."""
    console.print("\n[bold]Output format:[/bold]")
    formats = {"1": "txt", "2": "json", "3": "srt", "4": "csv", "5": "jsonl"}

    table = Table(show_header=False, box=None)
    table.add_row("1.", "TXT (plain text)")
    table.add_row("2.", "JSON (with metadata)")
    table.add_row("3.", "SRT (subtitle format)")
    table.add_row("4.", "CSV (spreadsheet)")
    table.add_row("5.", "JSONL (dataset)")
    console.print(table)
    choice = Prompt.ask("Select format", choices=list(formats), default="1")
    return formats[choice]


def _defaults(caption, transcribe):
    return ", ".join(DEFAULT_REPOS[key] for key, enabled in
                     (("caption", caption), ("transcribe", transcribe)) if enabled)


def get_model(caption=True, transcribe=False) -> str | None:
    defaults = _defaults(caption, transcribe)
    console.print(f"Default models — {defaults}")
    return _unquote(Prompt.ask("Custom HF repo or local path (Enter for defaults)", default="")) or None


def get_output_dir() -> str | None:
    """Prompt for output directory."""
    if Confirm.ask("\n[bold]Custom output directory?[/bold]", default=False):
        return _unquote(Prompt.ask("Output directory path")) or None
    return None


def get_options() -> dict:
    """Prompt for additional options."""
    console.print("\n[bold]Options:[/bold]")

    recursive = Confirm.ask("Scan subdirectories?", default=True)
    overwrite = Confirm.ask("Overwrite existing files?", default=False)
    quantize = Confirm.ask("4-bit NF4 quantization (lower VRAM, requires CUDA)?", default=False)

    return {
        "recursive": recursive,
        "overwrite": overwrite,
        "quantize": quantize,
    }


def run_tui():
    """Run the interactive TUI."""
    console.clear()
    show_banner()

    # Gather inputs
    input_path = get_input_path()
    caption, transcribe = get_mode()
    model = get_model(caption, transcribe)
    fmt = get_format()
    output_dir = get_output_dir()
    options = get_options()

    # Build CLI arguments
    args = [
        "--input", input_path,
        "--format", fmt,
    ]

    if caption:
        args.append("--caption")
    if transcribe:
        args.append("--transcribe")

    if model:
        args.extend(["--model", model])

    if output_dir:
        args.extend(["--output", output_dir])

    if not options["recursive"]:
        args.append("--no-recursive")

    if options["overwrite"]:
        args.append("--overwrite")

    if options["quantize"]:
        args.append("--quantize")

    # Show summary
    console.print("\n" + "="*50)
    console.print("[bold green]Ready to process![/bold green]")
    summary = Table(show_header=False, box=None, padding=(0, 2))
    summary.add_row("Input:", escape(input_path))
    summary.add_row("Model:", escape(model or _defaults(caption, transcribe)))
    summary.add_row("Mode:", "Caption" if caption and not transcribe else "Transcribe" if transcribe and not caption else "Both")
    summary.add_row("Format:", fmt)
    summary.add_row("Output:", escape(output_dir or "Same as audio files"))
    summary.add_row("Recursive:", "Yes" if options["recursive"] else "No")
    summary.add_row("Overwrite:", "Yes" if options["overwrite"] else "No")
    summary.add_row("Quantize:", "4-bit (bnb)" if options["quantize"] else "No")
    console.print(summary)
    console.print("="*50 + "\n")

    if not Confirm.ask("Start processing?", default=True):
        console.print("[yellow]Cancelled.[/yellow]")
        return

    try:
        cli.main(args=args, standalone_mode=False)
    except SystemExit as exc:
        if exc.code:
            console.print("[red]Processing failed.[/red]")
            raise
    except Exception as exc:
        console.print(f"[red]Error[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc
    else:
        console.print("[bold green]Done![/bold green]")
    finally:
        if os.getenv("HIBIKI_NO_PAUSE") != "1":
            input("\nPress Enter to exit...")


if __name__ == "__main__":
    run_tui()
