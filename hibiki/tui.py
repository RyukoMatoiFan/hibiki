"""Simple TUI for Hibiki using rich prompts"""

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table

from hibiki import __version__
from hibiki.cli import cli as cli_main

console = Console()


def show_banner():
    """Display welcome banner."""
    banner = f"""
[bold cyan]╔═══════════════════════════════════╗
║          Hibiki v{__version__}          ║
║   Audio Captioning & Transcription   ║
╚═══════════════════════════════════╝[/bold cyan]
"""
    console.print(banner)


def get_input_path() -> str:
    """Prompt for input path."""
    while True:
        path = Prompt.ask("\n[bold]Input path[/bold] (file or folder)")
        if Path(path).exists():
            return path
        console.print(f"[red]Path does not exist:[/red] {path}")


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
    formats = {"1": "txt", "2": "json", "3": "srt", "4": "csv"}

    table = Table(show_header=False, box=None)
    table.add_row("1.", "TXT (plain text)")
    table.add_row("2.", "JSON (with metadata)")
    table.add_row("3.", "SRT (subtitle format)")
    table.add_row("4.", "CSV (spreadsheet)")
    console.print(table)

    choice = Prompt.ask("Select format", choices=["1", "2", "3", "4"], default="1")
    return formats[choice]


def get_model() -> str | None:
    """Prompt for model selection."""
    console.print("\n[bold]Model:[/bold]")

    models = {
        "1": ("ACE-Step Captioner", "ACE-Step/acestep-captioner"),
    }

    table = Table(show_header=False, box=None)
    table.add_row("1.", "ACE-Step Captioner (Qwen2.5-Omni) [dim]— default[/dim]")
    console.print(table)

    choices = list(models.keys())
    choice = Prompt.ask("Select model", choices=choices, default="1")

    _, repo = models[choice]
    # Return None for default so CLI uses built-in defaults
    if repo == "ACE-Step/acestep-captioner":
        return None
    return repo


def get_output_dir() -> str | None:
    """Prompt for output directory."""
    if Confirm.ask("\n[bold]Custom output directory?[/bold]", default=False):
        return Prompt.ask("Output directory path")
    return None


def get_options() -> dict:
    """Prompt for additional options."""
    console.print("\n[bold]Options:[/bold]")

    recursive = Confirm.ask("Scan subdirectories?", default=True)
    overwrite = Confirm.ask("Overwrite existing files?", default=False)
    quantize = Confirm.ask("4-bit quantization (faster, less VRAM)?", default=True)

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
    model = get_model()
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
    summary.add_row("Input:", input_path)
    summary.add_row("Model:", model or "ACE-Step Captioner (default)")
    summary.add_row("Mode:", "Caption" if caption and not transcribe else "Transcribe" if transcribe and not caption else "Both")
    summary.add_row("Format:", fmt)
    summary.add_row("Output:", output_dir or "Same as audio files")
    summary.add_row("Recursive:", "Yes" if options["recursive"] else "No")
    summary.add_row("Overwrite:", "Yes" if options["overwrite"] else "No")
    summary.add_row("Quantize:", "4-bit (bnb)" if options["quantize"] else "No")
    console.print(summary)
    console.print("="*50 + "\n")

    if not Confirm.ask("Start processing?", default=True):
        console.print("[yellow]Cancelled.[/yellow]")
        return

    # Run CLI
    import sys
    sys.argv = ["hibiki"] + args

    try:
        cli_main(standalone_mode=False)
    except SystemExit:
        pass

    console.print("\n[bold green]Done![/bold green]")
    input("\nPress Enter to exit...")


if __name__ == "__main__":
    run_tui()
