"""Interactive Rich CLI for the Linux Laptop Hardware Q&A Assistant."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from agent import HardwareAssistantAgent
from system_tools import ALLOWED_COMMANDS

console = Console()


def print_banner() -> None:
    """Display startup welcome banner."""
    console.print(
        Panel.fit(
            "[bold cyan]Linux Laptop Hardware Q&A Assistant[/bold cyan]\n"
            "[dim]Read-only allow-listed hardware inspection powered by Google Gemini[/dim]\n"
            "Type [bold]help[/bold] for commands, [bold]clear[/bold] to reset context, "
            "or [bold]exit[/bold] to quit.",
            border_style="cyan",
        )
    )


def print_help() -> None:
    """Display interactive commands and allow-listed inspection tools."""
    cmd_table = Table(title="CLI Commands", show_header=True, header_style="bold magenta")
    cmd_table.add_column("Command", style="cyan", no_wrap=True)
    cmd_table.add_column("Description")
    cmd_table.add_row("help", "Show this help message and allow-listed tools")
    cmd_table.add_row("clear", "Clear the screen and reset conversation history")
    cmd_table.add_row("exit / quit", "Exit the assistant")
    console.print(cmd_table)

    tool_table = Table(
        title="Allow-Listed Read-Only System Tools",
        show_header=True,
        header_style="bold green",
    )
    tool_table.add_column("Command", style="green")
    for cmd in ALLOWED_COMMANDS:
        tool_table.add_row(cmd)
    console.print(tool_table)


def run_cli() -> int:
    """Run the interactive chat loop."""
    load_dotenv()
    print_banner()

    model = os.getenv("GEMINI_MODEL") or None
    try:
        agent = HardwareAssistantAgent(model=model)
    except ValueError as exc:
        console.print(f"[bold red]Configuration Error:[/bold red] {exc}")
        console.print(
            "[yellow]Tip:[/yellow] Set [bold]GEMINI_API_KEY[/bold] in your environment "
            "or a local [bold].env[/bold] file."
        )
        return 1

    def on_tool_call(command: str) -> None:
        console.print(f"  [dim cyan]⚙ Tool called:[/dim cyan] [dim]{command}[/dim]")

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            return 0

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"exit", "quit"}:
            console.print("[dim]Goodbye.[/dim]")
            return 0
        if lowered == "clear":
            agent.reset_history()
            console.clear()
            print_banner()
            console.print("[dim]Conversation history cleared.[/dim]")
            continue
        if lowered == "help":
            print_help()
            continue

        try:
            with console.status("[cyan]Analyzing hardware...[/cyan]", spinner="dots"):
                answer = agent.ask(user_input, on_tool_call=on_tool_call)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[bold red]Error:[/bold red] {exc}")
            continue

        console.print(
            Panel(
                Markdown(answer),
                title="[bold blue]Assistant[/bold blue]",
                border_style="blue",
            )
        )


if __name__ == "__main__":
    sys.exit(run_cli())
