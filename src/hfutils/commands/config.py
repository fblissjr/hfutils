"""`hfutils config` -- remember defaults such as the ComfyUI models root."""

from pathlib import Path

import typer
from rich.console import Console

from hfutils.cli_support import fail
from hfutils.config import KNOWN_KEYS, config_path, load_config, set_config_value

console = Console()

config_app = typer.Typer(
    help="Remember defaults (e.g. your ComfyUI models folder).",
    no_args_is_help=True,
)


@config_app.command("set")
def set_(
    key: str = typer.Argument(..., help=f"One of: {', '.join(KNOWN_KEYS)}"),
    value: str = typer.Argument(..., help="Value to store (paths are made absolute)"),
) -> None:
    """Store a default. Example: hfutils config set comfyui_root <comfyui>/models"""
    if key not in KNOWN_KEYS:
        fail(f"unknown key '{key}'. Valid: {', '.join(KNOWN_KEYS)}")
    if key == "comfyui_root":
        value = str(Path(value).expanduser().resolve())
    path = set_config_value(key, value)
    console.print(f"Saved {key} = {value}  ({path})", markup=False)


@config_app.command("get")
def get(key: str = typer.Argument(None, help="Key to show (default: all)")) -> None:
    """Show stored defaults."""
    data = load_config()
    if key:
        if key not in data:
            fail(f"'{key}' is not set")
        console.print(data[key], markup=False)
        return
    if not data:
        console.print("(nothing set)")
    for k, v in sorted(data.items()):
        console.print(f"{k} = {v}", markup=False)


@config_app.command("path")
def path_() -> None:
    """Print the config file location."""
    console.print(str(config_path()), markup=False)
