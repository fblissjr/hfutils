"""hfutils -- local model file toolkit."""

import typer
from rich.console import Console

from hfutils import __version__

_console = Console()


def _version_callback(value: bool) -> None:
    if value:
        _console.print(__version__)
        raise typer.Exit()


app = typer.Typer(
    name="hfutils",
    help="Local model file toolkit: inspect files/trees, convert between layouts.",
    epilog=(
        "Common tasks:\n\n"
        "  hfutils comfy <pipeline> [parts...]    convert a diffusers model into ComfyUI folders\n\n"
        "  hfutils single <src> -o <out>          merge into single .safetensors file(s)\n\n"
        "  hfutils inspect <path>                 see what's inside a model\n\n"
        "  hfutils config set comfyui_root <dir>  remember your ComfyUI models folder"
    ),
    no_args_is_help=True,
)


@app.callback()
def _main(
    version: bool = typer.Option(
        False, "--version",
        callback=_version_callback, is_eager=True,
        help="Show the hfutils version and exit.",
    ),
) -> None:
    """Root callback -- handles --version, then defers to sub-commands."""


def _register_commands() -> None:
    # Side-effect imports: each module registers itself via @app.command().
    from hfutils.commands import convert, inspect  # noqa: F401
    from hfutils.commands.civitai import civitai_app
    from hfutils.commands.config import config_app
    from hfutils.commands.lora import lora_app

    app.add_typer(civitai_app, name="civitai")
    app.add_typer(lora_app, name="lora")
    app.add_typer(config_app, name="config")


_register_commands()
