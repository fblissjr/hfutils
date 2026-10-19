"""User configuration: where the ComfyUI models root lives.

Precedence for the ComfyUI root: explicit flag > $COMFYUI_MODELS > config file.
The config file is a flat TOML file of string values (no extra dependency:
read with stdlib `tomllib`, written by hand).
"""

import json
import os
import tomllib
from pathlib import Path

ENV_COMFYUI_ROOT = "COMFYUI_MODELS"
KNOWN_KEYS = ("comfyui_root",)


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "hfutils" / "config.toml"


def load_config() -> dict[str, str]:
    path = config_path()
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        data = tomllib.load(f)
    return {k: v for k, v in data.items() if isinstance(v, str)}


def set_config_value(key: str, value: str) -> Path:
    data = load_config()
    data[key] = value
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # json.dumps yields a valid TOML basic string for plain paths.
    path.write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in sorted(data.items())))
    return path


def resolve_comfyui_root(flag: Path | None) -> Path | None:
    if flag is not None:
        return flag
    env = os.environ.get(ENV_COMFYUI_ROOT)
    if env:
        return Path(env).expanduser()
    value = load_config().get("comfyui_root")
    return Path(value).expanduser() if value else None
