"""CivitAI commands: search, info, download."""

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from hfutils.cli_support import cli_guard, fail
from hfutils.providers.civitai import (
    DEFAULT_HOST,
    CivitaiClient,
    DownloadInfo,
    ModelRef,
    parse_model_ref,
    primary_file,
)
from hfutils.providers.download import download_file, sha256_file
from hfutils.inspect.common import format_size

civitai_app = typer.Typer(
    name="civitai",
    help="Search, inspect, and download models from CivitAI. "
    "Authenticates with the CIVITAI_API_KEY environment variable (needed for login-gated downloads).",
    no_args_is_help=True,
)

console = Console()


@civitai_app.command()
@cli_guard
def search(
    query: str = typer.Argument(..., help="Search query"),
    limit: int = typer.Option(10, "--limit", "-n", help="Max results"),
) -> None:
    """Search CivitAI for models."""
    client = _api_call(CivitaiClient)
    results = _api_call(client.search, query, limit=limit)

    if not results:
        console.print("No results found.")
        return

    table = Table(title=f"CivitAI: '{escape(query)}'")
    table.add_column("ID", justify="right", style="cyan")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Creator")

    try:
        for item in results:
            table.add_row(
                str(item["id"]),
                escape(str(item["name"])),
                escape(str(item.get("type") or "")),
                escape(str((item.get("creator") or {}).get("username") or "")),
            )
    except KeyError as e:
        fail(f"unexpected CivitAI API response shape: missing {e}")

    console.print(table)


def _resolve_target(target: str, host: str | None) -> tuple[ModelRef, CivitaiClient]:
    """Parse `target` and build a client, exiting cleanly on bad input."""
    ref = parse_model_ref(target)
    if ref is None:
        fail(f"Could not parse model reference: {target}")
    return ref, _api_call(CivitaiClient, host=host if host is not None else ref.host)


def _api_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (OSError, ValueError) as e:
        fail(str(e))


@civitai_app.command()
@cli_guard
def info(
    target: str = typer.Argument(..., help="Model ID, URL (civitai.com/.red), or AIR URN"),
    host: str | None = typer.Option(None, "--host", help="API host override (e.g. civitai.com, civitai.red)"),
) -> None:
    """Show model details and available versions."""
    ref, client = _resolve_target(target, host)
    model = _api_call(client.get_model, ref.model_id)

    try:
        console.print(f"\n[bold]{escape(str(model['name']))}[/bold]")
        console.print(f"  ID: {model['id']}")
        if model.get("type"):
            console.print(f"  Type: {escape(str(model['type']))}")
        if (model.get("creator") or {}).get("username"):
            console.print(f"  Creator: {escape(str(model['creator']['username']))}")
        if client.host != DEFAULT_HOST:
            console.print(f"  Host: {client.host}")

        versions = model.get("modelVersions", [])
        if versions:
            console.print(f"\n  [bold]Versions ({len(versions)}):[/bold]")
            for v in versions:
                pf = primary_file(v.get("files", []))
                size_str = format_size(int(pf.get("sizeKB", 0)) * 1024) if pf else "?"
                marker = " [yellow](selected)[/yellow]" if ref.version_id == v.get("id") else ""
                console.print(f"    id={v['id']}  {escape(str(v['name']))}  ({size_str}){marker}")
    except KeyError as e:
        fail(f"unexpected CivitAI API response shape: missing {e}")


@civitai_app.command()
@cli_guard
def dl(
    target: str = typer.Argument(..., help="Model ID, URL (civitai.com/.red), or AIR URN"),
    output: Path = typer.Option(".", "--output", "-o", help="Output directory"),
    version: int | None = typer.Option(
        None,
        "--version",
        "-v",
        help="Specific version ID (overrides URL/AIR; default: latest)",
    ),
    host: str | None = typer.Option(None, "--host", help="API host override (e.g. civitai.com, civitai.red)"),
) -> None:
    """Download a model from CivitAI.

    Sends the CIVITAI_API_KEY environment variable as a Bearer token when set,
    to the CivitAI host only. Without it, models whose creator requires login
    cannot be downloaded. Refuses files CivitAI's malware scan flagged, and
    checks every download against the SHA256 CivitAI publishes.
    """
    ref, client = _resolve_target(target, host)
    effective_version = version if version is not None else ref.version_id
    dl_info = _api_call(
        client.resolve_download, ref.model_id, version_id=effective_version, file_id=ref.file_id
    )

    dest = output / dl_info.filename
    # safe_filename already reduces the name to one component; this is the
    # backstop if that ever regresses.
    if dest.parent != output or dest.name != dl_info.filename:
        fail(f"refusing to write outside {output}: {dl_info.filename!r}")

    flagged = [
        f"{label} scan: {result}"
        for label, result in (("malware", dl_info.virus_scan), ("pickle", dl_info.pickle_scan))
        if result == "Danger"
    ]
    if flagged:
        fail(f"CivitAI flagged {dl_info.filename} as dangerous ({'; '.join(flagged)}); not downloading")

    console.print(f"\n  Model:    {escape(dl_info.model_name)}")
    console.print(f"  Version:  {escape(dl_info.version_name)} (id={dl_info.version_id})")
    console.print(f"  File:     {escape(dl_info.filename)}")
    console.print(f"  Size:     {format_size(dl_info.size_bytes)}")
    if client.host != DEFAULT_HOST:
        console.print(f"  Host:     {escape(client.host)}")
    console.print(f"  Dest:     {escape(str(dest))}")

    warnings = _risk_warnings(dl_info)
    for w in warnings:
        console.print(f"  [yellow]warn:[/yellow] {escape(w)}")

    if not typer.confirm("\nProceed?", default=not warnings):
        raise typer.Abort()

    headers = client.auth_headers_for(dl_info.url)
    if client.api_key and not headers:
        console.print(
            "  [yellow]warn:[/yellow] download URL is not https on "
            f"{escape(client.host)}; not sending CIVITAI_API_KEY to it"
        )

    output.mkdir(parents=True, exist_ok=True)
    if not download_file(dl_info.url, dest, total_size=dl_info.size_bytes, headers=headers):
        if client.api_key:
            fail(f"download failed: {dl_info.filename}")
        fail(
            f"download failed: {dl_info.filename}. CIVITAI_API_KEY is not set; "
            "models that require login need it (export CIVITAI_API_KEY=<key>)."
        )
    _verify_sha256(dl_info, dest)
    _write_sidecar(dl_info, dest)


_PICKLE_SUFFIXES = (".ckpt", ".pt", ".pth", ".bin", ".pkl")


def _risk_warnings(info: DownloadInfo) -> list[str]:
    """Reasons to stop and think before downloading; any one makes the
    confirm prompt default to No."""
    warnings = []
    for label, result in (("malware", info.virus_scan), ("pickle", info.pickle_scan)):
        if result != "Success":
            warnings.append(f"CivitAI {label} scan is {result or 'missing'}; file not cleared")
    if info.file_format == "PickleTensor" or info.filename.lower().endswith(_PICKLE_SUFFIXES):
        warnings.append(
            "pickle-format file: loading it can run arbitrary code. Prefer a .safetensors version if one exists"
        )
    return warnings


def _verify_sha256(info: DownloadInfo, dest: Path) -> None:
    """Check `dest` against CivitAI's published SHA256. On a mismatch the
    file is renamed so ComfyUI won't pick it up, and the command fails."""
    if not info.sha256:
        console.print("  [yellow]warn:[/yellow] CivitAI publishes no SHA256 for this file; not verified")
        return
    actual = sha256_file(dest)
    if actual.lower() != info.sha256.lower():
        quarantined = dest.with_name(dest.name + ".sha256-mismatch")
        dest.replace(quarantined)
        fail(
            f"SHA256 mismatch for {dest.name}: expected {info.sha256.lower()}, got {actual}. "
            f"Moved to {quarantined}; delete it and download again."
        )
    console.print("  SHA256:   verified")


def _write_sidecar(info: DownloadInfo, dest: Path) -> None:
    """Write a <file>.civitai.json sidecar with usage metadata next to the download."""
    sidecar = dest.with_name(dest.name + ".civitai.json")
    payload = {
        "model_id": info.model_id,
        "version_id": info.version_id,
        "model_name": info.model_name,
        "version_name": info.version_name,
        "base_model": info.base_model,
        "trained_words": info.trained_words,
        "description": info.description,
        "sha256": info.sha256,
    }
    # Non-ASCII (descriptions, trigger words) stays literal UTF-8; bytes, not
    # write_text, so no platform newline translation.
    sidecar.write_bytes(json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"))
    if info.trained_words:
        console.print(f"  Triggers: {escape(', '.join(info.trained_words))}")
    console.print(f"  Sidecar:  {escape(str(sidecar))}")
