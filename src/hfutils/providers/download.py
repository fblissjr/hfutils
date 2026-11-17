"""Shared download logic with resume support and rich progress."""

import hashlib
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from hfutils.inspect.common import format_size
from hfutils.io.progress import COPY_CHUNK, make_progress

console = Console()

# Realistic User-Agent needed by some providers (CivitAI blocks default urllib agent)
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}


def get_file_metadata(url: str, headers: dict | None = None) -> tuple[int, str]:
    """Get file size and filename via a HEAD request."""
    hdrs = {**DEFAULT_HEADERS, **(headers or {})}
    req = urllib.request.Request(url, method="HEAD", headers=hdrs)

    try:
        with urllib.request.urlopen(req) as resp:
            size = int(resp.headers.get("Content-Length", 0))
            cd = resp.headers.get("Content-Disposition", "")
            filename = ""
            if "filename=" in cd:
                match = re.search(r'filename="?([^";]+)"?', cd)
                if match:
                    filename = match.group(1)
            if not filename:
                filename = Path(urllib.parse.urlparse(resp.url).path).name
            return size, filename
    except Exception:
        return 0, ""


# Headers that must reach only the host we asked, never a redirect target.
# urllib copies `req.headers` onto every redirect (whatever the host);
# `unredirected_hdrs` stays on the first hop. A provider's download URL
# redirects to a presigned storage URL that carries its own auth.
_FIRST_HOP_ONLY = frozenset({"authorization", "cookie"})

_HTML_PREFIXES = (b"<!doctype html", b"<html")


def _is_html_file(path: Path) -> bool:
    """True if `path` holds an HTML page (e.g. a login page saved by an
    earlier failed download) rather than the start of a model file."""
    with open(path, "rb") as f:
        head = f.read(64).lstrip().lower()
    return head.startswith(_HTML_PREFIXES)


def build_request(url: str, headers: dict | None) -> urllib.request.Request:
    """Request with DEFAULT_HEADERS + `headers`; credentials stay on the first hop."""
    req = urllib.request.Request(url)
    for name, value in {**DEFAULT_HEADERS, **(headers or {})}.items():
        if name.lower() in _FIRST_HOP_ONLY:
            req.add_unredirected_header(name, value)
        else:
            req.add_header(name, value)
    return req


def download_file(
    url: str,
    dest: Path,
    total_size: int,
    headers: dict | None = None,
    show_progress: bool = True,
) -> bool:
    """Download a file with resume support and rich progress bar.

    `Authorization` / `Cookie` in `headers` go to `url`'s host only and are
    not forwarded across redirects. An HTML response (a login or error page
    served with 200) is a failure, and `dest` is left as it was.

    Returns True on success, False on failure.
    """
    dest = Path(dest)
    req = build_request(url, headers)

    mode = "wb"
    start_byte = 0

    if dest.exists():
        start_byte = dest.stat().st_size
        if start_byte > 0 and _is_html_file(dest):
            console.print(
                f"[yellow]warn:[/yellow] {dest.name} is an HTML page from an earlier failed download; restarting"
            )
            start_byte = 0
        elif start_byte >= total_size and total_size > 0:
            console.print(f"Already downloaded: {dest.name}")
            return True
        if start_byte > 0:
            req.add_header("Range", f"bytes={start_byte}-")
            mode = "ab"
            console.print(f"Resuming from {format_size(start_byte)}...")

    try:
        with urllib.request.urlopen(req) as resp:
            final_url = getattr(resp, "url", "") or ""
            if urllib.parse.urlparse(url).scheme == "https" and final_url and (
                urllib.parse.urlparse(final_url).scheme != "https"
            ):
                console.print(
                    f"[red]Download failed:[/red] redirected from https to {escape(final_url.split('?')[0])}; "
                    "refusing an unencrypted download"
                )
                return False

            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype.startswith("text/html"):
                host = escape(urllib.parse.urlparse(final_url or url).netloc)
                console.print(
                    f"[red]Download failed:[/red] {host} returned an HTML page, not the file. "
                    "This is usually a login page: the download needs authentication."
                )
                return False

            if mode == "ab" and resp.status != 206:
                # Server/CDN ignored our Range request and returned the full
                # body -- appending it after the existing bytes would
                # corrupt the file, so restart from scratch instead.
                console.print("[yellow]warn:[/yellow] server ignored resume request; restarting download")
                mode = "wb"
                start_byte = 0

            with open(dest, mode) as f:
                if show_progress and total_size > 0:
                    with make_progress(console) as progress:
                        task = progress.add_task("Downloading", total=total_size, completed=start_byte)
                        while chunk := resp.read(256 * 1024):
                            f.write(chunk)
                            progress.advance(task, len(chunk))
                else:
                    while chunk := resp.read(256 * 1024):
                        f.write(chunk)

        console.print("Download complete.")
        return True
    except urllib.error.HTTPError as e:
        console.print(f"[red]Download error:[/red] {e.code} {e.reason}")
        return False
    except Exception as e:
        console.print(f"[red]Download failed:[/red] {e}")
        return False


def sha256_file(path: Path, show_progress: bool = True) -> str:
    """Hex SHA256 of `path`, streamed in COPY_CHUNK reads."""
    path = Path(path)
    h = hashlib.sha256()
    size = path.stat().st_size
    with open(path, "rb") as f:
        if show_progress and size > 0:
            with make_progress(console) as progress:
                task = progress.add_task("Verifying SHA256", total=size)
                while chunk := f.read(COPY_CHUNK):
                    h.update(chunk)
                    progress.advance(task, len(chunk))
        else:
            while chunk := f.read(COPY_CHUNK):
                h.update(chunk)
    return h.hexdigest()
