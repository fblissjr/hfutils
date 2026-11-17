"""CivitAI API client."""

import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import PureWindowsPath

import orjson

from hfutils.providers.download import build_request

DEFAULT_HOST = "civitai.com"


@dataclass
class DownloadInfo:
    url: str
    filename: str
    size_bytes: int
    model_name: str
    version_name: str
    model_id: int
    version_id: int
    trained_words: list[str]
    base_model: str | None = None
    description: str | None = None
    sha256: str | None = None
    pickle_scan: str | None = None
    virus_scan: str | None = None
    file_format: str | None = None


@dataclass
class ModelRef:
    """Parsed reference to a CivitAI model, optionally pinned to a version,
    a specific file of that version (AIR `+fileId`), and a host."""

    model_id: int
    version_id: int | None = None
    host: str = DEFAULT_HOST
    file_id: int | None = None


def safe_filename(name: str) -> str:
    """Reduce an API-supplied file name to a bare file name.

    `files[].name` is set by the uploader. Joined onto the output directory
    as-is, `..` segments escape it and an absolute name replaces it outright.
    Parsed as a Windows path, which splits on both separators and drops a
    drive (`C:x` is drive-relative on Windows, escaping the directory); a
    remaining `:` would address an NTFS alternate data stream, so it becomes
    `_`. Raises `ValueError` if nothing usable is left.
    """
    base = PureWindowsPath(name).name.replace(":", "_")
    if base in ("", ".", "..") or "\x00" in base:
        raise ValueError(f"unsafe file name from CivitAI API: {name!r}")
    return base


def primary_file(files: list[dict]) -> dict | None:
    """Select the primary file from a CivitAI version's file list."""
    return next((f for f in files if f.get("primary")), files[0] if files else None)


# A bare hostname with an optional port: no scheme, path, query, or userinfo
# that could redirect requests (and the API key) somewhere unintended.
_HOST_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*(?::\d{1,5})?")


class CivitaiClient:
    def __init__(self, api_key: str | None = None, host: str | None = None):
        self.api_key = api_key or os.environ.get("CIVITAI_API_KEY", "")
        host = host if host is not None else os.environ.get("CIVITAI_HOST", DEFAULT_HOST)
        if not _HOST_RE.fullmatch(host):
            raise ValueError(f"invalid CivitAI host {host!r}: expected a bare hostname like civitai.com")
        self.host = host.lower()

    @property
    def base_url(self) -> str:
        return f"https://{self.host}/api/v1"

    @property
    def auth_headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def auth_headers_for(self, url: str) -> dict[str, str]:
        """Auth headers only if `url` is https on this client's own host.

        Download URLs come from the API response; the key must never go to
        any other host, or over plain http.
        """
        parts = urllib.parse.urlparse(url)
        if parts.scheme == "https" and parts.netloc.lower() == self.host:
            return self.auth_headers
        return {}

    def _request(self, endpoint: str, params: dict[str, str] | None = None) -> dict:
        url = f"{self.base_url}/{endpoint}"
        if params:
            url += "?" + urllib.parse.urlencode(params)

        req = build_request(url, self.auth_headers)

        with urllib.request.urlopen(req) as resp:
            return orjson.loads(resp.read())

    def search(self, query: str, limit: int = 10) -> list[dict]:
        data = self._request("models", {"query": query, "limit": str(limit)})
        return data.get("items", [])

    def get_model(self, model_id: int) -> dict:
        return self._request(f"models/{model_id}")

    def resolve_download(
        self,
        model_id: int,
        *,
        version_id: int | None = None,
        file_id: int | None = None,
    ) -> DownloadInfo:
        """Get download info for a model.

        `version_id` None means the latest version, or, when `file_id` is
        given, whichever version holds that file. `file_id` None means the
        version's primary file.

        Raises `ValueError` -- including for a malformed API response missing
        an expected key -- never a raw `KeyError`, so callers routing through
        `_api_call`'s `(OSError, ValueError)` catch always get a clean error.
        """
        model = self.get_model(model_id)
        try:
            versions = model.get("modelVersions", [])
            if not versions:
                raise ValueError(f"No versions found for model {model_id}")

            if version_id is None and file_id is not None:
                version = next(
                    (v for v in versions if any(f.get("id") == file_id for f in v.get("files", []))),
                    None,
                )
                if version is None:
                    raise ValueError(f"File {file_id} not found in any version of model {model_id}")
            elif version_id is None:
                version = versions[0]
            else:
                version = next((v for v in versions if v.get("id") == version_id), None)
                if version is None:
                    available = ", ".join(str(v.get("id")) for v in versions)
                    raise ValueError(
                        f"Version {version_id} not found for model {model_id}. Available: {available}"
                    )

            files = version.get("files", [])
            if file_id is not None:
                chosen = next((f for f in files if f.get("id") == file_id), None)
                if chosen is None:
                    available = ", ".join(f"{f.get('id')} ({f.get('name')})" for f in files)
                    raise ValueError(
                        f"File {file_id} not found in version {version.get('id')}. Available: {available}"
                    )
                # The version-level downloadUrl serves the primary file; a
                # pinned file has its own URL on its files[] entry.
                url = chosen["downloadUrl"]
            else:
                chosen = primary_file(files)
                if not chosen:
                    raise ValueError(f"No files found for version {version.get('name', version_id)}")
                url = version["downloadUrl"]

            return DownloadInfo(
                url=url,
                filename=safe_filename(chosen["name"]),
                size_bytes=int(chosen.get("sizeKB", 0)) * 1024,
                model_name=model["name"],
                version_name=version["name"],
                model_id=int(model["id"]),
                version_id=int(version["id"]),
                trained_words=list(version.get("trainedWords") or []),
                base_model=version.get("baseModel"),
                description=model.get("description"),
                sha256=(chosen.get("hashes") or {}).get("SHA256"),
                pickle_scan=chosen.get("pickleScanResult"),
                virus_scan=chosen.get("virusScanResult"),
                file_format=(chosen.get("metadata") or {}).get("format"),
            )
        except (KeyError, TypeError) as e:
            raise ValueError(
                f"unexpected CivitAI API response shape for model {model_id}: {e}"
            ) from e


_AIR_RE = re.compile(r"(?:^|:)civitai:(\d+)(?:@(\d+))?(?:\+(\d+))?(?:$|[^\d])")
_URL_RE = re.compile(r"(civitai\.(?:com|red))/models/(\d+)")


def parse_model_ref(target: str) -> ModelRef | None:
    """Parse a model reference from numeric ID, AIR URN, or CivitAI URL.

    Supports civitai.com and civitai.red URLs, and AIR identifiers
    (https://developer.civitai.com/site/guide/air):
    `[urn:][air:][<eco>:<type>:]civitai:<modelId>[@<versionId>][+<fileId>][.<format>]`.
    `.<format>` is accepted and ignored; `+<fileId>` pins one file of the version.
    """
    if not target:
        return None
    if target.isdigit():
        return ModelRef(model_id=int(target))

    air = _AIR_RE.search(target)
    if air:
        ver = int(air.group(2)) if air.group(2) else None
        file_id = int(air.group(3)) if air.group(3) else None
        return ModelRef(model_id=int(air.group(1)), version_id=ver, file_id=file_id)

    url = _URL_RE.search(target)
    if url:
        host = url.group(1)
        model_id = int(url.group(2))
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(target).query)
        ver = qs.get("modelVersionId", [None])[0]
        version_id = int(ver) if ver else None
        return ModelRef(model_id=model_id, version_id=version_id, host=host)

    return None
