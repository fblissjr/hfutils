"""Shared types and formatting for model inspection."""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn


def read_json_if_exists(path: Path) -> dict | None:
    """Load JSON at `path`, or return None if missing / unreadable / malformed.

    Central helper so `inspect_directory`, `summary`, and `detect_source` share
    the same forgiving semantics for config files like `config.json` and
    `model_index.json`.
    """
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_bytes())
    except (ValueError, RecursionError, OSError):
        # ValueError covers json.JSONDecodeError and UnicodeDecodeError;
        # RecursionError is what json raises on pathologically deep nesting.
        return None


# An escaped UTF-16 surrogate (\uD800-\uDFFF). Paired ones are fine; a lone
# one decodes to a str that cannot be encoded back to UTF-8.
_SURROGATE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F]")


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON")


def _parse_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"number out of range: {text}")
    return value


def loads_strict(data: bytes | str) -> Any:
    """`json.loads` without the stdlib's extensions to JSON.

    For untrusted input whose parsed value may be written back out (a
    safetensors header) or fed to arithmetic (kohya tag counts). Rejects what
    RFC 8259 rejects and `json.loads` accepts: `NaN`/`Infinity`/`-Infinity`,
    numbers too large for a float (`1e400`, which `json.loads` makes `inf`),
    non-UTF-8 bytes, and unpaired surrogate escapes. Every malformed-input
    failure, including nesting deep enough to raise `RecursionError`, comes
    out as a `ValueError` (`json.JSONDecodeError` is one).
    """
    text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
    try:
        value = json.loads(text, parse_constant=_reject_constant, parse_float=_parse_finite_float)
        if _SURROGATE_ESCAPE.search(text):
            json.dumps(value, ensure_ascii=False).encode("utf-8")
    except RecursionError as e:
        raise ValueError("JSON nested too deeply") from e
    except UnicodeEncodeError as e:
        raise ValueError(f"JSON contains an unpaired surrogate escape ({e.reason})") from e
    return value


def format_size(size_bytes: int, decimals: int = 2) -> str:
    """Format byte count as human-readable string."""
    if size_bytes >= 1 << 30:
        return f"{size_bytes / (1 << 30):.{decimals}f} GB"
    if size_bytes >= 1 << 20:
        return f"{size_bytes / (1 << 20):.{decimals}f} MB"
    if size_bytes >= 1 << 10:
        return f"{size_bytes / (1 << 10):.{decimals}f} KB"
    return f"{size_bytes} B"


def format_params(count: int) -> str:
    """Format parameter count as human-readable string."""
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.2f}B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.2f}K"
    return str(count)


# Bytes per element for each dtype
DTYPE_SIZES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


# Sub-fp16 dtypes used for quantized weights -> user-facing label
QUANT_DTYPE_LABELS: dict[str, str] = {
    "F8_E4M3": "fp8_e4m3",
    "F8_E5M2": "fp8_e5m2",
    "I8": "int8",
    "U8": "uint8",
}


@dataclass
class TensorInfo:
    name: str
    shape: list[int]
    dtype: str

    @property
    def param_count(self) -> int:
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    @property
    def size_bytes(self) -> int:
        bpe = DTYPE_SIZES.get(self.dtype, 0)
        return int(self.param_count * bpe)


@dataclass
class DtypeBreakdown:
    dtype: str
    param_count: int
    tensor_count: int
    size_bytes: int


@dataclass
class SafetensorsHeader:
    tensors: list[TensorInfo]
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def total_params(self) -> int:
        return sum(t.param_count for t in self.tensors)

    @property
    def total_size_bytes(self) -> int:
        return sum(t.size_bytes for t in self.tensors)

    def dtype_breakdown(self) -> list[DtypeBreakdown]:
        by_dtype: dict[str, DtypeBreakdown] = {}
        for t in self.tensors:
            if t.dtype not in by_dtype:
                by_dtype[t.dtype] = DtypeBreakdown(t.dtype, 0, 0, 0)
            b = by_dtype[t.dtype]
            b.param_count += t.param_count
            b.tensor_count += 1
            b.size_bytes += t.size_bytes
        return sorted(by_dtype.values(), key=lambda b: b.size_bytes, reverse=True)

    @classmethod
    def combine(cls, headers: list["SafetensorsHeader"]) -> "SafetensorsHeader":
        """Flatten a list of headers into one aggregate for display.

        Metadata is merged last-write-wins; tensor lists are concatenated in
        input order. Useful when a multi-shard component needs to be summarized
        with `dtype_breakdown()` or totals across all shards at once."""
        combined_meta: dict[str, str] = {}
        combined_tensors: list[TensorInfo] = []
        for h in headers:
            combined_meta.update(h.metadata)
            combined_tensors.extend(h.tensors)
        return cls(tensors=combined_tensors, metadata=combined_meta)
