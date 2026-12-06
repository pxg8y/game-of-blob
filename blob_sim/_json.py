"""Fast JSON serialization helpers using ``orjson`` with stdlib ``json`` fallback."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

HAS_ORJSON: bool = _orjson is not None


def _sanitize_non_finite(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None so stdlib fallback matches orjson valid JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and not np.all(np.isfinite(obj)):
            return _sanitize_non_finite(obj.tolist())
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_non_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_non_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_non_finite(v) for v in obj]
    return obj


def _numpy_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def stdlib_dumps_str(obj: Any) -> str:
    """Serialize ``obj`` (including NumPy scalars/arrays) to a compact valid JSON string."""
    try:
        return json.dumps(
            obj,
            default=_numpy_default,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except ValueError:
        return json.dumps(
            _sanitize_non_finite(obj),
            default=_numpy_default,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )


def stdlib_dumps_bytes(obj: Any) -> bytes:
    """Serialize ``obj`` (including NumPy scalars/arrays) to UTF-8 JSON bytes."""
    return stdlib_dumps_str(obj).encode("utf-8")


def stdlib_loads(data: bytes | bytearray | memoryview | str) -> Any:
    """Parse UTF-8 JSON bytes or string using the stdlib decoder."""
    raw = data.tobytes() if isinstance(data, memoryview) else data
    return json.loads(raw)


def dumps_bytes(obj: Any) -> bytes:
    """Serialize ``obj`` to UTF-8 JSON bytes via ``orjson`` or stdlib fallback."""
    if _orjson is not None:
        return _orjson.dumps(
            obj,
            default=_numpy_default,
            option=_orjson.OPT_SERIALIZE_NUMPY,
        )
    return stdlib_dumps_bytes(obj)


def dumps_str(obj: Any) -> str:
    """Serialize ``obj`` to a UTF-8 JSON string via ``orjson`` or stdlib fallback."""
    if _orjson is not None:
        return _orjson.dumps(
            obj,
            default=_numpy_default,
            option=_orjson.OPT_SERIALIZE_NUMPY,
        ).decode("utf-8")
    return stdlib_dumps_str(obj)


def loads(data: bytes | bytearray | memoryview | str) -> Any:
    """Deserialize JSON bytes or string via ``orjson`` or stdlib fallback."""
    if _orjson is not None:
        return _orjson.loads(data)
    return stdlib_loads(data)
