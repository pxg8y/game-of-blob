"""FastAPI & WebSocket server for the Open-Ended Blob Life Simulator & /analyse Cockpit.

Supports:
- WebSocket Protocol v1 (``/ws`` or ``/ws?proto=1``, magic ``0x424C4F42``) for 100% legacy compatibility.
- WebSocket Protocol v2 (``/ws?proto=2``, magic ``0x424C4F32``) with ``uint64`` ticks, exact ``uint32``
  blob IDs, multicellular bonds, and raw binary ``Uint8Array`` grid map layers controlled by
  per-client ``set_map_mask`` commands.
- Lightweight telemetry WebSocket (``/ws?stream=lite``) for ``/analyse``.
- Non-blocking client registry (``_client_lock``) decoupled from simulation stepping (``lock``),
  so high-speed stepping never stalls the asyncio event loop.
- Decimated REST analytics endpoints (``/api/analytics``, ``/api/analytics/coupling``,
  ``/api/analytics/phylogeny``, ``/api/analytics/climate``, ``/api/analytics/export``,
  ``/api/analytics/export.csv``), curated Presets (``/api/presets``), and safe Checkpoint CRUD
  (``/api/checkpoints``, ``/api/checkpoints/save``, ``/api/checkpoints/load``, ``DELETE /api/checkpoints/{name}``).
"""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import asynccontextmanager
import copy
import inspect
import logging
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np

from ._json import dumps_bytes, dumps_str, loads
from .checkpoint import load_checkpoint, peek_checkpoint_metadata, save_checkpoint
from .config import NetworkConfig, WorldConfig
from .entities import FEELER_BASE_LENGTH, FOOD_KIND_CODES
from .logger import flush_telemetry_disk_queue
from .spatial import (
    WS_V2_FLAG_HAS_GRID_MAPS,
    WS_V2_HEADER_BYTES,
    WS_V2_MAGIC,
    pack_binary_v2_frame,
    warmup_simulation_engine,
)
from .world import SimulationWorld

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).parent / "static"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
RUNS_DIR = ROOT_DIR / "runs"

_LOG = logging.getLogger(__name__)
_HTML_CACHE: Dict[str, Tuple[float, str]] = {}
_WARMUP_STATE = {"done": False}
_WARMUP_LOCK = threading.Lock()

# Default WS v2 Section D bitmask: humus (0) | detritus (1) | inorganic_E (2)
DEFAULT_V2_MAP_MASK: int = 0x07
ALL_SUPPORTED_MAP_MASK: int = 0x3FFF  # Bits 0..9 (Spec §7.1) + 10..13 (spores, shelter, ice, moisture)
V2_MAP_STRIDE_FRAMES: int = 10

# Input safety / anti-DoS limits
MAX_COMMAND_BODY_BYTES: int = 1 * 1024 * 1024     # 1 MiB
MAX_IMPORT_BODY_BYTES: int = 32 * 1024 * 1024     # 32 MiB
MAX_WS_MESSAGE_BYTES: int = 256 * 1024            # 256 KiB
MAX_NETWORK_WIDTH: int = 256
MAX_NETWORK_DEPTH: int = 6
MAX_RECURRENT_DIM: int = 64
MAX_SPAWN_FOOD_COUNT: int = 200
MAX_STEP_DAYS: int = 30
MAX_IMPORT_BLOBS: int = 5000
ALLOWED_ACTIVATIONS: Tuple[str, ...] = ("tanh", "relu", "gelu", "silu")
ALLOWED_GOD_TOOLS: Tuple[str, ...] = ("inspect", "spawn_food", "spawn_blob", "toggle_rock", "trigger_disturbance")
_SAFE_CKPT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
_LOCAL_ORIGINS = frozenset({"localhost", "127.0.0.1", "::1"})

_STATIC_ANALYTICS_KEYS: Tuple[str, ...] = (
    "input_labels",
    "output_labels",
    "pathway_defs",
    "initial_coupling_matrix",
    "initial_coupling_matrix_abs",
    "world_cfg",
    "net_cfg",
    "prefs",
)

# Curated German world presets for GET /api/presets and reset{preset=...}
PRESETS: List[Dict[str, Any]] = [
    {
        "id": "open_ended",
        "name": "Open-Ended Biosphäre (Standard)",
        "description": (
            "Reine Tabula-Rasa-Emergenz über alle 8 Säulen (P1–P8): doppelte E+M-Erhaltung, "
            "120-Tage-Jahre, koevolvierende Flora & Pathogene, 48×16-Supernetze und Multizellularität."
        ),
        "tags": ["Standard", "P1–P8", "Tabula Rasa"],
        "config": {
            "world_cfg": {
                "initial_blobs": 350,
                "daily_food_spawn": 750,
                "ticks_per_day": 600,
                "days_per_year": 120,
                "climate_variability": 0.25,
                "disturbance_rate_per_day": 0.15,
                "max_population_cap": 0,
                "legacy_guild_scaffolding": False,
                "stoichiometry_enabled": True,
                "climate_epochs_enabled": True,
                "flora_coevolution_enabled": True,
                "pathogens_enabled": True,
                "multicellular_enabled": True,
                "social_learning_enabled": True,
            },
            "net_cfg": {
                "depth": 2,
                "width": 48,
                "recurrent_dim": 16,
                "activation": "tanh",
                "baldwin_plasticity": True,
                "complexification": True,
                "gated_recurrence": True,
                "abcd_plasticity": True,
                "wiring_cost_enabled": True,
            },
            "prefs": {
                "learning_rate": 0.015,
                "mutation_rate": 0.18,
                "mutation_strength": 0.14,
            },
        },
    },
    {
        "id": "lush_paradise",
        "name": "Üppiges Ökosystem (Wachstum)",
        "description": (
            "Hohes Solarbudget, mildes Klima und seltene Katastrophen — ideal, um schnelle "
            "Populationsblüten, komplexe Gehirne und große Zellkolonien zu beobachten."
        ),
        "tags": ["Hohe Energie", "Kolonien", "Einsteiger"],
        "config": {
            "world_cfg": {
                "initial_blobs": 350,
                "daily_food_spawn": 1150,
                "ticks_per_day": 600,
                "days_per_year": 120,
                "climate_variability": 0.12,
                "disturbance_rate_per_day": 0.05,
                "max_population_cap": 0,
                "legacy_guild_scaffolding": False,
                "stoichiometry_enabled": True,
                "climate_epochs_enabled": True,
                "flora_coevolution_enabled": True,
                "pathogens_enabled": True,
                "multicellular_enabled": True,
                "social_learning_enabled": True,
            },
            "net_cfg": {
                "depth": 2,
                "width": 48,
                "recurrent_dim": 16,
                "activation": "tanh",
                "baldwin_plasticity": True,
                "complexification": True,
                "gated_recurrence": True,
                "abcd_plasticity": True,
                "wiring_cost_enabled": True,
            },
            "prefs": {
                "learning_rate": 0.018,
                "mutation_rate": 0.18,
                "mutation_strength": 0.14,
            },
        },
    },
    {
        "id": "ice_age_challenge",
        "name": "Eiszeit & Epochen-Extrem",
        "description": (
            "Beschleunigte 60-Tage-Jahre, starke Klimaschwankungen und häufige Störungen — "
            "starker Selektionsdruck auf Thermophysiologie (TPC), Torpor und Geothermal-Refugien."
        ),
        "tags": ["Klima-Extrem", "60 d/Yr", "Torpor"],
        "config": {
            "world_cfg": {
                "initial_blobs": 350,
                "daily_food_spawn": 700,
                "ticks_per_day": 600,
                "days_per_year": 60,
                "climate_variability": 0.55,
                "disturbance_rate_per_day": 0.35,
                "max_population_cap": 0,
                "legacy_guild_scaffolding": False,
                "stoichiometry_enabled": True,
                "climate_epochs_enabled": True,
                "flora_coevolution_enabled": True,
                "pathogens_enabled": True,
                "multicellular_enabled": True,
                "social_learning_enabled": True,
            },
            "net_cfg": {
                "depth": 2,
                "width": 48,
                "recurrent_dim": 16,
                "activation": "tanh",
                "baldwin_plasticity": True,
                "complexification": True,
                "gated_recurrence": True,
                "abcd_plasticity": True,
                "wiring_cost_enabled": True,
            },
            "prefs": {
                "learning_rate": 0.020,
                "mutation_rate": 0.22,
                "mutation_strength": 0.16,
            },
        },
    },
    {
        "id": "pathogen_arms_race",
        "name": "Pathogen-Wettrüsten & Immunität",
        "description": (
            "Erhöhte zoonotische Pathogen-Rate in dichter Biosphäre — forciert Red-Queen-Dynamik, "
            "diploide S⁵-MHC-Diversität und die Evolution mutualistischer Endosymbionten."
        ),
        "tags": ["Red Queen", "S⁵ MHC", "Endosymbiose"],
        "config": {
            "world_cfg": {
                "initial_blobs": 420,
                "daily_food_spawn": 880,
                "ticks_per_day": 600,
                "days_per_year": 120,
                "climate_variability": 0.22,
                "disturbance_rate_per_day": 0.12,
                "pathogen_zoonotic_rate_per_day": 0.045,
                "max_population_cap": 0,
                "legacy_guild_scaffolding": False,
                "stoichiometry_enabled": True,
                "climate_epochs_enabled": True,
                "flora_coevolution_enabled": True,
                "pathogens_enabled": True,
                "multicellular_enabled": True,
                "social_learning_enabled": True,
            },
            "net_cfg": {
                "depth": 2,
                "width": 48,
                "recurrent_dim": 16,
                "activation": "tanh",
                "baldwin_plasticity": True,
                "complexification": True,
                "gated_recurrence": True,
                "abcd_plasticity": True,
                "wiring_cost_enabled": True,
            },
            "prefs": {
                "learning_rate": 0.016,
                "mutation_rate": 0.20,
                "mutation_strength": 0.15,
            },
        },
    },
    {
        "id": "fast_sandbox",
        "name": "Schnell-Sandbox (Kompakt)",
        "description": (
            "Kompakte 160-Blob-Population mit 360 Ticks/Tag, 60-Tage-Jahren und 2×32/8-Gehirnen "
            "für blitzschnelle Evolutionsexperimente im Browser."
        ),
        "tags": ["Schnell", "Kompakt", "Experimente"],
        "config": {
            "world_cfg": {
                "initial_blobs": 160,
                "daily_food_spawn": 450,
                "ticks_per_day": 360,
                "days_per_year": 60,
                "climate_variability": 0.25,
                "disturbance_rate_per_day": 0.15,
                "max_population_cap": 0,
                "legacy_guild_scaffolding": False,
                "stoichiometry_enabled": True,
                "climate_epochs_enabled": True,
                "flora_coevolution_enabled": True,
                "pathogens_enabled": True,
                "multicellular_enabled": True,
                "social_learning_enabled": True,
            },
            "net_cfg": {
                "depth": 2,
                "width": 32,
                "recurrent_dim": 8,
                "activation": "tanh",
                "baldwin_plasticity": True,
                "complexification": True,
                "gated_recurrence": True,
                "abcd_plasticity": True,
                "wiring_cost_enabled": True,
            },
            "prefs": {
                "learning_rate": 0.020,
                "mutation_rate": 0.20,
                "mutation_strength": 0.15,
            },
        },
    },
]
PRESETS_BY_ID: Dict[str, Dict[str, Any]] = {p["id"]: p for p in PRESETS}


class CommandValidationError(ValueError):
    """Raised on malformed/out-of-bounds REST or WebSocket command payloads (maps to HTTP 400)."""


def _json_response(obj: Any, status_code: int = 200) -> Response:
    return Response(
        content=dumps_bytes(obj),
        status_code=status_code,
        media_type="application/json",
    )


def _get_cached_html(filename: str) -> str:
    """Read HTML from ``STATIC_DIR`` with mtime-aware cache invalidation (supports live dev edits)."""
    p = STATIC_DIR / filename
    try:
        mtime = p.stat().st_mtime
    except OSError:
        mtime = 0.0
    cached = _HTML_CACHE.get(filename)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    text = p.read_text(encoding="utf-8")
    _HTML_CACHE[filename] = (mtime, text)
    return text


def _ensure_engine_warm() -> None:
    if _WARMUP_STATE["done"]:
        return
    with _WARMUP_LOCK:
        if not _WARMUP_STATE["done"]:
            warmup_simulation_engine()
            _WARMUP_STATE["done"] = True


def _parse_int_or_none(value: Optional[Any]) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_finite_float(
    value: Any,
    name: str,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    clamp: bool = False,
) -> float:
    if isinstance(value, bool) or value is None:
        raise CommandValidationError(f"Invalid numeric value for '{name}'")
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise CommandValidationError(f"Invalid numeric value for '{name}': {value!r}") from exc
    if not math.isfinite(f):
        raise CommandValidationError(f"Non-finite value for '{name}' is not allowed")
    if clamp:
        if lo is not None and f < lo:
            f = lo
        if hi is not None and f > hi:
            f = hi
    else:
        if lo is not None and f < lo:
            raise CommandValidationError(f"'{name}' must be >= {lo}")
        if hi is not None and f > hi:
            raise CommandValidationError(f"'{name}' must be <= {hi}")
    return f


def _parse_int_arg(
    value: Any,
    name: str,
    *,
    lo: Optional[int] = None,
    hi: Optional[int] = None,
    clamp: bool = False,
) -> int:
    if isinstance(value, bool) or value is None:
        raise CommandValidationError(f"Invalid integer value for '{name}'")
    if isinstance(value, float) and not math.isfinite(value):
        raise CommandValidationError(f"Non-finite integer value for '{name}'")
    try:
        iv = int(value)
    except (TypeError, ValueError) as exc:
        raise CommandValidationError(f"Invalid integer value for '{name}': {value!r}") from exc
    if clamp:
        if lo is not None and iv < lo:
            iv = lo
        if hi is not None and iv > hi:
            iv = hi
    else:
        if lo is not None and iv < lo:
            raise CommandValidationError(f"'{name}' must be >= {lo}")
        if hi is not None and iv > hi:
            raise CommandValidationError(f"'{name}' must be <= {hi}")
    return iv


def _parse_viewport_bounds(bounds: Any) -> Tuple[float, float, float, float]:
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
        raise CommandValidationError("Viewport bounds must be a 4-element array [min_x, min_y, max_x, max_y]")
    vals = [_parse_finite_float(v, f"bounds[{i}]") for i, v in enumerate(bounds)]
    x0, y0, x1, y1 = vals
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _normalize_seed(raw_seed: Any) -> Optional[int]:
    if raw_seed is None:
        return None
    if isinstance(raw_seed, str) and not raw_seed.strip():
        return None
    iv = _parse_int_arg(raw_seed, "seed")
    return iv & 0x7FFFFFFF


def _parse_env_int(name: str, default: int, *, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        _LOG.warning("Ignoring invalid integer env %s=%r (using default %d)", name, raw, default)
        return default
    if lo is not None and val < lo:
        val = lo
    if hi is not None and val > hi:
        val = hi
    return val


def _is_ws_origin_allowed(ws: WebSocket) -> bool:
    """Validate WebSocket Origin header to prevent Cross-Site WebSocket Hijacking."""
    origin = ws.headers.get("origin")
    if not origin:
        return True
    try:
        parsed = urlparse(origin)
        orig_host = (parsed.hostname or "").lower()
    except Exception:
        return False
    if not orig_host:
        return False
    if orig_host in _LOCAL_ORIGINS:
        return True
    req_host_hdr = ws.headers.get("host", "")
    req_host = req_host_hdr.split(":")[0].strip("[]").lower()
    return bool(req_host and orig_host == req_host)


async def _read_json_body(request: Request, max_bytes: int) -> Dict[str, Any]:
    cl_hdr = request.headers.get("content-length")
    if cl_hdr:
        try:
            if int(cl_hdr) > max_bytes:
                raise OverflowError(f"Request body exceeds limit ({max_bytes} bytes)")
        except ValueError:
            pass
    raw = await request.body()
    if len(raw) > max_bytes:
        raise OverflowError(f"Request body exceeds limit ({max_bytes} bytes)")
    if not raw or not raw.strip():
        raise CommandValidationError("Empty JSON request body")
    try:
        parsed = loads(raw)
    except Exception as exc:
        raise CommandValidationError(f"Malformed JSON body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise CommandValidationError("JSON body must be an object")
    return parsed


def _safe_copy_live_counters(counters: Any) -> Any:
    if not isinstance(counters, dict):
        return counters
    out = dict(counters)
    for k in ("sum_actions_abs", "sum_actions_signed", "active_outputs"):
        if isinstance(out.get(k), list):
            out[k] = list(out[k])
    for k in ("foraged_by_kind", "predation_by_guild"):
        if isinstance(out.get(k), dict):
            out[k] = dict(out[k])
    return out


def _safe_copy_analytics_snapshot(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Detach live mutable dicts/lists under ``controller.lock`` before off-lock JSON serialization."""
    snap = dict(payload)
    if "live_today_counters" in snap:
        snap["live_today_counters"] = _safe_copy_live_counters(snap["live_today_counters"])
    if isinstance(snap.get("daily_logs"), list):
        snap["daily_logs"] = [dict(r) if isinstance(r, dict) else r for r in snap["daily_logs"]]
    for list_key in ("collapse_logs", "disturbance_logs", "events", "extinction_events", "scatter_blobs"):
        if isinstance(snap.get(list_key), list):
            snap[list_key] = list(snap[list_key])
    if isinstance(snap.get("oee"), dict):
        oee_c = dict(snap["oee"])
        for sub_k in ("history", "pop_series", "paleo_chronicle"):
            if isinstance(oee_c.get(sub_k), list):
                oee_c[sub_k] = list(oee_c[sub_k])
        snap["oee"] = oee_c
    return snap


def _world_grid_dims(world: SimulationWorld) -> Tuple[int, int, float]:
    soil = getattr(world, "soil", None)
    if soil is not None:
        return int(soil.grid_h), int(soil.grid_w), float(soil.tile_size)
    wcfg = getattr(world, "world_cfg", None)
    if wcfg is not None:
        ny, nx = wcfg.soil_grid_shape
        return int(ny), int(nx), float(wcfg.soil_grid_res)
    return 60, 80, 100.0


def _export_extra_grid_bits(world: SimulationWorld, mask: int) -> bytes:
    """Export optional UI map bits 10..13 strictly after Spec §7.1 bits 0..9."""
    extra_mask = int(mask) & 0x3C00
    if extra_mask == 0:
        return b""
    grid_h, grid_w, _ = _world_grid_dims(world)
    zeros = bytes(grid_h * grid_w)
    chunks: List[bytes] = []

    # Bit 10 (0x400): Pathogen environmental spore load (matches world.py: / 1.5)
    if extra_mask & 0x400:
        pathogens = getattr(world, "pathogens", None)
        spore_grid = getattr(pathogens, "env_spore_load", None) if pathogens is not None else None
        if spore_grid is not None and spore_grid.shape == (grid_h, grid_w):
            u8 = np.rint(np.clip(spore_grid / 1.5, 0.0, 1.0) * 255.0).astype(np.uint8)
            chunks.append(u8.tobytes())
        else:
            chunks.append(zeros)

    # Bit 11 (0x800): Shelter microclimate buffer
    if extra_mask & 0x800:
        soil = getattr(world, "soil", None)
        if soil is not None and hasattr(soil, "export_uint8_layer"):
            try:
                chunks.append(soil.export_uint8_layer("shelter").tobytes())
            except Exception:
                chunks.append(zeros)
        else:
            chunks.append(zeros)

    # Bit 12 (0x1000): Realized ice mask
    if extra_mask & 0x1000:
        clim = getattr(world, "climate", None)
        if clim is not None and hasattr(clim, "export_uint8_layer"):
            try:
                chunks.append(clim.export_uint8_layer("ice").tobytes())
            except Exception:
                chunks.append(zeros)
        else:
            chunks.append(zeros)

    # Bit 13 (0x2000): Effective hydrology moisture
    if extra_mask & 0x2000:
        clim = getattr(world, "climate", None)
        if clim is not None and hasattr(clim, "export_uint8_layer"):
            try:
                chunks.append(clim.export_uint8_layer("moisture").tobytes())
            except Exception:
                chunks.append(zeros)
        else:
            chunks.append(zeros)

    return b"".join(chunks)


def _export_grid_maps_bytes(world: SimulationWorld, map_mask: int) -> Tuple[int, bytes]:
    mask = int(map_mask) & ALL_SUPPORTED_MAP_MASK
    if mask == 0:
        return 0, b""
    soil = getattr(world, "soil", None)
    clim = getattr(world, "climate", None)
    grid_h, grid_w, _ = _world_grid_dims(world)

    base_mask = mask & 0x3FF
    if base_mask:
        if soil is not None and hasattr(soil, "export_binary_layers"):
            base_bytes = soil.export_binary_layers(base_mask, climate=clim)
        else:
            n_bits = base_mask.bit_count()
            base_bytes = bytes(n_bits * grid_h * grid_w)
    else:
        base_bytes = b""

    extra_bytes = _export_extra_grid_bits(world, mask)
    return mask, base_bytes + extra_bytes


def _pack_world_v2_binary(
    world: SimulationWorld,
    include_foods: bool = True,
    viewport: Optional[Tuple[float, float, float, float]] = None,
    map_mask: int = 0,
    out_buf: Optional[np.ndarray] = None,
) -> bytes:
    """Pack a Spec §7.1 Binary Frame v2 (``0x424C4F32``), delegating to ``world`` if available."""
    mask = int(map_mask) & ALL_SUPPORTED_MAP_MASK

    world_v2_fn = getattr(world, "pack_ws_v2_binary", getattr(world, "pack_ws_v2_frame", None))
    if callable(world_v2_fn):
        raw = world_v2_fn(include_foods=include_foods, viewport=viewport, map_mask=mask)
        if len(raw) >= WS_V2_HEADER_BYTES:
            magic, flags, tick_u64, nb, nf, nbd, packed_mask = struct.unpack_from("<IIQIIII", raw, 0)
            if magic == WS_V2_MAGIC:
                missing_extra = (mask & 0x3C00) & ~packed_mask
                if missing_extra:
                    extra_bytes = _export_extra_grid_bits(world, missing_extra)
                    if extra_bytes:
                        patched = bytearray(raw)
                        patched.extend(extra_bytes)
                        struct.pack_into(
                            "<IIQIIII",
                            patched,
                            0,
                            magic,
                            flags | WS_V2_FLAG_HAS_GRID_MAPS,
                            tick_u64,
                            nb,
                            nf,
                            nbd,
                            (packed_mask | missing_extra) & 0xFFFFFFFF,
                        )
                        return bytes(patched)
                return raw

    # Fallback packer for partial/mock world instances using compiled spatial.pack_binary_v2_frame
    living = [b for b in world.blobs if b.alive]
    n_all = len(living)

    if viewport is not None and n_all > 0:
        min_x, min_y, max_x, max_y = viewport
        vis_indices = [
            i for i, b in enumerate(living)
            if (min_x <= b.x <= max_x and min_y <= b.y <= max_y)
        ]
        sel_blobs = [living[i] for i in vis_indices]
        vp_culled = True
    else:
        vis_indices = None
        sel_blobs = living
        vp_culled = False

    nb = len(sel_blobs)
    xs = np.empty(nb, dtype=np.float64)
    ys = np.empty(nb, dtype=np.float64)
    headings = np.empty(nb, dtype=np.float32)
    radii = np.empty(nb, dtype=np.float32)
    energies = np.empty(nb, dtype=np.float64)
    max_energies = np.empty(nb, dtype=np.float64)
    blob_ids = np.empty(nb, dtype=np.uint32)
    gene_rgbs = np.empty(nb, dtype=np.uint32)
    in_swamps = np.empty(nb, dtype=np.bool_)
    is_torpor = np.empty(nb, dtype=np.bool_)
    inf_load = np.empty(nb, dtype=np.float32)
    symb_strength = np.empty(nb, dtype=np.float32)
    life_stage = np.empty(nb, dtype=np.int8)
    g_armor = np.empty(nb, dtype=np.float32)
    g_venom = np.empty(nb, dtype=np.float32)
    guild_flags = np.empty(nb, dtype=np.uint16)
    bond_degrees = np.empty(nb, dtype=np.int32)
    active_h_counts = np.empty(nb, dtype=np.int32)
    minerals = np.empty(nb, dtype=np.float64)
    max_minerals = np.empty(nb, dtype=np.float64)
    signals = np.empty(nb, dtype=np.float32)
    sprints = np.empty(nb, dtype=np.float32)
    surplus_foods = np.empty(nb, dtype=np.float64)

    multicell = getattr(world, "multicell", None)
    mc_deg = getattr(multicell, "bond_deg", None) if multicell is not None else None

    for k, b in enumerate(sel_blobs):
        xs[k] = float(b.x)
        ys[k] = float(b.y)
        headings[k] = float(b.heading)
        radii[k] = float(b.body_radius)
        energies[k] = float(b.energy)
        max_energies[k] = float(getattr(b, "max_energy", 100.0))
        blob_ids[k] = int(b.id) & 0xFFFFFFFF
        g = b.genes
        gene_rgbs[k] = int(getattr(g, "_rgb_int", 0x38BDF8)) & 0xFFFFFF
        in_swamps[k] = bool(getattr(b, "in_swamp", False))
        is_torpor[k] = bool(getattr(b, "is_torpor", False))
        inf_load[k] = float(getattr(b, "infection_load", 0.0))
        symb_strength[k] = float(getattr(b, "symbiont_strength", 0.0))
        life_stage[k] = int(getattr(b, "life_stage", 1))
        g_armor[k] = float(getattr(g, "armor", 0.0))
        g_venom[k] = float(getattr(g, "venom", 0.0))
        guild_flags[k] = int(getattr(g, "_guild_flag", 0))
        orig_idx = vis_indices[k] if vis_indices is not None else k
        bond_degrees[k] = (
            int(mc_deg[orig_idx])
            if (mc_deg is not None and orig_idx < len(mc_deg))
            else int(getattr(b, "bond_degree", 0))
        )
        brain = getattr(b, "brain", None)
        active_h_counts[k] = int(getattr(brain, "active_hidden_count", 0)) if brain is not None else 0
        minerals[k] = float(getattr(b, "mineral", 1.0))
        max_minerals[k] = float(getattr(b, "mineral_cap", 2.0))
        signals[k] = float(getattr(b, "signal_value", 0.0))
        sprints[k] = float(getattr(b, "sprint_intensity", 0.0))
        surplus_foods[k] = float(getattr(b, "surplus_food", 0.0))

    # Section B: Foods / Flora
    foods_list = world.foods if include_foods else []
    nf = len(foods_list)
    if nf > 0:
        f_xs = np.empty(nf, dtype=np.float32)
        f_ys = np.empty(nf, dtype=np.float32)
        f_kinds = np.empty(nf, dtype=np.int8)
        f_pal = np.empty(nf, dtype=np.float32)
        f_tox = np.empty(nf, dtype=np.float32)
        f_tvec = np.zeros((nf, 4), dtype=np.float32)
        f_inf = np.full(nf, -1, dtype=np.int32)
        f_eng = np.empty(nf, dtype=np.float64)
        for fi, f in enumerate(foods_list):
            f_xs[fi] = float(f.x)
            f_ys[fi] = float(f.y)
            if getattr(f, "golden", False):
                f_kinds[fi] = 1
            else:
                f_kinds[fi] = int(FOOD_KIND_CODES.get(getattr(f, "kind", "fruit"), 0))
            f_pal[fi] = float(getattr(f, "palatability", 0.35))
            f_tox[fi] = float(getattr(f, "toxin_conc", 0.0))
            tv = getattr(f, "toxin_vec", None)
            if tv is not None and len(tv) >= 4:
                f_tvec[fi, 0] = float(tv[0])
                f_tvec[fi, 1] = float(tv[1])
                f_tvec[fi, 2] = float(tv[2])
                f_tvec[fi, 3] = float(tv[3])
            f_inf[fi] = int(getattr(f, "infectious_strain", -1))
            f_eng[fi] = float(getattr(f, "nutrition", 1.0))
    else:
        f_xs = f_ys = f_kinds = f_pal = f_tox = f_tvec = f_inf = f_eng = None

    # Section C: Multicellular bonds
    bond_a: Optional[np.ndarray] = None
    bond_b: Optional[np.ndarray] = None
    nbd = 0
    if multicell is not None and hasattr(multicell, "pack_bond_edges") and n_all > 0:
        edges = multicell.pack_bond_edges(n_all, as_bytes=False)
        if isinstance(edges, np.ndarray) and edges.ndim == 2 and len(edges) > 0:
            raw_a = np.ascontiguousarray(edges[:, 0], dtype=np.int32)
            raw_b = np.ascontiguousarray(edges[:, 1], dtype=np.int32)
            if vis_indices is not None:
                remap = np.full(n_all, -1, dtype=np.int32)
                for new_i, old_i in enumerate(vis_indices):
                    remap[old_i] = new_i
                ma = remap[raw_a]
                mb = remap[raw_b]
                keep = (ma >= 0) & (mb >= 0)
                bond_a = np.ascontiguousarray(ma[keep], dtype=np.uint32)
                bond_b = np.ascontiguousarray(mb[keep], dtype=np.uint32)
            else:
                bond_a = np.ascontiguousarray(raw_a, dtype=np.uint32)
                bond_b = np.ascontiguousarray(raw_b, dtype=np.uint32)
            nbd = len(bond_a)

    # Section D: Grid maps
    eff_mask, grid_bytes = _export_grid_maps_bytes(world, mask)

    return pack_binary_v2_frame(
        tick_count=int(world.tick_count),
        n_blobs=nb,
        xs=xs,
        ys=ys,
        headings=headings,
        radii=radii,
        energies=energies,
        max_energies=max_energies,
        blob_ids=blob_ids,
        gene_rgbs=gene_rgbs,
        in_swamps=in_swamps,
        is_torpor=is_torpor,
        inf_load=inf_load,
        symb_strength=symb_strength,
        life_stage=life_stage,
        g_armor=g_armor,
        g_venom=g_venom,
        guild_flags=guild_flags,
        bond_degrees=bond_degrees,
        active_h_counts=active_h_counts,
        minerals=minerals,
        max_minerals=max_minerals,
        signals=signals,
        sprints=sprints,
        surplus_foods=surplus_foods,
        n_foods=nf,
        food_xs=f_xs,
        food_ys=f_ys,
        food_kinds=f_kinds,
        food_palatability=f_pal,
        food_toxin_conc=f_tox,
        food_toxin_vec=f_tvec,
        food_inf_strain=f_inf,
        food_energies=f_eng,
        n_bonds=nbd,
        bond_idx_a=bond_a,
        bond_idx_b=bond_b,
        map_mask=eff_mask,
        grid_maps_bytes=grid_bytes,
        viewport_culled=vp_culled,
        out_buf=out_buf,
    )


def _enrich_v2_metadata(world: SimulationWorld, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Attach lightweight v5 planetary/conservation/inspector fields for WS proto=2 and drop hex soil."""
    out = dict(meta)
    out["proto"] = 2
    out["soil"] = None  # proto=2 uses Section D binary Uint8Array layers, never hex JSON
    grid_h, grid_w, tile_size = _world_grid_dims(world)
    out.setdefault(
        "soil_grid",
        {"grid_w": grid_w, "grid_h": grid_h, "tile_size": tile_size},
    )
    out.setdefault("feeler_base_len", float(FEELER_BASE_LENGTH))

    # Planetary climate HUD summary
    if not out.get("climate"):
        clim_fn = getattr(world, "get_climate_summary", None)
        clim_engine = getattr(world, "climate", None)
        if callable(clim_fn):
            out["climate"] = clim_fn()
        elif clim_engine is not None and hasattr(clim_engine, "get_summary"):
            out["climate"] = clim_engine.get_summary()
        else:
            dpy = max(1, int(getattr(world.world_cfg, "days_per_year", 120)))
            season = out.get("season") or {}
            out["climate"] = {
                "year": round((max(1, int(world.day_number)) - 1) / float(dpy) + 1.0, 2),
                "days_per_year": dpy,
                "season_id": season.get("id", "spring"),
                "season_label": season.get("label", "Frühling"),
                "epoch_id": "temperate",
                "epoch_label": "Gemäßigt",
                "global_mean_temp_c": float(getattr(world.world_cfg, "climate_base_temp_c", 20.0)),
                "ice_fraction": 0.0,
                "dust_optical_depth": 0.0,
                "geothermal_basins": [],
            }

    # Compact dual-conservation strip (ΔE & ΔM) for Epoch HUD Banner
    if not out.get("thermodynamics"):
        try:
            el = world.get_energy_ledger()
            out["thermodynamics"] = {
                "system_energy": el.get("system_energy", 0.0),
                "drift_error": el.get("drift_error", 0.0),
                "conservation_ok": bool(el.get("conservation_ok", abs(float(el.get("drift_error", 0.0))) < 1e-4)),
            }
        except Exception:
            out["thermodynamics"] = {"system_energy": 0.0, "drift_error": 0.0, "conservation_ok": True}

    if not out.get("minerals"):
        min_fn = getattr(world, "get_mineral_ledger", getattr(world, "mineral_ledger", None))
        if callable(min_fn):
            try:
                ml = min_fn()
                sys_m = ml.get("system_mineral", ml.get("mineral_total", 0.0))
                out["minerals"] = {
                    "system_mineral": sys_m,
                    "mineral_total": sys_m,
                    "mineral_drift": ml.get("mineral_drift", 0.0),
                    "mineral_ok": bool(ml.get("mineral_ok", abs(float(ml.get("mineral_drift", 0.0))) < 1e-6)),
                }
            except Exception:
                out["minerals"] = {"system_mineral": 0.0, "mineral_total": 0.0, "mineral_drift": 0.0, "mineral_ok": True}
        else:
            out["minerals"] = {"system_mineral": 0.0, "mineral_total": 0.0, "mineral_drift": 0.0, "mineral_ok": True}

    # Enrich selected blob inspector with local temperature, feeler length, Liebig & colony role
    sel = out.get("selected")
    if isinstance(sel, dict) and isinstance(sel.get("blob"), dict):
        sel_copy = dict(sel)
        blob_d = sel_copy["blob"]
        genes_d = blob_d.get("genes") or {}
        w_mech = float(genes_d.get("sense_mechano", 0.3333))
        sel_copy.setdefault(
            "feeler_length",
            round(float(FEELER_BASE_LENGTH) * (0.50 + 1.50 * w_mech), 1),
        )
        if "local_temp_c" not in sel_copy:
            clim_engine = getattr(world, "climate", None)
            if clim_engine is not None and hasattr(clim_engine, "sample_at"):
                sample = clim_engine.sample_at(float(blob_d.get("x", 0.0)), float(blob_d.get("y", 0.0)))
                sel_copy["local_temp_c"] = round(float(sample["temperature"]), 1)
                sel_copy["local_elevation"] = round(float(sample["elevation"]), 3)
                sel_copy["local_moisture"] = round(float(sample["moisture"]), 3)
            else:
                sel_copy["local_temp_c"] = round(
                    float((out.get("climate") or {}).get("global_mean_temp_c", 20.0)), 1
                )

        # Liebig bottleneck indicator
        if "liebig_limiter" not in sel_copy:
            e_ratio = float(blob_d.get("energy", 0.0)) / max(1e-6, float(blob_d.get("max_energy", 100.0)))
            m_ratio = float(blob_d.get("mineral", 1.0)) / max(1e-6, float(blob_d.get("max_mineral", 2.0)))
            sel_copy["liebig_limiter"] = "mineral" if m_ratio < e_ratio else "energy"

        # Colony size / bond degree / canonical int epigenetic role (0..6)
        if "colony_size" not in sel_copy or "bond_degree" not in sel_copy:
            mc = getattr(world, "multicell", None)
            b_obj = world._blobs_by_id.get(int(blob_d.get("id", -1))) if hasattr(world, "_blobs_by_id") else None
            idx = getattr(b_obj, "_soa_idx", getattr(b_obj, "_kin_idx", -1)) if b_obj is not None else -1
            mc_deg = getattr(mc, "bond_deg", None) if mc is not None else None
            mc_epi = getattr(mc, "epigenetic_role", None) if mc is not None else None
            if mc is not None and mc_deg is not None and 0 <= idx < len(mc_deg):
                deg = int(mc_deg[idx])
                csize = (
                    int(mc.colony_size[idx])
                    if hasattr(mc, "colony_size") and idx < len(mc.colony_size)
                    else (1 if deg == 0 else deg + 1)
                )
                sel_copy.setdefault("bond_degree", deg)
                sel_copy.setdefault("colony_size", max(1, csize))
                role_code = int(mc_epi[idx]) if (mc_epi is not None and idx < len(mc_epi)) else (5 if deg >= 3 else (1 if deg >= 1 else 0))
                sel_copy.setdefault("epigenetic_role", role_code)
            else:
                sel_copy.setdefault("bond_degree", 0)
                sel_copy.setdefault("colony_size", 1)
                sel_copy.setdefault("epigenetic_role", 0)

        out["selected"] = sel_copy

    return out


# ---------------------------------------------------------------------------
# Safe Checkpoint Path Resolution & Listing
# ---------------------------------------------------------------------------

def _sanitize_checkpoint_basename(raw_name: str, fallback_day: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw_name or "").strip()).strip("._-")
    if not cleaned:
        cleaned = f"ckpt_day{max(0, int(fallback_day)):06d}_{int(time.time())}"
    if not (cleaned.endswith(".pkl") or cleaned.endswith(".ckpt")):
        cleaned = f"{cleaned}.pkl"
    if len(cleaned) > 120:
        stem, ext = os.path.splitext(cleaned)
        cleaned = f"{stem[:115]}{ext}"
    if not _SAFE_CKPT_NAME_RE.match(cleaned) or ".." in cleaned:
        raise CommandValidationError("Invalid checkpoint filename")
    return cleaned


def _resolve_checkpoint_id(ckpt_id: str) -> Tuple[Path, str]:
    """Strictly validate and resolve a checkpoint ID within ``CHECKPOINTS_DIR`` or ``RUNS_DIR``."""
    raw = str(ckpt_id or "").strip()
    if not raw or "\x00" in raw or "\\" in raw or raw.startswith("/"):
        raise CommandValidationError("Invalid checkpoint id")
    parts = [p for p in raw.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise CommandValidationError("Path traversal in checkpoint id is not allowed")

    if len(parts) == 1:
        source = "checkpoint"
        base_dir = CHECKPOINTS_DIR
        rel_parts = parts
    elif parts[0] == "checkpoints" and len(parts) == 2:
        source = "checkpoint"
        base_dir = CHECKPOINTS_DIR
        rel_parts = parts[1:]
    elif parts[0] == "runs" and len(parts) in (2, 3):
        source = "run"
        base_dir = RUNS_DIR
        rel_parts = parts[1:]
    else:
        raise CommandValidationError("Checkpoint id must reference 'checkpoints/<name>' or 'runs/<run>/<name>'")

    fname = rel_parts[-1]
    if not (fname.endswith(".pkl") or fname.endswith(".ckpt")) or not _SAFE_CKPT_NAME_RE.match(fname):
        raise CommandValidationError("Unsupported checkpoint filename")

    base_resolved = base_dir.resolve()
    target = (base_dir.joinpath(*rel_parts)).resolve()
    if not target.is_relative_to(base_resolved):
        raise CommandValidationError("Checkpoint path escapes allowed directory")
    return target, source


def _list_available_checkpoints() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if CHECKPOINTS_DIR.exists():
        for p in CHECKPOINTS_DIR.iterdir():
            if p.is_file() and p.suffix in (".pkl", ".ckpt"):
                meta = peek_checkpoint_metadata(p)
                items.append(
                    {
                        "id": f"checkpoints/{p.name}",
                        "name": p.name,
                        "source": "checkpoint",
                        "day": meta["day"],
                        "size_bytes": meta["size_bytes"],
                        "mtime": meta["mtime"],
                        "compression": meta["compression"],
                    }
                )
    if RUNS_DIR.exists():
        for run_dir in sorted(RUNS_DIR.iterdir()):
            if run_dir.is_dir():
                for p in run_dir.iterdir():
                    if p.is_file() and p.suffix in (".pkl", ".ckpt"):
                        meta = peek_checkpoint_metadata(p)
                        items.append(
                            {
                                "id": f"runs/{run_dir.name}/{p.name}",
                                "name": f"{run_dir.name}/{p.name}",
                                "source": "run",
                                "day": meta["day"],
                                "size_bytes": meta["size_bytes"],
                                "mtime": meta["mtime"],
                                "compression": meta["compression"],
                            }
                        )
    items.sort(key=lambda x: (0 if x["source"] == "checkpoint" else 1, -float(x["mtime"])))
    return items


# ---------------------------------------------------------------------------
# Import JSON Validator (Validates BEFORE Mutating/Resetting Live World)
# ---------------------------------------------------------------------------

def _validate_import_payload(data: Dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise CommandValidationError("Import payload must be a JSON object")
    blobs = data.get("blobs")
    if not isinstance(blobs, list):
        raise CommandValidationError("Import payload must contain a 'blobs' array")
    if len(blobs) > MAX_IMPORT_BLOBS:
        raise CommandValidationError(f"Import payload exceeds maximum blob count ({MAX_IMPORT_BLOBS})")
    for i, b in enumerate(blobs):
        if not isinstance(b, dict):
            raise CommandValidationError(f"blobs[{i}] must be an object")
        br = b.get("brain")
        if not isinstance(br, dict) or not isinstance(br.get("weights"), list) or not isinstance(br.get("biases"), list):
            raise CommandValidationError(f"blobs[{i}].brain must be an object with 'weights' and 'biases' lists")

    if "seed" in data and data["seed"] is not None:
        _normalize_seed(data["seed"])
    if "day" in data and data["day"] is not None:
        _parse_int_arg(data["day"], "day", lo=1, hi=10_000_000)

    if "net_cfg" in data:
        nc = data["net_cfg"]
        if not isinstance(nc, dict):
            raise CommandValidationError("'net_cfg' must be an object")
        if "depth" in nc:
            _parse_int_arg(nc["depth"], "net_cfg.depth", lo=1, hi=MAX_NETWORK_DEPTH)
        if "width" in nc:
            _parse_int_arg(nc["width"], "net_cfg.width", lo=4, hi=MAX_NETWORK_WIDTH)
        if "recurrent_dim" in nc:
            _parse_int_arg(nc["recurrent_dim"], "net_cfg.recurrent_dim", lo=0, hi=MAX_RECURRENT_DIM)
        if "activation" in nc and str(nc["activation"]).lower() not in ALLOWED_ACTIVATIONS:
            raise CommandValidationError(f"Unsupported activation: {nc['activation']!r}")
        if nc.get("custom_layers") is not None:
            cl = nc["custom_layers"]
            if not isinstance(cl, list) or len(cl) > 8:
                raise CommandValidationError("net_cfg.custom_layers must be a list of at most 8 integers")
            for idx, w in enumerate(cl):
                _parse_int_arg(w, f"net_cfg.custom_layers[{idx}]", lo=4, hi=MAX_NETWORK_WIDTH)

    if "prefs" in data:
        pr = data["prefs"]
        if not isinstance(pr, dict):
            raise CommandValidationError("'prefs' must be an object")
        for key in ("learning_rate", "mutation_rate", "mutation_strength"):
            if key in pr:
                _parse_finite_float(pr[key], f"prefs.{key}", lo=0.0, hi=1.0)

    if "world_cfg" in data:
        wc = data["world_cfg"]
        if not isinstance(wc, dict):
            raise CommandValidationError("'world_cfg' must be an object")
        if "width" in wc:
            _parse_finite_float(wc["width"], "world_cfg.width", lo=400.0, hi=32000.0)
        if "height" in wc:
            _parse_finite_float(wc["height"], "world_cfg.height", lo=400.0, hi=32000.0)
        if "soil_grid_res" in wc:
            _parse_finite_float(wc["soil_grid_res"], "world_cfg.soil_grid_res", lo=25.0, hi=500.0)
        if "initial_blobs" in wc:
            _parse_int_arg(wc["initial_blobs"], "world_cfg.initial_blobs", lo=1, hi=MAX_IMPORT_BLOBS)
        if "ticks_per_day" in wc:
            _parse_int_arg(wc["ticks_per_day"], "world_cfg.ticks_per_day", lo=10, hi=3600)
        if "days_per_year" in wc:
            _parse_int_arg(wc["days_per_year"], "world_cfg.days_per_year", lo=16, hi=1000)
        for k, v in wc.items():
            if isinstance(v, float) and not math.isfinite(v):
                raise CommandValidationError(f"Non-finite value for world_cfg.{k}")


class SimulationController:
    def __init__(self) -> None:
        self.lock = threading.RLock()           # Protects SimulationWorld state & stepping
        self._client_lock = threading.RLock()   # Short-lived lock for WS client registry only (never blocks on sim!)
        self._world: Optional[SimulationWorld] = None
        self.running: bool = True
        self.steps_per_frame: int = _parse_env_int("BLOB_SPEED", 1, lo=1, hi=500)
        self.clients: Set[WebSocket] = set()
        self.lite_clients: Set[WebSocket] = set()
        self.client_topo_versions: Dict[WebSocket, int] = {}
        self.client_food_versions: Dict[WebSocket, int] = {}
        self.client_viewports: Dict[WebSocket, Optional[Tuple[float, float, float, float]]] = {}
        self.client_protos: Dict[WebSocket, int] = {}
        self.client_map_masks: Dict[WebSocket, int] = {}
        self.client_map_dirty: Set[WebSocket] = set()
        self.client_busy: Set[WebSocket] = set()
        self.client_send_locks: Dict[WebSocket, asyncio.Lock] = {}
        self._explicit_deselect: bool = False
        self._v2_map_counter: int = 0
        self._ws_v2_pack_buf: np.ndarray = np.empty(131072, dtype=np.uint8)
        self._loop_task: asyncio.Task | None = None

    @staticmethod
    def _create_default_world() -> SimulationWorld:
        seed = _parse_env_int("BLOB_SEED", 42) & 0x7FFFFFFF

        world_cfg = WorldConfig()
        blobs_env = _parse_int_or_none(os.environ.get("BLOB_INITIAL_BLOBS"))
        if blobs_env is not None and blobs_env >= 8:
            world_cfg.initial_blobs = min(12000, blobs_env)

        net_cfg = NetworkConfig(
            depth=2,
            width=48,
            recurrent_dim=16,
            baldwin_plasticity=True,
            activation="tanh",
        )
        persist = os.environ.get("BLOB_PERSIST_TELEMETRY", "").strip().lower() in ("1", "true", "yes")
        return SimulationWorld(world_cfg=world_cfg, net_cfg=net_cfg, seed=seed, persist_telemetry=persist)

    @property
    def world(self) -> SimulationWorld:
        if self._world is None:
            with self.lock:
                if self._world is None:
                    self._world = self._create_default_world()
        return self._world

    @world.setter
    def world(self, value: SimulationWorld) -> None:
        with self.lock:
            self._world = value

    def _cleanup_client_locked(self, ws: WebSocket) -> None:
        """Remove a client from all registries (caller holds ``_client_lock`` or ``lock``)."""
        with self._client_lock:
            self.clients.discard(ws)
            self.lite_clients.discard(ws)
            self.client_topo_versions.pop(ws, None)
            self.client_food_versions.pop(ws, None)
            self.client_viewports.pop(ws, None)
            self.client_protos.pop(ws, None)
            self.client_map_masks.pop(ws, None)
            self.client_map_dirty.discard(ws)
            self.client_busy.discard(ws)
            self.client_send_locks.pop(ws, None)

    def _mark_all_v2_clients_dirty(self, *, reset_versions: bool = False) -> None:
        with self._client_lock:
            for ws in self.clients:
                if self.client_protos.get(ws, 1) == 2:
                    self.client_map_dirty.add(ws)
                if reset_versions:
                    self.client_topo_versions[ws] = -1
                    self.client_food_versions[ws] = -1

    def _call_world_ws_state(
        self,
        *,
        include_topology: bool,
        include_foods: bool,
        include_binary: bool,
        lite: bool,
        proto: int = 1,
        map_mask: int = 0,
        viewport: Optional[Tuple[float, float, float, float]] = None,
        clear_eaten: bool = True,
    ) -> Tuple[Dict[str, Any], bytes]:
        """Call ``world.get_ws_state_and_binary`` safely, preserving ``recent_eaten_indices`` when requested."""
        w_cls = type(self.world)
        cache_cls = getattr(self, "_ws_sig_cls", None)
        if cache_cls is not w_cls:
            self._ws_sig_cls = w_cls
            params = inspect.signature(self.world.get_ws_state_and_binary).parameters
            self._ws_proto_supported = "proto" in params
            self._ws_clear_eaten_supported = "clear_eaten" in params

        saved_eaten: Optional[List[int]] = None
        if not clear_eaten and not self._ws_clear_eaten_supported:
            saved_eaten = list(self.world.recent_eaten_indices)

        kwargs: Dict[str, Any] = {
            "include_topology": include_topology,
            "include_foods": include_foods,
            "include_binary": include_binary,
            "lite": lite,
        }
        if viewport is not None:
            kwargs["viewport"] = viewport
        if proto == 2 and self._ws_proto_supported:
            kwargs["proto"] = 2
            kwargs["map_mask"] = map_mask
        if self._ws_clear_eaten_supported:
            kwargs["clear_eaten"] = clear_eaten

        meta, bin_data = self.world.get_ws_state_and_binary(**kwargs)

        if saved_eaten is not None:
            self.world.recent_eaten_indices[:] = saved_eaten
            meta = dict(meta)
            meta["eaten_foods"] = []
        if self._explicit_deselect and "selected" in meta:
            meta = dict(meta)
            meta["selected"] = None
        return meta, bin_data

    def _world_ws_call_v2_meta(
        self,
        *,
        include_topology: bool,
        include_foods: bool,
        map_mask: int,
        include_binary: bool = False,
        clear_eaten: bool = True,
    ) -> Tuple[Dict[str, Any], bytes]:
        """Call ``world.get_ws_state_and_binary`` with proto=2 if supported, else enrich v1 meta."""
        meta, bin_data = self._call_world_ws_state(
            include_topology=include_topology,
            include_foods=include_foods,
            include_binary=include_binary and getattr(self, "_ws_proto_supported", False),
            lite=False,
            proto=2,
            map_mask=map_mask,
            clear_eaten=clear_eaten,
        )
        if include_binary and not bin_data:
            bin_data = _pack_world_v2_binary(
                self.world,
                include_foods=include_foods,
                viewport=None,
                map_mask=map_mask,
                out_buf=self._ws_v2_pack_buf,
            )
        enriched = _enrich_v2_metadata(self.world, meta)
        if self._explicit_deselect:
            enriched["selected"] = None
        return enriched, bin_data

    def _pack_fallback_v2_sync(
        self,
        vp: Optional[Tuple[float, float, float, float]],
        include_foods: bool,
        map_mask: int,
    ) -> bytes:
        with self.lock:
            return _pack_world_v2_binary(
                self.world,
                include_foods=include_foods,
                viewport=vp,
                map_mask=map_mask,
                out_buf=self._ws_v2_pack_buf,
            )

    def _pack_fallback_v1_sync(
        self,
        vp: Optional[Tuple[float, float, float, float]],
        include_foods: bool,
    ) -> bytes:
        with self.lock:
            return self.world.pack_ws_binary(include_foods=include_foods, viewport=vp)

    async def broadcast_precomputed(
        self,
        text_payload: Optional[str],
        binary_payload: Optional[bytes],
        cur_topo: int,
        cur_food: int,
        vp_binaries: Optional[Dict[Tuple[float, float, float, float], bytes]] = None,
        lite_text_payload: Optional[str] = None,
        v2_text_payload: Optional[str] = None,
        v2_binaries: Optional[Dict[Tuple[Optional[Tuple[float, float, float, float]], int], bytes]] = None,
        v2_client_keys: Optional[Dict[WebSocket, Tuple[Optional[Tuple[float, float, float, float]], int]]] = None,
        v1_included_foods: bool = False,
        v2_included_foods: bool = False,
        had_eaten_deltas: bool = False,
    ) -> None:
        with self._client_lock:
            full_list = list(self.clients)
            lite_list = list(self.lite_clients)
        if not full_list and not lite_list:
            return

        async def _send_full(ws: WebSocket) -> bool:
            with self._client_lock:
                if ws not in self.clients:
                    return False
                proto = self.client_protos.get(ws, 1)
                send_lock = self.client_send_locks.get(ws)
                if send_lock is None:
                    send_lock = asyncio.Lock()
                    self.client_send_locks[ws] = send_lock

            if proto == 2:
                if v2_text_payload is None:
                    return True
            elif text_payload is None:
                return True

            if send_lock.locked() and self.running:
                if had_eaten_deltas:
                    # Force full food resync on next frame so skipped client never keeps ghost foods
                    with self._client_lock:
                        if ws in self.clients:
                            self.client_food_versions[ws] = -1
                return True

            async with send_lock:
                with self._client_lock:
                    if ws not in self.clients:
                        return False
                    self.client_busy.add(ws)
                    vp = self.client_viewports.get(ws)
                    want_mask = self.client_map_masks.get(ws, DEFAULT_V2_MAP_MASK)
                    is_map_dirty = ws in self.client_map_dirty
                    prev_food_ver = self.client_food_versions.get(ws, -1)
                try:
                    sent_foods_for_client = False
                    sent_map_mask = 0
                    if proto == 2:
                        key = v2_client_keys.get(ws) if v2_client_keys is not None else None
                        if key is not None and v2_binaries is not None and key in v2_binaries:
                            bin_out = v2_binaries[key]
                            sent_foods_for_client = v2_included_foods
                            sent_map_mask = key[1]
                        else:
                            need_f = prev_food_ver != cur_food
                            sent_map_mask = want_mask if is_map_dirty else 0
                            bin_out = await asyncio.to_thread(
                                self._pack_fallback_v2_sync, vp, need_f, sent_map_mask
                            )
                            sent_foods_for_client = need_f
                        async with asyncio.timeout(2.0):
                            await ws.send_text(v2_text_payload)  # type: ignore[arg-type]
                            await ws.send_bytes(bin_out)
                    elif vp is not None:
                        if vp_binaries is not None and vp in vp_binaries:
                            custom_bin = vp_binaries[vp]
                            sent_foods_for_client = v1_included_foods
                        else:
                            need_f = prev_food_ver != cur_food
                            custom_bin = await asyncio.to_thread(
                                self._pack_fallback_v1_sync, vp, need_f
                            )
                            sent_foods_for_client = need_f
                        async with asyncio.timeout(2.0):
                            await ws.send_text(text_payload)  # type: ignore[arg-type]
                            await ws.send_bytes(custom_bin)
                    else:
                        sent_foods_for_client = v1_included_foods
                        async with asyncio.timeout(2.0):
                            await ws.send_text(text_payload)  # type: ignore[arg-type]
                            await ws.send_bytes(binary_payload or b"")
                    with self._client_lock:
                        if ws in self.clients:
                            self.client_topo_versions[ws] = cur_topo
                            if prev_food_ver == cur_food or sent_foods_for_client:
                                self.client_food_versions[ws] = cur_food
                            if proto == 2 and sent_map_mask != 0:
                                self.client_map_dirty.discard(ws)
                            return True
                        return False
                except Exception:
                    return False
                finally:
                    with self._client_lock:
                        self.client_busy.discard(ws)

        async def _send_lite(ws: WebSocket) -> bool:
            if lite_text_payload is None:
                return True
            with self._client_lock:
                if ws not in self.lite_clients:
                    return False
                send_lock = self.client_send_locks.get(ws)
                if send_lock is None:
                    send_lock = asyncio.Lock()
                    self.client_send_locks[ws] = send_lock
            if send_lock.locked() and self.running:
                return True

            async with send_lock:
                with self._client_lock:
                    if ws not in self.lite_clients:
                        return False
                    self.client_busy.add(ws)
                try:
                    async with asyncio.timeout(2.0):
                        await ws.send_text(lite_text_payload)
                    with self._client_lock:
                        return ws in self.lite_clients
                except Exception:
                    return False
                finally:
                    with self._client_lock:
                        self.client_busy.discard(ws)

        tasks = [_send_full(ws) for ws in full_list] + [_send_lite(ws) for ws in lite_list]
        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        all_targets = full_list + lite_list
        stale: Set[WebSocket] = {ws for ws, ok in zip(all_targets, results, strict=False) if ok is not True}
        if stale:
            for ws in stale:
                self._cleanup_client_locked(ws)
                with contextlib.suppress(Exception):
                    async with asyncio.timeout(0.5):
                        await ws.close(code=1011)

    def _build_broadcast_bundle_locked(self, running: bool, steps: int) -> Optional[Dict[str, Any]]:
        """Build precomputed text + binary broadcast payloads (caller holds ``self.lock``)."""
        with self._client_lock:
            full_clients = list(self.clients)
            has_lite = bool(self.lite_clients)
            if not full_clients and not has_lite:
                return None
            protos_snap = {ws: self.client_protos.get(ws, 1) for ws in full_clients}
            topo_snap = {ws: self.client_topo_versions.get(ws, -1) for ws in full_clients}
            food_snap = {ws: self.client_food_versions.get(ws, -1) for ws in full_clients}
            vp_snap = {ws: self.client_viewports.get(ws) for ws in full_clients}
            mask_snap = {ws: self.client_map_masks.get(ws, DEFAULT_V2_MAP_MASK) for ws in full_clients}
            dirty_snap = {ws for ws in full_clients if ws in self.client_map_dirty}

        cur_topo = self.world.topology_version
        cur_food = self.world.food_version
        text_payload: Optional[str] = None
        binary_payload: Optional[bytes] = None
        vp_binaries: Optional[Dict[Tuple[float, float, float, float], bytes]] = None
        lite_text_payload: Optional[str] = None
        v2_text_payload: Optional[str] = None
        v2_binaries: Optional[Dict[Tuple[Optional[Tuple[float, float, float, float]], int], bytes]] = None
        v2_client_keys: Optional[Dict[WebSocket, Tuple[Optional[Tuple[float, float, float, float]], int]]] = None
        v1_included_foods = False
        v2_included_foods = False

        v1_clients = [ws for ws in full_clients if protos_snap[ws] != 2]
        v2_clients = [ws for ws in full_clients if protos_snap[ws] == 2]
        had_eaten_deltas = bool(self.world.recent_eaten_indices)

        shared_eaten: Optional[List[int]] = None
        if v1_clients and v2_clients:
            shared_eaten = list(self.world.recent_eaten_indices)

        if v1_clients:
            need_topo = any(topo_snap[ws] != cur_topo for ws in v1_clients)
            need_food = any(food_snap[ws] != cur_food for ws in v1_clients)
            v1_included_foods = need_food
            need_default_bin = any(vp_snap[ws] is None for ws in v1_clients)
            meta_v1, binary_payload = self._call_world_ws_state(
                include_topology=need_topo,
                include_foods=need_food,
                include_binary=need_default_bin,
                lite=False,
                proto=1,
                clear_eaten=True,
            )
            text_payload = dumps_str(
                {
                    "type": "state",
                    "data": meta_v1,
                    "running": running,
                    "speed": steps,
                }
            )
            unique_vps = {tuple(vp_snap[ws]) for ws in v1_clients if vp_snap[ws] is not None}
            if unique_vps:
                vp_binaries = {
                    vp: self.world.pack_ws_binary(include_foods=need_food, viewport=vp)
                    for vp in unique_vps
                }

        if v2_clients:
            need_topo_v2 = any(topo_snap[ws] != cur_topo for ws in v2_clients)
            need_food_v2 = any(food_snap[ws] != cur_food for ws in v2_clients)
            v2_included_foods = need_food_v2
            need_map_tick = (self._v2_map_counter % V2_MAP_STRIDE_FRAMES) == 0
            self._v2_map_counter += 1

            meta_v2, _ = self._world_ws_call_v2_meta(
                include_topology=need_topo_v2,
                include_foods=need_food_v2,
                map_mask=0,
                include_binary=False,
                clear_eaten=True,
            )
            if shared_eaten is not None:
                meta_v2["eaten_foods"] = shared_eaten

            v2_text_payload = dumps_str(
                {
                    "type": "state",
                    "data": meta_v2,
                    "running": running,
                    "speed": steps,
                }
            )

            v2_client_keys = {}
            unique_v2_keys: Set[Tuple[Optional[Tuple[float, float, float, float]], int]] = set()
            for ws in v2_clients:
                vp = vp_snap[ws]
                vp_key = tuple(vp) if vp is not None else None
                want_mask = mask_snap[ws]
                send_map = (
                    (ws in dirty_snap)
                    or (topo_snap[ws] != cur_topo)
                    or need_map_tick
                )
                eff_mask = want_mask if send_map else 0
                k = (vp_key, eff_mask)
                v2_client_keys[ws] = k
                unique_v2_keys.add(k)

            v2_binaries = {
                (vp_k, m_k): _pack_world_v2_binary(
                    self.world,
                    include_foods=need_food_v2,
                    viewport=vp_k,
                    map_mask=m_k,
                    out_buf=self._ws_v2_pack_buf,
                )
                for (vp_k, m_k) in unique_v2_keys
            }

        if has_lite:
            lite_meta, _ = self._call_world_ws_state(
                include_topology=False,
                include_foods=False,
                include_binary=False,
                lite=True,
                proto=1,
                clear_eaten=False,
            )
            lite_text_payload = dumps_str(
                {
                    "type": "state",
                    "data": lite_meta,
                    "running": running,
                    "speed": steps,
                }
            )

        return {
            "text": text_payload,
            "binary": binary_payload,
            "topo_ver": cur_topo,
            "food_ver": cur_food,
            "vp_binaries": vp_binaries,
            "lite_text": lite_text_payload,
            "v2_text": v2_text_payload,
            "v2_binaries": v2_binaries,
            "v2_client_keys": v2_client_keys,
            "v1_included_foods": v1_included_foods,
            "v2_included_foods": v2_included_foods,
            "had_eaten_deltas": had_eaten_deltas,
        }

    def _prepare_broadcast_state(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            return self._build_broadcast_bundle_locked(self.running, self.steps_per_frame)

    async def broadcast_state(self) -> None:
        with self._client_lock:
            if not self.clients and not self.lite_clients:
                return
        res = await asyncio.to_thread(self._prepare_broadcast_state)
        if res is not None:
            await self.broadcast_precomputed(
                res["text"],
                res["binary"],
                res["topo_ver"],
                res["food_ver"],
                vp_binaries=res["vp_binaries"],
                lite_text_payload=res["lite_text"],
                v2_text_payload=res["v2_text"],
                v2_binaries=res["v2_binaries"],
                v2_client_keys=res["v2_client_keys"],
                v1_included_foods=res["v1_included_foods"],
                v2_included_foods=res["v2_included_foods"],
                had_eaten_deltas=res["had_eaten_deltas"],
            )

    def _apply_preset_locked(self, preset_id: str) -> Dict[str, Any]:
        preset = PRESETS_BY_ID.get(preset_id)
        if preset is None:
            raise CommandValidationError(f"Unknown preset: {preset_id!r}")
        cfg = preset["config"]
        wcfg = self.world.world_cfg
        for k, v in cfg.get("world_cfg", {}).items():
            if hasattr(wcfg, k):
                setattr(wcfg, k, v)
        ncfg_d = cfg.get("net_cfg", {})
        if ncfg_d:
            self.world.net_cfg = NetworkConfig(**ncfg_d)
        for k, v in cfg.get("prefs", {}).items():
            if hasattr(self.world.prefs, k):
                setattr(self.world.prefs, k, float(v))
        return preset

    def _cmd_select_blob(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        has_blob_id = "blob_id" in msg
        has_coords = ("x" in msg) or ("y" in msg)
        if has_blob_id and msg["blob_id"] is None and not has_coords:
            self.world.selected_blob_id = None
            self._explicit_deselect = True
            return {"ok": True, "selected_blob_id": None}
        if has_blob_id and msg["blob_id"] is not None:
            bid = _parse_int_arg(msg["blob_id"], "blob_id", lo=0)
            self.world.selected_blob_id = bid
            self._explicit_deselect = False
            return {"ok": True, "selected_blob_id": self.world.selected_blob_id}

        x = _parse_finite_float(msg.get("x", 0.0), "x")
        y = _parse_finite_float(msg.get("y", 0.0), "y")
        pick_r = _parse_finite_float(msg.get("pick_radius", 95.0), "pick_radius", lo=1.0, hi=5000.0, clamp=True)
        living = [b for b in self.world.blobs if b.alive]
        if living:
            nearest = min(living, key=lambda b: (b.x - x) ** 2 + (b.y - y) ** 2)
            if ((nearest.x - x) ** 2 + (nearest.y - y) ** 2) <= max(95.0, pick_r) ** 2:
                self.world.selected_blob_id = nearest.id
                self._explicit_deselect = False
                return {"ok": True, "selected_blob_id": self.world.selected_blob_id}
        # Clicked empty space -> deselect cleanly
        self.world.selected_blob_id = None
        self._explicit_deselect = True
        return {"ok": True, "selected_blob_id": None}

    def _cmd_update_network(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.world.net_cfg
        depth = _parse_int_arg(msg.get("depth", cur.depth), "depth", lo=1, hi=MAX_NETWORK_DEPTH, clamp=True)
        width = _parse_int_arg(msg.get("width", cur.width), "width", lo=4, hi=MAX_NETWORK_WIDTH, clamp=True)
        activation = str(msg.get("activation", cur.activation)).strip().lower()
        if activation not in ALLOWED_ACTIVATIONS:
            raise CommandValidationError(
                f"Invalid activation {activation!r}; expected one of {', '.join(ALLOWED_ACTIVATIONS)}"
            )
        recurrent_dim = _parse_int_arg(
            msg.get("recurrent_dim", cur.get_recurrent_dim()),
            "recurrent_dim",
            lo=0,
            hi=MAX_RECURRENT_DIM,
            clamp=True,
        )
        baldwin_plasticity = bool(msg.get("baldwin_plasticity", cur.baldwin_plasticity))
        complexification = bool(msg.get("complexification", getattr(cur, "complexification", True)))
        gated_recurrence = bool(msg.get("gated_recurrence", getattr(cur, "gated_recurrence", True)))
        abcd_plasticity = bool(msg.get("abcd_plasticity", getattr(cur, "abcd_plasticity", True)))
        wiring_cost_enabled = bool(msg.get("wiring_cost_enabled", getattr(cur, "wiring_cost_enabled", True)))
        init_active_w = _parse_int_arg(
            msg.get("initial_active_width", getattr(cur, "initial_active_width", 16)),
            "initial_active_width",
            lo=4,
            hi=width,
            clamp=True,
        )
        evo_ceiling = _parse_int_arg(
            msg.get("evolution_max_hidden_ceiling", getattr(cur, "evolution_max_hidden_ceiling", 256)),
            "evolution_max_hidden_ceiling",
            lo=16,
            hi=512,
            clamp=True,
        )

        raw_custom = msg.get("custom_layers")
        custom_layers = None
        if isinstance(raw_custom, list) and raw_custom:
            custom_layers = [
                _parse_int_arg(v, f"custom_layers[{i}]", lo=4, hi=MAX_NETWORK_WIDTH, clamp=True)
                for i, v in enumerate(raw_custom[:8])
            ]
        elif isinstance(raw_custom, str) and raw_custom.strip():
            parts = [x.strip() for x in raw_custom.split(",") if x.strip()]
            parsed = [
                _parse_int_arg(x, f"custom_layers[{i}]", lo=4, hi=MAX_NETWORK_WIDTH, clamp=True)
                for i, x in enumerate(parts[:8])
            ]
            if parsed:
                custom_layers = parsed

        reset_weights = bool(msg.get("reset_weights", False))
        if not reset_weights:
            pool = getattr(self.world, "_brain_pool", None)
            if pool is not None:
                if hasattr(pool, "flush_all"):
                    pool.flush_all()
                elif hasattr(pool, "flush_weights"):
                    pool.flush_weights()

        new_cfg = NetworkConfig(
            depth=depth,
            width=width,
            custom_layers=custom_layers,
            activation=activation,
            recurrent_dim=recurrent_dim,
            baldwin_plasticity=baldwin_plasticity,
            complexification=complexification,
            gated_recurrence=gated_recurrence,
            abcd_plasticity=abcd_plasticity,
            wiring_cost_enabled=wiring_cost_enabled,
            initial_active_width=min(init_active_w, min(custom_layers) if custom_layers else width),
            evolution_max_hidden_ceiling=max(width, evo_ceiling),
        )
        self.world.update_network_architecture(new_cfg, reset_weights=reset_weights)
        self.world.invalidate_config_caches()
        return {"ok": True, "net_cfg": new_cfg.to_dict()}

    def _cmd_update_prefs(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        prefs_data = msg.get("prefs", msg)
        if not isinstance(prefs_data, dict):
            raise CommandValidationError("'prefs' must be an object")
        for key in ("learning_rate", "mutation_rate", "mutation_strength"):
            if key in prefs_data:
                old_val = float(getattr(self.world.prefs, key))
                new_val = _parse_finite_float(prefs_data[key], key, lo=0.0, hi=1.0, clamp=True)
                setattr(self.world.prefs, key, new_val)
                if abs(old_val - new_val) > 1e-7:
                    self.world.log_event(
                        "intervention",
                        f"Plastizität {key}: {old_val:.3f} -> {new_val:.3f} (Tag {self.world.day_number})",
                    )
        self.world.invalidate_config_caches()
        return {"ok": True, "prefs": self.world.prefs.to_dict()}

    def _cmd_update_world(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        w_data = msg.get("world", msg)
        if not isinstance(w_data, dict):
            raise CommandValidationError("'world' must be an object")
        wcfg = self.world.world_cfg

        int_bounds = {
            "daily_food_spawn": (0, 25000),
            "ticks_per_day": (120, 1800),
            "days_per_year": (16, 1000),
            "initial_blobs": (8, 12000),
        }
        float_bounds = {
            "survival_food_need": (0.25, 5.0),
            "weight_decay_per_day": (0.0, 0.25),
            "climate_variability": (0.0, 1.5),
            "climate_timescale_days": (1.0, 365.0),
            "disturbance_rate_per_day": (0.0, 5.0),
            "disturbance_radius": (50.0, 3000.0),
            "landscape_wander": (0.0, 0.5),
            "soil_diffusion_rate": (0.001, 0.24),
            "gene_bounds_scale": (1.0, 4.0),
        }

        for key, (lo, hi) in int_bounds.items():
            if key in w_data and hasattr(wcfg, key):
                clamped = _parse_int_arg(w_data[key], key, lo=lo, hi=hi, clamp=True)
                old = getattr(wcfg, key)
                setattr(wcfg, key, clamped)
                if key == "days_per_year":
                    clim = getattr(self.world, "climate", None)
                    if clim is not None:
                        clim.days_per_year = int(clamped)
                    tel = getattr(self.world, "telemetry", None)
                    if tel is not None:
                        tel.days_per_year = int(clamped)
                elif key == "ticks_per_day":
                    clim = getattr(self.world, "climate", None)
                    if clim is not None:
                        clim.ticks_per_day = int(clamped)
                if old != clamped:
                    self.world.log_event(
                        "intervention",
                        f"Parameter {key}: {old} -> {clamped} (Tag {self.world.day_number})",
                    )

        for key, (lo, hi) in float_bounds.items():
            if key in w_data and hasattr(wcfg, key):
                clamped_f = _parse_finite_float(w_data[key], key, lo=lo, hi=hi, clamp=True)
                old = getattr(wcfg, key)
                setattr(wcfg, key, clamped_f)
                if key == "soil_diffusion_rate" and self.world.soil is not None:
                    self.world.soil.diffusion_rate = float(clamped_f)
                if old != clamped_f:
                    self.world.log_event(
                        "intervention",
                        f"Parameter {key}: {old} -> {clamped_f} (Tag {self.world.day_number})",
                    )

        bool_switches = (
            "legacy_guild_scaffolding",
            "stoichiometry_enabled",
            "climate_epochs_enabled",
            "flora_coevolution_enabled",
            "pathogens_enabled",
            "multicellular_enabled",
            "social_learning_enabled",
        )
        for bkey in bool_switches:
            if bkey in w_data and hasattr(wcfg, bkey):
                old_b = bool(getattr(wcfg, bkey))
                new_b = bool(w_data[bkey])
                setattr(wcfg, bkey, new_b)
                if bkey == "climate_epochs_enabled":
                    clim = getattr(self.world, "climate", None)
                    if clim is not None:
                        clim.epochs_enabled = new_b
                if old_b != new_b:
                    self.world.log_event(
                        "intervention",
                        f"Schalter {bkey}: {old_b} -> {new_b} (Tag {self.world.day_number})",
                    )

        if "max_population_cap" in w_data:
            raw_cap = _parse_int_arg(w_data["max_population_cap"], "max_population_cap")
            old_cap = int(wcfg.max_population_cap)
            new_cap = 0 if raw_cap <= 0 else max(100, min(25000, raw_cap))
            wcfg.max_population_cap = new_cap
            if old_cap != new_cap:
                self.world.log_event(
                    "intervention",
                    f"Parameter max_population_cap: {old_cap} -> {new_cap} (Tag {self.world.day_number})",
                )

        if bool(msg.get("reset_if_needed", False)) or bool(w_data.get("reset_if_needed", False)):
            self.world.reset_world()
            self._explicit_deselect = False
            self._mark_all_v2_clients_dirty(reset_versions=True)

        self.world.invalidate_config_caches()
        return {"ok": True, "world_cfg": wcfg.to_dict()}

    def _cmd_god_action(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        tool = str(msg.get("tool", "inspect")).strip()
        if tool not in ALLOWED_GOD_TOOLS:
            raise CommandValidationError(f"Unknown god_action tool: {tool!r}")
        w_w = float(self.world.world_cfg.width)
        w_h = float(self.world.world_cfg.height)
        x = _parse_finite_float(msg.get("x", w_w * 0.5), "x", lo=0.0, hi=w_w, clamp=True)
        y = _parse_finite_float(msg.get("y", w_h * 0.5), "y", lo=0.0, hi=w_h, clamp=True)
        if tool == "inspect":
            pick_r = _parse_finite_float(msg.get("pick_radius", 95.0), "pick_radius", lo=1.0, hi=5000.0, clamp=True)
            return self._cmd_select_blob({"x": x, "y": y, "pick_radius": pick_r})
        if tool == "spawn_food":
            cnt = _parse_int_arg(msg.get("count", 8), "count", lo=1, hi=MAX_SPAWN_FOOD_COUNT, clamp=True)
            self.world.spawn_custom_food_cluster(x, y, count=cnt)
        elif tool == "spawn_blob":
            self.world.spawn_custom_blob(x, y)
            self._explicit_deselect = False
        elif tool == "toggle_rock":
            self.world.toggle_rock_at(x, y)
        elif tool == "trigger_disturbance":
            rad_raw = msg.get("radius")
            rad = (
                _parse_finite_float(rad_raw, "radius", lo=50.0, hi=3000.0, clamp=True)
                if rad_raw is not None
                else None
            )
            sev = _parse_finite_float(msg.get("severity", 0.88), "severity", lo=0.05, hi=1.0, clamp=True)
            self.world.trigger_disturbance_at(x, y, radius=rad, severity=sev)
        return {"ok": True}

    def _step_one_day_locked(self) -> Tuple[int, int]:
        tpd = max(1, int(self.world.world_cfg.ticks_per_day))
        rem = max(1, tpd - int(self.world.tick_in_day))
        self.world.advance_ticks(rem)
        return int(self.world.day_number), int(self.world.tick_count)

    def _step_one_day_sync(self) -> Tuple[int, int]:
        with self.lock:
            self.running = False
            return self._step_one_day_locked()

    async def step_days_async(self, days: int) -> Dict[str, Any]:
        """Advance ``days`` simulated days, releasing ``controller.lock`` between days."""
        n_days = _parse_int_arg(days, "days", lo=1, hi=MAX_STEP_DAYS, clamp=True)
        day_now = 0
        tick_now = 0
        for _ in range(n_days):
            day_now, tick_now = await asyncio.to_thread(self._step_one_day_sync)
            await asyncio.sleep(0)
        return {
            "ok": True,
            "running": False,
            "day": day_now,
            "tick": tick_now,
            "days_stepped": n_days,
        }

    def handle_command(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(msg, dict):
            raise CommandValidationError("Command payload must be a JSON object")
        with self.lock:
            cmd = str(msg.get("cmd", "")).strip()

            if cmd == "pause":
                self.running = False
                return {"ok": True, "running": self.running}
            if cmd == "resume":
                self.running = True
                return {"ok": True, "running": self.running}
            if cmd == "toggle_pause":
                self.running = not self.running
                return {"ok": True, "running": self.running}
            if cmd == "set_running":
                self.running = bool(msg.get("running", True))
                return {"ok": True, "running": self.running}

            if cmd in ("step", "step_once"):
                self.running = False
                max_steps = max(1200, int(self.world.world_cfg.ticks_per_day))
                steps = _parse_int_arg(msg.get("steps", 1), "steps", lo=1, hi=max_steps, clamp=True)
                self.world.advance_ticks(steps)
                return {
                    "ok": True,
                    "running": self.running,
                    "day": int(self.world.day_number),
                    "tick": int(self.world.tick_count),
                }

            if cmd == "step_days":
                self.running = False
                n_days = _parse_int_arg(msg.get("days", 1), "days", lo=1, hi=MAX_STEP_DAYS, clamp=True)
                day_now = int(self.world.day_number)
                tick_now = int(self.world.tick_count)
                for _ in range(n_days):
                    day_now, tick_now = self._step_one_day_locked()
                return {
                    "ok": True,
                    "running": self.running,
                    "day": day_now,
                    "tick": tick_now,
                    "days_stepped": n_days,
                }

            if cmd == "set_speed":
                self.steps_per_frame = _parse_int_arg(msg.get("speed", 1), "speed", lo=1, hi=500, clamp=True)
                return {"ok": True, "speed": self.steps_per_frame}

            if cmd in ("reset", "reset_world"):
                seed = _normalize_seed(msg.get("seed"))
                preset_id = msg.get("preset")
                applied_preset: Optional[str] = None
                if preset_id is not None and str(preset_id).strip():
                    p_info = self._apply_preset_locked(str(preset_id).strip())
                    applied_preset = p_info["id"]
                if "initial_blobs" in msg and msg["initial_blobs"] is not None:
                    self.world.world_cfg.initial_blobs = _parse_int_arg(
                        msg["initial_blobs"], "initial_blobs", lo=8, hi=12000, clamp=True
                    )
                if "days_per_year" in msg and msg["days_per_year"] is not None:
                    self.world.world_cfg.days_per_year = _parse_int_arg(
                        msg["days_per_year"], "days_per_year", lo=16, hi=1000, clamp=True
                    )
                if "ticks_per_day" in msg and msg["ticks_per_day"] is not None:
                    self.world.world_cfg.ticks_per_day = _parse_int_arg(
                        msg["ticks_per_day"], "ticks_per_day", lo=120, hi=1800, clamp=True
                    )
                self.world.reset_world(seed=seed)
                self.world.invalidate_config_caches()
                self._explicit_deselect = False
                self._mark_all_v2_clients_dirty(reset_versions=True)
                return {"ok": True, "seed": self.world.seed, "preset": applied_preset}

            if cmd == "set_viewport":
                return {"ok": False, "error": "set_viewport requires an active WebSocket connection"}

            if cmd in ("set_map_mask", "map_mask"):
                return {"ok": False, "error": "set_map_mask requires an active WebSocket connection"}

            dispatch = {
                "select_blob": self._cmd_select_blob,
                "update_network": self._cmd_update_network,
                "update_prefs": self._cmd_update_prefs,
                "update_world": self._cmd_update_world,
                "god_action": self._cmd_god_action,
            }
            handler = dispatch.get(cmd)
            if handler is not None:
                return handler(msg)

            return {"ok": False, "error": f"Unknown command: {cmd}"}

    def _step_worker(
        self, steps: int, need_topo: bool, need_food: bool, running: bool, speed: int
    ) -> Tuple[str, bytes, int, int]:
        """Legacy v1 (0x424C4F42) synchronous step helper preserved for test_server_m3_streaming."""
        with self.lock:
            self.world.advance_ticks(steps)
            meta, binary_payload = self.world.get_ws_state_and_binary(
                include_topology=need_topo,
                include_foods=need_food,
            )
            text_payload = dumps_str(
                {
                    "type": "state",
                    "data": meta,
                    "running": running,
                    "speed": speed,
                }
            )
            return text_payload, binary_payload, self.world.topology_version, self.world.food_version

    def _step_loop_worker(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            steps = self.steps_per_frame
            running = self.running
            self.world.advance_ticks(steps)

            with self._client_lock:
                has_full = bool(self.clients)
                has_lite = bool(self.lite_clients)
            if not has_full and not has_lite:
                if len(self.world.recent_eaten_indices) > 512:
                    self.world.recent_eaten_indices.clear()
                    self.world.food_version += 1
                    self.world._ws_food_bump_count = getattr(self.world, "_ws_food_bump_count", 0) + 1
                return None

            return self._build_broadcast_bundle_locked(running, steps)


controller = SimulationController()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    target_frame_dt = 1.0 / 30.0
    if controller.running:
        await asyncio.to_thread(_ensure_engine_warm)

    async def simulation_loop() -> None:
        while True:
            try:
                if controller.running:
                    t0 = time.perf_counter()
                    res = await asyncio.to_thread(controller._step_loop_worker)
                    if res is not None:
                        await controller.broadcast_precomputed(
                            res["text"],
                            res["binary"],
                            res["topo_ver"],
                            res["food_ver"],
                            vp_binaries=res["vp_binaries"],
                            lite_text_payload=res["lite_text"],
                            v2_text_payload=res["v2_text"],
                            v2_binaries=res["v2_binaries"],
                            v2_client_keys=res["v2_client_keys"],
                            v1_included_foods=res["v1_included_foods"],
                            v2_included_foods=res["v2_included_foods"],
                            had_eaten_deltas=res["had_eaten_deltas"],
                        )
                    elapsed = time.perf_counter() - t0
                    await asyncio.sleep(max(0.002, target_frame_dt - elapsed))
                else:
                    await asyncio.sleep(0.025)
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOG.exception("Unhandled error in simulation_loop iteration; backing off")
                await asyncio.sleep(0.1)

    controller._loop_task = asyncio.create_task(simulation_loop())
    try:
        yield
    finally:
        if controller._loop_task is not None:
            controller._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await controller._loop_task
        await asyncio.to_thread(flush_telemetry_disk_queue)
        with controller.lock:
            if controller._world is not None and hasattr(controller._world, "close"):
                with contextlib.suppress(Exception):
                    controller._world.close()


app = FastAPI(title="Blob Life: Open-Ended Artificial Life & Online-RL", lifespan=lifespan)


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next: Any) -> Response:
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    return response


@app.get("/", response_class=HTMLResponse)
async def get_index() -> HTMLResponse:
    return HTMLResponse(_get_cached_html("index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/analyse", response_class=HTMLResponse)
async def get_analyse() -> HTMLResponse:
    return HTMLResponse(_get_cached_html("analyse.html"), headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def get_health() -> Response:
    with controller._client_lock:
        n_clients = len(controller.clients) + len(controller.lite_clients)
    world = controller._world
    return _json_response(
        {
            "ok": True,
            "status": "ok",
            "running": controller.running,
            "speed": controller.steps_per_frame,
            "initialized": world is not None,
            "day": int(world.day_number) if world is not None else 0,
            "tick": int(world.tick_count) if world is not None else 0,
            "population": int(world.blob_soa.count) if (world is not None and hasattr(world, "blob_soa")) else 0,
            "clients": n_clients,
        }
    )


@app.get("/api/presets")
async def get_presets() -> Response:
    return _json_response({"presets": PRESETS})


# ---------------------------------------------------------------------------
# Safe Checkpoint Management Endpoints (checkpoints/ + read-only runs/)
# ---------------------------------------------------------------------------

def _save_checkpoint_sync(raw_name: str) -> Dict[str, Any]:
    with controller.lock:
        world = controller.world
        day_num = int(world.day_number)
        fname = _sanitize_checkpoint_basename(raw_name, fallback_day=day_num)
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        target = (CHECKPOINTS_DIR / fname).resolve()
        if not target.is_relative_to(CHECKPOINTS_DIR.resolve()):
            raise CommandValidationError("Invalid checkpoint path")
        save_checkpoint(world, target, monitor=getattr(world, "oee", None), compress=True)
        meta = peek_checkpoint_metadata(target)
        return {
            "id": f"checkpoints/{target.name}",
            "name": target.name,
            "source": "checkpoint",
            "day": meta["day"] if meta["day"] is not None else day_num,
            "size_bytes": meta["size_bytes"],
            "mtime": meta["mtime"],
            "compression": meta["compression"],
        }


def _load_checkpoint_sync(ckpt_id: str) -> Dict[str, Any]:
    target, _source = _resolve_checkpoint_id(ckpt_id)
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_id}")
    # Load & migrate outside controller.lock so active queries aren't stalled during decompression
    loaded_world, loaded_mon, _extra = load_checkpoint(target)
    if loaded_world is None:
        raise ValueError("Checkpoint contained no world state")
    if getattr(loaded_world, "oee", None) is None and loaded_mon is not None:
        loaded_world.oee = loaded_mon

    old_world: Optional[SimulationWorld] = None
    with controller.lock:
        old_world = controller._world
        old_sess = (
            int(getattr(getattr(old_world, "telemetry", None), "session_id", 1))
            if old_world is not None
            else 1
        )
        tel = getattr(loaded_world, "telemetry", None)
        if tel is not None:
            tel.session_id = max(int(getattr(tel, "session_id", 1)), old_sess) + 1
        controller._world = loaded_world
        controller._explicit_deselect = False
        controller._mark_all_v2_clients_dirty(reset_versions=True)
        day_now = int(loaded_world.day_number)
        tick_now = int(loaded_world.tick_count)
        pop_now = int(
            loaded_world.blob_soa.count
            if hasattr(loaded_world, "blob_soa")
            else sum(1 for b in loaded_world.blobs if b.alive)
        )
    if old_world is not None and old_world is not loaded_world and hasattr(old_world, "close"):
        with contextlib.suppress(Exception):
            old_world.close()
    return {
        "ok": True,
        "id": ckpt_id,
        "day": day_now,
        "tick": tick_now,
        "population": pop_now,
    }


@app.get("/api/checkpoints")
async def list_checkpoints() -> Response:
    items = await asyncio.to_thread(_list_available_checkpoints)
    return _json_response({"checkpoints": items})


@app.post("/api/checkpoints/save")
async def api_save_checkpoint(request: Request) -> Response:
    try:
        raw = await request.body()
        if len(raw) > MAX_COMMAND_BODY_BYTES:
            return _json_response({"ok": False, "error": "Request body too large"}, status_code=413)
        data = loads(raw) if (raw and raw.strip()) else {}
        if not isinstance(data, dict):
            raise CommandValidationError("Body must be a JSON object")
        name = str(data.get("name", "") or "")
        info = await asyncio.to_thread(_save_checkpoint_sync, name)
        return _json_response({"ok": True, "id": info["id"], "name": info["name"], "checkpoint": info})
    except CommandValidationError as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        _LOG.exception("Failed to save checkpoint")
        return _json_response({"ok": False, "error": f"Checkpoint save failed: {exc}"}, status_code=500)


@app.post("/api/checkpoints/load")
async def api_load_checkpoint(request: Request) -> Response:
    try:
        data = await _read_json_body(request, MAX_COMMAND_BODY_BYTES)
        ckpt_id = str(data.get("id") or data.get("name") or "").strip()
        if not ckpt_id:
            raise CommandValidationError("Missing checkpoint 'id'")
        res = await asyncio.to_thread(_load_checkpoint_sync, ckpt_id)
        await controller.broadcast_state()
        return _json_response(res)
    except OverflowError as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=413)
    except FileNotFoundError as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=404)
    except (CommandValidationError, ValueError) as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        _LOG.exception("Failed to load checkpoint")
        return _json_response({"ok": False, "error": f"Checkpoint load failed: {exc}"}, status_code=500)


@app.delete("/api/checkpoints/{name}")
async def api_delete_checkpoint(name: str) -> Response:
    if (
        not name
        or "/" in name
        or "\\" in name
        or ".." in name
        or not (name.endswith(".pkl") or name.endswith(".ckpt"))
        or not _SAFE_CKPT_NAME_RE.match(name)
    ):
        return _json_response({"ok": False, "error": "Invalid checkpoint filename"}, status_code=400)
    target = (CHECKPOINTS_DIR / name).resolve()
    if not target.is_relative_to(CHECKPOINTS_DIR.resolve()):
        return _json_response({"ok": False, "error": "Invalid checkpoint path"}, status_code=400)
    if not target.exists() or not target.is_file():
        return _json_response({"ok": False, "error": "Checkpoint not found"}, status_code=404)
    try:
        target.unlink()
    except OSError as exc:
        return _json_response({"ok": False, "error": f"Could not delete checkpoint: {exc}"}, status_code=500)
    return _json_response({"ok": True, "deleted": name})


# ---------------------------------------------------------------------------
# Non-Blocking Decimated REST Endpoints (JSON serialized OUTSIDE controller.lock!)
# ---------------------------------------------------------------------------

def _build_analytics_bytes(
    since_day: int = 0,
    resolution: str = "auto",
    from_day: Optional[int] = None,
    to_day: Optional[int] = None,
    max_points: int = 600,
    include_static: bool = True,
) -> bytes:
    eff_max_pts = max(2, min(2000, int(max_points)))
    with controller.lock:
        world = controller.world
        tel = world.telemetry
        sig = inspect.signature(tel.get_analytics_payload)
        if "resolution" in sig.parameters:
            payload = tel.get_analytics_payload(
                world,
                since_day=since_day,
                resolution=resolution,
                from_day=from_day,
                to_day=to_day,
                max_points=eff_max_pts,
            )
        else:
            payload = tel.get_analytics_payload(world, since_day=since_day)

        snapshot = _safe_copy_analytics_snapshot(payload)
        snapshot["running"] = controller.running
        snapshot["speed"] = controller.steps_per_frame
        if not include_static:
            for k in _STATIC_ANALYTICS_KEYS:
                snapshot.pop(k, None)

    # Serialize OUTSIDE controller.lock so simulation loop is never blocked by JSON encoding
    return dumps_bytes(snapshot)


def _build_coupling_bytes(day: str = "latest") -> bytes:
    parsed_day: Any = "latest"
    raw = str(day).strip().lower()
    if raw and raw != "latest":
        try:
            parsed_day = int(raw)
        except ValueError:
            parsed_day = "latest"

    with controller.lock:
        world = controller.world
        world_fn = getattr(world, "get_coupling_payload", None)
        if callable(world_fn):
            payload = dict(world_fn(day=parsed_day))
        else:
            payload = dict(world.telemetry.get_coupling_payload(day=parsed_day))
        if isinstance(payload.get("pathways"), dict):
            payload["pathways"] = dict(payload["pathways"])
        if isinstance(payload.get("pathway_signed"), dict):
            payload["pathway_signed"] = dict(payload["pathway_signed"])
        if isinstance(payload.get("available_days"), list):
            payload["available_days"] = list(payload["available_days"])

    return dumps_bytes(payload)


def _build_phylogeny_bytes(max_nodes: int = 400) -> bytes:
    eff_max = max(10, min(2000, int(max_nodes)))
    with controller.lock:
        world = controller.world
        world_fn = getattr(world, "get_phylogeny_payload", None)
        if callable(world_fn):
            payload = copy.deepcopy(world_fn(max_nodes=eff_max))
        else:
            payload = copy.deepcopy(world.telemetry.get_phylogeny_payload(world, max_nodes=eff_max))

    return dumps_bytes(payload)


def _build_climate_bytes(
    max_points: int = 600,
    resolution: str = "auto",
    from_day: Optional[int] = None,
    to_day: Optional[int] = None,
) -> bytes:
    eff_max = max(2, min(2000, int(max_points)))
    with controller.lock:
        world = controller.world
        tel = world.telemetry
        sig = inspect.signature(tel.get_climate_payload)
        if "from_day" in sig.parameters:
            payload = dict(
                tel.get_climate_payload(
                    world,
                    max_points=eff_max,
                    resolution=resolution,
                    from_day=from_day,
                    to_day=to_day,
                )
            )
        else:
            payload = dict(tel.get_climate_payload(world, max_points=eff_max))
        if isinstance(payload.get("timeline"), list):
            payload["timeline"] = list(payload["timeline"])
        if isinstance(payload.get("current"), dict):
            payload["current"] = dict(payload["current"])

    return dumps_bytes(payload)


def _build_analytics_export_bytes() -> Tuple[bytes, int]:
    with controller.lock:
        world = controller.world
        tel = world.telemetry
        payload = _safe_copy_analytics_snapshot(tel.get_analytics_payload(world, since_day=0))
        if hasattr(tel, "get_full_export_records"):
            payload["daily_logs"] = [dict(r) for r in tel.get_full_export_records()]
        payload["decadal_rollups"] = [dict(r) for r in getattr(tel, "decadal_rollups", [])]
        payload["annual_rollups"] = [dict(r) for r in getattr(tel, "annual_rollups", [])]
        day = int(world.day_number)

    return dumps_bytes(payload), day


def _build_analytics_csv_bytes(fmt: str = "verification") -> Tuple[bytes, int, str]:
    clean_fmt = "century" if str(fmt).strip().lower() == "century" else "verification"
    with controller.lock:
        world = controller.world
        day = int(world.day_number)
        csv_bytes = world.telemetry.render_csv_bytes(fmt=clean_fmt)
    return csv_bytes, day, clean_fmt


def _build_state_bytes() -> bytes:
    with controller.lock:
        payload = dict(controller.world.get_state_payload())
        for list_key in ("obstacles", "history", "events"):
            if isinstance(payload.get(list_key), list):
                payload[list_key] = list(payload[list_key])
        if controller._explicit_deselect:
            payload["selected"] = None
    return dumps_bytes(payload)


def _build_export_bytes() -> bytes:
    with controller.lock:
        pool = getattr(controller.world, "_brain_pool", None)
        if pool is not None:
            if hasattr(pool, "flush_all"):
                pool.flush_all()
            elif hasattr(pool, "flush_weights"):
                pool.flush_weights()
        payload = dict(controller.world.export_population_json())
    return dumps_bytes(payload)


def _import_population_sync(data: Dict[str, Any]) -> int:
    _validate_import_payload(data)
    with controller.lock:
        controller.world.import_population_json(data)
        controller._explicit_deselect = False
        controller._mark_all_v2_clients_dirty(reset_versions=True)
        return len(controller.world.blobs)


@app.get("/api/analytics")
async def get_analytics(
    since_day: int = 0,
    resolution: str = "auto",
    from_day: Optional[str] = None,
    to_day: Optional[str] = None,
    max_points: int = 600,
    include_static: int = 1,
) -> Response:
    raw = await asyncio.to_thread(
        _build_analytics_bytes,
        since_day,
        resolution,
        _parse_int_or_none(from_day),
        _parse_int_or_none(to_day),
        max_points,
        bool(include_static),
    )
    return Response(content=raw, media_type="application/json")


@app.get("/api/analytics/coupling")
async def get_analytics_coupling(day: str = "latest") -> Response:
    raw = await asyncio.to_thread(_build_coupling_bytes, day)
    return Response(content=raw, media_type="application/json")


@app.get("/api/analytics/phylogeny")
async def get_analytics_phylogeny(max_nodes: int = 400) -> Response:
    raw = await asyncio.to_thread(_build_phylogeny_bytes, max_nodes)
    return Response(content=raw, media_type="application/json")


@app.get("/api/analytics/climate")
async def get_analytics_climate(
    max_points: int = 600,
    resolution: str = "auto",
    from_day: Optional[str] = None,
    to_day: Optional[str] = None,
) -> Response:
    raw = await asyncio.to_thread(
        _build_climate_bytes,
        max_points,
        resolution,
        _parse_int_or_none(from_day),
        _parse_int_or_none(to_day),
    )
    return Response(content=raw, media_type="application/json")


@app.get("/api/analytics/export")
async def export_analytics() -> Response:
    raw, day = await asyncio.to_thread(_build_analytics_export_bytes)
    return Response(
        content=raw,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="blob_telemetry_tag_{day}.json"'},
    )


@app.get("/api/analytics/export.csv")
async def export_analytics_csv(format: str = "verification") -> Response:
    csv_bytes, day, clean_fmt = await asyncio.to_thread(_build_analytics_csv_bytes, format)
    cols_tag = "80col" if clean_fmt == "century" else "43col"
    filename = f"blob_{clean_fmt}_{cols_tag}_tag_{day}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/state")
async def get_state() -> Response:
    raw = await asyncio.to_thread(_build_state_bytes)
    return Response(content=raw, media_type="application/json")


@app.get("/api/export")
async def export_population() -> Response:
    raw = await asyncio.to_thread(_build_export_bytes)
    return Response(content=raw, media_type="application/json")


@app.post("/api/import")
async def import_population(request: Request) -> Response:
    try:
        data = await _read_json_body(request, MAX_IMPORT_BODY_BYTES)
        pop = await asyncio.to_thread(_import_population_sync, data)
        await controller.broadcast_state()
        return _json_response({"ok": True, "population": pop})
    except OverflowError as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=413)
    except (CommandValidationError, ValueError, TypeError, KeyError) as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        _LOG.exception("Failed to import population JSON")
        return _json_response({"ok": False, "error": f"Import failed: {exc}"}, status_code=500)


@app.post("/api/command")
async def post_command(request: Request) -> Response:
    try:
        msg = await _read_json_body(request, MAX_COMMAND_BODY_BYTES)
        cmd = str(msg.get("cmd", "")).strip()
        if cmd == "step_days":
            res = await controller.step_days_async(msg.get("days", 1))
            await controller.broadcast_state()
            return _json_response(res)
        res = await asyncio.to_thread(controller.handle_command, msg)
        if not controller.running and res.get("ok", False):
            await controller.broadcast_state()
        status_code = 200 if res.get("ok", False) else 400
        return _json_response(res, status_code=status_code)
    except OverflowError as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=413)
    except (CommandValidationError, ValueError, TypeError) as exc:
        return _json_response({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        _LOG.exception("Unhandled error in /api/command")
        return _json_response({"ok": False, "error": f"Command error: {exc}"}, status_code=500)


def _prepare_ws_init(
    ws: WebSocket,
    is_lite: bool,
    proto: int,
    init_map_mask: int,
    send_lock: asyncio.Lock,
) -> Tuple[str, bytes, int, int]:
    with controller._client_lock:
        controller.client_busy.add(ws)
        controller.client_send_locks[ws] = send_lock
    with controller.lock:
        cur_topo = controller.world.topology_version
        cur_food = controller.world.food_version
        if is_lite:
            meta, binary_payload = controller._call_world_ws_state(
                include_topology=False,
                include_foods=False,
                include_binary=False,
                lite=True,
                proto=1,
                clear_eaten=False,
            )
        elif proto == 2:
            meta, _ = controller._world_ws_call_v2_meta(
                include_topology=True,
                include_foods=True,
                map_mask=init_map_mask,
                include_binary=False,
                clear_eaten=False,
            )
            binary_payload = _pack_world_v2_binary(
                controller.world,
                include_foods=True,
                viewport=None,
                map_mask=init_map_mask,
                out_buf=controller._ws_v2_pack_buf,
            )
        else:
            meta, binary_payload = controller._call_world_ws_state(
                include_topology=True,
                include_foods=True,
                include_binary=True,
                lite=False,
                proto=1,
                clear_eaten=False,
            )
        init_payload = dumps_str(
            {
                "type": "state",
                "data": meta,
                "running": controller.running,
                "speed": controller.steps_per_frame,
            }
        )
        return init_payload, binary_payload, cur_topo, cur_food


def _prepare_single_v2_map_refresh(ws: WebSocket) -> Optional[Tuple[str, bytes]]:
    with controller._client_lock:
        if ws not in controller.clients or controller.client_protos.get(ws, 1) != 2:
            return None
        vp = controller.client_viewports.get(ws)
        mask = controller.client_map_masks.get(ws, DEFAULT_V2_MAP_MASK)
    with controller.lock:
        meta, _ = controller._world_ws_call_v2_meta(
            include_topology=False,
            include_foods=False,
            map_mask=mask,
            include_binary=False,
            clear_eaten=False,
        )
        binary_payload = _pack_world_v2_binary(
            controller.world,
            include_foods=False,
            viewport=vp,
            map_mask=mask,
            out_buf=controller._ws_v2_pack_buf,
        )
        text_payload = dumps_str(
            {
                "type": "state",
                "data": meta,
                "running": controller.running,
                "speed": controller.steps_per_frame,
            }
        )
    with controller._client_lock:
        controller.client_map_dirty.discard(ws)
    return text_payload, binary_payload


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    if not _is_ws_origin_allowed(ws):
        await ws.close(code=1008)
        return

    is_lite = ws.query_params.get("stream", "").strip().lower() == "lite"
    proto_raw = ws.query_params.get("proto", "1").strip()
    proto = 2 if (not is_lite and proto_raw == "2") else 1
    mask_raw = ws.query_params.get("map_mask")
    if proto == 2:
        parsed_mask = _parse_int_or_none(mask_raw)
        init_map_mask = (parsed_mask & ALL_SUPPORTED_MAP_MASK) if parsed_mask is not None else DEFAULT_V2_MAP_MASK
    else:
        init_map_mask = 0

    send_lock = asyncio.Lock()

    async def _send_ws_error(message: str) -> None:
        err_text = dumps_str({"type": "error", "ok": False, "error": message})
        async with send_lock:
            await ws.send_text(err_text)

    try:
        await ws.accept()
        init_payload, binary_payload, cur_topo, cur_food = await asyncio.to_thread(
            _prepare_ws_init, ws, is_lite, proto, init_map_mask, send_lock
        )
        async with send_lock:
            await ws.send_text(init_payload)
            if not is_lite:
                await ws.send_bytes(binary_payload)
        with controller._client_lock:
            if is_lite:
                controller.lite_clients.add(ws)
            else:
                controller.clients.add(ws)
                controller.client_protos[ws] = proto
                controller.client_map_masks[ws] = init_map_mask
                controller.client_topo_versions[ws] = cur_topo
                controller.client_food_versions[ws] = cur_food
                controller.client_viewports[ws] = None
            controller.client_busy.discard(ws)

        while True:
            raw = await ws.receive_text()
            if len(raw.encode("utf-8")) > MAX_WS_MESSAGE_BYTES:
                await _send_ws_error("WebSocket message exceeds max size")
                continue
            try:
                msg = loads(raw)
                if not isinstance(msg, dict):
                    raise CommandValidationError("WebSocket message must be a JSON object")
            except Exception as exc:
                await _send_ws_error(f"Malformed JSON message: {exc}")
                continue

            cmd = str(msg.get("cmd", "")).strip()
            try:
                if cmd == "set_viewport":
                    if not is_lite:
                        enabled = bool(msg.get("enabled", False))
                        parsed_vp = _parse_viewport_bounds(msg.get("bounds")) if (enabled and msg.get("bounds") is not None) else None
                        with controller._client_lock:
                            if ws in controller.clients:
                                controller.client_viewports[ws] = parsed_vp
                elif cmd in ("set_map_mask", "map_mask"):
                    if not is_lite and proto == 2:
                        raw_m = _parse_int_arg(msg.get("map_mask", msg.get("mask", DEFAULT_V2_MAP_MASK)), "map_mask")
                        new_mask = raw_m & ALL_SUPPORTED_MAP_MASK
                        with controller._client_lock:
                            if ws not in controller.clients:
                                continue
                            controller.client_map_masks[ws] = new_mask
                            controller.client_map_dirty.add(ws)
                        refresh = await asyncio.to_thread(_prepare_single_v2_map_refresh, ws)
                        if refresh is not None:
                            async with send_lock:
                                await ws.send_text(refresh[0])
                                await ws.send_bytes(refresh[1])
                elif cmd == "step_days":
                    await controller.step_days_async(msg.get("days", 1))
                    await controller.broadcast_state()
                else:
                    res = await asyncio.to_thread(controller.handle_command, msg)
                    if not res.get("ok", False):
                        await _send_ws_error(str(res.get("error", "Command failed")))
                    elif not controller.running:
                        await controller.broadcast_state()
            except (CommandValidationError, ValueError, TypeError) as exc:
                await _send_ws_error(str(exc))
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception:
        _LOG.debug("WebSocket session closed unexpectedly", exc_info=True)
    finally:
        controller._cleanup_client_locked(ws)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
