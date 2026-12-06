"""Century-Scale Multi-Resolution Telemetry, Dual Conservation, Genetics & 48x16 Neural Jacobian Logger.

Maintains bounded O(1)-RAM multi-resolution rollups in memory (365-day ``daily_ring``,
10-day ``decadal_rollups``, annual ``annual_rollups``, and 64-keyframe ``coupling_snapshots``),
preserves live ``daily_logs[-1]["weights"]["coupling_matrix"]`` while stripping rolled-over
matrices, bounds all event/collapse/disturbance histories, rotates/gzips JSONL logs, preserves
all 43 ``VERIFICATION_CSV_COLUMNS`` alongside ``CENTURY_CSV_COLUMNS``, and provides sub-5ms
decimated analytics serializers (``< 200 KB`` even at Year 100 / Day 36,500).
"""

from __future__ import annotations

from collections import Counter
import contextlib
import csv
import gzip
import io
import logging
import math
from pathlib import Path
import queue
import shutil
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING, Union

import numpy as np
from numba import njit

from ._json import dumps_bytes
from .neural import (
    INPUT_DIM,
    INPUT_LABELS,
    OUTPUT_DIM,
    OUTPUT_LABELS,
    PATHWAY_DEFINITIONS,
    activation_derivative,
    apply_activation,
    batch_brain_input_output_jacobian,
)

try:
    from .thermodynamics import ENERGY_PER_FOOD
except ImportError:  # pragma: no cover - fallback during partial bootstrap
    try:
        from .soil import ENERGY_PER_FOOD
    except ImportError:
        ENERGY_PER_FOOD = 44.0

if TYPE_CHECKING:
    from .entities import Blob, FoodItem
    from .world import SimulationWorld


LOG_DIR = Path(__file__).resolve().parent.parent / "logs"

DAILY_RING_CAP: int = 365
COUPLING_SNAPSHOT_CAP: int = 64
COLLAPSE_LOG_CAP: int = 512
DISTURBANCE_LOG_CAP: int = 512
EVENTS_LOG_CAP: int = 512
DEFAULT_JSONL_MAX_BYTES: int = 16 * 1024 * 1024  # 16 MB before gzipped rotation
DEFAULT_JSONL_ROTATIONS: int = 3

CANONICAL_EVENT_KINDS: Tuple[str, ...] = (
    "climate_epoch",
    "volcanic_shock",
    "met_milestone",
    "mass_extinction",
    "pandemic_wave",
    "speciation_burst",
    "disturbance",
    "hgt_event",
)

_LOG = logging.getLogger(__name__)
_DISK_QUEUE: "queue.Queue[Tuple[Any, ...]]" = queue.Queue()
_DISK_LOCK = threading.Lock()
_DISK_STATE: Dict[str, Optional[threading.Thread]] = {"thread": None}


def _rotate_jsonl_gzip(path: Path, max_rotations: int, already_gzipped: bool = False) -> None:
    """Atomically rotate ``path`` into ``path.1.gz .. path.{k}.gz`` without double-gzipping."""
    if max_rotations <= 0 or not path.exists():
        try:
            path.write_bytes(b"")
        except OSError as exc:
            _LOG.warning("Failed to truncate telemetry file %s: %s", path, exc)
        return
    base_stem = path.name[:-3] if (already_gzipped and path.name.endswith(".gz")) else path.name
    for idx in range(max_rotations, 1, -1):
        src = path.with_name(f"{base_stem}.{idx - 1}.gz")
        dst = path.with_name(f"{base_stem}.{idx}.gz")
        if src.exists():
            try:
                src.replace(dst)
            except OSError as exc:
                _LOG.warning("Failed rotating telemetry archive %s -> %s: %s", src, dst, exc)
    dst1 = path.with_name(f"{base_stem}.1.gz")
    if already_gzipped:
        try:
            path.replace(dst1)
            with gzip.open(path, "wb", compresslevel=3) as fh:
                fh.write(b"")
        except OSError as exc:
            _LOG.warning("Failed rotating gzipped telemetry %s -> %s: %s", path, dst1, exc)
        return
    tmp_gz = path.with_name(f"{base_stem}.1.gz.tmp")
    try:
        with path.open("rb") as f_in, gzip.open(tmp_gz, "wb", compresslevel=3) as f_out:
            shutil.copyfileobj(f_in, f_out, length=128 * 1024)
        tmp_gz.replace(dst1)
        path.write_bytes(b"")
    except OSError as exc:
        _LOG.warning("Failed compressing rotated telemetry %s: %s", path, exc)
        with contextlib.suppress(OSError):
            tmp_gz.unlink()


def _disk_writer_loop() -> None:
    while True:
        item = _DISK_QUEUE.get()
        try:
            op = item[0]
            if op == "flush":
                ev = item[1]
                if isinstance(ev, threading.Event):
                    ev.set()
                continue
            _, path, payload, max_bytes, max_rotations, use_gzip = item
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if op == "reset":
                    if use_gzip:
                        with gzip.open(path, "wb", compresslevel=3) as fh:
                            fh.write(b"")
                    else:
                        path.write_bytes(b"")
                elif op == "append":
                    if max_bytes > 0 and path.exists() and path.stat().st_size >= max_bytes:
                        _rotate_jsonl_gzip(path, max_rotations, already_gzipped=use_gzip)
                    if use_gzip:
                        with gzip.open(path, "ab", compresslevel=3) as fh:
                            fh.write(payload)
                    else:
                        with path.open("ab") as fh:
                            fh.write(payload)
                            fh.flush()
            except OSError as exc:
                _LOG.warning("Telemetry disk write (%s %s) failed: %s", op, path, exc)
        except Exception:
            _LOG.exception("Unexpected error in telemetry disk writer loop")
        finally:
            _DISK_QUEUE.task_done()


def _enqueue_disk_op(
    op: str,
    path: Path,
    payload: bytes,
    max_bytes: int = DEFAULT_JSONL_MAX_BYTES,
    max_rotations: int = DEFAULT_JSONL_ROTATIONS,
    use_gzip: bool = False,
) -> None:
    t = _DISK_STATE["thread"]
    if t is None or not t.is_alive():
        with _DISK_LOCK:
            t = _DISK_STATE["thread"]
            if t is None or not t.is_alive():
                t = threading.Thread(target=_disk_writer_loop, name="telemetry-jsonl-writer", daemon=True)
                t.start()
                _DISK_STATE["thread"] = t
    _DISK_QUEUE.put((op, path, payload, int(max_bytes), int(max_rotations), bool(use_gzip)))


def flush_telemetry_disk_queue(timeout: float = 10.0) -> bool:
    """Wait (up to ``timeout`` seconds) until all queued telemetry JSONL writes finish flushing."""
    t = _DISK_STATE["thread"]
    if t is None or not t.is_alive():
        return True
    ev = threading.Event()
    _DISK_QUEUE.put(("flush", ev))
    return ev.wait(timeout=max(0.1, float(timeout)))


def brain_input_output_jacobian(
    brain: Any, obs: Optional[np.ndarray] = None, use_hidden_state: bool = False
) -> np.ndarray:
    """Local sensitivity d(action_k) / d(sensor_i) of one brain at observation ``obs`` (48 -> 16).

    Respects sparse masked supernets (``node_masks``) and chains exact activation derivatives
    through all layers while holding recurrent hidden state constant for instantaneous sensitivity.
    """
    n_in = len(INPUT_LABELS)
    n_out = len(OUTPUT_LABELS)
    obs_vec = np.zeros(n_in, dtype=np.float64) if obs is None else np.asarray(obs, dtype=np.float64).ravel()[:n_in]
    if len(obs_vec) < n_in:
        padded = np.zeros(n_in, dtype=np.float64)
        padded[: len(obs_vec)] = obs_vec
        obs_vec = padded

    rec = int(getattr(brain, "recurrent_dim", 0) or 0)
    if rec > 0:
        hs = getattr(brain, "hidden_state", None) if use_hidden_state else None
        if hs is not None:
            hs_arr = np.asarray(hs, dtype=np.float64).ravel()
            rec_vec = hs_arr[:rec] if hs_arr.size >= rec else np.pad(hs_arr, (0, rec - hs_arr.size))
        else:
            rec_vec = np.zeros(rec, dtype=np.float64)
        a = np.concatenate([obs_vec, rec_vec])
    else:
        a = obs_vec
    weights = brain.weights
    if not weights or a.shape[0] != weights[0].shape[0]:
        return np.zeros((n_in, n_out), dtype=np.float64)

    act = brain.config.activation
    n_layers = len(weights)
    use_masks = not bool(getattr(brain, "_is_fully_dense", True))
    node_masks = getattr(brain, "node_masks", None) if use_masks else None

    jac = np.eye(a.shape[0], dtype=np.float64)
    for idx in range(n_layers):
        w = np.asarray(weights[idx], dtype=np.float64)
        z = a @ w + np.asarray(brain.biases[idx], dtype=np.float64)
        jz = jac @ w
        if idx < n_layers - 1:
            a32 = apply_activation(z.astype(np.float32), act)
            d = activation_derivative(a32, act).astype(np.float64)
            a = a32.astype(np.float64)
            if node_masks is not None and idx < len(node_masks):
                nm = np.asarray(node_masks[idx], dtype=np.float64)
                a = a * nm
                d = d * nm
        else:
            a = np.tanh(z)
            d = 1.0 - a * a
        jac = jz * d[None, :]
    return jac[:n_in, :n_out]


_EMPTY_F32_3D_LOG = np.zeros((1, 1, 1), dtype=np.float32)


@njit(nogil=True, cache=True)
def record_step_actions_numba(
    actions_batch: np.ndarray,
    n: int,
    cols: int,
    sum_abs_buf: np.ndarray,
    sum_signed_buf: np.ndarray,
    active_cnt_buf: np.ndarray,
) -> None:
    """Zero-allocation single-pass accumulator for per-tick motor action telemetry (``fastmath=False``)."""
    for i in range(n):
        for k in range(cols):
            v = float(actions_batch[i, k])
            av = -v if v < 0.0 else v
            sum_abs_buf[k] += av
            sum_signed_buf[k] += v
            if av > 0.35:
                active_cnt_buf[k] += 1


@njit(nogil=True, cache=True)
def _layer_weight_stats_numba(
    w_cap: np.ndarray,
    b_cap: np.ndarray,
    iw_cap: np.ndarray,
    slots: np.ndarray,
    eff_rows: int,
    eff_cols: int,
    full_rows: int,
    full_cols: int,
    has_innate: bool,
    out_w_mean: np.ndarray,
    out_b_mean: np.ndarray,
    out_baldwin_sq: np.ndarray,
) -> Tuple[float, float, float, float, int, float, float]:
    """Pool-direct single-pass weight statistics over sampled slots (zero 3D temp stack copies).

    Handles compact dynamic backing strides (``eff_rows <= full_rows``, ``eff_cols <= full_cols``)
    exact-identically by treating out-of-stride entries as 0.0.
    Returns ``(sum_abs, lay_max, lay_std, lay_l2, sat_cnt, w_std_across, mean_abs_b)``.
    """
    n_samp = slots.shape[0]
    inv_n = 1.0 / float(n_samp) if n_samp > 0 else 0.0

    # Zero output mean buffers
    for r in range(full_rows):
        for c in range(full_cols):
            out_w_mean[r, c] = 0.0
    for c in range(full_cols):
        out_b_mean[c] = 0.0

    sum_all = 0.0
    sum_sq_all = 0.0
    sum_abs = 0.0
    lay_max = 0.0
    sat_cnt = 0
    l2_sum = 0.0
    b_abs_sum = 0.0

    # Pass 1: per-blob L2, Baldwin divergence, global weight sums, and mean accumulators
    for k in range(n_samp):
        s = int(slots[k])
        blob_sq = 0.0
        bald_sq = 0.0
        for r in range(eff_rows):
            for c in range(eff_cols):
                w = float(w_cap[s, r, c])
                aw = -w if w < 0.0 else w
                out_w_mean[r, c] += w
                sum_all += w
                w2 = w * w
                sum_sq_all += w2
                blob_sq += w2
                sum_abs += aw
                if aw > lay_max:
                    lay_max = aw
                if aw >= 3.0:
                    sat_cnt += 1
                if has_innate:
                    d = w - float(iw_cap[s, r, c])
                    bald_sq += d * d
        l2_sum += math.sqrt(blob_sq)
        if has_innate:
            out_baldwin_sq[k] += bald_sq
        for c in range(eff_cols):
            bv = float(b_cap[s, c])
            out_b_mean[c] += bv
            b_abs_sum += -bv if bv < 0.0 else bv

    for r in range(eff_rows):
        for c in range(eff_cols):
            out_w_mean[r, c] *= inv_n
    for c in range(eff_cols):
        out_b_mean[c] *= inv_n

    # Pass 2: across-blob per-weight std (diversity) over active backing region
    std_across_sum = 0.0
    if n_samp > 1:
        for r in range(eff_rows):
            for c in range(eff_cols):
                mu = out_w_mean[r, c]
                var = 0.0
                for k in range(n_samp):
                    d = float(w_cap[int(slots[k]), r, c]) - mu
                    var += d * d
                var *= inv_n
                if var > 0.0:
                    std_across_sum += math.sqrt(var)

    n_params = float(max(1, full_rows * full_cols))
    total_elems = float(max(1, n_samp * full_rows * full_cols))
    mean_all = sum_all / total_elems
    var_all = sum_sq_all / total_elems - mean_all * mean_all
    lay_std = math.sqrt(var_all) if var_all > 0.0 else 0.0
    lay_l2 = l2_sum * inv_n
    w_std_across = (std_across_sum / n_params) if n_samp > 1 else 0.0
    mean_abs_b = b_abs_sum / float(max(1, n_samp * full_cols))
    return (sum_abs, lay_max, lay_std, lay_l2, sat_cnt, w_std_across, mean_abs_b)


def _empty_daily_counters() -> Dict[str, Any]:
    return {
        "foraged_count": 0,
        "foraged_golden_count": 0,
        "foraged_food_units": 0.0,
        "foraged_by_kind": {"sprout": 0, "fruit": 0, "carcass": 0, "fungus": 0, "stash": 0},
        "disgust_contacts": 0,
        "trophallaxis_count": 0,
        "trophallaxis_energy_given": 0.0,
        "trophallaxis_energy_gained": 0.0,
        "trophallaxis_kinship_sum": 0.0,
        "predation_bites": 0,
        "predation_dmg_total": 0.0,
        "predation_energy_gained": 0.0,
        "predation_cover_hits": 0,
        "foods_stashed": 0,
        "stashed_food_units": 0.0,
        "nests_built": 0,
        "rocks_mined": 0,
        "nest_rocks_mined": 0,
        "natural_rocks_mined": 0,
        "rock_veins_depleted": 0,
        "crowd_shoves": 0,
        "rock_collisions": 0,
        "swamp_immersions": 0,
        "disturbances_today": 0,
        "disturbance_units_lost": 0.0,
        "extinctions_today": 0,
        "births_sexual": 0,
        "births_asexual": 0,
        "deaths_starvation": 0,
        "deaths_senescence": 0,
        "deaths_predation": 0,
        "deaths_disturbance": 0,
        "deaths_in_swamp": 0,
        "deaths_pathogen": 0,
        "deaths_thermal": 0,
        "hgt_events_today": 0,
        "bonds_formed_today": 0,
        "bonds_autotomy_today": 0,
        "action_blob_samples": 0,
        "sum_actions_abs": [0.0] * OUTPUT_DIM,
        "sum_actions_signed": [0.0] * OUTPUT_DIM,
        "active_outputs": [0] * OUTPUT_DIM,
    }


def _strip_coupling_from_snapshot(snap: Dict[str, Any]) -> None:
    """Replace ``snap['weights']`` with a copy lacking bulky 48x16 matrices (race-free for readers)."""
    w = snap.get("weights")
    if isinstance(w, dict) and ("coupling_matrix" in w or "coupling_matrix_abs" in w):
        w_new = dict(w)
        w_new.pop("coupling_matrix", None)
        w_new.pop("coupling_matrix_abs", None)
        snap["weights"] = w_new


def _climate_fields(
    cl: Optional[Dict[str, Any]],
    fallback_epoch: str = "",
    day: int = 0,
    days_per_year: int = 120,
    default_year_from_day: bool = False,
) -> Tuple[str, float, float, float, float]:
    """Extract canonical ``(epoch_name, year_number, global_temp_c, ice_fraction, volcanic_tau)``.

    Accepts both live ``ClimateState.to_dict()`` keys (``epoch_id``, ``global_mean_temp_c``,
    ``year``, ``dust_optical_depth``) and rolled-up climate keys (``epoch_name``,
    ``global_temp_c``, ``year_number``, ``volcanic_tau``).
    """
    c = cl if isinstance(cl, dict) else {}
    ep = c.get("epoch_id")
    if ep is None or ep == "":
        ep = c.get("epoch_name")
    epoch_name = str(ep if (ep is not None and ep != "") else fallback_epoch)

    raw_temp = c.get("global_mean_temp_c")
    if raw_temp is None:
        raw_temp = c.get("global_temp_c", 20.0)
    global_temp_c = float(raw_temp)

    raw_ice = c.get("ice_fraction", 0.0)
    ice_fraction = float(0.0 if raw_ice is None else raw_ice)

    raw_tau = c.get("dust_optical_depth")
    if raw_tau is None:
        raw_tau = c.get("volcanic_tau", 0.0)
    volcanic_tau = float(0.0 if raw_tau is None else raw_tau)

    raw_yr = c.get("year")
    if raw_yr is None:
        raw_yr = c.get("year_number")
    if raw_yr is None:
        year_number = (
            round(float(day) / float(max(1, days_per_year)), 2) if default_year_from_day else 0.0
        )
    else:
        year_number = float(raw_yr)
    return epoch_name, year_number, global_temp_c, ice_fraction, volcanic_tau


def _compact_rollup_bin(snaps: Sequence[Dict[str, Any]], resolution: str) -> Dict[str, Any]:
    """Aggregate a slice of daily snapshots into a lightweight century-scale rollup record."""
    if not snaps:
        return {}
    n = float(len(snaps))
    d_start = int(snaps[0].get("day", 0))
    d_end = int(snaps[-1].get("day", d_start))
    last = snaps[-1]

    def _mean(getter) -> float:
        return sum(float(getter(s)) for s in snaps) / n

    def _sum(getter) -> float:
        return sum(float(getter(s)) for s in snaps)

    def _oee(s: Dict[str, Any], k: str, default: float = 0.0) -> float:
        o = s.get("oee") or {}
        return float(o.get(k, default) or default)

    def _th(s: Dict[str, Any], k: str, default: float = 0.0) -> float:
        t = s.get("thermodynamics") or {}
        return float(t.get(k, default) or default)

    def _min(s: Dict[str, Any], k: str, default: float = 0.0) -> float:
        m = s.get("minerals") or {}
        return float(m.get(k, default) or default)

    def _clim(s: Dict[str, Any], k: str, default: float = 0.0) -> float:
        c = s.get("climate") or {}
        return float(c.get(k, default) or default)

    def _ec(s: Dict[str, Any], k: str, default: float = 0.0) -> float:
        e = s.get("ecology") or {}
        return float(e.get(k, default) or default)

    def _ix(s: Dict[str, Any], k: str, default: float = 0.0) -> float:
        ix = s.get("interactions") or {}
        return float(ix.get(k, default) or default)

    def _gen(s: Dict[str, Any], trait: str, field: str = "mean", default: float = 0.0) -> float:
        g = s.get("genetics") or {}
        sub = g.get(trait)
        if isinstance(sub, dict):
            return float(sub.get(field, default) or default)
        if field == "mean" and f"{trait}_mean" in g:
            return float(g.get(f"{trait}_mean", default) or default)
        return default

    def _gc(s: Dict[str, Any], guild: str) -> float:
        gc = (s.get("genetics") or {}).get("guild_counts") or {}
        return float(gc.get(guild, 0) or 0)

    def _w(s: Dict[str, Any], k: str, default: float = 0.0) -> float:
        w = s.get("weights") or {}
        return float(w.get(k, default) or default)

    def _dist_agg(trait: str, default: float = 0.0, decimals: int = 3) -> Dict[str, float]:
        return {
            "mean": round(_mean(lambda s: _gen(s, trait, "mean", default)), decimals),
            "std": round(_mean(lambda s: _gen(s, trait, "std", 0.0)), decimals),
            "p10": round(_mean(lambda s: _gen(s, trait, "p10", default)), decimals),
            "p50": round(_mean(lambda s: _gen(s, trait, "p50", default)), decimals),
            "p90": round(_mean(lambda s: _gen(s, trait, "p90", default)), decimals),
            "min": round(min(_gen(s, trait, "min", default) for s in snaps), decimals),
            "max": round(max(_gen(s, trait, "max", default) for s in snaps), decimals),
        }

    def _act_vec(field: str, decimals: int = 3) -> List[float]:
        out_v = [0.0] * OUTPUT_DIM
        cnt = 0
        for s in snaps:
            arr = (s.get("actions") or {}).get(field)
            if isinstance(arr, list) and len(arr) >= OUTPUT_DIM:
                for k in range(OUTPUT_DIM):
                    out_v[k] += float(arr[k])
                cnt += 1
        if cnt <= 0:
            return out_v
        inv_c = 1.0 / float(cnt)
        return [round(v * inv_c, decimals) for v in out_v]

    last_clim = last.get("climate") or {}
    last_ep, last_yr, _, _, _ = _climate_fields(last_clim, fallback_epoch=str(last.get("season_id", "")), day=d_end)
    clim_temps = [_climate_fields(s.get("climate"))[2] for s in snaps]
    clim_ices = [_climate_fields(s.get("climate"))[3] for s in snaps]
    clim_taus = [_climate_fields(s.get("climate"))[4] for s in snaps]
    speed_agg = _dist_agg("speed", 1.0, 3)
    sense_agg = _dist_agg("sense", 1.0, 3)
    size_agg = _dist_agg("size", 1.0, 3)
    basal_agg = _dist_agg("basal_cost", 0.06, 4)
    sys_min_mean = round(_mean(lambda s: _min(s, "system_mineral")), 4)
    max_gen_val = int(
        max(
            int(((s.get("genetics") or {}).get("generation") or {}).get("max", (s.get("genetics") or {}).get("max_gen", 1)))
            for s in snaps
        )
    )
    gen_mean_val = round(
        _mean(lambda s: float(((s.get("genetics") or {}).get("generation") or {}).get("mean", 1.0))),
        2,
    )
    return {
        "resolution": resolution,
        "day": d_end,
        "day_start": d_start,
        "day_end": d_end,
        "days_in_bin": len(snaps),
        "tick": int(last.get("tick", 0)),
        "season_id": last.get("season_id", ""),
        "season_label": last.get("season_label", ""),
        "epoch_name": last_ep,
        "population": round(_mean(lambda s: s.get("population", 0)), 1),
        "population_min": int(min(int(s.get("population", 0)) for s in snaps)),
        "population_max": int(max(int(s.get("population", 0)) for s in snaps)),
        "births": int(round(_sum(lambda s: s.get("births", 0)))),
        "deaths": int(round(_sum(lambda s: s.get("deaths", 0)))),
        "sexual_births": int(round(_sum(lambda s: s.get("sexual_births", 0)))),
        "clonal_births": int(round(_sum(lambda s: s.get("clonal_births", 0)))),
        "avg_reward": round(_mean(lambda s: s.get("avg_reward", 0.0)), 2),
        "thermodynamics": {
            "system_energy": round(_mean(lambda s: _th(s, "system_energy")), 2),
            "soil_energy": round(_mean(lambda s: _th(s, "soil_energy")), 2),
            "soil_nutrients_energy": round(_mean(lambda s: _th(s, "soil_nutrients_energy")), 2),
            "soil_humus_energy": round(_mean(lambda s: _th(s, "soil_humus_energy")), 2),
            "soil_detritus_energy": round(_mean(lambda s: _th(s, "soil_detritus_energy")), 2),
            "biomass_energy": round(_mean(lambda s: _th(s, "biomass_energy")), 2),
            "soil_chem_toxin_energy": round(_mean(lambda s: _th(s, "soil_chem_toxin_energy")), 2),
            "seed_bank_energy": round(_mean(lambda s: _th(s, "seed_bank_energy")), 2),
            "pathogens_energy": round(_mean(lambda s: _th(s, "pathogens_energy")), 2),
            "vascular_dissipation_energy": round(_mean(lambda s: _th(s, "vascular_dissipation_energy")), 4),
            "solar_absorbed": round(_th(last, "solar_absorbed"), 2),
            "metabolic_dissipation": round(_th(last, "metabolic_dissipation"), 2),
            "drift_error": float(max((_th(s, "drift_error") for s in snaps), key=abs, default=0.0)),
            "drift_error_exact": float(max((_th(s, "drift_error_exact", _th(s, "drift_error")) for s in snaps), key=abs, default=0.0)),
        },
        "minerals": {
            "system_mineral": sys_min_mean,
            "mineral_total": sys_min_mean,
            "soil_inorg_M": round(_mean(lambda s: _min(s, "soil_inorg_M")), 4),
            "soil_org_M": round(_mean(lambda s: _min(s, "soil_org_M")), 4),
            "rocks_M": round(_mean(lambda s: _min(s, "rocks_M")), 4),
            "foods_M": round(_mean(lambda s: _min(s, "foods_M")), 4),
            "seeds_M": round(_mean(lambda s: _min(s, "seeds_M")), 4),
            "blobs_M": round(_mean(lambda s: _min(s, "blobs_M")), 4),
            "pathogens_M": round(_mean(lambda s: _min(s, "pathogens_M")), 4),
            "mineral_drift": float(max((_min(s, "mineral_drift") for s in snaps), key=abs, default=0.0)),
        },
        "climate": {
            "epoch_id": last_ep,
            "epoch_name": last_ep,
            "global_mean_temp_c": round(sum(clim_temps) / n, 2),
            "global_temp_c": round(sum(clim_temps) / n, 2),
            "ice_fraction": round(sum(clim_ices) / n, 4),
            "dust_optical_depth": round(max(clim_taus, default=0.0), 4),
            "volcanic_tau": round(max(clim_taus, default=0.0), 4),
            "year_number": round(last_yr, 2),
        },
        "ecology": {
            "mean_soil_saturation": round(_mean(lambda s: _ec(s, "mean_soil_saturation")), 4),
            "mean_soil_humus": round(_mean(lambda s: _ec(s, "mean_soil_humus")), 4),
            "mean_soil_detritus": round(_mean(lambda s: _ec(s, "mean_soil_detritus")), 4),
            "climate_multiplier": round(_mean(lambda s: _ec(s, "climate_multiplier", 1.0)), 3),
            "wild_food_count": round(_mean(lambda s: _ec(s, "wild_food_count")), 1),
            "food_per_blob": round(_mean(lambda s: _ec(s, "food_per_blob")), 2),
            "sprouts_count": int(round(_mean(lambda s: _ec(s, "sprouts_count")))),
            "ripe_fruits_count": int(round(_mean(lambda s: _ec(s, "ripe_fruits_count")))),
            "carcasses_count": int(round(_mean(lambda s: _ec(s, "carcasses_count")))),
            "fungi_count": int(round(_mean(lambda s: _ec(s, "fungi_count")))),
            "stashes_count": int(round(_mean(lambda s: _ec(s, "stashes_count")))),
        },
        "interactions": {
            "foraged_count": int(round(_sum(lambda s: _ix(s, "foraged_count")))),
            "disgust_contacts": int(round(_sum(lambda s: _ix(s, "disgust_contacts")))),
            "trophallaxis_count": int(round(_sum(lambda s: _ix(s, "trophallaxis_count")))),
            "predation_bites": int(round(_sum(lambda s: _ix(s, "predation_bites")))),
            "foods_stashed": int(round(_sum(lambda s: _ix(s, "foods_stashed")))),
            "nests_built": int(round(_sum(lambda s: _ix(s, "nests_built")))),
            "rocks_mined": int(round(_sum(lambda s: _ix(s, "rocks_mined")))),
            "crowd_shoves": int(round(_sum(lambda s: _ix(s, "crowd_shoves")))),
            "births_sexual": int(round(_sum(lambda s: _ix(s, "births_sexual", float(s.get("sexual_births", 0)))))),
            "births_asexual": int(round(_sum(lambda s: _ix(s, "births_asexual", float(s.get("clonal_births", 0)))))),
            "deaths_starvation": int(round(_sum(lambda s: _ix(s, "deaths_starvation")))),
            "deaths_senescence": int(round(_sum(lambda s: _ix(s, "deaths_senescence")))),
            "deaths_predation": int(round(_sum(lambda s: _ix(s, "deaths_predation")))),
            "deaths_disturbance": int(round(_sum(lambda s: _ix(s, "deaths_disturbance")))),
            "deaths_in_swamp": int(round(_sum(lambda s: _ix(s, "deaths_in_swamp")))),
            "deaths_pathogen": int(round(_sum(lambda s: _ix(s, "deaths_pathogen")))),
            "deaths_thermal": int(round(_sum(lambda s: _ix(s, "deaths_thermal")))),
            "hgt_events_today": int(round(_sum(lambda s: _ix(s, "hgt_events_today")))),
            "bonds_formed_today": int(round(_sum(lambda s: _ix(s, "bonds_formed_today")))),
            "bonds_autotomy_today": int(round(_sum(lambda s: _ix(s, "bonds_autotomy_today")))),
        },
        "actions": {
            "mean_abs": _act_vec("mean_abs", 3),
            "mean_signed": _act_vec("mean_signed", 3),
            "active_pct": _act_vec("active_pct", 1),
        },
        "genetics": {
            "speed_mean": speed_agg["mean"],
            "sense_mean": sense_agg["mean"],
            "size_mean": size_agg["mean"],
            "speed": speed_agg,
            "sense": sense_agg,
            "size": size_agg,
            "basal_cost": basal_agg,
            "enz_flora": _dist_agg("enz_flora", 0.42, 3),
            "enz_carrion": _dist_agg("enz_carrion", 0.29, 3),
            "enz_fungus": _dist_agg("enz_fungus", 0.29, 3),
            "guild_counts": {
                "herbivore": int(round(_mean(lambda s: _gc(s, "herbivore")))),
                "scavenger": int(round(_mean(lambda s: _gc(s, "scavenger")))),
                "saprophyte": int(round(_mean(lambda s: _gc(s, "saprophyte")))),
                "generalist": int(round(_mean(lambda s: _gc(s, "generalist")))),
            },
            "guild_entropy": round(_mean(lambda s: float((s.get("genetics") or {}).get("guild_entropy", 0.0))), 4),
            "generation": {"mean": gen_mean_val, "max": max_gen_val, "min": 1},
            "max_gen": max_gen_val,
        },
        "weights": {
            "weight_l2_norm": round(_mean(lambda s: _w(s, "weight_l2_norm")), 3),
            "weight_drift_day1": round(_mean(lambda s: _w(s, "weight_drift_day1")), 3),
            "weight_velocity_daily": round(_mean(lambda s: _w(s, "weight_velocity_daily")), 4),
            "brain_diversity_std": round(_mean(lambda s: _w(s, "brain_diversity_std")), 4),
            "baldwin_divergence_l2": round(_mean(lambda s: _w(s, "baldwin_divergence_l2")), 4),
        },
        "oee": {
            "novelty_rel": round(_mean(lambda s: _oee(s, "novelty_rel")), 4),
            "milestone_novelty": round(_mean(lambda s: _oee(s, "milestone_novelty")), 4),
            "niches": round(_mean(lambda s: _oee(s, "niches")), 1),
            "shannon": round(_mean(lambda s: _oee(s, "shannon")), 4),
            "guild_entropy": round(_mean(lambda s: _oee(s, "guild_entropy")), 4),
            "new_components": round(_mean(lambda s: _oee(s, "new_components")), 2),
            "null_new_components": round(_mean(lambda s: _oee(s, "null_new_components")), 2),
            "active_components": round(_mean(lambda s: _oee(s, "active_components")), 1),
            "bedau_class": int(last.get("oee", {}).get("bedau_class", 1)),
            "total_unique_components": int(last.get("oee", {}).get("total_unique_components", 0)),
            "modes_change": round(_mean(lambda s: _oee(s, "modes_change")), 4),
            "modes_novelty": round(_mean(lambda s: _oee(s, "modes_novelty")), 4),
            "modes_complexity": round(_mean(lambda s: _oee(s, "modes_complexity")), 4),
            "modes_ecology": round(_mean(lambda s: _oee(s, "modes_ecology")), 4),
            "spectral_modularity_q": round(_mean(lambda s: _oee(s, "spectral_modularity_q")), 4),
            "mrca_depth_days": round(_oee(last, "mrca_depth_days"), 2),
            "mrca_depth_gens": round(_oee(last, "mrca_depth_gens"), 2),
            "phylo_richness": int(round(_mean(lambda s: _oee(s, "phylo_richness")))),
            "mean_patristic_dist": round(_mean(lambda s: _oee(s, "mean_patristic_dist")), 2),
            "speciation_rate": round(_mean(lambda s: _oee(s, "speciation_rate")), 4),
            "extinction_rate": round(_mean(lambda s: _oee(s, "extinction_rate")), 4),
            "mean_active_neurons": round(_mean(lambda s: _oee(s, "mean_active_neurons")), 2),
            "max_active_neurons": int(max(int(_oee(s, "max_active_neurons")) for s in snaps)),
            "mean_active_synapses": round(_mean(lambda s: _oee(s, "mean_active_synapses")), 1),
            "mean_active_recurrent": round(_mean(lambda s: _oee(s, "mean_active_recurrent")), 2),
            "mti": round(_mean(lambda s: _oee(s, "mti")), 4),
            "dol_r2": round(_mean(lambda s: _oee(s, "dol_r2")), 4),
            "sei": round(_mean(lambda s: _oee(s, "sei")), 4),
            "cir": round(_mean(lambda s: _oee(s, "cir")), 4),
            "v_rq": round(_mean(lambda s: _oee(s, "v_rq")), 4),
            "v_rq_flora": round(_mean(lambda s: _oee(s, "v_rq_flora")), 4),
            "v_rq_path": round(_mean(lambda s: _oee(s, "v_rq_path")), 4),
            "nci": round(_mean(lambda s: _oee(s, "nci")), 4),
            "infected_fraction": round(_mean(lambda s: _oee(s, "infected_fraction")), 4),
            "multicell_colonies": int(round(_mean(lambda s: _oee(s, "multicell_colonies")))),
            "max_colony_size": int(max(int(_oee(s, "max_colony_size", 1)) for s in snaps)),
        },
    }


def _decimate_records(records: Sequence[Dict[str, Any]], max_points: int) -> List[Dict[str, Any]]:
    """Uniformly decimate a chronological list to ``<= max_points`` preserving first & last entries."""
    n = len(records)
    cap = max(2, int(max_points))
    if n <= cap:
        return list(records)
    idx = np.linspace(0, n - 1, cap, dtype=np.int64)
    seen: set[int] = set()
    out: List[Dict[str, Any]] = []
    for i in idx.tolist():
        if i not in seen:
            seen.add(i)
            out.append(records[i])
    return out


class SimulationTelemetryLogger:
    """Multi-resolution telemetry aggregator powering `/analyse` across century-scale runs."""

    def __init__(
        self,
        persist_to_disk: bool = True,
        *,
        daily_ring_cap: int = DAILY_RING_CAP,
        coupling_stride_days: int = 10,
        coupling_snapshot_cap: int = COUPLING_SNAPSHOT_CAP,
        decadal_bin_days: int = 10,
        days_per_year: int = 120,
        gzip_jsonl: bool = False,
        max_jsonl_bytes: int = DEFAULT_JSONL_MAX_BYTES,
        max_jsonl_rotations: int = DEFAULT_JSONL_ROTATIONS,
        log_path: Optional[Path] = None,
    ) -> None:
        self.persist_to_disk = persist_to_disk
        self.daily_ring_cap: int = max(16, int(daily_ring_cap))
        self.coupling_stride_days: int = max(1, int(coupling_stride_days))
        self.coupling_snapshot_cap: int = max(8, int(coupling_snapshot_cap))
        self.decadal_bin_days: int = max(2, int(decadal_bin_days))
        self.days_per_year: int = max(16, int(days_per_year))
        self.gzip_jsonl: bool = bool(gzip_jsonl)
        self.max_jsonl_bytes: int = int(max_jsonl_bytes)
        self.max_jsonl_rotations: int = int(max_jsonl_rotations)
        self._custom_log_path: Optional[Path] = Path(log_path) if log_path is not None else None

        self.session_id: int = 1
        self.daily_ring: List[Dict[str, Any]] = []
        self.decadal_rollups: List[Dict[str, Any]] = []
        self.annual_rollups: List[Dict[str, Any]] = []
        self.coupling_snapshots: List[Dict[str, Any]] = []
        self.collapse_logs: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.disturbance_logs: List[Dict[str, Any]] = []
        self.daily_counters: Dict[str, Any] = _empty_daily_counters()
        self._act_sum_abs: np.ndarray = np.zeros(OUTPUT_DIM, dtype=np.float64)
        self._act_sum_signed: np.ndarray = np.zeros(OUTPUT_DIM, dtype=np.float64)
        self._act_active_cnt: np.ndarray = np.zeros(OUTPUT_DIM, dtype=np.int64)
        self._act_samples_buf: int = 0

        self._decadal_acc: List[Dict[str, Any]] = []
        self._annual_acc: List[Dict[str, Any]] = []
        self._total_days_recorded: int = 0

        self._initial_mean_flat: Optional[np.ndarray] = None
        self._prev_mean_flat: Optional[np.ndarray] = None
        self._initial_coupling_matrix: Optional[List[List[float]]] = None
        self._initial_coupling_matrix_abs: Optional[List[List[float]]] = None
        self._last_coupling_matrix: Optional[List[List[float]]] = None
        self._last_coupling_matrix_abs: Optional[List[List[float]]] = None
        self._last_pathways: Dict[str, float] = {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS}
        self._last_pathway_signed: Dict[str, float] = {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS}
        self._last_coupling_day: int = -(10 ** 9)

        self._peak_population: int = 0
        self._peak_pop_day: int = 1
        self._recent_window_peak: int = 0
        self._recent_window_peak_day: int = 1
        self._last_collapse_day: int = 0
        self._next_collapse_id: int = 1

    # ------------------------------------------------------------------ backward-compatible properties
    @property
    def daily_logs(self) -> List[Dict[str, Any]]:
        """Live 365-day daily ring (drop-in alias for v4 ``daily_logs``)."""
        return self.daily_ring

    @daily_logs.setter
    def daily_logs(self, value: List[Dict[str, Any]]) -> None:
        self.daily_ring = list(value)[-self.daily_ring_cap :]

    @property
    def annual_chronicle(self) -> List[Dict[str, Any]]:
        """Spec §3.9 alias for ``annual_rollups``."""
        return self.annual_rollups

    def _jsonl_path(self) -> Path:
        if getattr(self, "_custom_log_path", None) is not None:
            return Path(self._custom_log_path)  # type: ignore[arg-type]
        return LOG_DIR / ("latest_telemetry.jsonl.gz" if self.gzip_jsonl else "latest_telemetry.jsonl")

    def strip_historical_coupling(self) -> None:
        """Strip 48x16 coupling matrices from every entry in ``daily_ring[:-1]`` (keeps latest intact)."""
        if len(self.daily_ring) > 1:
            for old_snap in self.daily_ring[:-1]:
                _strip_coupling_from_snapshot(old_snap)

    def __getstate__(self) -> Dict[str, Any]:
        self._flush_action_buffers_to_counters()
        self.strip_historical_coupling()
        st = dict(self.__dict__)
        st.pop("daily_logs", None)
        return st

    def __setstate__(self, state: Dict[str, Any]) -> None:
        st = dict(state)
        legacy_logs = st.pop("daily_logs", None)
        self.__dict__.update(st)
        if not hasattr(self, "daily_ring_cap"):
            self.daily_ring_cap = DAILY_RING_CAP
        if not hasattr(self, "coupling_stride_days"):
            self.coupling_stride_days = 10
        if not hasattr(self, "coupling_snapshot_cap"):
            self.coupling_snapshot_cap = COUPLING_SNAPSHOT_CAP
        if not hasattr(self, "decadal_bin_days"):
            self.decadal_bin_days = 10
        if not hasattr(self, "days_per_year"):
            self.days_per_year = 120
        if not hasattr(self, "gzip_jsonl"):
            self.gzip_jsonl = False
        if not hasattr(self, "max_jsonl_bytes"):
            self.max_jsonl_bytes = DEFAULT_JSONL_MAX_BYTES
        if not hasattr(self, "max_jsonl_rotations"):
            self.max_jsonl_rotations = DEFAULT_JSONL_ROTATIONS
        if not hasattr(self, "daily_ring"):
            self.daily_ring = list(legacy_logs)[-self.daily_ring_cap :] if legacy_logs else []
            self.strip_historical_coupling()
        if not hasattr(self, "decadal_rollups"):
            self.decadal_rollups = []
        if not hasattr(self, "annual_rollups"):
            self.annual_rollups = []
        if not hasattr(self, "coupling_snapshots"):
            self.coupling_snapshots = []
        if not hasattr(self, "_decadal_acc"):
            self._decadal_acc = []
        if not hasattr(self, "_annual_acc"):
            self._annual_acc = []
        if not hasattr(self, "_total_days_recorded"):
            self._total_days_recorded = len(self.daily_ring)
        if not hasattr(self, "_custom_log_path"):
            self._custom_log_path = None
        if not hasattr(self, "_next_collapse_id"):
            max_cid = max((int(c.get("id", 0)) for c in getattr(self, "collapse_logs", [])), default=0)
            self._next_collapse_id = max(len(getattr(self, "collapse_logs", [])) + 1, max_cid + 1)
        if not hasattr(self, "_last_coupling_matrix"):
            self._last_coupling_matrix = None
            self._last_coupling_matrix_abs = None
            self._last_pathways = {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS}
            self._last_pathway_signed = {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS}
            self._last_coupling_day = -(10 ** 9)
        # Ensure daily_counters has current OUTPUT_DIM (16) slots
        c = getattr(self, "daily_counters", None)
        if not isinstance(c, dict) or len(c.get("sum_actions_abs", [])) != OUTPUT_DIM:
            self.daily_counters = _empty_daily_counters()
        if not hasattr(self, "_act_sum_abs") or len(self._act_sum_abs) != OUTPUT_DIM:
            self._act_sum_abs = np.zeros(OUTPUT_DIM, dtype=np.float64)
            self._act_sum_signed = np.zeros(OUTPUT_DIM, dtype=np.float64)
            self._act_active_cnt = np.zeros(OUTPUT_DIM, dtype=np.int64)
            self._act_samples_buf = 0

    def _reset_action_buffers(self) -> None:
        self._act_sum_abs.fill(0.0)
        self._act_sum_signed.fill(0.0)
        self._act_active_cnt.fill(0)
        self._act_samples_buf = 0

    def _snapshot_live_today_counters(self) -> Dict[str, Any]:
        """Return a non-mutating snapshot of `daily_counters` including buffered action sums."""
        c = self.daily_counters
        snap = dict(c)
        if self._act_samples_buf <= 0:
            return snap
        snap["action_blob_samples"] = int(c.get("action_blob_samples", 0)) + int(self._act_samples_buf)
        s_abs = list(c.get("sum_actions_abs", []))
        s_sig = list(c.get("sum_actions_signed", []))
        s_act = list(c.get("active_outputs", []))
        for k in range(min(OUTPUT_DIM, len(s_abs), len(s_sig), len(s_act))):
            s_abs[k] = float(s_abs[k]) + float(self._act_sum_abs[k])
            s_sig[k] = float(s_sig[k]) + float(self._act_sum_signed[k])
            s_act[k] = int(s_act[k]) + int(self._act_active_cnt[k])
        snap["sum_actions_abs"] = s_abs
        snap["sum_actions_signed"] = s_sig
        snap["active_outputs"] = s_act
        return snap

    def _flush_action_buffers_to_counters(self) -> None:
        """Fold buffered Numba action reductions into ``daily_counters`` in O(16) and clear buffers."""
        if self._act_samples_buf <= 0:
            return
        c = self.daily_counters
        c["action_blob_samples"] += self._act_samples_buf
        s_abs = c["sum_actions_abs"]
        s_sig = c["sum_actions_signed"]
        s_act = c["active_outputs"]
        for k in range(OUTPUT_DIM):
            s_abs[k] += float(self._act_sum_abs[k])
            s_sig[k] += float(self._act_sum_signed[k])
            s_act[k] += int(self._act_active_cnt[k])
        self._reset_action_buffers()

    def reset(self, world: "SimulationWorld") -> None:
        self.session_id += 1
        self.daily_ring.clear()
        self.decadal_rollups.clear()
        self.annual_rollups.clear()
        self.coupling_snapshots.clear()
        self.collapse_logs.clear()
        self.events.clear()
        self.disturbance_logs.clear()
        self._decadal_acc.clear()
        self._annual_acc.clear()
        self._total_days_recorded = 0
        self.daily_counters = _empty_daily_counters()
        self._reset_action_buffers()

        wcfg = getattr(world, "world_cfg", None)
        if wcfg is not None:
            dpy = int(getattr(wcfg, "days_per_year", 0) or 0)
            if dpy >= 16:
                self.days_per_year = dpy

        self._initial_mean_flat = None
        self._prev_mean_flat = None
        self._initial_coupling_matrix = None
        self._initial_coupling_matrix_abs = None
        self._last_coupling_matrix = None
        self._last_coupling_matrix_abs = None
        self._last_pathways = {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS}
        self._last_pathway_signed = {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS}
        self._last_coupling_day = -(10 ** 9)

        pop = sum(1 for b in world.blobs if b.alive)
        self._peak_population = pop
        self._peak_pop_day = world.day_number
        self._recent_window_peak = pop
        self._recent_window_peak_day = world.day_number
        self._last_collapse_day = 0
        self._next_collapse_id = 1

        if self.persist_to_disk:
            _enqueue_disk_op(
                "reset",
                self._jsonl_path(),
                b"",
                max_bytes=self.max_jsonl_bytes,
                max_rotations=self.max_jsonl_rotations,
                use_gzip=self.gzip_jsonl,
            )

    def log_event(
        self,
        day: int,
        tick: int,
        kind: str,
        message: str,
        severity: str = "info",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.events.append(
            {
                "day": int(day),
                "tick": int(tick),
                "kind": str(kind),
                "severity": str(severity),
                "message": str(message),
                "metrics": metrics or {},
            }
        )
        if len(self.events) > EVENTS_LOG_CAP:
            self.events = self.events[-EVENTS_LOG_CAP:]

    def record_step_actions_fast(self, n: int, actions_batch: np.ndarray, dt: int) -> None:
        """Zero-allocation compiled action telemetry accumulation (called every step/cadence from world.py)."""
        if n <= 0 or dt <= 0 or actions_batch.shape[1] == 0:
            return
        cols = min(OUTPUT_DIM, int(actions_batch.shape[1]))
        record_step_actions_numba(
            actions_batch,
            int(n),
            cols,
            self._act_sum_abs,
            self._act_sum_signed,
            self._act_active_cnt,
        )
        self._act_samples_buf += int(n)

    def record_step_actions(self, living_blobs: List["Blob"], actions_batch: np.ndarray, dt: int) -> None:
        n = len(living_blobs)
        if n == 0 or dt <= 0 or actions_batch.shape[1] == 0:
            return
        self.record_step_actions_fast(n, actions_batch, dt)
        self._flush_action_buffers_to_counters()

    def on_rock_collision(self, count: int = 1) -> None:
        self.daily_counters["rock_collisions"] += int(count)

    def on_food_foraged(self, blob: "Blob", food: "FoodItem", consumed: float) -> None:
        _ = blob
        c = self.daily_counters
        c["foraged_count"] += 1
        if getattr(food, "golden", False):
            c["foraged_golden_count"] += 1
        c["foraged_food_units"] += float(consumed)
        fbk = c.get("foraged_by_kind")
        if fbk is not None:
            k = getattr(food, "kind", "fruit")
            fbk[k] = fbk.get(k, 0) + 1

    def on_trophallaxis(
        self,
        donor: "Blob",
        receiver: "Blob",
        energy_given: float,
        energy_gained: float,
        kinship: float,
    ) -> None:
        c = self.daily_counters
        c["trophallaxis_count"] += 1
        c["trophallaxis_energy_given"] += float(energy_given)
        c["trophallaxis_energy_gained"] += float(energy_gained)
        c["trophallaxis_kinship_sum"] += float(kinship)
        dg = getattr(donor, "genes", None)
        rg = getattr(receiver, "genes", None)
        if dg is not None and rg is not None:
            g_d = dg.guild_name() if callable(getattr(dg, "guild_name", None)) else "generalist"
            g_r = rg.guild_name() if callable(getattr(rg, "guild_name", None)) else "generalist"
            if g_d == g_r:
                c["trophallaxis_same_guild"] = c.get("trophallaxis_same_guild", 0) + 1

    def on_predation_bite(
        self,
        attacker: "Blob",
        defender: "Blob",
        dmg: float,
        gained: float,
        has_cover: bool,
    ) -> None:
        c = self.daily_counters
        c["predation_bites"] += 1
        c["predation_dmg_total"] += float(dmg)
        c["predation_energy_gained"] += float(gained)
        if has_cover:
            c["predation_cover_hits"] += 1
        ag = getattr(attacker, "genes", None)
        dg = getattr(defender, "genes", None)
        if ag is not None and dg is not None:
            g_a = ag.guild_name() if callable(getattr(ag, "guild_name", None)) else "generalist"
            g_d = dg.guild_name() if callable(getattr(dg, "guild_name", None)) else "generalist"
            by_guild = c.setdefault("predation_by_guild", {})
            by_guild[g_a] = by_guild.get(g_a, 0) + 1
            if g_a != g_d:
                c["predation_cross_guild"] = c.get("predation_cross_guild", 0) + 1

    def on_food_stashed(self, blob: "Blob", amount: float) -> None:
        _ = blob
        c = self.daily_counters
        c["foods_stashed"] += 1
        c["stashed_food_units"] += float(amount)

    def on_nest_built(self, blob: "Blob") -> None:
        _ = blob
        self.daily_counters["nests_built"] += 1

    def on_rock_mined(
        self,
        blob: "Blob",
        stored_energy: float,
        gate_kind: str = "",
        *,
        vein_depleted: bool = False,
        day: int = 0,
        tick: int = 0,
    ) -> None:
        """Aggregate mining into daily counters without per-hit event spam (Audit Bug #3 fix)."""
        _ = blob
        c = self.daily_counters
        c["rocks_mined"] += 1
        kind_low = str(gate_kind).lower()
        if kind_low == "nest" or (kind_low == "" and 0.0 < float(stored_energy) <= 16.0):
            c["nest_rocks_mined"] += 1
        else:
            c["natural_rocks_mined"] += 1
        if vein_depleted:
            c["rock_veins_depleted"] = c.get("rock_veins_depleted", 0) + 1
            if day > 0:
                self.log_event(
                    day=day,
                    tick=tick,
                    kind="disturbance",
                    severity="info",
                    message=f"Felsader erschöpft an Tag {day} ({kind_low or 'natural'}).",
                    metrics={"gate_kind": kind_low or "natural"},
                )

    def on_crowd_shove(self, count: int) -> None:
        self.daily_counters["crowd_shoves"] += int(count)

    def on_hgt_event(self, day: int, tick: int, module_name: str, count: int = 1) -> None:
        self.daily_counters["hgt_events_today"] = self.daily_counters.get("hgt_events_today", 0) + int(count)
        self.log_event(
            day=day,
            tick=tick,
            kind="hgt_event",
            severity="info",
            message=f"Horizontaler Gentransfer (HGT): Modul '{module_name}' übertragen.",
            metrics={"module": module_name, "count": int(count)},
        )

    def on_birth(self, parent: "Blob", partner: Optional["Blob"], child: "Blob") -> None:
        _ = (parent, child)
        c = self.daily_counters
        if partner is not None:
            c["births_sexual"] += 1
        else:
            c["births_asexual"] += 1

    def on_blob_death(self, world: "SimulationWorld", blob: "Blob", reason: str) -> None:
        _ = world
        c = self.daily_counters
        r_low = str(reason).lower()
        if "präd" in r_low or "pred" in r_low or "biss" in r_low:
            c["deaths_predation"] += 1
        elif "katastroph" in r_low or "disturb" in r_low:
            c["deaths_disturbance"] += 1
        elif "senesc" in r_low or "alter" in r_low:
            c["deaths_senescence"] += 1
        elif "pathog" in r_low or "infekt" in r_low or "seuch" in r_low:
            c["deaths_pathogen"] = c.get("deaths_pathogen", 0) + 1
        elif "therm" in r_low or "hitze" in r_low or "frost" in r_low or "kälte" in r_low:
            c["deaths_thermal"] = c.get("deaths_thermal", 0) + 1
        else:
            c["deaths_starvation"] += 1
        if getattr(blob, "in_swamp", False):
            c["deaths_in_swamp"] += 1

    def on_disturbance(
        self, day: int, tick: int, cx: float, cy: float, radius: float, lost_units: float, lost_pct: float = 0.0
    ) -> None:
        c = self.daily_counters
        c["disturbances_today"] += 1
        c["disturbance_units_lost"] += float(lost_units)
        self.disturbance_logs.append(
            {
                "day": int(day),
                "tick": int(tick),
                "x": round(float(cx), 1),
                "y": round(float(cy), 1),
                "radius": round(float(radius), 1),
                "lost_units": round(float(lost_units), 2),
                "lost_pct": round(float(lost_pct), 2),
                "lost_energy": round(float(lost_units) * ENERGY_PER_FOOD, 1),
            }
        )
        if len(self.disturbance_logs) > DISTURBANCE_LOG_CAP:
            self.disturbance_logs = self.disturbance_logs[-DISTURBANCE_LOG_CAP:]

    def on_extinction(self, day: int, tick: int, seeded_count: int) -> None:
        self.daily_counters["extinctions_today"] += 1
        self.log_event(
            day=day,
            tick=tick,
            kind="mass_extinction",
            severity="danger",
            message=f"Totales Aussterben an Tag {day} → Abiogenese säte {seeded_count} Gen-1 Zufalls-Blobs.",
            metrics={"seeded": seeded_count},
        )

    # ------------------------------------------------------------------ Genetics & Neuro-Cortex Analysis
    def _compute_genetic_stats(self, living: List["Blob"]) -> Dict[str, Any]:
        n = len(living)
        if n == 0:
            empty_g = {"mean": 1.0, "std": 0.0, "p10": 1.0, "p50": 1.0, "p90": 1.0, "min": 1.0, "max": 1.0}
            return {
                "speed": dict(empty_g),
                "sense": dict(empty_g),
                "size": dict(empty_g),
                "metabolism": {"mean": 1.0, "std": 0.0},
                "basal_cost": {"mean": 0.06, "std": 0.0, "p10": 0.06, "p50": 0.06, "p90": 0.06, "min": 0.06, "max": 0.06},
                "generation": {"mean": 1.0, "max": 1, "min": 1},
                "age_days": {"mean": 0.0, "max": 0, "p90": 0.0},
                "drive_energy": dict(empty_g),
                "drive_pain": dict(empty_g),
                "drive_social": {"mean": 0.3, "std": 0.0, "p10": 0.3, "p50": 0.3, "p90": 0.3, "min": 0.3, "max": 0.3},
                "plasticity_lr": dict(empty_g),
                "sigma_mut": {"mean": 0.05, "std": 0.0, "p10": 0.05, "p50": 0.05, "p90": 0.05, "min": 0.05, "max": 0.05},
                "enz_flora": {"mean": 0.42, "std": 0.0, "p10": 0.42, "p50": 0.42, "p90": 0.42, "min": 0.42, "max": 0.42},
                "enz_carrion": {"mean": 0.29, "std": 0.0, "p10": 0.29, "p50": 0.29, "p90": 0.29, "min": 0.29, "max": 0.29},
                "enz_fungus": {"mean": 0.29, "std": 0.0, "p10": 0.29, "p50": 0.29, "p90": 0.29, "min": 0.29, "max": 0.29},
                "guild_counts": {"herbivore": 0, "scavenger": 0, "saprophyte": 0, "generalist": 0},
                "guild_entropy": 0.0,
            }

        step = max(1, n // 512)
        sampled = living[::step]
        m = len(sampled)

        def _dist(arr: np.ndarray, decimals: int = 3) -> Dict[str, float]:
            p10, p50, p90 = np.percentile(arr, [10, 50, 90])
            return {
                "mean": round(float(np.mean(arr)), decimals),
                "std": round(float(np.std(arr)), decimals),
                "p10": round(float(p10), decimals),
                "p50": round(float(p50), decimals),
                "p90": round(float(p90), decimals),
                "min": round(float(np.min(arr)), decimals),
                "max": round(float(np.max(arr)), decimals),
            }

        speeds = np.fromiter((b.genes.speed for b in sampled), dtype=np.float32, count=m)
        senses = np.fromiter((b.genes.sense for b in sampled), dtype=np.float32, count=m)
        sizes = np.fromiter((b.genes.size for b in sampled), dtype=np.float32, count=m)
        metabs = np.fromiter((b.genes.metabolism for b in sampled), dtype=np.float32, count=m)
        costs = np.fromiter((b.genes._basal_cost for b in sampled), dtype=np.float32, count=m)
        gens = np.fromiter((b.generation for b in sampled), dtype=np.int32, count=m)
        ages = np.fromiter((b.age_days for b in sampled), dtype=np.int32, count=m)
        drive_e = np.fromiter((b.genes.drive_energy for b in sampled), dtype=np.float32, count=m)
        drive_p = np.fromiter((b.genes.drive_pain for b in sampled), dtype=np.float32, count=m)
        drive_s = np.fromiter((b.genes.drive_social for b in sampled), dtype=np.float32, count=m)
        plas_lr = np.fromiter((b.genes.plasticity_lr for b in sampled), dtype=np.float32, count=m)
        sig_mut = np.fromiter((b.genes.sigma_mut for b in sampled), dtype=np.float32, count=m)
        enz_f = np.fromiter((b.genes.enz_flora for b in sampled), dtype=np.float32, count=m)
        enz_c = np.fromiter((b.genes.enz_carrion for b in sampled), dtype=np.float32, count=m)
        enz_m = np.fromiter((b.genes.enz_fungus for b in sampled), dtype=np.float32, count=m)
        guild_counts = {"herbivore": 0, "scavenger": 0, "saprophyte": 0, "generalist": 0}
        for b in living:
            gname = b.genes.guild_name()
            guild_counts[gname] = guild_counts.get(gname, 0) + 1
        active_guilds = [cnt for cnt in guild_counts.values() if cnt > 0]
        if len(active_guilds) <= 1 or n <= 0:
            guild_entropy = 0.0
        else:
            inv_n = 1.0 / float(n)
            guild_entropy = round(
                max(0.0, -sum((cnt * inv_n) * math.log(cnt * inv_n) for cnt in active_guilds)),
                4,
            )

        return {
            "speed": _dist(speeds, 3),
            "sense": _dist(senses, 3),
            "size": _dist(sizes, 3),
            "metabolism": {"mean": round(float(np.mean(metabs)), 3), "std": round(float(np.std(metabs)), 3)},
            "basal_cost": _dist(costs, 4),
            "generation": {"mean": round(float(np.mean(gens)), 2), "max": int(np.max(gens)), "min": int(np.min(gens))},
            "age_days": {"mean": round(float(np.mean(ages)), 2), "max": int(np.max(ages)), "p90": round(float(np.percentile(ages, 90)), 1)},
            "drive_energy": _dist(drive_e, 3),
            "drive_pain": _dist(drive_p, 3),
            "drive_social": _dist(drive_s, 3),
            "plasticity_lr": _dist(plas_lr, 3),
            "sigma_mut": _dist(sig_mut, 4),
            "enz_flora": _dist(enz_f, 3),
            "enz_carrion": _dist(enz_c, 3),
            "enz_fungus": _dist(enz_m, 3),
            "guild_counts": guild_counts,
            "guild_entropy": guild_entropy,
        }

    def _record_coupling_snapshot(
        self,
        day: int,
        tick: int,
        coupling_matrix: List[List[float]],
        coupling_matrix_abs: List[List[float]],
        pathways: Dict[str, float],
        pathway_signed: Dict[str, float],
    ) -> None:
        entry = {
            "day": int(day),
            "tick": int(tick),
            "coupling_matrix": coupling_matrix,
            "coupling_matrix_abs": coupling_matrix_abs,
            "pathways": dict(pathways),
            "pathway_signed": dict(pathway_signed),
        }
        if self.coupling_snapshots and self.coupling_snapshots[-1]["day"] == int(day):
            self.coupling_snapshots[-1] = entry
        else:
            self.coupling_snapshots.append(entry)
        if len(self.coupling_snapshots) > self.coupling_snapshot_cap:
            # Always preserve Day 1 anchor + evenly spaced historical keyframes + newest tail
            first = self.coupling_snapshots[0]
            rest = self.coupling_snapshots[1:]
            keep_n = self.coupling_snapshot_cap - 1
            idx = np.linspace(0, len(rest) - 1, keep_n, dtype=np.int64)
            self.coupling_snapshots = [first] + [rest[i] for i in idx.tolist()]

    def _compute_neural_weight_stats(
        self,
        living: List["Blob"],
        obs_ref: Optional[np.ndarray] = None,
        *,
        force_coupling: bool = True,
        day: int = 0,
        tick: int = 0,
    ) -> Dict[str, Any]:
        n = len(living)
        n_in = len(INPUT_LABELS)
        n_out = len(OUTPUT_LABELS)
        if n == 0:
            return {
                "weight_l2_norm": 0.0,
                "weight_mean_abs": 0.0,
                "weight_max_abs": 0.0,
                "saturation_pct": 0.0,
                "brain_diversity_std": 0.0,
                "weight_drift_day1": 0.0,
                "weight_velocity_daily": 0.0,
                "baldwin_divergence_l2": 0.0,
                "baldwin_enabled": False,
                "layers": [],
                "pathways": {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS},
                "pathway_signed": {p["id"]: 0.0 for p in PATHWAY_DEFINITIONS},
                "coupling_matrix": [[0.0] * n_out for _ in range(n_in)],
                "coupling_matrix_abs": [[0.0] * n_out for _ in range(n_in)],
            }

        step = max(1, n // 64)
        sampled = living[::step]
        n_samp = len(sampled)

        seen_pools: set[int] = set()
        for b in sampled:
            pool = getattr(b.brain, "_pool_ref", None)
            if pool is not None:
                pid = id(pool)
                if pid not in seen_pools:
                    seen_pools.add(pid)
                    if getattr(pool, "_has_pending_w_updates", False) or getattr(pool, "_abcd_ptr", 0) > 0:
                        if hasattr(pool, "flush_all"):
                            pool.flush_all()
                        else:
                            pool.flush_weights()

        shape_sigs = [tuple(w.shape for w in b.brain.weights) for b in sampled]
        modal_sig, modal_cnt = Counter(shape_sigs).most_common(1)[0]
        base_shapes = list(modal_sig)
        num_layers = len(base_shapes)
        if modal_cnt < n_samp:
            # Group strictly on the true modal architecture across sampled brains
            sampled = [b for b, sig in zip(sampled, shape_sigs, strict=False) if sig == modal_sig]
            n_samp = len(sampled)

        baldwin_enabled = bool(sampled[0].brain.config.baldwin_plasticity and sampled[0].brain.innate_weights)
        all_uniform_innate = baldwin_enabled and all(
            b.brain.innate_weights
            and len(b.brain.innate_weights) == num_layers
            and all(b.brain.innate_weights[layer_idx].shape == base_shapes[layer_idx] for layer_idx in range(num_layers))
            for b in sampled
        )
        baldwin_sq = np.zeros(n_samp, dtype=np.float64) if all_uniform_innate else None

        layer_stats: List[Dict[str, Any]] = []
        flat_means: List[np.ndarray] = []
        diversity_stds: List[float] = []
        total_params = 0
        saturated_count = 0
        sum_abs_all = 0.0
        max_abs_all = 0.0
        sum_sq_norm = 0.0

        # Fast pool-direct compiled weight stats path (zero 3D np.stack copies!)
        first_pool = getattr(sampled[0].brain, "_pool_ref", None)
        use_pool_fast = (
            first_pool is not None
            and hasattr(first_pool, "_W_cap")
            and hasattr(first_pool, "_B_cap")
            and len(first_pool._W_cap) == num_layers
        )
        pool_slots: Optional[np.ndarray] = None
        if use_pool_fast:
            slots_arr = np.empty(n_samp, dtype=np.int32)
            for idx_b, b in enumerate(sampled):
                br = b.brain
                sl = getattr(br, "_pool_slot", -1)
                if getattr(br, "_pool_ref", None) is not first_pool or sl < 0:
                    use_pool_fast = False
                    break
                slots_arr[idx_b] = sl
            if use_pool_fast:
                pool_slots = slots_arr

        for lay_idx in range(num_layers):
            full_r, full_c = int(base_shapes[lay_idx][0]), int(base_shapes[lay_idx][1])
            pool_ok_layer = False
            if use_pool_fast and pool_slots is not None:
                w_cap = first_pool._W_cap[lay_idx]
                b_cap = first_pool._B_cap[lay_idx]
                eff_r = int(w_cap.shape[1])
                eff_c = int(w_cap.shape[2])
                iw_list = getattr(first_pool, "_W_innate_cap", None)
                has_inn_cap = (
                    baldwin_sq is not None
                    and iw_list is not None
                    and lay_idx < len(iw_list)
                    and iw_list[lay_idx] is not None
                    and iw_list[lay_idx].shape == w_cap.shape
                )
                if eff_r <= full_r and eff_c <= full_c and (baldwin_sq is None or has_inn_cap):
                    pool_ok_layer = True
                    w_mean = np.empty((full_r, full_c), dtype=np.float64)
                    b_mean = np.empty(full_c, dtype=np.float64)
                    iw_cap = iw_list[lay_idx] if has_inn_cap else _EMPTY_F32_3D_LOG
                    bsq_buf = baldwin_sq if baldwin_sq is not None else np.zeros(1, dtype=np.float64)
                    sum_abs, lay_max, lay_std, lay_l2, sat_cnt, w_std_across, mean_abs_b = (
                        _layer_weight_stats_numba(
                            w_cap,
                            b_cap,
                            iw_cap,
                            pool_slots,
                            eff_r,
                            eff_c,
                            full_r,
                            full_c,
                            bool(has_inn_cap),
                            w_mean,
                            b_mean,
                            bsq_buf,
                        )
                    )
                    n_elems = n_samp * full_r * full_c
                    flat_means.append(w_mean.ravel())
                    flat_means.append(b_mean.ravel())
                    diversity_stds.append(float(w_std_across))
                    total_params += n_elems
                    saturated_count += int(sat_cnt)
                    sum_abs_all += float(sum_abs)
                    if lay_max > max_abs_all:
                        max_abs_all = float(lay_max)
                    sum_sq_norm += float(lay_l2) * float(lay_l2)
                    layer_stats.append(
                        {
                            "layer": lay_idx,
                            "shape": [full_r, full_c],
                            "mean_abs_w": round(float(sum_abs / max(1, n_elems)), 4),
                            "std_w": round(float(lay_std), 4),
                            "max_abs_w": round(float(lay_max), 3),
                            "l2_norm": round(float(lay_l2), 3),
                            "saturation_pct": round(float((sat_cnt / max(1, n_elems)) * 100.0), 2),
                            "diversity_std": round(float(w_std_across), 4),
                            "mean_abs_b": round(float(mean_abs_b), 4),
                        }
                    )

            if not pool_ok_layer:
                w_stack = np.stack([b.brain.weights[lay_idx] for b in sampled], axis=0)
                b_stack = np.stack([b.brain.biases[lay_idx] for b in sampled], axis=0)
                if baldwin_sq is not None:
                    iw_stack = np.stack([b.brain.innate_weights[lay_idx] for b in sampled], axis=0)
                    diff = w_stack - iw_stack
                    baldwin_sq += np.sum((diff * diff).reshape(n_samp, -1), axis=1)
                w_mean = np.mean(w_stack, axis=0)
                b_mean = np.mean(b_stack, axis=0)
                flat_means.append(w_mean.ravel())
                flat_means.append(b_mean.ravel())

                w_std_across = float(np.mean(np.std(w_stack, axis=0))) if n_samp > 1 else 0.0
                diversity_stds.append(w_std_across)

                abs_w = np.abs(w_stack)
                lay_l2 = float(np.mean(np.linalg.norm(w_stack.reshape(n_samp, -1), axis=1)))
                lay_max = float(np.max(abs_w))
                total_params += w_stack.size
                saturated_count += int(np.count_nonzero(abs_w >= 3.0))
                sum_abs_all += float(np.sum(abs_w))
                if lay_max > max_abs_all:
                    max_abs_all = lay_max
                sum_sq_norm += lay_l2 * lay_l2

                layer_stats.append(
                    {
                        "layer": lay_idx,
                        "shape": list(w_mean.shape),
                        "mean_abs_w": round(float(np.mean(abs_w)), 4),
                        "std_w": round(float(np.std(w_stack)), 4),
                        "max_abs_w": round(lay_max, 3),
                        "l2_norm": round(lay_l2, 3),
                        "saturation_pct": round(float(np.mean(abs_w >= 3.0) * 100.0), 2),
                        "diversity_std": round(w_std_across, 4),
                        "mean_abs_b": round(float(np.mean(np.abs(b_stack))), 4),
                    }
                )

        if baldwin_sq is not None:
            baldwin_div_l2 = float(np.mean(np.sqrt(baldwin_sq)))
        elif baldwin_enabled:
            baldwin_divs = [
                math.sqrt(
                    sum(float(np.sum((w - iw) ** 2)) for w, iw in zip(b.brain.weights, b.brain.innate_weights, strict=False))
                )
                for b in sampled
                if b.brain.innate_weights and len(b.brain.innate_weights) == num_layers
            ]
            baldwin_div_l2 = float(np.mean(baldwin_divs)) if baldwin_divs else 0.0
        else:
            baldwin_div_l2 = 0.0

        full_mean_flat = np.concatenate(flat_means)
        if self._initial_mean_flat is None or self._initial_mean_flat.shape != full_mean_flat.shape:
            self._initial_mean_flat = full_mean_flat.copy()
            drift_day1 = 0.0
        else:
            drift_day1 = float(np.linalg.norm(full_mean_flat - self._initial_mean_flat))

        if self._prev_mean_flat is None or self._prev_mean_flat.shape != full_mean_flat.shape:
            velocity_daily = 0.0
        else:
            velocity_daily = float(np.linalg.norm(full_mean_flat - self._prev_mean_flat))
        self._prev_mean_flat = full_mean_flat.copy()

        # Strided 48x16 Jacobian evaluation (always fresh when force_coupling=True or cache empty)
        do_jac = force_coupling or self._last_coupling_matrix is None
        if do_jac:
            ref = None
            if obs_ref is not None:
                cand_ref = np.nan_to_num(np.asarray(obs_ref, dtype=np.float64))
                if cand_ref.ndim == 2 and cand_ref.shape[0] > 0 and cand_ref.shape[1] >= n_in:
                    ref = cand_ref

            sub_blobs = sampled[:32]
            if ref is not None:
                brains_128 = [b.brain for b in sub_blobs for _ in range(4)]
                stride = max(1, ref.shape[0] // 128)
                row_idx = (np.arange(len(brains_128)) * stride) % ref.shape[0]
                jac_arr = batch_brain_input_output_jacobian(brains_128, ref[row_idx, :n_in])
            else:
                jac_arr = batch_brain_input_output_jacobian([b.brain for b in sub_blobs])
            m_signed = np.mean(jac_arr, axis=0)
            m_abs = np.mean(np.abs(jac_arr), axis=0)

            coupling_matrix = np.round(m_signed, 4).tolist()
            coupling_matrix_abs = np.round(m_abs, 4).tolist()
            if self._initial_coupling_matrix is None:
                self._initial_coupling_matrix = coupling_matrix
            if self._initial_coupling_matrix_abs is None:
                self._initial_coupling_matrix_abs = coupling_matrix_abs

            pathways_mag: Dict[str, float] = {}
            pathways_signed: Dict[str, float] = {}
            for pdef in PATHWAY_DEFINITIONS:
                pid = pdef["id"]
                in_i = [ix for ix in pdef["in_idx"] if ix < m_abs.shape[0]]
                out_i = [ox for ox in pdef["out_idx"] if ox < m_abs.shape[1]]
                if not in_i or not out_i:
                    pathways_mag[pid] = 0.0
                    pathways_signed[pid] = 0.0
                    continue
                sub_abs = m_abs[np.ix_(in_i, out_i)]
                sub_sig = m_signed[np.ix_(in_i, out_i)]
                pathways_mag[pid] = round(float(np.mean(sub_abs)), 4)
                if pid in ("food_nav", "soil_chemotaxis", "memory_nav") and len(in_i) >= 2 and len(out_i) >= 2:
                    diag_val = 0.5 * (m_signed[in_i[0], out_i[0]] + m_signed[in_i[1], out_i[1]])
                    pathways_signed[pid] = round(float(diag_val), 4)
                else:
                    pathways_signed[pid] = round(float(np.mean(sub_sig)), 4)

            self._last_coupling_matrix = coupling_matrix
            self._last_coupling_matrix_abs = coupling_matrix_abs
            self._last_pathways = pathways_mag
            self._last_pathway_signed = pathways_signed
            if day > 0:
                self._last_coupling_day = int(day)
                self._record_coupling_snapshot(day, tick, coupling_matrix, coupling_matrix_abs, pathways_mag, pathways_signed)
        else:
            coupling_matrix = self._last_coupling_matrix
            coupling_matrix_abs = self._last_coupling_matrix_abs
            pathways_mag = dict(self._last_pathways)
            pathways_signed = dict(self._last_pathway_signed)

        return {
            "weight_l2_norm": round(math.sqrt(sum_sq_norm), 3),
            "weight_mean_abs": round(sum_abs_all / max(1, total_params), 4),
            "weight_max_abs": round(max_abs_all, 3),
            "saturation_pct": round((saturated_count / max(1, total_params)) * 100.0, 2),
            "brain_diversity_std": round(float(np.mean(diversity_stds)), 4),
            "weight_drift_day1": round(drift_day1, 3),
            "weight_velocity_daily": round(velocity_daily, 4),
            "baldwin_divergence_l2": round(baldwin_div_l2, 4),
            "baldwin_enabled": baldwin_enabled,
            "layers": layer_stats,
            "pathways": pathways_mag,
            "pathway_signed": pathways_signed,
            "coupling_matrix": coupling_matrix,
            "coupling_matrix_abs": coupling_matrix_abs,
        }

    # ------------------------------------------------------------------ Collapse & Extinction Autopsy
    def _detect_and_record_collapse(self, world: "SimulationWorld", snap: Dict[str, Any]) -> None:
        day = snap["day"]
        pop = snap["population"]
        if pop > self._peak_population:
            self._peak_population = pop
            self._peak_pop_day = day

        if pop > self._recent_window_peak:
            self._recent_window_peak = pop
            self._recent_window_peak_day = day

        prev_pop = self.daily_ring[-1]["population"] if self.daily_ring else pop
        daily_drop_pct = ((prev_pop - pop) / max(1, prev_pop)) * 100.0 if prev_pop > pop else 0.0
        window_drop_pct = (
            ((self._recent_window_peak - pop) / max(1, self._recent_window_peak)) * 100.0
            if self._recent_window_peak > pop
            else 0.0
        )

        extinction_hit = snap["interactions"]["extinctions_today"] > 0
        is_sharp_daily = prev_pop >= 25 and daily_drop_pct >= 26.0
        is_sustained = self._recent_window_peak >= 35 and window_drop_pct >= 42.0 and (day - self._last_collapse_day) >= 3
        if not (is_sharp_daily or is_sustained or extinction_hit):
            return

        self._last_collapse_day = day
        peak_before = self._recent_window_peak
        peak_day_before = self._recent_window_peak_day
        self._recent_window_peak = pop
        self._recent_window_peak_day = day

        ecol = snap["ecology"]
        genes = snap["genetics"]
        weights = snap["weights"]
        inter = snap["interactions"]
        thermo = snap["thermodynamics"]

        causes: List[str] = []
        if extinction_hit:
            causes.append("💀 Totales Aussterben → Abiogenese-Neustart auf Basis zufälliger Gen-1-Netzwerke")
        if snap["season_id"] == "winter":
            causes.append("❄️ Winter-Engpass & Kälte-Metabolismus")
        if ecol["climate_multiplier"] < 0.72:
            causes.append(f"🌧️ Negativer Klima-Trend ({ecol['climate_multiplier']:.2f}x Solar-Einstrahlung)")
        if inter["disturbances_today"] > 0:
            causes.append(f"🔥 Akute Katastrophe (-{inter['disturbance_units_lost']:.1f} Boden-Nährstoffe)")
        if ecol["mean_soil_saturation"] < 0.25 or ecol["food_per_blob"] < 0.65:
            causes.append(f"🏜️ Boden-Erschöpfung (Sättigung {ecol['mean_soil_saturation']*100:.0f}%, {ecol['food_per_blob']:.2f}🍏/Blob)")
        if inter["predation_bites"] >= max(5, pop // 4):
            causes.append(f"🦷 Starke Prädations-Welle ({inter['predation_bites']} Bisse, {inter['predation_dmg_total']:.0f} E Schaden)")
        if genes["basal_cost"]["mean"] >= 0.068:
            causes.append(f"⚡ Hoher metabolischer Selektionsdruck (Ø Grundumsatz {genes['basal_cost']['mean']:.4f}/Tick)")

        cid = int(getattr(self, "_next_collapse_id", len(self.collapse_logs) + 1))
        self._next_collapse_id = cid + 1
        report = {
            "id": cid,
            "day": day,
            "season_id": snap["season_id"],
            "season_label": snap["season_label"],
            "peak_day": peak_day_before,
            "peak_population": peak_before,
            "post_population": pop,
            "drop_pct": round(max(daily_drop_pct, window_drop_pct), 1),
            "daily_drop_pct": round(daily_drop_pct, 1),
            "deaths_total": snap["deaths"],
            "deaths_in_swamp": inter["deaths_in_swamp"],
            "extinctions_today": inter["extinctions_today"],
            "food_per_blob": ecol["food_per_blob"],
            "mean_soil_saturation": ecol["mean_soil_saturation"],
            "climate_multiplier": ecol["climate_multiplier"],
            "system_energy": thermo["system_energy"],
            "avg_speed": genes["speed"]["mean"],
            "avg_sense": genes["sense"]["mean"],
            "avg_size": genes["size"]["mean"],
            "avg_basal_cost": genes["basal_cost"]["mean"],
            "brain_diversity_std": weights["brain_diversity_std"],
            "causes": causes or ["⚖️ Thermodynamische Bestandskorrektur"],
        }
        self.collapse_logs.append(report)
        if len(self.collapse_logs) > COLLAPSE_LOG_CAP:
            self.collapse_logs = self.collapse_logs[-COLLAPSE_LOG_CAP:]
        self.log_event(
            day=day,
            tick=world.tick_count,
            kind="mass_extinction" if extinction_hit else "disturbance",
            severity="danger",
            message=(
                f"Kollaps an Tag {day} ({snap['season_label']}): -{report['drop_pct']}% "
                f"({peak_before} → {pop} Blobs). Ursachen: {'; '.join(report['causes'][:3])}"
            ),
            metrics=report,
        )

    # ------------------------------------------------------------------ Multi-Resolution Rollup Ingestion
    def _persist_snapshot_to_disk(self, snap: Dict[str, Any]) -> None:
        disk_snap = dict(snap)
        w = snap.get("weights")
        if isinstance(w, dict) and ("coupling_matrix" in w or "coupling_matrix_abs" in w):
            w_copy = dict(w)
            w_copy.pop("coupling_matrix", None)
            w_copy.pop("coupling_matrix_abs", None)
            disk_snap["weights"] = w_copy
        _enqueue_disk_op(
            "append",
            self._jsonl_path(),
            dumps_bytes(disk_snap) + b"\n",
            max_bytes=self.max_jsonl_bytes,
            max_rotations=self.max_jsonl_rotations,
            use_gzip=self.gzip_jsonl,
        )

    def ingest_snapshot(self, snap: Dict[str, Any], *, write_disk: bool = True) -> None:
        """Append a daily snapshot into ``daily_ring``, strip prior coupling, and advance rollups."""
        day = int(snap.get("day", self._total_days_recorded + 1))
        if self.daily_ring and self.daily_ring[-1].get("day") == day:
            self.daily_ring[-1] = snap
            if self._decadal_acc and self._decadal_acc[-1].get("day") == day:
                self._decadal_acc[-1] = snap
            if self._annual_acc and self._annual_acc[-1].get("day") == day:
                self._annual_acc[-1] = snap
            if write_disk and self.persist_to_disk:
                self._persist_snapshot_to_disk(snap)
            return

        # Strip coupling matrices from previous latest day before appending new day!
        if self.daily_ring:
            _strip_coupling_from_snapshot(self.daily_ring[-1])

        self.daily_ring.append(snap)
        if len(self.daily_ring) > self.daily_ring_cap:
            del self.daily_ring[: len(self.daily_ring) - self.daily_ring_cap]

        self._total_days_recorded += 1
        self._decadal_acc.append(snap)
        if len(self._decadal_acc) >= self.decadal_bin_days:
            self.decadal_rollups.append(_compact_rollup_bin(self._decadal_acc, "decadal"))
            self._decadal_acc.clear()

        self._annual_acc.append(snap)
        if len(self._annual_acc) >= self.days_per_year:
            self.annual_rollups.append(_compact_rollup_bin(self._annual_acc, "annual"))
            self._annual_acc.clear()

        if write_disk and self.persist_to_disk:
            self._persist_snapshot_to_disk(snap)

    # ------------------------------------------------------------------ Daily snapshot
    def record_daily_snapshot(self, world: "SimulationWorld") -> Dict[str, Any]:
        living = [b for b in world.blobs if b.alive]
        pop = len(living)
        day = world.day_number
        wcfg = getattr(world, "world_cfg", None)
        if wcfg is not None:
            dpy = int(getattr(wcfg, "days_per_year", 0) or 0)
            if dpy >= 16:
                self.days_per_year = dpy
        sid, slabel, w_mult, _, cold_mult = world.season_info
        self._flush_action_buffers_to_counters()
        c = self.daily_counters

        mean_sat = world.soil.mean_fertility() if world.soil is not None else 0.0
        mean_humus = float(np.mean(world.soil.humus)) if world.soil is not None else 0.0
        mean_detr = float(np.mean(world.soil.detritus)) if world.soil is not None else 0.0
        fsoa = getattr(world, "food_soa", None)
        if fsoa is not None and hasattr(fsoa, "kind"):
            kc = getattr(fsoa, "kind_counts", None)
            if kc is not None and len(kc) >= 6:
                food_kind_counts = {
                    "sprout": int(kc[2]),
                    "fruit": int(kc[0]) + int(kc[1]),
                    "carcass": int(kc[3]),
                    "fungus": int(kc[4]),
                    "stash": int(kc[5]),
                }
            else:
                fcnt = int(fsoa.count)
                bc = np.bincount(fsoa.kind[:fcnt], minlength=6) if fcnt > 0 else np.zeros(6, dtype=np.int64)
                food_kind_counts = {
                    "sprout": int(bc[2]),
                    "fruit": int(bc[0]) + int(bc[1]),
                    "carcass": int(bc[3]),
                    "fungus": int(bc[4]),
                    "stash": int(bc[5]),
                }
        else:
            food_kind_counts = {"sprout": 0, "fruit": 0, "carcass": 0, "fungus": 0, "stash": 0}
            for f in world.foods:
                k = f.kind
                food_kind_counts[k] = food_kind_counts.get(k, 0) + 1
        if pop > 0:
            soa_clean = (
                not getattr(world, "_has_dead_blobs", True)
                and getattr(world, "_kin_populated", False)
                and getattr(world, "_last_synced_blob_count", -1) == len(world.blobs)
            )
            avg_rew_val = (
                float(np.mean(world._kin_cum_rewards[:pop]))
                if soa_clean
                else float(np.mean([b.cumulative_reward for b in living]))
            )
        else:
            avg_rew_val = 0.0
        nest_rocks = sum(1 for ob in world.obstacles if ob.kind == "rock" and ob.gate_kind == "nest")
        natural_rocks = sum(1 for ob in world.obstacles if ob.kind == "rock" and ob.gate_kind != "nest")
        swamps = sum(1 for ob in world.obstacles if ob.kind == "swamp")

        samp = max(1, c["action_blob_samples"])
        mean_actions_abs = [round(c["sum_actions_abs"][k] / samp, 3) for k in range(OUTPUT_DIM)]
        mean_actions_signed = [round(c["sum_actions_signed"][k] / samp, 3) for k in range(OUTPUT_DIM)]
        active_outputs_pct = [round((c["active_outputs"][k] / samp) * 100.0, 1) for k in range(OUTPUT_DIM)]

        genetics = self._compute_genetic_stats(living)
        n_obs = int(getattr(world, "_last_obs_n", 0) or 0)
        obs_cache = getattr(world, "_obs_batch_cache", None)
        obs_ref = obs_cache[:n_obs] if (obs_cache is not None and n_obs > 0) else None
        force_jac = (
            day <= 5
            or self._last_coupling_matrix is None
            or (day - self._last_coupling_day) >= self.coupling_stride_days
        )
        weights = self._compute_neural_weight_stats(
            living, obs_ref=obs_ref, force_coupling=force_jac, day=day, tick=world.tick_count
        )
        thermo = world.get_energy_ledger()
        mineral_fn = getattr(world, "get_mineral_ledger", getattr(world, "mineral_ledger", None))
        minerals = mineral_fn() if callable(mineral_fn) else {}

        clim_engine = getattr(world, "climate", None)
        climate_summary = clim_engine.get_summary() if (clim_engine is not None and hasattr(clim_engine, "get_summary")) else {}

        oee_rec = (
            world.oee.history[-1]
            if (world.oee is not None and world.oee.history)
            else {"day": day, "skipped": True, "novelty_rel": 0.0, "niches": 0, "shannon": 0.0}
        )

        kin_count = max(1, c["trophallaxis_count"])
        snap: Dict[str, Any] = {
            "day": day,
            "tick": world.tick_count,
            "season_id": sid,
            "season_label": slabel,
            "season_food_mult": round(w_mult, 3),
            "season_cold_mult": round(cold_mult, 3),
            "population": pop,
            "births": world.births_today,
            "sexual_births": getattr(world, "sexual_births_today", c["births_sexual"]),
            "clonal_births": getattr(world, "clonal_births_today", c["births_asexual"]),
            "deaths": world.deaths_today,
            "avg_reward": round(avg_rew_val, 2),
            "oee": oee_rec,
            "thermodynamics": thermo,
            "minerals": minerals,
            "climate": climate_summary,
            "ecology": {
                "wild_food_count": len(world.foods),
                "sprouts_count": food_kind_counts["sprout"],
                "ripe_fruits_count": food_kind_counts["fruit"],
                "carcasses_count": food_kind_counts["carcass"],
                "fungi_count": food_kind_counts["fungus"],
                "stashes_count": food_kind_counts["stash"],
                "food_per_blob": round(len(world.foods) / max(1, pop), 2),
                "mean_soil_saturation": round(mean_sat, 4),
                "mean_soil_humus": round(mean_humus, 4),
                "mean_soil_detritus": round(mean_detr, 4),
                "climate_multiplier": round(world.climate_multiplier, 3),
                "effective_solar_mult": round(w_mult * world.climate_multiplier, 3),
                "disturbances_total": world.disturbances_total,
                "nest_rocks_count": nest_rocks,
                "natural_rocks_count": natural_rocks,
                "swamps_count": swamps,
            },
            "interactions": {
                "foraged_count": c["foraged_count"],
                "foraged_golden_count": c["foraged_golden_count"],
                "foraged_food_units": round(c["foraged_food_units"], 2),
                "foraged_by_kind": dict(c.get("foraged_by_kind", {})),
                "disgust_contacts": int(c.get("disgust_contacts", 0)),
                "trophallaxis_count": c["trophallaxis_count"],
                "trophallaxis_energy_given": round(c["trophallaxis_energy_given"], 1),
                "trophallaxis_energy_gained": round(c["trophallaxis_energy_gained"], 1),
                "trophallaxis_mean_kinship": round(c["trophallaxis_kinship_sum"] / kin_count, 3) if c["trophallaxis_count"] > 0 else 0.0,
                "predation_bites": c["predation_bites"],
                "predation_dmg_total": round(c["predation_dmg_total"], 1),
                "predation_energy_gained": round(c["predation_energy_gained"], 1),
                "predation_cover_hits": c["predation_cover_hits"],
                "foods_stashed": c["foods_stashed"],
                "stashed_food_units": round(c["stashed_food_units"], 2),
                "nests_built": c["nests_built"],
                "rocks_mined": c["rocks_mined"],
                "nest_rocks_mined": c["nest_rocks_mined"],
                "natural_rocks_mined": c["natural_rocks_mined"],
                "rock_veins_depleted": int(c.get("rock_veins_depleted", 0)),
                "crowd_shoves": c["crowd_shoves"],
                "rock_collisions": c["rock_collisions"],
                "swamp_immersions": c["swamp_immersions"],
                "disturbances_today": c["disturbances_today"],
                "disturbance_units_lost": round(c["disturbance_units_lost"], 2),
                "extinctions_today": c["extinctions_today"],
                "births_sexual": c["births_sexual"],
                "births_asexual": c["births_asexual"],
                "deaths_starvation": c["deaths_starvation"],
                "deaths_senescence": c["deaths_senescence"],
                "deaths_predation": c["deaths_predation"],
                "deaths_disturbance": c["deaths_disturbance"],
                "deaths_in_swamp": c["deaths_in_swamp"],
                "deaths_pathogen": int(c.get("deaths_pathogen", 0)),
                "deaths_thermal": int(c.get("deaths_thermal", 0)),
                "hgt_events_today": int(c.get("hgt_events_today", 0)),
                "bonds_formed_today": int(c.get("bonds_formed_today", 0)),
                "bonds_autotomy_today": int(c.get("bonds_autotomy_today", 0)),
            },
            "actions": {
                "mean_abs": mean_actions_abs,
                "mean_signed": mean_actions_signed,
                "active_pct": active_outputs_pct,
            },
            "genetics": genetics,
            "weights": weights,
        }

        if not (self.daily_ring and self.daily_ring[-1]["day"] == day):
            self._detect_and_record_collapse(world, snap)
        self.ingest_snapshot(snap, write_disk=True)
        self.daily_counters = _empty_daily_counters()
        return snap

    # ------------------------------------------------------------------ Decimated Century API Serializers
    def _select_series(
        self,
        resolution: str = "auto",
        from_day: Optional[int] = None,
        to_day: Optional[int] = None,
        max_points: int = 600,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        lo = int(from_day) if from_day is not None else 0
        hi = int(to_day) if to_day is not None else (10 ** 9)

        first_daily = int(self.daily_ring[0]["day"]) if self.daily_ring else 0
        last_daily = int(self.daily_ring[-1]["day"]) if self.daily_ring else 0
        total_span = max(0, min(hi, last_daily) - max(lo, 1)) if last_daily > 0 else 0

        res = str(resolution).lower()
        if res == "auto":
            if (lo >= first_daily or self._total_days_recorded <= self.daily_ring_cap) and total_span <= self.daily_ring_cap:
                res = "daily"
            elif total_span <= self.decadal_bin_days * max_points and self.decadal_rollups:
                res = "decadal"
            elif self.annual_rollups:
                res = "annual"
            elif self.decadal_rollups:
                res = "decadal"
            else:
                res = "daily"

        if res == "annual" and self.annual_rollups:
            src = [r for r in self.annual_rollups if r.get("day", 0) >= lo and r.get("day", 0) <= hi]
            if self._annual_acc:
                tail = _compact_rollup_bin(self._annual_acc, "annual")
                if tail and tail["day"] >= lo and tail["day"] <= hi:
                    src.append(tail)
        elif res == "decadal" and self.decadal_rollups:
            src = [r for r in self.decadal_rollups if r.get("day", 0) >= lo and r.get("day", 0) <= hi]
            if self._decadal_acc:
                tail = _compact_rollup_bin(self._decadal_acc, "decadal")
                if tail and tail["day"] >= lo and tail["day"] <= hi:
                    src.append(tail)
        else:
            res = "daily"
            src = [r for r in self.daily_ring if r.get("day", 0) >= lo and r.get("day", 0) <= hi]

        decimated = _decimate_records(src, max_points=max_points)
        # Strip bulky 48x16 matrices from serialized history series (served on-demand via get_coupling_payload)
        cleaned: List[Dict[str, Any]] = []
        for idx_r, row in enumerate(decimated):
            w = row.get("weights")
            if isinstance(w, dict) and ("coupling_matrix" in w or "coupling_matrix_abs" in w) and idx_r < len(decimated) - 1:
                row_copy = dict(row)
                w_copy = dict(w)
                w_copy.pop("coupling_matrix", None)
                w_copy.pop("coupling_matrix_abs", None)
                row_copy["weights"] = w_copy
                cleaned.append(row_copy)
            else:
                cleaned.append(row)
        return res, cleaned

    def get_analytics_payload(
        self,
        world: Optional["SimulationWorld"] = None,
        since_day: int = 0,
        *,
        resolution: str = "auto",
        from_day: Optional[int] = None,
        to_day: Optional[int] = None,
        max_points: int = 600,
    ) -> Dict[str, Any]:
        eff_from = from_day if from_day is not None else (since_day if since_day > 0 else None)
        eff_res, series = self._select_series(
            resolution=resolution, from_day=eff_from, to_day=to_day, max_points=max_points
        )

        # Standalone / pure-logger mode when `world is None`
        if world is None:
            last = self.daily_ring[-1] if self.daily_ring else {}
            return {
                "session_id": self.session_id,
                "resolution": eff_res,
                "total_days": self._total_days_recorded,
                "day": int(last.get("day", 0)),
                "tick": int(last.get("tick", 0)),
                "decadal_count": len(self.decadal_rollups),
                "annual_count": len(self.annual_rollups),
                "daily_logs": series,
                "thermodynamics": last.get("thermodynamics", {}),
                "minerals": last.get("minerals", {}),
                "climate": last.get("climate", {}),
                "collapse_logs": self.collapse_logs[-100:],
                "disturbance_logs": self.disturbance_logs[-100:],
                "events": self.events[-150:],
                "input_labels": INPUT_LABELS,
                "output_labels": OUTPUT_LABELS,
                "pathway_defs": PATHWAY_DEFINITIONS,
            }

        living = [b for b in world.blobs if b.alive]
        mc = getattr(world, "multicell", None)
        mc_col_sz = getattr(mc, "colony_size", None) if mc is not None else None
        mc_bond_deg = getattr(mc, "bond_deg", None) if mc is not None else None
        mc_epi_role = getattr(mc, "epigenetic_role", None) if mc is not None else None

        def _blob_colony_size(b: Any) -> int:
            sidx = int(getattr(b, "_soa_idx", -1))
            if mc_col_sz is not None and 0 <= sidx < len(mc_col_sz):
                return max(1, int(mc_col_sz[sidx]))
            return max(1, int(getattr(b, "colony_size", 1)))

        step = max(1, len(living) // 350)
        scatter_blobs = [
            {
                "id": b.id,
                "gen": b.generation,
                "age": b.age_days,
                "speed": b.genes.speed,
                "sense": b.genes.sense,
                "size": b.genes.size,
                "cost": round(b.genes._basal_cost, 4),
                "energy": round(b.energy, 1),
                "food": round(b.total_food, 2),
                "drive_energy": b.genes.drive_energy,
                "drive_pain": b.genes.drive_pain,
                "drive_social": b.genes.drive_social,
                "plasticity_lr": b.genes.plasticity_lr,
                "sigma_mut": b.genes.sigma_mut,
                "enz_flora": b.genes.enz_flora,
                "enz_carrion": b.genes.enz_carrion,
                "enz_fungus": b.genes.enz_fungus,
                "armor": round(float(getattr(b.genes, "armor", 0.0)), 4),
                "venom": round(float(getattr(b.genes, "venom", 0.0)), 4),
                "t_opt": round(float(getattr(b.genes, "t_opt", 20.0)), 2),
                "insulation": round(float(getattr(b.genes, "insulation", 0.0)), 4),
                "detox_cap": round(float(getattr(b.genes, "detox_cap", 0.0)), 4),
                "imm_invest": round(float(getattr(b.genes, "imm_invest", 0.25)), 4),
                "colony_size": _blob_colony_size(b),
                "life_stage": int(getattr(b, "life_stage", 1)),
                "guild": b.genes.guild_name(),
                "reward": round(b.cumulative_reward, 2),
                "hue": round(b.genes.hue, 1),
                "color": f"hsl({int(b.genes.hue)}, 75%, 56%)",
                "trophallaxis": b.trophallaxis_count,
                "bites": b.bites_won,
                "children": b.children_count,
            }
            for b in living[::step]
        ]

        selected_blob = None
        if world.selected_blob_id is not None:
            selected_blob = next((b for b in living if b.id == world.selected_blob_id), None)
        if selected_blob is None and living:
            selected_blob = max(
                living,
                key=lambda b: b.food_eaten_lifetime * 1.5 + b.children_count * 3.0 + b.cumulative_reward * 0.3,
            )

        inspector_data = None
        if selected_blob is not None:
            sidx = int(getattr(selected_blob, "_soa_idx", -1))
            col_sz = _blob_colony_size(selected_blob)
            b_deg = int(mc_bond_deg[sidx]) if (mc_bond_deg is not None and 0 <= sidx < len(mc_bond_deg)) else 0
            epi_r = int(mc_epi_role[sidx]) if (mc_epi_role is not None and 0 <= sidx < len(mc_epi_role)) else 0
            br_payload = selected_blob.brain.to_inspector_payload()
            if isinstance(br_payload, dict):
                br_payload.setdefault("layer_dims", list(getattr(selected_blob.brain, "layer_dims", [])))
                br_payload.setdefault(
                    "active_hidden_count",
                    int(getattr(selected_blob.brain, "active_hidden_count", 0)),
                )
            blob_summary = selected_blob.to_summary_dict()
            inspector_data = {
                "blob": blob_summary,
                "gen": int(selected_blob.generation),
                "basal_cost": round(selected_blob.genes._basal_cost, 4),
                "food_eaten_lifetime": round(selected_blob.food_eaten_lifetime, 2),
                "colony_size": col_sz,
                "bond_degree": b_deg,
                "epigenetic_role": epi_r,
                "is_torpor": bool(getattr(selected_blob, "is_torpor", False)),
                "in_torpor": bool(getattr(selected_blob, "is_torpor", False)),
                "life_stage": int(getattr(selected_blob, "life_stage", 1)),
                "trophallaxis": int(selected_blob.trophallaxis_count),
                "bites": int(selected_blob.bites_won),
                "nests": int(selected_blob.nests_built),
                "mined": int(selected_blob.rocks_mined),
                "brain": br_payload,
            }

        world_d, net_d, prefs_d = world._get_cached_cfg_dicts()
        sid, slabel, w_mult, _, _ = world.season_info
        mineral_fn = getattr(world, "get_mineral_ledger", getattr(world, "mineral_ledger", None))
        minerals = mineral_fn() if callable(mineral_fn) else {}
        clim_engine = getattr(world, "climate", None)
        climate_summary = clim_engine.get_summary() if (clim_engine is not None and hasattr(clim_engine, "get_summary")) else {}

        season_len = max(1, int(self.days_per_year) // 4)
        live_counters = self._snapshot_live_today_counters()
        return {
            "session_id": self.session_id,
            "resolution": eff_res,
            "total_days": self._total_days_recorded,
            "decadal_count": len(self.decadal_rollups),
            "annual_count": len(self.annual_rollups),
            "day": world.day_number,
            "tick": world.tick_count,
            "tick_in_day": world.tick_in_day,
            "ticks_per_day": world.world_cfg.ticks_per_day,
            "time_of_day": round(world.time_of_day, 3),
            "is_night": world.is_night,
            "season": {
                "id": sid,
                "label": slabel,
                "day_in_season": ((world.day_number - 1) % season_len) + 1,
                "season_days": season_len,
                "food_mult": round(w_mult * world.climate_multiplier, 3),
                "climate_mult": round(world.climate_multiplier, 3),
            },
            "climate": climate_summary,
            "summary": {
                "current_population": len(living),
                "peak_population": self._peak_population,
                "peak_pop_day": self._peak_pop_day,
                "collapse_events_count": len(self.collapse_logs),
                "extinction_count": len(world.extinction_events),
                "disturbances_total": world.disturbances_total,
                "total_births": world.total_births_all_time,
                "total_sexual_births": getattr(world, "total_sexual_births_all_time", 0),
                "total_clonal_births": getattr(world, "total_clonal_births_all_time", 0),
                "total_deaths": world.total_deaths_all_time,
                "total_trophallaxis": world.total_trophallaxis_all_time,
                "total_bites": world.total_bites_all_time,
                "total_stashes": world.total_stashes_all_time,
                "total_nests": world.total_nests_all_time,
                "total_rocks_mined": world.total_rocks_mined_all_time,
                "total_shoves": world.total_shoves_all_time,
                "max_gen": max((b.generation for b in living), default=1),
            },
            "oee": world.oee.to_analytics_dict(limit=min(max_points, 365)) if world.oee is not None else {},
            "thermodynamics": world.get_energy_ledger(),
            "minerals": minerals,
            "extinction_events": world.extinction_events[-100:],
            "disturbance_logs": self.disturbance_logs[-100:],
            "input_labels": INPUT_LABELS,
            "output_labels": OUTPUT_LABELS,
            "pathway_defs": PATHWAY_DEFINITIONS,
            "initial_coupling_matrix": self._initial_coupling_matrix,
            "initial_coupling_matrix_abs": self._initial_coupling_matrix_abs,
            "coupling_snapshot_days": [s["day"] for s in self.coupling_snapshots],
            "daily_logs": series,
            "live_today_counters": live_counters,
            "collapse_logs": self.collapse_logs[-100:],
            "events": self.events[-200:],
            "scatter_blobs": scatter_blobs,
            "selected": inspector_data,
            "net_cfg": net_d,
            "prefs": prefs_d,
            "world_cfg": world_d,
        }

    def get_coupling_payload(self, day: Union[str, int] = "latest") -> Dict[str, Any]:
        """On-demand 48x16 Jacobian & 18 named pathways payload for `/api/analytics/coupling`."""
        chosen: Optional[Dict[str, Any]] = None
        if isinstance(day, str) and day.lower() == "latest":
            if self.daily_ring:
                w = self.daily_ring[-1].get("weights") or {}
                if "coupling_matrix" in w:
                    chosen = {
                        "day": self.daily_ring[-1].get("day", 0),
                        "tick": self.daily_ring[-1].get("tick", 0),
                        "coupling_matrix": w.get("coupling_matrix"),
                        "coupling_matrix_abs": w.get("coupling_matrix_abs"),
                        "pathways": w.get("pathways", {}),
                        "pathway_signed": w.get("pathway_signed", {}),
                    }
            if chosen is None and self.coupling_snapshots:
                chosen = self.coupling_snapshots[-1]
        else:
            target = int(day)
            if self.coupling_snapshots:
                chosen = min(self.coupling_snapshots, key=lambda s: abs(int(s["day"]) - target))

        return {
            "day": int(chosen["day"]) if chosen else 0,
            "tick": int(chosen["tick"]) if chosen else 0,
            "input_dim": INPUT_DIM,
            "output_dim": OUTPUT_DIM,
            "input_labels": INPUT_LABELS,
            "output_labels": OUTPUT_LABELS,
            "pathway_defs": PATHWAY_DEFINITIONS,
            "available_days": [int(s["day"]) for s in self.coupling_snapshots],
            "coupling_matrix": chosen.get("coupling_matrix") if chosen else self._last_coupling_matrix,
            "coupling_matrix_abs": chosen.get("coupling_matrix_abs") if chosen else self._last_coupling_matrix_abs,
            "pathways": chosen.get("pathways", {}) if chosen else dict(self._last_pathways),
            "pathway_signed": chosen.get("pathway_signed", {}) if chosen else dict(self._last_pathway_signed),
            "initial_coupling_matrix": self._initial_coupling_matrix,
            "initial_coupling_matrix_abs": self._initial_coupling_matrix_abs,
        }

    def get_phylogeny_payload(
        self, world: Optional["SimulationWorld"] = None, max_nodes: int = 400
    ) -> Dict[str, Any]:
        """Coalescent phylogeny tree + Paleontological MET Chronicle for `/api/analytics/phylogeny`."""
        oee = getattr(world, "oee", None) if world is not None else None
        if oee is not None and hasattr(oee, "export_phylogeny_tree"):
            return oee.export_phylogeny_tree(max_nodes=max_nodes)
        return {
            "day": int(self.daily_ring[-1]["day"]) if self.daily_ring else 0,
            "total_nodes": 0,
            "total_fossils": 0,
            "mrca_depth_days": 0.0,
            "mrca_depth_gens": 0.0,
            "phylo_richness": 0,
            "mean_patristic_dist": 0.0,
            "speciation_rate": 0.0,
            "extinction_rate": 0.0,
            "nodes": [],
            "fossils": [],
            "paleo_chronicle": [],
        }

    def get_climate_payload(
        self,
        world: Optional["SimulationWorld"] = None,
        max_points: int = 600,
        *,
        resolution: str = "auto",
        from_day: Optional[int] = None,
        to_day: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Multi-timescale planetary climate timeline for `/api/analytics/climate`."""
        res, series = self._select_series(
            resolution=resolution,
            from_day=from_day,
            to_day=to_day,
            max_points=max_points,
        )
        timeline = []
        for s in series:
            cl = s.get("climate") or {}
            ec = s.get("ecology") or {}
            d_i = int(s.get("day", 0))
            ep_name, yr_num, g_temp, ice_f, v_tau = _climate_fields(
                cl,
                fallback_epoch=str(s.get("season_id", "")),
                day=d_i,
                days_per_year=self.days_per_year,
                default_year_from_day=True,
            )
            timeline.append(
                {
                    "day": d_i,
                    "epoch_id": ep_name,
                    "epoch_name": ep_name,
                    "global_mean_temp_c": round(g_temp, 2),
                    "global_temp_c": round(g_temp, 2),
                    "ice_fraction": round(ice_f, 4),
                    "dust_optical_depth": round(v_tau, 4),
                    "volcanic_tau": round(v_tau, 4),
                    "year_number": round(yr_num, 2),
                    "climate_multiplier": ec.get("climate_multiplier", 1.0),
                }
            )
        current: Dict[str, Any] = {}
        if world is not None:
            clim_engine = getattr(world, "climate", None)
            if clim_engine is not None and hasattr(clim_engine, "get_summary"):
                current = clim_engine.get_summary()
        elif timeline:
            current = timeline[-1]
        return {
            "resolution": res,
            "days_per_year": self.days_per_year,
            "current": current,
            "timeline": timeline,
        }

    def get_full_export_records(self) -> List[Dict[str, Any]]:
        """Return complete un-decimated chronological timeline (historical rollups + full daily ring)."""
        first_daily = int(self.daily_ring[0]["day"]) if self.daily_ring else (10 ** 9)
        historical = [r for r in self.decadal_rollups if int(r.get("day", 0)) < first_daily]
        if not historical and self.annual_rollups:
            historical = [r for r in self.annual_rollups if int(r.get("day", 0)) < first_daily]
        return historical + list(self.daily_ring)

    def render_csv_bytes(self, fmt: str = "verification") -> bytes:
        """Render complete server-side CSV (43-col verification or 80-col century) as UTF-8 bytes."""
        is_century = str(fmt).strip().lower() == "century"
        cols = CENTURY_CSV_COLUMNS if is_century else VERIFICATION_CSV_COLUMNS
        row_fn = snapshot_to_century_row if is_century else snapshot_to_verification_row
        records = self.get_full_export_records()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(cols)
        for rec in records:
            writer.writerow(row_fn(rec))
        return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Preserved 43-Column VERIFICATION_CSV_COLUMNS + Extended CENTURY_CSV_COLUMNS
# ---------------------------------------------------------------------------
VERIFICATION_CSV_COLUMNS: List[str] = [
    # Original 29 CSV columns (analyse.js)
    "day",
    "season_id",
    "population",
    "births",
    "deaths",
    "oee_novelty_rel",
    "oee_niches",
    "oee_shannon",
    "oee_new_components",
    "oee_null_new_components",
    "system_energy",
    "soil_energy",
    "biomass_energy",
    "drift_error",
    "soil_saturation",
    "climate_multiplier",
    "trophallaxis",
    "predation_bites",
    "foods_stashed",
    "nests_built",
    "rocks_mined",
    "crowd_shoves",
    "avg_speed",
    "avg_sense",
    "avg_size",
    "avg_basal_cost",
    "weight_drift_day1",
    "brain_diversity_std",
    "baldwin_divergence_l2",
    # Additional 14 ecological & trait columns
    "guild_entropy",
    "n_herbivore",
    "n_scavenger",
    "n_saprophyte",
    "n_generalist",
    "mean_enz_flora",
    "std_enz_flora",
    "mean_enz_carrion",
    "std_enz_carrion",
    "mean_enz_fungus",
    "std_enz_fungus",
    "std_size",
    "births_sexual",
    "births_asexual",
]

CENTURY_EXTRA_CSV_COLUMNS: List[str] = [
    # Dual Conservation (P1)
    "system_mineral",
    "mineral_drift",
    "soil_chem_toxin_energy",
    "seed_bank_energy",
    "pathogens_energy",
    "vascular_dissipation_energy",
    # Planetary Epochs (P2)
    "epoch_name",
    "year_number",
    "global_temp_c",
    "ice_fraction",
    "volcanic_tau",
    # OEE v2, MODES & Phylogeny (P8)
    "bedau_class",
    "total_unique_components",
    "modes_change",
    "modes_novelty",
    "modes_complexity",
    "modes_ecology",
    "spectral_modularity_q",
    "mrca_depth_days",
    "mrca_depth_gens",
    "phylo_richness",
    "mean_patristic_dist",
    "speciation_rate",
    "extinction_rate",
    # Cognitive Complexity (P5)
    "mean_active_neurons",
    "max_active_neurons",
    "mean_active_synapses",
    "mean_active_recurrent",
    # MET & Red Queen (P4, P6, P7)
    "mti",
    "dol_r2",
    "sei",
    "cir",
    "v_rq",
    "nci",
    "infected_fraction",
    "multicell_colonies",
    "max_colony_size",
]

CENTURY_CSV_COLUMNS: List[str] = list(VERIFICATION_CSV_COLUMNS) + list(CENTURY_EXTRA_CSV_COLUMNS)


def snapshot_to_verification_row(
    snap: Dict[str, Any],
    oee_rec: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    """Flatten a daily telemetry snapshot and optional OEE record into the exact 43-column CSV row."""
    oee = oee_rec if oee_rec is not None else (snap.get("oee") or {})
    th = snap.get("thermodynamics") or {}
    ec = snap.get("ecology") or {}
    ix = snap.get("interactions") or {}
    g = snap.get("genetics") or {}
    w = snap.get("weights") or {}
    gc = g.get("guild_counts") or {}

    if not oee.get("skipped") and oee.get("guild_entropy") is not None:
        guild_entropy = oee["guild_entropy"]
    else:
        guild_entropy = g.get("guild_entropy", 0.0)

    births_sexual = ix.get("births_sexual")
    if births_sexual is None:
        births_sexual = snap.get("sexual_births", 0)
    births_asexual = ix.get("births_asexual")
    if births_asexual is None:
        births_asexual = snap.get("clonal_births", 0)

    return [
        snap.get("day", 0),
        snap.get("season_id", ""),
        snap.get("population", 0),
        snap.get("births", 0),
        snap.get("deaths", 0),
        oee.get("novelty_rel", 0.0),
        oee.get("niches", 0),
        oee.get("shannon", 0.0),
        oee.get("new_components", 0),
        oee.get("null_new_components", 0),
        th.get("system_energy", 0.0),
        th.get("soil_energy", 0.0),
        th.get("biomass_energy", 0.0),
        th.get("drift_error", 0.0),
        ec.get("mean_soil_saturation", 0.0),
        ec.get("climate_multiplier", 1.0),
        ix.get("trophallaxis_count", 0),
        ix.get("predation_bites", 0),
        ix.get("foods_stashed", 0),
        ix.get("nests_built", 0),
        ix.get("rocks_mined", 0),
        ix.get("crowd_shoves", 0),
        (g.get("speed") or {}).get("mean", 1.0),
        (g.get("sense") or {}).get("mean", 1.0),
        (g.get("size") or {}).get("mean", 1.0),
        (g.get("basal_cost") or {}).get("mean", 0.0),
        w.get("weight_drift_day1", 0.0),
        w.get("brain_diversity_std", 0.0),
        w.get("baldwin_divergence_l2", 0.0),
        guild_entropy,
        gc.get("herbivore", 0),
        gc.get("scavenger", 0),
        gc.get("saprophyte", 0),
        gc.get("generalist", 0),
        (g.get("enz_flora") or {}).get("mean", 0.0),
        (g.get("enz_flora") or {}).get("std", 0.0),
        (g.get("enz_carrion") or {}).get("mean", 0.0),
        (g.get("enz_carrion") or {}).get("std", 0.0),
        (g.get("enz_fungus") or {}).get("mean", 0.0),
        (g.get("enz_fungus") or {}).get("std", 0.0),
        (g.get("size") or {}).get("std", 0.0),
        births_sexual,
        births_asexual,
    ]


def snapshot_to_century_row(
    snap: Dict[str, Any],
    oee_rec: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    """Flatten a daily snapshot into the extended ``CENTURY_CSV_COLUMNS`` row (43 + 37 = 80 cols)."""
    base = snapshot_to_verification_row(snap, oee_rec=oee_rec)
    oee = oee_rec if oee_rec is not None else (snap.get("oee") or {})
    th = snap.get("thermodynamics") or {}
    mi = snap.get("minerals") or {}
    cl = snap.get("climate") or {}
    ep_name, yr_num, g_temp, ice_f, v_tau = _climate_fields(
        cl,
        fallback_epoch=str(snap.get("season_id", "")),
        day=int(snap.get("day", 0)),
        default_year_from_day=False,
    )
    return base + [
        mi.get("system_mineral", 0.0),
        mi.get("mineral_drift", 0.0),
        th.get("soil_chem_toxin_energy", 0.0),
        th.get("seed_bank_energy", 0.0),
        th.get("pathogens_energy", 0.0),
        th.get("vascular_dissipation_energy", 0.0),
        ep_name,
        yr_num,
        g_temp,
        ice_f,
        v_tau,
        oee.get("bedau_class", 1),
        oee.get("total_unique_components", 0),
        oee.get("modes_change", 0.0),
        oee.get("modes_novelty", 0.0),
        oee.get("modes_complexity", 0.0),
        oee.get("modes_ecology", 0.0),
        oee.get("spectral_modularity_q", 0.0),
        oee.get("mrca_depth_days", 0.0),
        oee.get("mrca_depth_gens", 0.0),
        oee.get("phylo_richness", 0),
        oee.get("mean_patristic_dist", 0.0),
        oee.get("speciation_rate", 0.0),
        oee.get("extinction_rate", 0.0),
        oee.get("mean_active_neurons", 0.0),
        oee.get("max_active_neurons", 0),
        oee.get("mean_active_synapses", 0.0),
        oee.get("mean_active_recurrent", 0.0),
        oee.get("mti", 0.0),
        oee.get("dol_r2", 0.0),
        oee.get("sei", 0.0),
        oee.get("cir", 0.0),
        oee.get("v_rq", 0.0),
        oee.get("nci", 0.0),
        oee.get("infected_fraction", 0.0),
        oee.get("multicell_colonies", 0),
        oee.get("max_colony_size", 1),
    ]
