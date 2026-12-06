"""
Pillar 3: Co-Evolving Flora, 4D Chemical Warfare, Janzen-Connell Diversity & Endozoochory.

Provides:
- `FoodSoA`: High-performance contiguous Struct-of-Arrays store with O(1) swap-remove
  preserving exact v4 `FOOD_KIND_CODES (0..5)` (`0=fruit, 1=golden, 2=sprout,
  3=carcass, 4=fungus, 5=stash`), exact `float64` dual conservation (`energy` in E_food,
  `mineral` in M_std), and 4D secondary-metabolite flora genomes on S^3.
- `FoodView` / `FoodListProxy`: Mutable sequence compatibility proxy over `FoodSoA`
  supporting legacy `world.foods` and `FoodItem` inspection/mutation patterns.
- `SeedBankSoA`: Compact dormant seed bank with per-tile `(ny, nx, k_seed)` ring-buffer
  eviction, O(1) swap-remove, contiguous `energy[:count]` / `mineral[:count]` storage,
  and strict 1st-Law energy & zero-loss mineral conservation.
- `GutSeedBuffer`: Palatability-gated endozoochory gut-seed transit buffer (`80..220` ticks)
  with strict (E, M) conservation on ingestion, defecation, and host death.
- Numba-jitted kernels: `detox_match_4d_numba`, `detox_match_batch_numba`,
  `step_flora_and_seeds_numba`, `step_seeds_dormancy_numba`,
  `janzen_connell_germination_mult_numba`, `stash_rot_multiplier_numba`,
  and exact toxin/palatability/autotroph-stoichiometry helpers.
"""

from __future__ import annotations

import math
from collections.abc import MutableSequence
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np
from numba import njit, prange

try:
    from .thermodynamics import (
        ENERGY_PER_FOOD,
        autotroph_mineral_ratio,
        autotroph_mineral_ratio_numba,
    )
except ImportError:  # Wave 1 parallel build safety
    ENERGY_PER_FOOD = 44.0

    @njit(nogil=True, cache=True)
    def autotroph_mineral_ratio_numba(
        mineral_inorg: float,
        toxin_conc: float = 0.0,
        km: float = 0.35,
        base_ratio: float = 0.22,
        toxin_slope: float = 0.28,
        r_min: float = 0.12,
        r_max: float = 0.55,
    ) -> float:
        """Flexible autotroph stoichiometry ratio r_M in [0.12, 0.55] (Sterner & Elser 2002)."""
        tc = 0.0 if toxin_conc < 0.0 else (1.0 if toxin_conc > 1.0 else toxin_conc)
        m = mineral_inorg if mineral_inorg > 0.0 else 0.0
        r_target = base_ratio + toxin_slope * (tc ** 1.6)
        denom = m + km
        sat = (m / denom) if denom > 0.0 else 0.0
        r_real = r_target * sat
        if r_real < r_min:
            return r_min
        if r_real > r_max:
            return r_max
        return r_real

    def autotroph_mineral_ratio(
        mineral_inorg: float,
        toxin_conc: float = 0.0,
        km: float = 0.35,
        base_ratio: float = 0.22,
        toxin_slope: float = 0.28,
        r_min: float = 0.12,
        r_max: float = 0.55,
    ) -> float:
        """Flexible autotroph stoichiometry ratio r_M in [0.12, 0.55] (Sterner & Elser 2002)."""
        return float(
            autotroph_mineral_ratio_numba(
                float(mineral_inorg),
                float(toxin_conc),
                float(km),
                float(base_ratio),
                float(toxin_slope),
                float(r_min),
                float(r_max),
            )
        )

try:
    from .entities import FOOD_KIND_CODES, FoodItem
except ImportError:  # Fallback if imported in isolation
    FOOD_KIND_CODES = {
        "fruit": 0,
        "sprout": 2,
        "carcass": 3,
        "fungus": 4,
        "stash": 5,
    }
    FoodItem = None  # type: ignore[assignment,misc]

if FoodItem is not None:
    class _DetachedFoodSnapshot(FoodItem):
        """Detached `FoodItem` subclass preserving P1/P3/P4 fields across `FoodListProxy.pop()`."""

        __slots__ = (
            "canopy",
            "dispersal",
            "dormancy_temp",
            "growth_rate",
            "infectious_strain",
            "infectious_ttl",
            "mineral",
            "palatability",
            "strain_id",
            "t_opt",
            "toxin_conc",
            "toxin_vec",
        )
else:
    _DetachedFoodSnapshot = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Canonical Constants (Architecture Spec v5 §2.2 & §3.4)
# ---------------------------------------------------------------------------
CHEM_DIM: int = 4

FOOD_KIND_FRUIT: int = 0
FOOD_KIND_GOLDEN: int = 1
FOOD_KIND_SPROUT: int = 2
FOOD_KIND_CARCASS: int = 3
FOOD_KIND_FUNGUS: int = 4
FOOD_KIND_STASH: int = 5

KIND_CODE_TO_NAME: Tuple[str, ...] = (
    "fruit",
    "fruit",   # golden fruit has kind="fruit" and golden=True
    "sprout",
    "carcass",
    "fungus",
    "stash",
)

TOXIN_GROWTH_PENALTY_COEFF: float = 0.55
TOXIN_GROWTH_PENALTY_EXP: float = 1.6
TOXIN_ENERGY_FRACTION: float = 0.35
TOXIN_INV_MAX: float = 0.50
PALATABILITY_TOXIN_DISCOUNT: float = 0.85

AUTOTROPH_KM: float = 0.35
AUTOTROPH_RM_MIN: float = 0.12
AUTOTROPH_RM_MAX: float = 0.55

JC_CONSPECIFIC_DOT_THRESH: float = 0.85
JC_FOULING_EXP_COEFF: float = 1.5
JC_FOULING_DEPOSIT: float = 0.35
JC_FOULING_MAX: float = 3.0
ALLELOPATHY_MAX_PENALTY: float = 0.25
ALLELOPATHY_HALF_SAT: float = 0.50

SEED_DEFAULT_ENERGY: float = 0.06
SEED_DORMANT_DECAY_RATE: float = 1.0e-5
SEED_DEFAULT_MAX_AGE: int = 360000  # ~600 days (survives multi-season winters / Ice Ages)
SEED_GERMINATION_MOISTURE_MIN: float = 0.20

GUT_TRANSIT_MIN_TICKS: int = 80
GUT_TRANSIT_MAX_TICKS: int = 220

STASH_CREATOR_GRACE_TICKS: int = 90
STASH_KIN_GRACE_TICKS: int = 90
STASH_LEGACY_KIN_GRACE_TICKS: int = 120
STASH_BASE_ROT_TICKS: int = 600
STASH_TEMP_REF_C: float = 20.0
STASH_TEMP_SCALE_C: float = 12.0
STASH_SHELTER_THRESH: float = 0.10
STASH_SHELTER_ROT_MULT: float = 0.50

PARALLEL_GUARD_THRESHOLD: int = 128
PARALLEL_FLORA_THRESHOLD: int = 8192  # Tuned empirically: serial fast-skip beats 2-phase TBB barrier below ~8192 foods

# Internal lifecycle Phase-1 -> Phase-2 action tags
_LC_ACT_NONE: int = 0
_LC_ACT_SPROUT: int = 1
_LC_ACT_FRUIT_ROT: int = 2
_LC_ACT_CARCASS: int = 3
_LC_ACT_FUNGUS_ROT: int = 4
_LC_ACT_STASH: int = 5

# Shared zero-sized fallback arrays for optional rock/soil/climate inputs in Numba batch spawners
_EMPTY_F32_1D = np.empty(0, dtype=np.float32)
_EMPTY_I32_1D = np.empty(0, dtype=np.int32)
_EMPTY_F64_2D = np.empty((1, 1), dtype=np.float64)
_EMPTY_F32_2D = np.empty((1, 1), dtype=np.float32)
_EMPTY_I32_2D = np.empty((1, 1), dtype=np.int32)
_EMPTY_F32_3D = np.empty((1, 1, CHEM_DIM), dtype=np.float32)


def _draw_rng_seed_u64(rng: Optional[np.random.Generator]) -> np.uint64:
    """Draw a deterministic uint64 seed from a NumPy Generator in O(1) with zero array allocs."""
    if rng is None:
        return np.uint64(0x243F6A8885A308D3)
    bg = getattr(rng, "bit_generator", None)
    if bg is not None:
        return np.uint64(int(bg.random_raw()) & 0xFFFFFFFFFFFFFFFF)
    return np.uint64(int(rng.integers(0, 1 << 63)) & 0xFFFFFFFFFFFFFFFF)


@njit(nogil=True, inline="always", cache=True)
def _sm64_next(state: np.uint64) -> Tuple[np.uint64, np.uint64]:
    """One SplitMix64 step returning (next_state, mixed_u64)."""
    s = state + np.uint64(0x9E3779B97F4A7C15)
    z = s
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return s, z


@njit(nogil=True, inline="always", cache=True)
def _sm64_u01(state: np.uint64) -> Tuple[np.uint64, float]:
    """Uniform float64 in [0, 1) from top 53 bits of SplitMix64."""
    s, z = _sm64_next(state)
    return s, float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(nogil=True, inline="always", cache=True)
def _sm64_normal_pair(state: np.uint64) -> Tuple[np.uint64, float, float]:
    """Box-Muller pair of standard normal draws from SplitMix64."""
    s, u1 = _sm64_u01(state)
    s, u2 = _sm64_u01(s)
    if u1 < 1e-12:
        u1 = 1e-12
    mag = math.sqrt(-2.0 * math.log(u1))
    ang = 6.283185307179586 * u2
    return s, mag * math.cos(ang), mag * math.sin(ang)


@njit(nogil=True, inline="always", cache=True)
def _clamp_f(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


@njit(nogil=True, inline="always", cache=True)
def _point_hits_rock_csr_numba(
    px: float,
    py: float,
    pad: float,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_len_sq: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
) -> bool:
    """Bit-exact Numba replica of World._point_hits_rock over the obstacle CSR grid."""
    n_rocks = rock_x1.shape[0]
    if n_rocks == 0:
        return False
    n_idx = rock_indices.shape[0]
    if pad <= 64.0 and rock_gw > 0 and rock_gh > 0 and n_idx > 0:
        gx = int(px * rock_inv_cell)
        gy = int(py * rock_inv_cell)
        if 0 <= gx < rock_gw and 0 <= gy < rock_gh:
            mcell = gx * rock_gh + gy
            start = int(rock_offsets[mcell])
            end = int(rock_offsets[mcell + 1])
            if start >= end:
                return False
            for k in range(start, end):
                idx = int(rock_indices[k])
                sx1 = float(rock_x1[idx])
                sy1 = float(rock_y1[idx])
                sdx = float(rock_dx[idx])
                sdy = float(rock_dy[idx])
                t = ((px - sx1) * sdx + (py - sy1) * sdy) * float(rock_inv_len_sq[idx])
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dx = px - (sx1 + t * sdx)
                dy = py - (sy1 + t * sdy)
                thresh = float(rock_r[idx]) + pad
                if dx * dx + dy * dy < thresh * thresh:
                    return True
            return False
    elif pad <= 64.0 and n_idx == 0:
        return False

    for idx in range(n_rocks):
        sx1 = float(rock_x1[idx])
        sy1 = float(rock_y1[idx])
        sdx = float(rock_dx[idx])
        sdy = float(rock_dy[idx])
        t = ((px - sx1) * sdx + (py - sy1) * sdy) * float(rock_inv_len_sq[idx])
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        dx = px - (sx1 + t * sdx)
        dy = py - (sy1 + t * sdy)
        thresh = float(rock_r[idx]) + pad
        if dx * dx + dy * dy < thresh * thresh:
            return True
    return False


# ---------------------------------------------------------------------------
# Pure Math & Numba Kernels
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _normalize_s3_inplace(vec: np.ndarray, idx: int) -> None:
    """Normalize vec[idx, 0..3] onto unit 3-sphere S^3."""
    v0 = float(vec[idx, 0])
    v1 = float(vec[idx, 1])
    v2 = float(vec[idx, 2])
    v3 = float(vec[idx, 3])
    nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
    if nrm > 1e-8:
        inv = 1.0 / nrm
        vec[idx, 0] = np.float32(v0 * inv)
        vec[idx, 1] = np.float32(v1 * inv)
        vec[idx, 2] = np.float32(v2 * inv)
        vec[idx, 3] = np.float32(v3 * inv)
    else:
        vec[idx, 0] = np.float32(1.0)
        vec[idx, 1] = np.float32(0.0)
        vec[idx, 2] = np.float32(0.0)
        vec[idx, 3] = np.float32(0.0)


def _clamp(val: float, lo: float, hi: float) -> float:
    """Zero-overhead pure-Python scalar clamp (avoids NumPy scalar np.clip dispatch in hot loops)."""
    v = float(val)
    return lo if v < lo else (hi if v > hi else v)


def normalize_s3(vec: Union[np.ndarray, Iterable[float]]) -> np.ndarray:
    """Normalize a 4D vector (or batch [..., 4]) onto the unit hypersphere S^3."""
    if isinstance(vec, np.ndarray) and vec.ndim == 1 and vec.shape[0] == CHEM_DIM:
        v0 = float(vec[0])
        v1 = float(vec[1])
        v2 = float(vec[2])
        v3 = float(vec[3])
        nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
        if nrm > 1e-8:
            inv = 1.0 / nrm
            return np.array((v0 * inv, v1 * inv, v2 * inv, v3 * inv), dtype=np.float32)
        return np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != CHEM_DIM:
            raise ValueError(f"Expected 4D chemical vector, got shape {arr.shape}")
        v0 = float(arr[0])
        v1 = float(arr[1])
        v2 = float(arr[2])
        v3 = float(arr[3])
        nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
        if nrm > 1e-8:
            inv = 1.0 / nrm
            return np.array((v0 * inv, v1 * inv, v2 * inv, v3 * inv), dtype=np.float32)
        return np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    out = np.empty_like(arr, dtype=np.float32)
    valid = norms[..., 0] > 1e-8
    out[valid] = arr[valid] / norms[valid]
    if not np.all(valid):
        out[~valid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return out


@njit(nogil=True, inline="always", cache=True)
def flora_growth_multiplier_numba(
    toxin_conc: float,
    growth_penalty: float = 0.55,
    convex_exp: float = 1.6,
) -> float:
    """Convex toxin growth-defense trade-off: ``1 - growth_penalty * c ** convex_exp``."""
    c = 0.0 if toxin_conc < 0.0 else (1.0 if toxin_conc > 1.0 else toxin_conc)
    mult = 1.0 - growth_penalty * (c ** convex_exp)
    return 0.0 if mult < 0.0 else mult


@njit(nogil=True, inline="always", cache=True)
def compute_toxin_energy_split_numba(
    energy: float,
    toxin_conc: float,
    energy_lock_frac: float = 0.35,
) -> Tuple[float, float]:
    """
    Exact 1st-Law plant energy split into (E_edible, E_tox):
      E_tox = energy_lock_frac * c * E
      E_edible = E - E_tox
    Guarantees E_edible + E_tox == E identically in float64.
    """
    e = 0.0 if energy < 0.0 else energy
    c = 0.0 if toxin_conc < 0.0 else (1.0 if toxin_conc > 1.0 else toxin_conc)
    frac = 0.0 if energy_lock_frac < 0.0 else (1.0 if energy_lock_frac > 1.0 else energy_lock_frac)
    e_tox = frac * c * e
    if e_tox > e:
        e_tox = e
    e_edible = e - e_tox
    return e_edible, e_tox


@njit(nogil=True, cache=True)
def effective_toxicity_numba(
    toxin_conc: float,
    palatability: float,
    palatability_discount: float = 0.85,
) -> float:
    """Palatability vs. defense trade-off: c_eff = toxin_conc * (1 - palatability_discount * palatability)."""
    c = 0.0 if toxin_conc < 0.0 else (1.0 if toxin_conc > 1.0 else toxin_conc)
    p = 0.0 if palatability < 0.0 else (1.0 if palatability > 1.0 else palatability)
    disc = 0.0 if palatability_discount < 0.0 else (1.0 if palatability_discount > 1.0 else palatability_discount)
    return c * (1.0 - disc * p)


@njit(nogil=True, cache=True)
def detox_match_4d_numba(
    k0: float,
    k1: float,
    k2: float,
    k3: float,
    c0: float,
    c1: float,
    c2: float,
    c3: float,
    g_detox: float,
) -> float:
    """
    Unified 4D lock-and-key chemical match (P3 flora toxins & P6 blob venoms):
      match(k, c) = max(0, (1 + k_hat . c_hat) / 2) * clip(g_detox, 0, 1)
    """
    gd = 0.0 if g_detox < 0.0 else (1.0 if g_detox > 1.0 else g_detox)
    if gd <= 0.0:
        return 0.0
    nk = math.sqrt(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3)
    nc = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)
    if nk <= 1e-8 or nc <= 1e-8:
        dot = 0.0
    else:
        dot = (k0 * c0 + k1 * c1 + k2 * c2 + k3 * c3) / (nk * nc)
        if dot < -1.0:
            dot = -1.0
        elif dot > 1.0:
            dot = 1.0
    m = 0.5 * (1.0 + dot)
    if m < 0.0:
        m = 0.0
    return m * gd


@njit(nogil=True, cache=True)
def detox_residual_4d_numba(
    k0: float,
    k1: float,
    k2: float,
    k3: float,
    c0: float,
    c1: float,
    c2: float,
    c3: float,
    g_detox: float,
    c_eff: float,
) -> float:
    """Unneutralized residual toxicity: c_eff * (1 - match(k, c))."""
    if c_eff <= 0.0:
        return 0.0
    m = detox_match_4d_numba(k0, k1, k2, k3, c0, c1, c2, c3, g_detox)
    res = c_eff * (1.0 - m)
    return 0.0 if res < 0.0 else res


@njit(nogil=True, cache=True)
def _detox_match_batch_serial(
    n: int,
    detox_vecs: np.ndarray,
    g_detox: np.ndarray,
    toxin_vecs: np.ndarray,
    c_eff: np.ndarray,
    out_match: np.ndarray,
    out_residual: np.ndarray,
) -> None:
    for i in range(n):
        m = detox_match_4d_numba(
            float(detox_vecs[i, 0]),
            float(detox_vecs[i, 1]),
            float(detox_vecs[i, 2]),
            float(detox_vecs[i, 3]),
            float(toxin_vecs[i, 0]),
            float(toxin_vecs[i, 1]),
            float(toxin_vecs[i, 2]),
            float(toxin_vecs[i, 3]),
            float(g_detox[i]),
        )
        out_match[i] = np.float32(m)
        ce = float(c_eff[i])
        out_residual[i] = np.float32(ce * (1.0 - m) if ce > 0.0 else 0.0)


@njit(nogil=True, parallel=True, cache=True)
def _detox_match_batch_parallel(
    n: int,
    detox_vecs: np.ndarray,
    g_detox: np.ndarray,
    toxin_vecs: np.ndarray,
    c_eff: np.ndarray,
    out_match: np.ndarray,
    out_residual: np.ndarray,
) -> None:
    for i in prange(n):
        m = detox_match_4d_numba(
            float(detox_vecs[i, 0]),
            float(detox_vecs[i, 1]),
            float(detox_vecs[i, 2]),
            float(detox_vecs[i, 3]),
            float(toxin_vecs[i, 0]),
            float(toxin_vecs[i, 1]),
            float(toxin_vecs[i, 2]),
            float(toxin_vecs[i, 3]),
            float(g_detox[i]),
        )
        out_match[i] = np.float32(m)
        ce = float(c_eff[i])
        out_residual[i] = np.float32(ce * (1.0 - m) if ce > 0.0 else 0.0)


def detox_match_batch_numba(
    detox_vecs: np.ndarray,
    g_detox: np.ndarray,
    toxin_vecs: np.ndarray,
    c_eff: np.ndarray,
    out_match: Optional[np.ndarray] = None,
    out_residual: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batch 4D lock-and-key detox matching with `if n < 128: serial` guard."""
    n = int(detox_vecs.shape[0])
    if out_match is None or len(out_match) < n:
        out_match = np.empty(n, dtype=np.float32)
    if out_residual is None or len(out_residual) < n:
        out_residual = np.empty(n, dtype=np.float32)
    if n == 0:
        return out_match[:0], out_residual[:0]
    if n < PARALLEL_GUARD_THRESHOLD:
        _detox_match_batch_serial(n, detox_vecs, g_detox, toxin_vecs, c_eff, out_match, out_residual)
    else:
        _detox_match_batch_parallel(n, detox_vecs, g_detox, toxin_vecs, c_eff, out_match, out_residual)
    return out_match[:n], out_residual[:n]


@njit(nogil=True, cache=True)
def janzen_connell_germination_mult_numba(
    s0: float,
    s1: float,
    s2: float,
    s3: float,
    lf0: float,
    lf1: float,
    lf2: float,
    lf3: float,
    jc_fouling: float,
    chem_toxin_energy: float,
    conspecific_dot_thresh: float = 0.85,
    fouling_exp_coeff: float = 1.5,
) -> float:
    """
    True Janzen-Connell negative conspecific feedback + bounded allelopathy:
    - Conspecific match (dot > conspecific_dot_thresh): penalized by exp(-fouling_exp_coeff * jc_fouling).
    - Heterospecific soil allelopathy: secondary competitive pressure capped at -25%.
    Ensures Janzen-Connell species turnover dominates over monoculture lock-in.
    """
    ns = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
    nl = math.sqrt(lf0 * lf0 + lf1 * lf1 + lf2 * lf2 + lf3 * lf3)
    cos_sim = 0.0
    if ns > 1e-8 and nl > 1e-8:
        cos_sim = (s0 * lf0 + s1 * lf1 + s2 * lf2 + s3 * lf3) / (ns * nl)

    mult = 1.0
    if cos_sim > conspecific_dot_thresh and jc_fouling > 0.0:
        mult *= math.exp(-fouling_exp_coeff * jc_fouling)
    elif chem_toxin_energy > 0.0:
        frac = chem_toxin_energy / 0.50
        if frac > 1.0:
            frac = 1.0
        mult *= 1.0 - 0.25 * frac
    return mult


@njit(nogil=True, cache=True)
def stash_rot_multiplier_numba(temp_c: float, shelter_buffer: float) -> float:
    """
    Cold-burrow stash refrigeration & temperature-dependent rot scaling:
      rot_mult = exp((T_local - 20.0) / 12.0) * (0.5 if shelter_buffer > 0.1 else 1.0)
    Clamped to [0.05, 8.0] for numerical stability across polar/greenhouse extremes.
    """
    x = (temp_c - 20.0) / 12.0
    if x < -4.0:
        x = -4.0
    elif x > 3.0:
        x = 3.0
    m = math.exp(x)
    if shelter_buffer > 0.10:
        m *= 0.50
    if m < 0.05:
        m = 0.05
    elif m > 8.0:
        m = 8.0
    return m


def can_eat_stash(
    creator_id: int,
    eater_id: int,
    stash_age_ticks: int,
    kinship: float = 0.0,
    legacy_guild_scaffolding: bool = False,
    creator_grace_ticks: int = STASH_CREATOR_GRACE_TICKS,
    kin_grace_ticks: Optional[int] = None,
) -> bool:
    """
    Stash access rule (fixing permanent creator self-lock from world.py:2941):
    - De-scaffolded (default): creator & kin (>= 0.30) observe a configurable grace window
      (default 90 ticks); once ``age >= creator_grace_ticks``, the creator can reclaim its winter cache.
    - Legacy mode: preserves permanent creator self-lock and 120-tick kin grace.
    """
    cid = int(creator_id)
    if cid <= 0:
        return True
    age = int(stash_age_ticks)
    if legacy_guild_scaffolding:
        if cid == int(eater_id):
            return False
        if age < STASH_LEGACY_KIN_GRACE_TICKS and float(kinship) >= 0.30:
            return False
        return True
    c_grace = max(0, int(creator_grace_ticks))
    k_grace = c_grace if kin_grace_ticks is None else max(0, int(kin_grace_ticks))
    if cid == int(eater_id) and age < c_grace:
        return False
    if age < k_grace and float(kinship) >= 0.30:
        return False
    return True


def evaluate_forage_toxin_intake(
    consumed_energy: float,
    consumed_mineral: float,
    toxin_conc: float,
    palatability: float,
    flora_toxin_vec: np.ndarray,
    blob_detox_vec: np.ndarray,
    blob_g_detox: float,
    energy_lock_frac: float = TOXIN_ENERGY_FRACTION,
    palatability_discount: float = PALATABILITY_TOXIN_DISCOUNT,
) -> Tuple[float, float, float, float, float]:
    """
    Evaluate exact 1st-Law chemical defense split & 4D detox matching on a foraging bite.

    Returns:
      (edible_energy, toxin_energy_locked, mineral_avail, match_score, residual_tox)
    Invariant:
      edible_energy + toxin_energy_locked == consumed_energy (exact float64)
    """
    e_edible, e_tox = compute_toxin_energy_split_numba(
        float(consumed_energy), float(toxin_conc), float(energy_lock_frac)
    )
    c_eff = effective_toxicity_numba(
        float(toxin_conc), float(palatability), float(palatability_discount)
    )
    m = detox_match_4d_numba(
        float(blob_detox_vec[0]),
        float(blob_detox_vec[1]),
        float(blob_detox_vec[2]),
        float(blob_detox_vec[3]),
        float(flora_toxin_vec[0]),
        float(flora_toxin_vec[1]),
        float(flora_toxin_vec[2]),
        float(flora_toxin_vec[3]),
        float(blob_g_detox),
    )
    res = c_eff * (1.0 - m) if c_eff > 0.0 else 0.0
    return float(e_edible), float(e_tox), float(consumed_mineral), float(m), float(res)


@njit(nogil=True, inline="always", cache=True)
def _update_jc_fouling_tile(
    r: int,
    c: int,
    t0: float,
    t1: float,
    t2: float,
    t3: float,
    last_flora_vec: np.ndarray,
    jc_fouling: np.ndarray,
    deposit: float,
) -> None:
    """Update tile's Janzen-Connell conspecific signature and fouling level."""
    prev_f = float(jc_fouling[r, c])
    w_old = prev_f * 0.5
    w_new = deposit
    v0 = w_old * float(last_flora_vec[r, c, 0]) + w_new * t0
    v1 = w_old * float(last_flora_vec[r, c, 1]) + w_new * t1
    v2 = w_old * float(last_flora_vec[r, c, 2]) + w_new * t2
    v3 = w_old * float(last_flora_vec[r, c, 3]) + w_new * t3
    nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
    if nrm > 1e-8:
        inv = 1.0 / nrm
        last_flora_vec[r, c, 0] = np.float32(v0 * inv)
        last_flora_vec[r, c, 1] = np.float32(v1 * inv)
        last_flora_vec[r, c, 2] = np.float32(v2 * inv)
        last_flora_vec[r, c, 3] = np.float32(v3 * inv)
    nf = prev_f + deposit
    if nf > 3.0:
        nf = 3.0
    jc_fouling[r, c] = np.float32(nf)


@njit(nogil=True, inline="always", cache=True)
def _deposit_chem_toxin_tile(
    r: int,
    c: int,
    tox_e: float,
    t0: float,
    t1: float,
    t2: float,
    t3: float,
    chem_toxin_energy: np.ndarray,
    chem_toxin_vec: np.ndarray,
) -> None:
    """Conservatively add chemical defense energy to soil_chem_toxin_energy & blend 4D vector."""
    if tox_e <= 0.0:
        return
    prev_e = float(chem_toxin_energy[r, c])
    new_e = prev_e + tox_e
    chem_toxin_energy[r, c] = new_e
    v0 = prev_e * float(chem_toxin_vec[r, c, 0]) + tox_e * t0
    v1 = prev_e * float(chem_toxin_vec[r, c, 1]) + tox_e * t1
    v2 = prev_e * float(chem_toxin_vec[r, c, 2]) + tox_e * t2
    v3 = prev_e * float(chem_toxin_vec[r, c, 3]) + tox_e * t3
    nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
    if nrm > 1e-8:
        inv = 1.0 / nrm
        chem_toxin_vec[r, c, 0] = np.float32(v0 * inv)
        chem_toxin_vec[r, c, 1] = np.float32(v1 * inv)
        chem_toxin_vec[r, c, 2] = np.float32(v2 * inv)
        chem_toxin_vec[r, c, 3] = np.float32(v3 * inv)


@njit(nogil=True, cache=True)
def step_flora_lifecycle_numba(
    n_foods: int,
    dt: int,
    is_day: bool,
    base_ripen_rate: float,
    fruit_rot_ticks: int,
    carcass_rate: float,
    fungus_rot_ticks: int,
    stash_rot_ticks: int,
    inv_ts: float,
    # FoodSoA buffers
    xs: np.ndarray,
    ys: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    mineral: np.ndarray,
    kind: np.ndarray,
    golden: np.ndarray,
    age: np.ndarray,
    rot_progress: np.ndarray,
    tile_row: np.ndarray,
    tile_col: np.ndarray,
    on_soil_tile: np.ndarray,
    infectious_strain: np.ndarray,
    infectious_ttl: np.ndarray,
    toxin_vec: np.ndarray,
    toxin_conc: np.ndarray,
    growth_rate: np.ndarray,
    t_opt: np.ndarray,
    canopy: np.ndarray,
    # Soil & climate grids (ny, nx)
    soil_nutrients: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_inorg: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_chem_toxin_energy: np.ndarray,
    soil_chem_toxin_vec: np.ndarray,
    soil_last_flora_vec: np.ndarray,
    soil_jc_fouling: np.ndarray,
    soil_swamp: np.ndarray,
    tile_fruit_counts: np.ndarray,
    temp_field: np.ndarray,
    moisture_field: np.ndarray,
    shelter_buffer: np.ndarray,
    # Output index buffers (size >= n_foods)
    out_rem_idx: np.ndarray,
    out_seed_drop_idx: np.ndarray,
    out_seed_drop_e: np.ndarray,
    out_seed_drop_m: np.ndarray,
    enable_seed_drop: bool,
    seed_drop_energy: float,
    stoich_on: bool = True,
    tox_growth_pen: float = 0.55,
    tox_convex_exp: float = 1.6,
    tox_energy_lock: float = 0.35,
    auto_km: float = 0.35,
    auto_base_r: float = 0.22,
    auto_tox_slope: float = 0.28,
    auto_r_min: float = 0.12,
    auto_r_max: float = 0.55,
) -> Tuple[int, int, int]:
    """
    Advance all foods (sprouts, fruits, golden fruits, carcasses, fungi, stashes)
    with exact 1st-Law float64 Energy and zero-loss float64 Mineral conservation.

    Returns (n_removed, n_transitioned, n_seed_drops).
    `out_rem_idx[:n_removed]` is strictly ascending for O(1) descending swap-remove.
    """
    ny, nx = soil_nutrients.shape
    max_r = ny - 1
    max_c = nx - 1
    n_rem = 0
    n_trans = 0
    n_seed_drops = 0
    dt_f = float(dt)

    for idx in range(n_foods):
        age_t = int(age[idx]) + dt
        age[idx] = np.int32(age_t)

        # Decay infectious carcass TTL if present
        if int(infectious_strain[idx]) >= 0:
            ittl = int(infectious_ttl[idx]) - dt
            if ittl <= 0:
                infectious_strain[idx] = np.int32(-1)
                infectious_ttl[idx] = np.int32(0)
            else:
                infectious_ttl[idx] = np.int32(ittl)

        tr = int(tile_row[idx])
        tc = int(tile_col[idx])
        if 0 <= tr < ny and 0 <= tc < nx:
            r = tr
            c = tc
        else:
            c = int(float(xs[idx]) * inv_ts)
            if c < 0:
                c = 0
            elif c > max_c:
                c = max_c
            r = int(float(ys[idx]) * inv_ts)
            if r < 0:
                r = 0
            elif r > max_r:
                r = max_r

        k_id = int(kind[idx])
        t_loc = float(temp_field[r, c])
        w_loc = float(moisture_field[r, c])

        if k_id == 2:  # Sprout
            e_cur = float(energy[idx])
            m_cur = float(mineral[idx])
            e_tgt = float(max_energy[idx])

            if is_day and base_ripen_rate > 0.0 and t_loc > -2.0 and w_loc >= 0.08:
                need = e_tgt - e_cur
                if need > 0.0:
                    avail = float(soil_nutrients[r, c]) - 0.05
                    if avail > 0.0:
                        tc_val = float(toxin_conc[idx])
                        tox_mult = flora_growth_multiplier_numba(tc_val, tox_growth_pen, tox_convex_exp)
                        g_mult = float(growth_rate[idx])
                        dt_opt = t_loc - float(t_opt[idx])
                        tpc_mult = math.exp(-0.5 * (dt_opt * dt_opt) / (14.0 * 14.0))
                        if tpc_mult < 0.10:
                            tpc_mult = 0.10
                        # Tall canopy intercepts slightly more light (neutral 1.0 at default 0.35); water gates growth
                        can_mult = 0.86 + 0.40 * float(canopy[idx])
                        w_mult = 1.0 if w_loc >= 0.45 else (w_loc / 0.45)
                        eff_rate = base_ripen_rate * dt_f * tox_mult * g_mult * tpc_mult * w_mult * can_mult
                        draw = need if need < eff_rate else eff_rate
                        if avail < draw:
                            draw = avail
                        if draw > 0.0:
                            before_n = float(soil_nutrients[r, c])
                            soil_nutrients[r, c] = before_n - draw
                            actual_e = before_n - float(soil_nutrients[r, c])
                            e_cur += actual_e
                            energy[idx] = e_cur

                            # Flexible autotroph mineral uptake (zero-loss, gated on stoich_on)
                            if stoich_on:
                                m_avail = float(soil_mineral_inorg[r, c])
                                if m_avail > 0.0 and actual_e > 0.0:
                                    r_m = autotroph_mineral_ratio_numba(
                                        m_avail, tc_val, auto_km, auto_base_r, auto_tox_slope, auto_r_min, auto_r_max
                                    )
                                    m_draw = actual_e * r_m
                                    if m_draw > m_avail:
                                        m_draw = m_avail
                                    before_m = float(soil_mineral_inorg[r, c])
                                    soil_mineral_inorg[r, c] = before_m - m_draw
                                    actual_m = before_m - float(soil_mineral_inorg[r, c])
                                    m_cur += actual_m
                                    mineral[idx] = m_cur

            if e_cur >= e_tgt - 1e-4:
                new_k = 1 if golden[idx] else 0
                kind[idx] = np.int8(new_k)
                age[idx] = np.int32(0)
                rot_progress[idx] = np.float32(0.0)
                n_trans += 1
                _update_jc_fouling_tile(
                    r, c,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_last_flora_vec, soil_jc_fouling, 0.20,
                )
            elif age_t >= 1400:
                # Stunted sprout rots back conservatively
                tc_val = float(toxin_conc[idx])
                rem_e, tox_e = compute_toxin_energy_split_numba(e_cur, tc_val, tox_energy_lock)
                _deposit_chem_toxin_tile(
                    r, c, tox_e,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_chem_toxin_energy, soil_chem_toxin_vec,
                )
                hum_add = (0.15 * rem_e) if soil_swamp[r, c] > 0 else (0.52 * rem_e)
                det_add = rem_e - hum_add
                soil_humus[r, c] += hum_add
                soil_detritus[r, c] += det_add
                soil_mineral_org[r, c] += m_cur
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                _update_jc_fouling_tile(
                    r, c,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_last_flora_vec, soil_jc_fouling, 0.35,
                )
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif k_id == 0 or k_id == 1:  # Ripe or golden fruit
            if fruit_rot_ticks > 0 and age_t >= fruit_rot_ticks:
                rot_e = float(energy[idx])
                rot_m = float(mineral[idx])
                # Optional seed shedding strictly deducted from rotting fruit (exact E & M)
                if enable_seed_drop and rot_e > seed_drop_energy + 0.02:
                    s_e = seed_drop_energy
                    s_m = rot_m * (s_e / rot_e) if rot_e > 0.0 else 0.0
                    if s_m > rot_m:
                        s_m = rot_m
                    rot_e = rot_e - s_e
                    rot_m = rot_m - s_m
                    out_seed_drop_idx[n_seed_drops] = np.int32(idx)
                    out_seed_drop_e[n_seed_drops] = s_e
                    out_seed_drop_m[n_seed_drops] = s_m
                    n_seed_drops += 1

                tc_val = float(toxin_conc[idx])
                rem_e, tox_e = compute_toxin_energy_split_numba(rot_e, tc_val, tox_energy_lock)
                _deposit_chem_toxin_tile(
                    r, c, tox_e,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_chem_toxin_energy, soil_chem_toxin_vec,
                )
                hum_add = (0.15 * rem_e) if soil_swamp[r, c] > 0 else (0.52 * rem_e)
                det_add = rem_e - hum_add
                soil_humus[r, c] += hum_add
                soil_detritus[r, c] += det_add
                soil_mineral_org[r, c] += rot_m
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                _update_jc_fouling_tile(
                    r, c,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_last_flora_vec, soil_jc_fouling, 0.35,
                )
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif k_id == 3:  # Carcass
            e_cur = float(energy[idx])
            m_cur = float(mineral[idx])
            mult = 2.0 if soil_swamp[r, c] > 0 else 1.0
            dec_e = carcass_rate * dt_f * mult
            if e_cur < dec_e:
                dec_e = e_cur
            if dec_e > 0.0:
                frac = dec_e / e_cur if e_cur > 0.0 else 1.0
                dec_m = m_cur * frac
                if dec_m > m_cur:
                    dec_m = m_cur
                new_e = e_cur - dec_e
                actual_e = e_cur - new_e
                new_m = m_cur - dec_m
                actual_m = m_cur - new_m
                e_cur = new_e
                m_cur = new_m
                energy[idx] = e_cur
                mineral[idx] = m_cur
                soil_detritus[r, c] += actual_e
                soil_mineral_org[r, c] += actual_m
            if e_cur <= 0.02:
                if e_cur > 0.0:
                    soil_detritus[r, c] += e_cur
                    energy[idx] = 0.0
                if m_cur > 0.0:
                    soil_mineral_org[r, c] += m_cur
                    mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif k_id == 4:  # Fungus
            if fungus_rot_ticks > 0 and age_t >= fungus_rot_ticks:
                rot_e = float(energy[idx])
                rot_m = float(mineral[idx])
                tc_val = float(toxin_conc[idx])
                rem_e, tox_e = compute_toxin_energy_split_numba(rot_e, tc_val, tox_energy_lock)
                _deposit_chem_toxin_tile(
                    r, c, tox_e,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_chem_toxin_energy, soil_chem_toxin_vec,
                )
                soil_humus[r, c] += rem_e
                soil_mineral_org[r, c] += rot_m
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif k_id == 5:  # Stash (cold-burrow preservation & foul fermentation)
            det_rc = float(soil_detritus[r, c])
            is_foul = (det_rc >= 0.22) or (soil_swamp[r, c] > 0)
            sh_buf = float(shelter_buffer[r, c])
            rot_inc = stash_rot_multiplier_numba(t_loc, sh_buf) * float(dt)
            rp = float(rot_progress[idx]) + rot_inc
            rot_progress[idx] = np.float32(rp)

            if is_foul and age_t >= 120 and sh_buf <= 0.10:
                # Unburrowed stash in foul detritus/swamp ferments into fungus
                draw_e = 0.40 if det_rc >= 0.40 else det_rc
                if draw_e < 0.0:
                    draw_e = 0.0
                before_det = float(soil_detritus[r, c])
                soil_detritus[r, c] = before_det - draw_e
                actual_draw_e = before_det - float(soil_detritus[r, c])
                # Pull proportional organic mineral if available
                if stoich_on:
                    m_org = float(soil_mineral_org[r, c])
                    if m_org > 0.0 and before_det > 1e-8 and actual_draw_e > 0.0:
                        draw_m = m_org * (actual_draw_e / before_det)
                        if draw_m > m_org:
                            draw_m = m_org
                        before_m = float(soil_mineral_org[r, c])
                        soil_mineral_org[r, c] = before_m - draw_m
                        actual_draw_m = before_m - float(soil_mineral_org[r, c])
                        mineral[idx] = float(mineral[idx]) + actual_draw_m
                new_fung_e = float(energy[idx]) + actual_draw_e
                energy[idx] = new_fung_e
                max_energy[idx] = new_fung_e
                kind[idx] = np.int8(4)
                age[idx] = np.int32(0)
                rot_progress[idx] = np.float32(0.0)
                if on_soil_tile[idx]:
                    if tile_fruit_counts[r, c] > 0:
                        tile_fruit_counts[r, c] -= 1
                    on_soil_tile[idx] = False
                n_trans += 1
            elif stash_rot_ticks > 0 and rp >= float(stash_rot_ticks):
                soil_humus[r, c] += float(energy[idx])
                soil_mineral_org[r, c] += float(mineral[idx])
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

    return n_rem, n_trans, n_seed_drops


@njit(nogil=True, cache=True)
def step_seeds_dormancy_numba(
    n_seeds: int,
    dt: int,
    decay_rate: float,
    run_germination: bool,
    base_germ_prob: float,
    tile_fruit_cap: int,
    # SeedBankSoA buffers
    seed_energy: np.ndarray,
    seed_mineral: np.ndarray,
    seed_age: np.ndarray,
    seed_max_age: np.ndarray,
    seed_tile_row: np.ndarray,
    seed_tile_col: np.ndarray,
    seed_toxin_vec: np.ndarray,
    seed_dormancy_temp: np.ndarray,
    # Soil & climate fields
    soil_nutrients: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_chem_toxin_energy: np.ndarray,
    soil_last_flora_vec: np.ndarray,
    soil_jc_fouling: np.ndarray,
    tile_fruit_counts: np.ndarray,
    temp_field: np.ndarray,
    moisture_field: np.ndarray,
    rand_u: np.ndarray,
    # Outputs (ascending indices)
    out_germ_idx: np.ndarray,
    out_dead_idx: np.ndarray,
    min_moisture: float = 0.20,
    jc_dot_thresh: float = 0.85,
    jc_penalty_coeff: float = 1.5,
) -> Tuple[int, int]:
    """
    Advance dormant seeds with strict 1st-Law energy & zero-loss mineral conservation:
    - Each tick pays `decay_rate * E * dt` to `soil_detritus` and proportional M to `soil_mineral_org`.
    - Expired seeds return 100% of remaining (E, M) to soil.
    - When `run_germination` is True, evaluates dormancy temp, moisture >= 0.20,
      and Janzen-Connell + allelopathy germination probabilities.
    """
    ny, nx = soil_detritus.shape
    n_germ = 0
    n_dead = 0

    for i in range(n_seeds):
        r = int(seed_tile_row[i])
        c = int(seed_tile_col[i])
        if r < 0:
            r = 0
        elif r >= ny:
            r = ny - 1
        if c < 0:
            c = 0
        elif c >= nx:
            c = nx - 1

        e_cur = float(seed_energy[i])
        m_cur = float(seed_mineral[i])
        age_t = int(seed_age[i]) + dt
        seed_age[i] = np.int32(age_t)

        # Dormant maintenance decay to soil detritus + organic mineral
        if e_cur > 0.0 and decay_rate > 0.0:
            d_e = e_cur * decay_rate * float(dt)
            if d_e > e_cur:
                d_e = e_cur
            frac = d_e / e_cur
            d_m = m_cur * frac
            if d_m > m_cur:
                d_m = m_cur
            new_e = e_cur - d_e
            actual_e = e_cur - new_e
            new_m = m_cur - d_m
            actual_m = m_cur - new_m
            e_cur = new_e
            m_cur = new_m
            seed_energy[i] = e_cur
            seed_mineral[i] = m_cur
            soil_detritus[r, c] += actual_e
            soil_mineral_org[r, c] += actual_m

        if age_t >= int(seed_max_age[i]) or e_cur <= 1e-4:
            if e_cur > 0.0:
                soil_detritus[r, c] += e_cur
                seed_energy[i] = 0.0
            if m_cur > 0.0:
                soil_mineral_org[r, c] += m_cur
                seed_mineral[i] = 0.0
            out_dead_idx[n_dead] = np.int32(i)
            n_dead += 1
            continue

        if run_germination:
            t_loc = float(temp_field[r, c])
            w_loc = float(moisture_field[r, c])
            if (
                t_loc >= float(seed_dormancy_temp[i])
                and w_loc >= min_moisture
                and float(soil_nutrients[r, c]) >= 0.05
                and int(tile_fruit_counts[r, c]) < tile_fruit_cap
            ):
                jc_mult = janzen_connell_germination_mult_numba(
                    float(seed_toxin_vec[i, 0]),
                    float(seed_toxin_vec[i, 1]),
                    float(seed_toxin_vec[i, 2]),
                    float(seed_toxin_vec[i, 3]),
                    float(soil_last_flora_vec[r, c, 0]),
                    float(soil_last_flora_vec[r, c, 1]),
                    float(soil_last_flora_vec[r, c, 2]),
                    float(soil_last_flora_vec[r, c, 3]),
                    float(soil_jc_fouling[r, c]),
                    float(soil_chem_toxin_energy[r, c]),
                    jc_dot_thresh,
                    jc_penalty_coeff,
                )
                prob = base_germ_prob * jc_mult
                if float(rand_u[i]) < prob:
                    out_germ_idx[n_germ] = np.int32(i)
                    n_germ += 1

    return n_germ, n_dead


# ---------------------------------------------------------------------------
# Wave P2A Strictly-Lossless HPC Kernels (fastmath=False STRICTLY)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _step_flora_lifecycle_serial_with_counts(
    n_foods: int,
    dt: int,
    is_day: bool,
    base_ripen_rate: float,
    fruit_rot_ticks: int,
    carcass_rate: float,
    fungus_rot_ticks: int,
    stash_rot_ticks: int,
    inv_ts: float,
    xs: np.ndarray,
    ys: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    mineral: np.ndarray,
    kind: np.ndarray,
    golden: np.ndarray,
    age: np.ndarray,
    rot_progress: np.ndarray,
    tile_row: np.ndarray,
    tile_col: np.ndarray,
    on_soil_tile: np.ndarray,
    creator_id: np.ndarray,
    infectious_strain: np.ndarray,
    infectious_ttl: np.ndarray,
    toxin_vec: np.ndarray,
    toxin_conc: np.ndarray,
    growth_rate: np.ndarray,
    t_opt: np.ndarray,
    canopy: np.ndarray,
    kind_counts: np.ndarray,
    soil_nutrients: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_inorg: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_chem_toxin_energy: np.ndarray,
    soil_chem_toxin_vec: np.ndarray,
    soil_last_flora_vec: np.ndarray,
    soil_jc_fouling: np.ndarray,
    soil_swamp: np.ndarray,
    tile_fruit_counts: np.ndarray,
    temp_field: np.ndarray,
    moisture_field: np.ndarray,
    shelter_buffer: np.ndarray,
    out_rem_idx: np.ndarray,
    out_seed_drop_idx: np.ndarray,
    out_seed_drop_e: np.ndarray,
    out_seed_drop_m: np.ndarray,
    enable_seed_drop: bool,
    seed_drop_energy: float,
    stoich_on: bool,
    tox_growth_pen: float,
    tox_convex_exp: float,
    tox_energy_lock: float,
    auto_km: float,
    auto_base_r: float,
    auto_tox_slope: float,
    auto_r_min: float,
    auto_r_max: float,
) -> Tuple[int, int, int]:
    """Serial flora lifecycle step updating FoodSoA.kind_counts[6] in O(1) on transitions."""
    ny, nx = soil_nutrients.shape
    max_r = ny - 1
    max_c = nx - 1
    n_rem = 0
    n_trans = 0
    n_seed_drops = 0
    dt_f = float(dt)

    for idx in range(n_foods):
        age_t = int(age[idx]) + dt
        age[idx] = np.int32(age_t)

        if int(infectious_strain[idx]) >= 0:
            ittl = int(infectious_ttl[idx]) - dt
            if ittl <= 0:
                infectious_strain[idx] = np.int32(-1)
                infectious_ttl[idx] = np.int32(0)
            else:
                infectious_ttl[idx] = np.int32(ittl)

        k_id = int(kind[idx])

        # Fast-skip non-rotting ripe fruits & fungi before touching grid arrays
        if k_id == 0 or k_id == 1:
            if fruit_rot_ticks <= 0 or age_t < fruit_rot_ticks:
                continue
        elif k_id == 4:
            if fungus_rot_ticks <= 0 or age_t < fungus_rot_ticks:
                continue

        tr = int(tile_row[idx])
        tc = int(tile_col[idx])
        if 0 <= tr < ny and 0 <= tc < nx:
            r = tr
            c = tc
        else:
            c = int(float(xs[idx]) * inv_ts)
            if c < 0:
                c = 0
            elif c > max_c:
                c = max_c
            r = int(float(ys[idx]) * inv_ts)
            if r < 0:
                r = 0
            elif r > max_r:
                r = max_r

        if k_id == 2:  # Sprout
            e_cur = float(energy[idx])
            m_cur = float(mineral[idx])
            e_tgt = float(max_energy[idx])
            t_loc = float(temp_field[r, c])
            w_loc = float(moisture_field[r, c])

            if is_day and base_ripen_rate > 0.0 and t_loc > -2.0 and w_loc >= 0.08:
                need = e_tgt - e_cur
                if need > 0.0:
                    avail = float(soil_nutrients[r, c]) - 0.05
                    if avail > 0.0:
                        tc_val = float(toxin_conc[idx])
                        tox_mult = flora_growth_multiplier_numba(tc_val, tox_growth_pen, tox_convex_exp)
                        g_mult = float(growth_rate[idx])
                        dt_opt = t_loc - float(t_opt[idx])
                        tpc_mult = math.exp(-0.5 * (dt_opt * dt_opt) / (14.0 * 14.0))
                        if tpc_mult < 0.10:
                            tpc_mult = 0.10
                        can_mult = 0.86 + 0.40 * float(canopy[idx])
                        w_mult = 1.0 if w_loc >= 0.45 else (w_loc / 0.45)
                        eff_rate = base_ripen_rate * dt_f * tox_mult * g_mult * tpc_mult * w_mult * can_mult
                        draw = need if need < eff_rate else eff_rate
                        if avail < draw:
                            draw = avail
                        if draw > 0.0:
                            before_n = float(soil_nutrients[r, c])
                            soil_nutrients[r, c] = before_n - draw
                            actual_e = before_n - float(soil_nutrients[r, c])
                            e_cur += actual_e
                            energy[idx] = e_cur

                            if stoich_on:
                                m_avail = float(soil_mineral_inorg[r, c])
                                if m_avail > 0.0 and actual_e > 0.0:
                                    r_m = autotroph_mineral_ratio_numba(
                                        m_avail, tc_val, auto_km, auto_base_r, auto_tox_slope, auto_r_min, auto_r_max
                                    )
                                    m_draw = actual_e * r_m
                                    if m_draw > m_avail:
                                        m_draw = m_avail
                                    before_m = float(soil_mineral_inorg[r, c])
                                    soil_mineral_inorg[r, c] = before_m - m_draw
                                    actual_m = before_m - float(soil_mineral_inorg[r, c])
                                    m_cur += actual_m
                                    mineral[idx] = m_cur

            if e_cur >= e_tgt - 1e-4:
                new_k = 1 if golden[idx] else 0
                kind[idx] = np.int8(new_k)
                if kind_counts[2] > 0:
                    kind_counts[2] -= np.int32(1)
                kind_counts[new_k] += np.int32(1)
                age[idx] = np.int32(0)
                rot_progress[idx] = np.float32(0.0)
                n_trans += 1
                _update_jc_fouling_tile(
                    r, c,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_last_flora_vec, soil_jc_fouling, 0.20,
                )
            elif age_t >= 1400:
                tc_val = float(toxin_conc[idx])
                rem_e, tox_e = compute_toxin_energy_split_numba(e_cur, tc_val, tox_energy_lock)
                _deposit_chem_toxin_tile(
                    r, c, tox_e,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_chem_toxin_energy, soil_chem_toxin_vec,
                )
                hum_add = (0.15 * rem_e) if soil_swamp[r, c] > 0 else (0.52 * rem_e)
                det_add = rem_e - hum_add
                soil_humus[r, c] += hum_add
                soil_detritus[r, c] += det_add
                soil_mineral_org[r, c] += m_cur
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                _update_jc_fouling_tile(
                    r, c,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_last_flora_vec, soil_jc_fouling, 0.35,
                )
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif k_id == 0 or k_id == 1:  # Rotting ripe/golden fruit
            rot_e = float(energy[idx])
            rot_m = float(mineral[idx])
            if enable_seed_drop and rot_e > seed_drop_energy + 0.02:
                s_e = seed_drop_energy
                s_m = rot_m * (s_e / rot_e) if rot_e > 0.0 else 0.0
                if s_m > rot_m:
                    s_m = rot_m
                rot_e = rot_e - s_e
                rot_m = rot_m - s_m
                out_seed_drop_idx[n_seed_drops] = np.int32(idx)
                out_seed_drop_e[n_seed_drops] = s_e
                out_seed_drop_m[n_seed_drops] = s_m
                n_seed_drops += 1

            tc_val = float(toxin_conc[idx])
            rem_e, tox_e = compute_toxin_energy_split_numba(rot_e, tc_val, tox_energy_lock)
            _deposit_chem_toxin_tile(
                r, c, tox_e,
                float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                soil_chem_toxin_energy, soil_chem_toxin_vec,
            )
            hum_add = (0.15 * rem_e) if soil_swamp[r, c] > 0 else (0.52 * rem_e)
            det_add = rem_e - hum_add
            soil_humus[r, c] += hum_add
            soil_detritus[r, c] += det_add
            soil_mineral_org[r, c] += rot_m
            energy[idx] = 0.0
            mineral[idx] = 0.0
            if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                tile_fruit_counts[r, c] -= 1
            _update_jc_fouling_tile(
                r, c,
                float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                soil_last_flora_vec, soil_jc_fouling, 0.35,
            )
            out_rem_idx[n_rem] = np.int32(idx)
            n_rem += 1

        elif k_id == 3:  # Carcass
            e_cur = float(energy[idx])
            m_cur = float(mineral[idx])
            mult = 2.0 if soil_swamp[r, c] > 0 else 1.0
            dec_e = carcass_rate * dt_f * mult
            if e_cur < dec_e:
                dec_e = e_cur
            if dec_e > 0.0:
                frac = dec_e / e_cur if e_cur > 0.0 else 1.0
                dec_m = m_cur * frac
                if dec_m > m_cur:
                    dec_m = m_cur
                new_e = e_cur - dec_e
                actual_e = e_cur - new_e
                new_m = m_cur - dec_m
                actual_m = m_cur - new_m
                e_cur = new_e
                m_cur = new_m
                energy[idx] = e_cur
                mineral[idx] = m_cur
                soil_detritus[r, c] += actual_e
                soil_mineral_org[r, c] += actual_m
            if e_cur <= 0.02:
                if e_cur > 0.0:
                    soil_detritus[r, c] += e_cur
                    energy[idx] = 0.0
                if m_cur > 0.0:
                    soil_mineral_org[r, c] += m_cur
                    mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif k_id == 4:  # Rotting fungus
            rot_e = float(energy[idx])
            rot_m = float(mineral[idx])
            tc_val = float(toxin_conc[idx])
            rem_e, tox_e = compute_toxin_energy_split_numba(rot_e, tc_val, tox_energy_lock)
            _deposit_chem_toxin_tile(
                r, c, tox_e,
                float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                soil_chem_toxin_energy, soil_chem_toxin_vec,
            )
            soil_humus[r, c] += rem_e
            soil_mineral_org[r, c] += rot_m
            energy[idx] = 0.0
            mineral[idx] = 0.0
            if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                tile_fruit_counts[r, c] -= 1
            out_rem_idx[n_rem] = np.int32(idx)
            n_rem += 1

        elif k_id == 5:  # Stash
            t_loc = float(temp_field[r, c])
            det_rc = float(soil_detritus[r, c])
            is_foul = (det_rc >= 0.22) or (soil_swamp[r, c] > 0)
            sh_buf = float(shelter_buffer[r, c])
            rot_inc = stash_rot_multiplier_numba(t_loc, sh_buf) * float(dt)
            rp = float(rot_progress[idx]) + rot_inc
            rot_progress[idx] = np.float32(rp)

            if is_foul and age_t >= 120 and sh_buf <= 0.10:
                draw_e = 0.40 if det_rc >= 0.40 else det_rc
                if draw_e < 0.0:
                    draw_e = 0.0
                before_det = float(soil_detritus[r, c])
                soil_detritus[r, c] = before_det - draw_e
                actual_draw_e = before_det - float(soil_detritus[r, c])
                if stoich_on:
                    m_org = float(soil_mineral_org[r, c])
                    if m_org > 0.0 and before_det > 1e-8 and actual_draw_e > 0.0:
                        draw_m = m_org * (actual_draw_e / before_det)
                        if draw_m > m_org:
                            draw_m = m_org
                        before_m = float(soil_mineral_org[r, c])
                        soil_mineral_org[r, c] = before_m - draw_m
                        actual_draw_m = before_m - float(soil_mineral_org[r, c])
                        mineral[idx] = float(mineral[idx]) + actual_draw_m
                new_fung_e = float(energy[idx]) + actual_draw_e
                energy[idx] = new_fung_e
                max_energy[idx] = new_fung_e
                creator_id[idx] = np.int32(0)
                kind[idx] = np.int8(4)
                if kind_counts[5] > 0:
                    kind_counts[5] -= np.int32(1)
                kind_counts[4] += np.int32(1)
                age[idx] = np.int32(0)
                rot_progress[idx] = np.float32(0.0)
                if on_soil_tile[idx]:
                    if tile_fruit_counts[r, c] > 0:
                        tile_fruit_counts[r, c] -= 1
                    on_soil_tile[idx] = False
                n_trans += 1
            elif stash_rot_ticks > 0 and rp >= float(stash_rot_ticks):
                soil_humus[r, c] += float(energy[idx])
                soil_mineral_org[r, c] += float(mineral[idx])
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

    return n_rem, n_trans, n_seed_drops


@njit(nogil=True, parallel=True, cache=True)
def _step_flora_lifecycle_phase1_parallel(
    n_foods: int,
    dt: int,
    is_day: bool,
    base_ripen_rate: float,
    fruit_rot_ticks: int,
    fungus_rot_ticks: int,
    stash_rot_ticks: int,
    inv_ts: float,
    ny: int,
    nx: int,
    xs: np.ndarray,
    ys: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    kind: np.ndarray,
    age: np.ndarray,
    rot_progress: np.ndarray,
    tile_row: np.ndarray,
    tile_col: np.ndarray,
    infectious_strain: np.ndarray,
    infectious_ttl: np.ndarray,
    toxin_conc: np.ndarray,
    growth_rate: np.ndarray,
    t_opt: np.ndarray,
    canopy: np.ndarray,
    soil_nutrients: np.ndarray,
    soil_detritus: np.ndarray,
    soil_swamp: np.ndarray,
    temp_field: np.ndarray,
    moisture_field: np.ndarray,
    shelter_buffer: np.ndarray,
    out_action: np.ndarray,
    out_rate: np.ndarray,
    out_tr: np.ndarray,
    out_tc: np.ndarray,
    tox_growth_pen: float,
    tox_convex_exp: float,
) -> None:
    """
    Phase 1 (race-free prange): advance ages/TTLs, evaluate sprout TPC+toxin growth rates
    and stash refrigeration rot multipliers into per-food buffers without writing soil grids.
    """
    max_r = ny - 1
    max_c = nx - 1
    dt_f = float(dt)

    for idx in prange(n_foods):
        age_t = int(age[idx]) + dt
        age[idx] = np.int32(age_t)

        if int(infectious_strain[idx]) >= 0:
            ittl = int(infectious_ttl[idx]) - dt
            if ittl <= 0:
                infectious_strain[idx] = np.int32(-1)
                infectious_ttl[idx] = np.int32(0)
            else:
                infectious_ttl[idx] = np.int32(ittl)

        k_id = int(kind[idx])
        if k_id == 0 or k_id == 1:
            if fruit_rot_ticks > 0 and age_t >= fruit_rot_ticks:
                tr = int(tile_row[idx])
                tc = int(tile_col[idx])
                if 0 <= tr < ny and 0 <= tc < nx:
                    r = tr
                    c = tc
                else:
                    c = int(float(xs[idx]) * inv_ts)
                    c = 0 if c < 0 else (max_c if c > max_c else c)
                    r = int(float(ys[idx]) * inv_ts)
                    r = 0 if r < 0 else (max_r if r > max_r else r)
                out_tr[idx] = np.int32(r)
                out_tc[idx] = np.int32(c)
                out_action[idx] = np.int8(2)  # _LC_ACT_FRUIT_ROT
            else:
                out_action[idx] = np.int8(0)
            continue

        if k_id == 4:
            if fungus_rot_ticks > 0 and age_t >= fungus_rot_ticks:
                tr = int(tile_row[idx])
                tc = int(tile_col[idx])
                if 0 <= tr < ny and 0 <= tc < nx:
                    r = tr
                    c = tc
                else:
                    c = int(float(xs[idx]) * inv_ts)
                    c = 0 if c < 0 else (max_c if c > max_c else c)
                    r = int(float(ys[idx]) * inv_ts)
                    r = 0 if r < 0 else (max_r if r > max_r else r)
                out_tr[idx] = np.int32(r)
                out_tc[idx] = np.int32(c)
                out_action[idx] = np.int8(4)  # _LC_ACT_FUNGUS_ROT
            else:
                out_action[idx] = np.int8(0)
            continue

        tr = int(tile_row[idx])
        tc = int(tile_col[idx])
        if 0 <= tr < ny and 0 <= tc < nx:
            r = tr
            c = tc
        else:
            c = int(float(xs[idx]) * inv_ts)
            c = 0 if c < 0 else (max_c if c > max_c else c)
            r = int(float(ys[idx]) * inv_ts)
            r = 0 if r < 0 else (max_r if r > max_r else r)

        if k_id == 2:  # Sprout
            e_cur = float(energy[idx])
            e_tgt = float(max_energy[idx])
            eff_rate = 0.0
            if is_day and base_ripen_rate > 0.0:
                need = e_tgt - e_cur
                if need > 0.0:
                    t_loc = float(temp_field[r, c])
                    w_loc = float(moisture_field[r, c])
                    if t_loc > -2.0 and w_loc >= 0.08 and float(soil_nutrients[r, c]) > 0.05:
                        tc_val = float(toxin_conc[idx])
                        tox_mult = flora_growth_multiplier_numba(tc_val, tox_growth_pen, tox_convex_exp)
                        g_mult = float(growth_rate[idx])
                        dt_opt = t_loc - float(t_opt[idx])
                        tpc_mult = math.exp(-0.5 * (dt_opt * dt_opt) / (14.0 * 14.0))
                        if tpc_mult < 0.10:
                            tpc_mult = 0.10
                        can_mult = 0.86 + 0.40 * float(canopy[idx])
                        w_mult = 1.0 if w_loc >= 0.45 else (w_loc / 0.45)
                        eff_rate = base_ripen_rate * dt_f * tox_mult * g_mult * tpc_mult * w_mult * can_mult
                        if need < eff_rate:
                            eff_rate = need
            if eff_rate > 0.0 or e_cur >= e_tgt - 1e-4 or age_t >= 1400:
                out_tr[idx] = np.int32(r)
                out_tc[idx] = np.int32(c)
                out_rate[idx] = eff_rate
                out_action[idx] = np.int8(1)  # _LC_ACT_SPROUT
            else:
                out_action[idx] = np.int8(0)
        elif k_id == 3:  # Carcass
            out_tr[idx] = np.int32(r)
            out_tc[idx] = np.int32(c)
            out_action[idx] = np.int8(3)  # _LC_ACT_CARCASS
        elif k_id == 5:  # Stash
            t_loc = float(temp_field[r, c])
            sh_buf = float(shelter_buffer[r, c])
            rot_inc = stash_rot_multiplier_numba(t_loc, sh_buf) * dt_f
            rp = float(rot_progress[idx]) + rot_inc
            rot_progress[idx] = np.float32(rp)
            # Defer detritus check to Phase 2 scatter so same-tick fruit rot detritus matches serial bit-exactly
            if (age_t >= 120 and sh_buf <= 0.10) or (
                stash_rot_ticks > 0 and rp >= float(stash_rot_ticks)
            ):
                out_tr[idx] = np.int32(r)
                out_tc[idx] = np.int32(c)
                out_rate[idx] = sh_buf
                out_action[idx] = np.int8(5)  # _LC_ACT_STASH
            else:
                out_action[idx] = np.int8(0)
        else:
            out_action[idx] = np.int8(0)


@njit(nogil=True, cache=True)
def _step_flora_lifecycle_phase2_scatter(
    n_foods: int,
    dt: int,
    carcass_rate: float,
    stash_rot_ticks: int,
    energy: np.ndarray,
    max_energy: np.ndarray,
    mineral: np.ndarray,
    kind: np.ndarray,
    golden: np.ndarray,
    age: np.ndarray,
    rot_progress: np.ndarray,
    on_soil_tile: np.ndarray,
    creator_id: np.ndarray,
    toxin_vec: np.ndarray,
    toxin_conc: np.ndarray,
    kind_counts: np.ndarray,
    in_action: np.ndarray,
    in_rate: np.ndarray,
    in_tr: np.ndarray,
    in_tc: np.ndarray,
    soil_nutrients: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_inorg: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_chem_toxin_energy: np.ndarray,
    soil_chem_toxin_vec: np.ndarray,
    soil_last_flora_vec: np.ndarray,
    soil_jc_fouling: np.ndarray,
    soil_swamp: np.ndarray,
    tile_fruit_counts: np.ndarray,
    out_rem_idx: np.ndarray,
    out_seed_drop_idx: np.ndarray,
    out_seed_drop_e: np.ndarray,
    out_seed_drop_m: np.ndarray,
    enable_seed_drop: bool,
    seed_drop_energy: float,
    stoich_on: bool,
    tox_energy_lock: float,
    auto_km: float,
    auto_base_r: float,
    auto_tox_slope: float,
    auto_r_min: float,
    auto_r_max: float,
) -> Tuple[int, int, int]:
    """
    Phase 2 (deterministic strict-float64 serial scatter): executes all soil/mineral
    debits & credits in exact ascending index order, bit-identical to serial lifecycle.
    """
    n_rem = 0
    n_trans = 0
    n_seed_drops = 0
    dt_f = float(dt)

    for idx in range(n_foods):
        act = int(in_action[idx])
        if act == 0:
            continue

        r = int(in_tr[idx])
        c = int(in_tc[idx])

        if act == 1:  # Sprout growth / ripen / stunt-rot
            e_cur = float(energy[idx])
            m_cur = float(mineral[idx])
            e_tgt = float(max_energy[idx])
            req_draw = float(in_rate[idx])
            if req_draw > 0.0:
                avail = float(soil_nutrients[r, c]) - 0.05
                if avail > 0.0:
                    draw = req_draw if req_draw < avail else avail
                    if draw > 0.0:
                        before_n = float(soil_nutrients[r, c])
                        soil_nutrients[r, c] = before_n - draw
                        actual_e = before_n - float(soil_nutrients[r, c])
                        e_cur += actual_e
                        energy[idx] = e_cur

                        if stoich_on:
                            m_avail = float(soil_mineral_inorg[r, c])
                            if m_avail > 0.0 and actual_e > 0.0:
                                r_m = autotroph_mineral_ratio_numba(
                                    m_avail, float(toxin_conc[idx]),
                                    auto_km, auto_base_r, auto_tox_slope, auto_r_min, auto_r_max,
                                )
                                m_draw = actual_e * r_m
                                if m_draw > m_avail:
                                    m_draw = m_avail
                                before_m = float(soil_mineral_inorg[r, c])
                                soil_mineral_inorg[r, c] = before_m - m_draw
                                actual_m = before_m - float(soil_mineral_inorg[r, c])
                                m_cur += actual_m
                                mineral[idx] = m_cur

            if e_cur >= e_tgt - 1e-4:
                new_k = 1 if golden[idx] else 0
                kind[idx] = np.int8(new_k)
                if kind_counts[2] > 0:
                    kind_counts[2] -= np.int32(1)
                kind_counts[new_k] += np.int32(1)
                age[idx] = np.int32(0)
                rot_progress[idx] = np.float32(0.0)
                n_trans += 1
                _update_jc_fouling_tile(
                    r, c,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_last_flora_vec, soil_jc_fouling, 0.20,
                )
            elif int(age[idx]) >= 1400:
                rem_e, tox_e = compute_toxin_energy_split_numba(e_cur, float(toxin_conc[idx]), tox_energy_lock)
                _deposit_chem_toxin_tile(
                    r, c, tox_e,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_chem_toxin_energy, soil_chem_toxin_vec,
                )
                hum_add = (0.15 * rem_e) if soil_swamp[r, c] > 0 else (0.52 * rem_e)
                det_add = rem_e - hum_add
                soil_humus[r, c] += hum_add
                soil_detritus[r, c] += det_add
                soil_mineral_org[r, c] += m_cur
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                _update_jc_fouling_tile(
                    r, c,
                    float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                    float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                    soil_last_flora_vec, soil_jc_fouling, 0.35,
                )
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif act == 2:  # Fruit rot + optional seed drop
            rot_e = float(energy[idx])
            rot_m = float(mineral[idx])
            if enable_seed_drop and rot_e > seed_drop_energy + 0.02:
                s_e = seed_drop_energy
                s_m = rot_m * (s_e / rot_e) if rot_e > 0.0 else 0.0
                if s_m > rot_m:
                    s_m = rot_m
                rot_e = rot_e - s_e
                rot_m = rot_m - s_m
                out_seed_drop_idx[n_seed_drops] = np.int32(idx)
                out_seed_drop_e[n_seed_drops] = s_e
                out_seed_drop_m[n_seed_drops] = s_m
                n_seed_drops += 1

            rem_e, tox_e = compute_toxin_energy_split_numba(rot_e, float(toxin_conc[idx]), tox_energy_lock)
            _deposit_chem_toxin_tile(
                r, c, tox_e,
                float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                soil_chem_toxin_energy, soil_chem_toxin_vec,
            )
            hum_add = (0.15 * rem_e) if soil_swamp[r, c] > 0 else (0.52 * rem_e)
            det_add = rem_e - hum_add
            soil_humus[r, c] += hum_add
            soil_detritus[r, c] += det_add
            soil_mineral_org[r, c] += rot_m
            energy[idx] = 0.0
            mineral[idx] = 0.0
            if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                tile_fruit_counts[r, c] -= 1
            _update_jc_fouling_tile(
                r, c,
                float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                soil_last_flora_vec, soil_jc_fouling, 0.35,
            )
            out_rem_idx[n_rem] = np.int32(idx)
            n_rem += 1

        elif act == 3:  # Carcass decay
            e_cur = float(energy[idx])
            m_cur = float(mineral[idx])
            mult = 2.0 if soil_swamp[r, c] > 0 else 1.0
            dec_e = carcass_rate * dt_f * mult
            if e_cur < dec_e:
                dec_e = e_cur
            if dec_e > 0.0:
                frac = dec_e / e_cur if e_cur > 0.0 else 1.0
                dec_m = m_cur * frac
                if dec_m > m_cur:
                    dec_m = m_cur
                new_e = e_cur - dec_e
                actual_e = e_cur - new_e
                new_m = m_cur - dec_m
                actual_m = m_cur - new_m
                e_cur = new_e
                m_cur = new_m
                energy[idx] = e_cur
                mineral[idx] = m_cur
                soil_detritus[r, c] += actual_e
                soil_mineral_org[r, c] += actual_m
            if e_cur <= 0.02:
                if e_cur > 0.0:
                    soil_detritus[r, c] += e_cur
                    energy[idx] = 0.0
                if m_cur > 0.0:
                    soil_mineral_org[r, c] += m_cur
                    mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

        elif act == 4:  # Fungus rot
            rot_e = float(energy[idx])
            rot_m = float(mineral[idx])
            rem_e, tox_e = compute_toxin_energy_split_numba(rot_e, float(toxin_conc[idx]), tox_energy_lock)
            _deposit_chem_toxin_tile(
                r, c, tox_e,
                float(toxin_vec[idx, 0]), float(toxin_vec[idx, 1]),
                float(toxin_vec[idx, 2]), float(toxin_vec[idx, 3]),
                soil_chem_toxin_energy, soil_chem_toxin_vec,
            )
            soil_humus[r, c] += rem_e
            soil_mineral_org[r, c] += rot_m
            energy[idx] = 0.0
            mineral[idx] = 0.0
            if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                tile_fruit_counts[r, c] -= 1
            out_rem_idx[n_rem] = np.int32(idx)
            n_rem += 1

        elif act == 5:  # Stash fermentation or rot
            det_rc = float(soil_detritus[r, c])
            is_foul = (det_rc >= 0.22) or (soil_swamp[r, c] > 0)
            sh_buf = float(in_rate[idx])
            rp = float(rot_progress[idx])
            if is_foul and int(age[idx]) >= 120 and sh_buf <= 0.10:
                draw_e = 0.40 if det_rc >= 0.40 else det_rc
                if draw_e < 0.0:
                    draw_e = 0.0
                before_det = float(soil_detritus[r, c])
                soil_detritus[r, c] = before_det - draw_e
                actual_draw_e = before_det - float(soil_detritus[r, c])
                if stoich_on:
                    m_org = float(soil_mineral_org[r, c])
                    if m_org > 0.0 and before_det > 1e-8 and actual_draw_e > 0.0:
                        draw_m = m_org * (actual_draw_e / before_det)
                        if draw_m > m_org:
                            draw_m = m_org
                        before_m = float(soil_mineral_org[r, c])
                        soil_mineral_org[r, c] = before_m - draw_m
                        actual_draw_m = before_m - float(soil_mineral_org[r, c])
                        mineral[idx] = float(mineral[idx]) + actual_draw_m
                new_fung_e = float(energy[idx]) + actual_draw_e
                energy[idx] = new_fung_e
                max_energy[idx] = new_fung_e
                creator_id[idx] = np.int32(0)
                kind[idx] = np.int8(4)
                if kind_counts[5] > 0:
                    kind_counts[5] -= np.int32(1)
                kind_counts[4] += np.int32(1)
                age[idx] = np.int32(0)
                rot_progress[idx] = np.float32(0.0)
                if on_soil_tile[idx]:
                    if tile_fruit_counts[r, c] > 0:
                        tile_fruit_counts[r, c] -= 1
                    on_soil_tile[idx] = False
                n_trans += 1
            elif stash_rot_ticks > 0 and rp >= float(stash_rot_ticks):
                soil_humus[r, c] += float(energy[idx])
                soil_mineral_org[r, c] += float(mineral[idx])
                energy[idx] = 0.0
                mineral[idx] = 0.0
                if on_soil_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = np.int32(idx)
                n_rem += 1

    return n_rem, n_trans, n_seed_drops


@njit(nogil=True, cache=True)
def batch_remove_foods_numba(
    rem_indices: np.ndarray,
    n_rem: int,
    descending: bool,
    count: int,
    kind_counts: np.ndarray,
    f_id: np.ndarray,
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_energy: np.ndarray,
    f_max_energy: np.ndarray,
    f_mineral: np.ndarray,
    f_kind: np.ndarray,
    f_golden: np.ndarray,
    f_age: np.ndarray,
    f_max_age: np.ndarray,
    f_rot_progress: np.ndarray,
    f_tile_row: np.ndarray,
    f_tile_col: np.ndarray,
    f_on_soil_tile: np.ndarray,
    f_creator_id: np.ndarray,
    f_inf_strain: np.ndarray,
    f_inf_ttl: np.ndarray,
    f_toxin_vec: np.ndarray,
    f_toxin_conc: np.ndarray,
    f_palatability: np.ndarray,
    f_growth_rate: np.ndarray,
    f_t_opt: np.ndarray,
    f_dormancy_temp: np.ndarray,
    f_canopy: np.ndarray,
    f_dispersal: np.ndarray,
    f_strain_id: np.ndarray,
) -> int:
    """
    Compiled O(n_rem) swap-remove over all FoodSoA buffers, maintaining kind_counts[6] exact
    and zeroing tail conserved fields (energy, mineral, id).
    When descending=True, expects rem_indices[:n_rem] strictly descending;
    when descending=False, expects rem_indices[:n_rem] strictly ascending.
    """
    n = count
    prev_idx = -1
    for step in range(n_rem):
        k = step if descending else (n_rem - 1 - step)
        idx = int(rem_indices[k])
        if idx < 0 or idx >= n or idx == prev_idx:
            continue
        prev_idx = idx
        kc = int(f_kind[idx])
        if 0 <= kc < 6 and kind_counts[kc] > 0:
            kind_counts[kc] -= np.int32(1)
        last = n - 1
        if idx != last:
            f_id[idx] = f_id[last]
            f_x[idx] = f_x[last]
            f_y[idx] = f_y[last]
            f_energy[idx] = f_energy[last]
            f_max_energy[idx] = f_max_energy[last]
            f_mineral[idx] = f_mineral[last]
            f_kind[idx] = f_kind[last]
            f_golden[idx] = f_golden[last]
            f_age[idx] = f_age[last]
            f_max_age[idx] = f_max_age[last]
            f_rot_progress[idx] = f_rot_progress[last]
            f_tile_row[idx] = f_tile_row[last]
            f_tile_col[idx] = f_tile_col[last]
            f_on_soil_tile[idx] = f_on_soil_tile[last]
            f_creator_id[idx] = f_creator_id[last]
            f_inf_strain[idx] = f_inf_strain[last]
            f_inf_ttl[idx] = f_inf_ttl[last]
            f_toxin_vec[idx, 0] = f_toxin_vec[last, 0]
            f_toxin_vec[idx, 1] = f_toxin_vec[last, 1]
            f_toxin_vec[idx, 2] = f_toxin_vec[last, 2]
            f_toxin_vec[idx, 3] = f_toxin_vec[last, 3]
            f_toxin_conc[idx] = f_toxin_conc[last]
            f_palatability[idx] = f_palatability[last]
            f_growth_rate[idx] = f_growth_rate[last]
            f_t_opt[idx] = f_t_opt[last]
            f_dormancy_temp[idx] = f_dormancy_temp[last]
            f_canopy[idx] = f_canopy[last]
            f_dispersal[idx] = f_dispersal[last]
            f_strain_id[idx] = f_strain_id[last]
        f_energy[last] = 0.0
        f_mineral[last] = 0.0
        f_id[last] = np.int32(0)
        n = last
    return n


@njit(nogil=True, cache=True)
def spawn_sprouts_batch_numba(
    n_in: int,
    in_xs: np.ndarray,
    in_ys: np.ndarray,
    in_rows: np.ndarray,
    in_cols: np.ndarray,
    ded_e: float,
    fruit_e: float,
    gold_prob: float,
    as_ripe: bool,
    flora_on: bool,
    stoich_on: bool,
    rock_pad: float,
    rng_seed: np.uint64,
    next_food_id: int,
    next_strain_id: int,
    start_count: int,
    has_soil: bool,
    has_climate: bool,
    # Rock CSR grid
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_len_sq: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    # Soil & climate fields
    soil_nutrients: np.ndarray,
    soil_mineral_inorg: np.ndarray,
    soil_last_flora_vec: np.ndarray,
    tile_fruit_counts: np.ndarray,
    temp_field: np.ndarray,
    # FoodSoA buffers (pre-grown to >= start_count + n_in)
    kind_counts: np.ndarray,
    f_id: np.ndarray,
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_energy: np.ndarray,
    f_max_energy: np.ndarray,
    f_mineral: np.ndarray,
    f_kind: np.ndarray,
    f_golden: np.ndarray,
    f_age: np.ndarray,
    f_max_age: np.ndarray,
    f_rot_progress: np.ndarray,
    f_tile_row: np.ndarray,
    f_tile_col: np.ndarray,
    f_on_soil_tile: np.ndarray,
    f_creator_id: np.ndarray,
    f_inf_strain: np.ndarray,
    f_inf_ttl: np.ndarray,
    f_toxin_vec: np.ndarray,
    f_toxin_conc: np.ndarray,
    f_palatability: np.ndarray,
    f_growth_rate: np.ndarray,
    f_t_opt: np.ndarray,
    f_dormancy_temp: np.ndarray,
    f_canopy: np.ndarray,
    f_dispersal: np.ndarray,
    f_strain_id: np.ndarray,
    auto_km: float = 0.35,
    auto_base_r: float = 0.22,
    auto_tox_slope: float = 0.28,
    auto_r_min: float = 0.12,
    auto_r_max: float = 0.55,
) -> Tuple[int, int, int, int]:
    """
    Batch-spawn sprouts/fruits directly into FoodSoA with rock-CSR collision check,
    strict-float64 rock-blocked energy refund + inorganic mineral uptake, and in-kernel
    SplitMix64/Box-Muller flora genome generation.
    Returns (new_count, new_next_food_id, new_next_strain_id, n_added).
    """
    st = rng_seed
    cnt = start_count
    fid = next_food_id
    sid_next = next_strain_id
    n_added = 0
    e_val = ded_e if ded_e > 0.0 else 0.0

    for k in range(n_in):
        fx = float(in_xs[k])
        fy = float(in_ys[k])
        row = int(in_rows[k])
        col = int(in_cols[k])

        if _point_hits_rock_csr_numba(
            fx, fy, rock_pad,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_len_sq, rock_r,
            rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
        ):
            if has_soil:
                soil_nutrients[row, col] += ded_e
                if tile_fruit_counts[row, col] > 0:
                    tile_fruit_counts[row, col] -= 1
            continue

        st, u_gold = _sm64_u01(st)
        is_gold = u_gold < gold_prob
        target_e = ded_e if as_ripe else fruit_e * (1.2 if is_gold else 1.0)
        kc = (1 if is_gold else 0) if as_ripe else 2

        if flora_on:
            t_loc = float(temp_field[row, col]) if has_climate else 20.0
            st, z0, z1 = _sm64_normal_pair(st)
            st, z2, z3 = _sm64_normal_pair(st)
            use_prev = False
            pv0 = 0.0
            pv1 = 0.0
            pv2 = 0.0
            pv3 = 0.0
            if has_soil:
                pv0 = float(soil_last_flora_vec[row, col, 0])
                pv1 = float(soil_last_flora_vec[row, col, 1])
                pv2 = float(soil_last_flora_vec[row, col, 2])
                pv3 = float(soil_last_flora_vec[row, col, 3])
                if pv0 * pv0 + pv1 * pv1 + pv2 * pv2 + pv3 * pv3 > 0.1:
                    use_prev = True
            if use_prev:
                v0 = pv0 + z0 * 0.35
                v1 = pv1 + z1 * 0.35
                v2 = pv2 + z2 * 0.35
                v3 = pv3 + z3 * 0.35
            else:
                v0 = z0
                v1 = z1
                v2 = z2
                v3 = z3
            nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
            if nrm > 1e-8:
                inv = 1.0 / nrm
                v0 *= inv
                v1 *= inv
                v2 *= inv
                v3 *= inv
            else:
                v0 = 1.0
                v1 = 0.0
                v2 = 0.0
                v3 = 0.0

            st, u_tc = _sm64_u01(st)
            st, u_pal = _sm64_u01(st)
            st, u_gr = _sm64_u01(st)
            st, z_topt, _ = _sm64_normal_pair(st)
            st, u_dtmp = _sm64_u01(st)
            st, u_can = _sm64_u01(st)
            st, u_disp = _sm64_u01(st)

            tc = 0.05 + 0.23 * u_tc
            pal = 0.35 + 0.43 * u_pal
            gr = 0.85 + 0.40 * u_gr
            topt = _clamp_f(t_loc + z_topt * 4.0, 4.0, 42.0)
            dtmp = _clamp_f(t_loc - (4.0 + 8.0 * u_dtmp), 2.0, 24.0)
            can = 0.20 + 0.45 * u_can
            disp = 0.20 + 0.45 * u_disp
            sid = sid_next
            sid_next += 1
        else:
            v0 = 1.0
            v1 = 0.0
            v2 = 0.0
            v3 = 0.0
            tc = 0.0
            pal = 0.5
            gr = 1.0
            topt = 20.0
            dtmp = 8.0
            can = 0.35
            disp = 0.30
            sid = 0

        # Exact 1:1 inorganic mineral uptake (strict IEEE float64)
        m_drawn = 0.0
        if stoich_on and has_soil:
            m_avail = float(soil_mineral_inorg[row, col])
            if m_avail > 0.0:
                r_m = autotroph_mineral_ratio_numba(
                    m_avail, tc, auto_km, auto_base_r, auto_tox_slope, auto_r_min, auto_r_max
                )
                req_m = ded_e * r_m
                if req_m > m_avail:
                    req_m = m_avail
                soil_mineral_inorg[row, col] = m_avail - req_m
                m_drawn = m_avail - float(soil_mineral_inorg[row, col])
                if m_drawn < 0.0:
                    m_drawn = 0.0

        idx = cnt
        f_id[idx] = np.int32(fid)
        f_x[idx] = np.float32(fx)
        f_y[idx] = np.float32(fy)
        f_energy[idx] = e_val
        f_max_energy[idx] = target_e if target_e > 0.0 else 0.0
        f_mineral[idx] = m_drawn
        f_kind[idx] = np.int8(kc)
        f_golden[idx] = is_gold
        f_age[idx] = np.int32(0)
        f_max_age[idx] = np.int32(600)
        f_rot_progress[idx] = np.float32(0.0)
        f_tile_row[idx] = np.int32(row)
        f_tile_col[idx] = np.int32(col)
        f_on_soil_tile[idx] = True
        f_creator_id[idx] = np.int32(0)
        f_inf_strain[idx] = np.int32(-1)
        f_inf_ttl[idx] = np.int32(0)
        f_toxin_vec[idx, 0] = np.float32(v0)
        f_toxin_vec[idx, 1] = np.float32(v1)
        f_toxin_vec[idx, 2] = np.float32(v2)
        f_toxin_vec[idx, 3] = np.float32(v3)
        f_toxin_conc[idx] = np.float32(tc)
        f_palatability[idx] = np.float32(pal)
        f_growth_rate[idx] = np.float32(gr)
        f_t_opt[idx] = np.float32(topt)
        f_dormancy_temp[idx] = np.float32(dtmp)
        f_canopy[idx] = np.float32(can)
        f_dispersal[idx] = np.float32(disp)
        f_strain_id[idx] = np.int32(sid)

        kind_counts[kc] += np.int32(1)
        cnt += 1
        fid += 1
        n_added += 1

    return cnt, fid, sid_next, n_added


@njit(nogil=True, cache=True)
def spawn_fungus_batch_numba(
    n_in: int,
    in_xs: np.ndarray,
    in_ys: np.ndarray,
    in_rows: np.ndarray,
    in_cols: np.ndarray,
    fung_e: float,
    stoich_on: bool,
    rock_pad: float,
    next_food_id: int,
    start_count: int,
    has_soil: bool,
    # Rock CSR grid
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_len_sq: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    # Soil grids
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    tile_fruit_counts: np.ndarray,
    # FoodSoA buffers (pre-grown to >= start_count + n_in)
    kind_counts: np.ndarray,
    f_id: np.ndarray,
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_energy: np.ndarray,
    f_max_energy: np.ndarray,
    f_mineral: np.ndarray,
    f_kind: np.ndarray,
    f_golden: np.ndarray,
    f_age: np.ndarray,
    f_max_age: np.ndarray,
    f_rot_progress: np.ndarray,
    f_tile_row: np.ndarray,
    f_tile_col: np.ndarray,
    f_on_soil_tile: np.ndarray,
    f_creator_id: np.ndarray,
    f_inf_strain: np.ndarray,
    f_inf_ttl: np.ndarray,
    f_toxin_vec: np.ndarray,
    f_toxin_conc: np.ndarray,
    f_palatability: np.ndarray,
    f_growth_rate: np.ndarray,
    f_t_opt: np.ndarray,
    f_dormancy_temp: np.ndarray,
    f_canopy: np.ndarray,
    f_dispersal: np.ndarray,
    f_strain_id: np.ndarray,
) -> Tuple[int, int, int]:
    """
    Batch-spawn saprotrophic fungi directly into FoodSoA with rock-CSR check,
    strict-float64 rock-blocked detritus refund, and organic mineral uptake.
    Returns (new_count, new_next_food_id, n_added).
    """
    cnt = start_count
    fid = next_food_id
    n_added = 0
    e_val = fung_e if fung_e > 0.0 else 0.0

    for k in range(n_in):
        fx = float(in_xs[k])
        fy = float(in_ys[k])
        row = int(in_rows[k])
        col = int(in_cols[k])

        if _point_hits_rock_csr_numba(
            fx, fy, rock_pad,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_len_sq, rock_r,
            rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
        ):
            if has_soil:
                soil_detritus[row, col] += fung_e
                if tile_fruit_counts[row, col] > 0:
                    tile_fruit_counts[row, col] -= 1
            continue

        m_drawn = 0.0
        if stoich_on and has_soil:
            m_avail = float(soil_mineral_org[row, col])
            if m_avail > 0.0:
                req_m = fung_e * 0.25
                if req_m > m_avail:
                    req_m = m_avail
                soil_mineral_org[row, col] = m_avail - req_m
                m_drawn = m_avail - float(soil_mineral_org[row, col])
                if m_drawn < 0.0:
                    m_drawn = 0.0

        idx = cnt
        f_id[idx] = np.int32(fid)
        f_x[idx] = np.float32(fx)
        f_y[idx] = np.float32(fy)
        f_energy[idx] = e_val
        f_max_energy[idx] = e_val
        f_mineral[idx] = m_drawn
        f_kind[idx] = np.int8(4)
        f_golden[idx] = False
        f_age[idx] = np.int32(0)
        f_max_age[idx] = np.int32(600)
        f_rot_progress[idx] = np.float32(0.0)
        f_tile_row[idx] = np.int32(row)
        f_tile_col[idx] = np.int32(col)
        f_on_soil_tile[idx] = True
        f_creator_id[idx] = np.int32(0)
        f_inf_strain[idx] = np.int32(-1)
        f_inf_ttl[idx] = np.int32(0)
        f_toxin_vec[idx, 0] = np.float32(1.0)
        f_toxin_vec[idx, 1] = np.float32(0.0)
        f_toxin_vec[idx, 2] = np.float32(0.0)
        f_toxin_vec[idx, 3] = np.float32(0.0)
        f_toxin_conc[idx] = np.float32(0.0)
        f_palatability[idx] = np.float32(0.5)
        f_growth_rate[idx] = np.float32(1.0)
        f_t_opt[idx] = np.float32(20.0)
        f_dormancy_temp[idx] = np.float32(8.0)
        f_canopy[idx] = np.float32(0.35)
        f_dispersal[idx] = np.float32(0.30)
        f_strain_id[idx] = np.int32(0)

        kind_counts[4] += np.int32(1)
        cnt += 1
        fid += 1
        n_added += 1

    return cnt, fid, n_added


@njit(nogil=True, cache=True)
def step_seeds_dormancy_fast_numba(
    n_seeds: int,
    dt: int,
    decay_rate: float,
    run_germination: bool,
    base_germ_prob: float,
    tile_fruit_cap: int,
    rng_seed: np.uint64,
    seed_energy: np.ndarray,
    seed_mineral: np.ndarray,
    seed_age: np.ndarray,
    seed_max_age: np.ndarray,
    seed_tile_row: np.ndarray,
    seed_tile_col: np.ndarray,
    seed_toxin_vec: np.ndarray,
    seed_dormancy_temp: np.ndarray,
    soil_nutrients: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_chem_toxin_energy: np.ndarray,
    soil_last_flora_vec: np.ndarray,
    soil_jc_fouling: np.ndarray,
    tile_fruit_counts: np.ndarray,
    temp_field: np.ndarray,
    moisture_field: np.ndarray,
    out_germ_idx: np.ndarray,
    out_dead_idx: np.ndarray,
    min_moisture: float = 0.20,
    jc_dot_thresh: float = 0.85,
    jc_penalty_coeff: float = 1.5,
) -> Tuple[int, int]:
    """
    Zero-allocation dormant seed decay & germination step using in-kernel SplitMix64 RNG.
    Strictly fastmath=False for exact float64 energy & mineral conservation.
    """
    ny, nx = soil_detritus.shape
    n_germ = 0
    n_dead = 0
    st = rng_seed
    dt_f = float(dt)

    for i in range(n_seeds):
        r = int(seed_tile_row[i])
        c = int(seed_tile_col[i])
        if r < 0:
            r = 0
        elif r >= ny:
            r = ny - 1
        if c < 0:
            c = 0
        elif c >= nx:
            c = nx - 1

        e_cur = float(seed_energy[i])
        m_cur = float(seed_mineral[i])
        age_t = int(seed_age[i]) + dt
        seed_age[i] = np.int32(age_t)

        if e_cur > 0.0 and decay_rate > 0.0:
            d_e = e_cur * decay_rate * dt_f
            if d_e > e_cur:
                d_e = e_cur
            frac = d_e / e_cur
            d_m = m_cur * frac
            if d_m > m_cur:
                d_m = m_cur
            new_e = e_cur - d_e
            actual_e = e_cur - new_e
            new_m = m_cur - d_m
            actual_m = m_cur - new_m
            e_cur = new_e
            m_cur = new_m
            seed_energy[i] = e_cur
            seed_mineral[i] = m_cur
            soil_detritus[r, c] += actual_e
            soil_mineral_org[r, c] += actual_m

        if age_t >= int(seed_max_age[i]) or e_cur <= 1e-4:
            if e_cur > 0.0:
                soil_detritus[r, c] += e_cur
                seed_energy[i] = 0.0
            if m_cur > 0.0:
                soil_mineral_org[r, c] += m_cur
                seed_mineral[i] = 0.0
            out_dead_idx[n_dead] = np.int32(i)
            n_dead += 1
            continue

        if run_germination:
            if (
                float(temp_field[r, c]) >= float(seed_dormancy_temp[i])
                and float(moisture_field[r, c]) >= min_moisture
                and float(soil_nutrients[r, c]) >= 0.05
                and int(tile_fruit_counts[r, c]) < tile_fruit_cap
            ):
                jc_mult = janzen_connell_germination_mult_numba(
                    float(seed_toxin_vec[i, 0]),
                    float(seed_toxin_vec[i, 1]),
                    float(seed_toxin_vec[i, 2]),
                    float(seed_toxin_vec[i, 3]),
                    float(soil_last_flora_vec[r, c, 0]),
                    float(soil_last_flora_vec[r, c, 1]),
                    float(soil_last_flora_vec[r, c, 2]),
                    float(soil_last_flora_vec[r, c, 3]),
                    float(soil_jc_fouling[r, c]),
                    float(soil_chem_toxin_energy[r, c]),
                    jc_dot_thresh,
                    jc_penalty_coeff,
                )
                prob = base_germ_prob * jc_mult
                st, u = _sm64_u01(st)
                if u < prob:
                    out_germ_idx[n_germ] = np.int32(i)
                    n_germ += 1

    return n_germ, n_dead


@njit(nogil=True, cache=True)
def _seed_bank_remove_at_numba(
    idx: int,
    sb_count: int,
    tile_slots: np.ndarray,
    tile_counts: np.ndarray,
    sb_x: np.ndarray,
    sb_y: np.ndarray,
    sb_energy: np.ndarray,
    sb_mineral: np.ndarray,
    sb_tile_row: np.ndarray,
    sb_tile_col: np.ndarray,
    sb_ring_slot: np.ndarray,
    sb_age: np.ndarray,
    sb_max_age: np.ndarray,
    sb_toxin_vec: np.ndarray,
    sb_toxin_conc: np.ndarray,
    sb_palatability: np.ndarray,
    sb_growth_rate: np.ndarray,
    sb_t_opt: np.ndarray,
    sb_dormancy_temp: np.ndarray,
    sb_canopy: np.ndarray,
    sb_dispersal: np.ndarray,
    sb_strain_id: np.ndarray,
) -> int:
    """Compiled O(1) swap-remove of slot `idx` from SeedBankSoA; returns new sb_count."""
    r_rem = int(sb_tile_row[idx])
    c_rem = int(sb_tile_col[idx])
    slot_rem = int(sb_ring_slot[idx])

    if tile_slots[r_rem, c_rem, slot_rem] == idx:
        tile_slots[r_rem, c_rem, slot_rem] = np.int32(-1)
        if tile_counts[r_rem, c_rem] > 0:
            tile_counts[r_rem, c_rem] -= np.int16(1)

    last = sb_count - 1
    if idx != last:
        r_last = int(sb_tile_row[last])
        c_last = int(sb_tile_col[last])
        slot_last = int(sb_ring_slot[last])

        sb_x[idx] = sb_x[last]
        sb_y[idx] = sb_y[last]
        sb_energy[idx] = sb_energy[last]
        sb_mineral[idx] = sb_mineral[last]
        sb_tile_row[idx] = sb_tile_row[last]
        sb_tile_col[idx] = sb_tile_col[last]
        sb_ring_slot[idx] = sb_ring_slot[last]
        sb_age[idx] = sb_age[last]
        sb_max_age[idx] = sb_max_age[last]
        sb_toxin_vec[idx, 0] = sb_toxin_vec[last, 0]
        sb_toxin_vec[idx, 1] = sb_toxin_vec[last, 1]
        sb_toxin_vec[idx, 2] = sb_toxin_vec[last, 2]
        sb_toxin_vec[idx, 3] = sb_toxin_vec[last, 3]
        sb_toxin_conc[idx] = sb_toxin_conc[last]
        sb_palatability[idx] = sb_palatability[last]
        sb_growth_rate[idx] = sb_growth_rate[last]
        sb_t_opt[idx] = sb_t_opt[last]
        sb_dormancy_temp[idx] = sb_dormancy_temp[last]
        sb_canopy[idx] = sb_canopy[last]
        sb_dispersal[idx] = sb_dispersal[last]
        sb_strain_id[idx] = sb_strain_id[last]

        tile_slots[r_last, c_last, slot_last] = np.int32(idx)

    sb_energy[last] = 0.0
    sb_mineral[last] = 0.0
    return last


@njit(nogil=True, cache=True)
def _seed_bank_insert_one_numba(
    x: float,
    y: float,
    tile_row: int,
    tile_col: int,
    energy: float,
    mineral: float,
    tv0: float,
    tv1: float,
    tv2: float,
    tv3: float,
    toxin_conc: float,
    palatability: float,
    growth_rate: float,
    t_opt: float,
    dormancy_temp: float,
    canopy: float,
    dispersal: float,
    strain_id: int,
    max_age: int,
    ny: int,
    nx: int,
    k_seed: int,
    sb_capacity: int,
    sb_count: int,
    tile_slots: np.ndarray,
    tile_write_ptr: np.ndarray,
    tile_counts: np.ndarray,
    sb_x: np.ndarray,
    sb_y: np.ndarray,
    sb_energy: np.ndarray,
    sb_mineral: np.ndarray,
    sb_tile_row: np.ndarray,
    sb_tile_col: np.ndarray,
    sb_ring_slot: np.ndarray,
    sb_age: np.ndarray,
    sb_max_age: np.ndarray,
    sb_toxin_vec: np.ndarray,
    sb_toxin_conc: np.ndarray,
    sb_palatability: np.ndarray,
    sb_growth_rate: np.ndarray,
    sb_t_opt: np.ndarray,
    sb_dormancy_temp: np.ndarray,
    sb_canopy: np.ndarray,
    sb_dispersal: np.ndarray,
    sb_strain_id: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
) -> int:
    """
    Compiled ring-buffer seed insertion with strict-float64 eviction back to soil.
    Returns updated sb_count.
    """
    r = 0 if tile_row < 0 else ((ny - 1) if tile_row >= ny else tile_row)
    c = 0 if tile_col < 0 else ((nx - 1) if tile_col >= nx else tile_col)
    e_val = energy if energy > 0.0 else 0.0
    m_val = mineral if mineral > 0.0 else 0.0

    ptr = int(tile_write_ptr[r, c]) % k_seed
    existing_idx = int(tile_slots[r, c, ptr])
    if existing_idx >= 0 and int(tile_counts[r, c]) < k_seed:
        for off in range(1, k_seed):
            cand = (ptr + off) % k_seed
            if int(tile_slots[r, c, cand]) < 0:
                ptr = cand
                existing_idx = -1
                break

    if existing_idx >= 0:
        soil_detritus[r, c] += float(sb_energy[existing_idx])
        soil_mineral_org[r, c] += float(sb_mineral[existing_idx])
        idx = existing_idx
    else:
        if sb_count >= sb_capacity:
            oldest_idx = 0
            oldest_age = int(sb_age[0])
            for j in range(1, sb_count):
                aj = int(sb_age[j])
                if aj > oldest_age:
                    oldest_age = aj
                    oldest_idx = j
            old_r = int(sb_tile_row[oldest_idx])
            old_c = int(sb_tile_col[oldest_idx])
            ev_e = float(sb_energy[oldest_idx])
            ev_m = float(sb_mineral[oldest_idx])
            sb_count = _seed_bank_remove_at_numba(
                oldest_idx, sb_count, tile_slots, tile_counts,
                sb_x, sb_y, sb_energy, sb_mineral, sb_tile_row, sb_tile_col, sb_ring_slot,
                sb_age, sb_max_age, sb_toxin_vec, sb_toxin_conc, sb_palatability,
                sb_growth_rate, sb_t_opt, sb_dormancy_temp, sb_canopy, sb_dispersal, sb_strain_id,
            )
            soil_detritus[old_r, old_c] += ev_e
            soil_mineral_org[old_r, old_c] += ev_m
        idx = sb_count
        sb_count += 1
        tile_slots[r, c, ptr] = np.int32(idx)
        tc_new = int(tile_counts[r, c]) + 1
        tile_counts[r, c] = np.int16(k_seed if tc_new > k_seed else tc_new)

    tile_write_ptr[r, c] = np.int16((ptr + 1) % k_seed)

    sb_x[idx] = np.float32(x)
    sb_y[idx] = np.float32(y)
    sb_energy[idx] = e_val
    sb_mineral[idx] = m_val
    sb_tile_row[idx] = np.int32(r)
    sb_tile_col[idx] = np.int32(c)
    sb_ring_slot[idx] = np.int16(ptr)
    sb_age[idx] = np.int32(0)
    sb_max_age[idx] = np.int32(max_age if max_age > 1 else 1)
    sb_toxin_vec[idx, 0] = np.float32(tv0)
    sb_toxin_vec[idx, 1] = np.float32(tv1)
    sb_toxin_vec[idx, 2] = np.float32(tv2)
    sb_toxin_vec[idx, 3] = np.float32(tv3)
    sb_toxin_conc[idx] = np.float32(_clamp_f(toxin_conc, 0.0, 1.0))
    sb_palatability[idx] = np.float32(_clamp_f(palatability, 0.0, 1.0))
    sb_growth_rate[idx] = np.float32(_clamp_f(growth_rate, 0.5, 1.8))
    sb_t_opt[idx] = np.float32(_clamp_f(t_opt, 0.0, 46.0))
    sb_dormancy_temp[idx] = np.float32(_clamp_f(dormancy_temp, 2.0, 26.0))
    sb_canopy[idx] = np.float32(_clamp_f(canopy, 0.0, 1.0))
    sb_dispersal[idx] = np.float32(_clamp_f(dispersal, 0.0, 1.0))
    sb_strain_id[idx] = np.int32(strain_id)
    return sb_count


@njit(nogil=True, cache=True)
def _drop_seeds_batch_kernel_numba(
    n_drops: int,
    seed_idx_buf: np.ndarray,
    seed_e_buf: np.ndarray,
    seed_m_buf: np.ndarray,
    tile_size: float,
    inv_ts: float,
    world_width: float,
    world_height: float,
    mut_sigma: float,
    rng_seed: np.uint64,
    # Parent FoodSoA fields
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_toxin_vec: np.ndarray,
    f_toxin_conc: np.ndarray,
    f_palatability: np.ndarray,
    f_growth_rate: np.ndarray,
    f_t_opt: np.ndarray,
    f_dormancy_temp: np.ndarray,
    f_canopy: np.ndarray,
    f_dispersal: np.ndarray,
    f_strain_id: np.ndarray,
    # SeedBankSoA fields
    ny: int,
    nx: int,
    k_seed: int,
    sb_capacity: int,
    sb_count: int,
    tile_slots: np.ndarray,
    tile_write_ptr: np.ndarray,
    tile_counts: np.ndarray,
    sb_x: np.ndarray,
    sb_y: np.ndarray,
    sb_energy: np.ndarray,
    sb_mineral: np.ndarray,
    sb_tile_row: np.ndarray,
    sb_tile_col: np.ndarray,
    sb_ring_slot: np.ndarray,
    sb_age: np.ndarray,
    sb_max_age: np.ndarray,
    sb_toxin_vec: np.ndarray,
    sb_toxin_conc: np.ndarray,
    sb_palatability: np.ndarray,
    sb_growth_rate: np.ndarray,
    sb_t_opt: np.ndarray,
    sb_dormancy_temp: np.ndarray,
    sb_canopy: np.ndarray,
    sb_dispersal: np.ndarray,
    sb_strain_id: np.ndarray,
    # Soil eviction targets
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    # Rock CSR grid
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_len_sq: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    rock_pad: float,
) -> int:
    """Compiled ballistic/wind seed-drop mutation, rock-CSR avoidance & SeedBankSoA ring insertion."""
    st = rng_seed
    cnt = sb_count
    s_vec = mut_sigma * 1.4
    max_x = world_width - 1.0
    max_y = world_height - 1.0
    check_rocks = rock_x1.shape[0] > 0

    for i in range(n_drops):
        pidx = int(seed_idx_buf[i])
        s_e = float(seed_e_buf[i])
        s_m = float(seed_m_buf[i])

        px = float(f_x[pidx])
        py = float(f_y[pidx])
        disp_r = (0.35 + 2.65 * float(f_dispersal[pidx])) * tile_size
        st, u_ang = _sm64_u01(st)
        st, u_rad = _sm64_u01(st)
        ang = 6.283185307179586 * u_ang
        rad = disp_r * u_rad
        sx = _clamp_f(px + math.cos(ang) * rad, 1.0, max_x)
        sy = _clamp_f(py + math.sin(ang) * rad, 1.0, max_y)

        if check_rocks and _point_hits_rock_csr_numba(
            sx, sy, rock_pad,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_len_sq, rock_r,
            rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
        ):
            landed_ok = False
            for _attempt in range(4):
                st, u_ang2 = _sm64_u01(st)
                st, u_rad2 = _sm64_u01(st)
                ang2 = 6.283185307179586 * u_ang2
                rad2 = disp_r * u_rad2
                cx_try = _clamp_f(px + math.cos(ang2) * rad2, 1.0, max_x)
                cy_try = _clamp_f(py + math.sin(ang2) * rad2, 1.0, max_y)
                if not _point_hits_rock_csr_numba(
                    cx_try, cy_try, rock_pad,
                    rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_len_sq, rock_r,
                    rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
                ):
                    sx = cx_try
                    sy = cy_try
                    landed_ok = True
                    break
            if not landed_ok:
                # Fall back to parent's position if rock-free, else conservatively recycle to soil
                if not _point_hits_rock_csr_numba(
                    px, py, rock_pad,
                    rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_len_sq, rock_r,
                    rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
                ):
                    sx = _clamp_f(px, 1.0, max_x)
                    sy = _clamp_f(py, 1.0, max_y)
                else:
                    sc_fb = int(px * inv_ts)
                    sc_fb = 0 if sc_fb < 0 else ((nx - 1) if sc_fb >= nx else sc_fb)
                    sr_fb = int(py * inv_ts)
                    sr_fb = 0 if sr_fb < 0 else ((ny - 1) if sr_fb >= ny else sr_fb)
                    soil_detritus[sr_fb, sc_fb] += s_e
                    soil_mineral_org[sr_fb, sc_fb] += s_m
                    continue

        sc = int(sx * inv_ts)
        sc = 0 if sc < 0 else ((nx - 1) if sc >= nx else sc)
        sr = int(sy * inv_ts)
        sr = 0 if sr < 0 else ((ny - 1) if sr >= ny else sr)

        st, n0, n1 = _sm64_normal_pair(st)
        st, n2, n3 = _sm64_normal_pair(st)
        st, n4, n5 = _sm64_normal_pair(st)
        st, n6, n7 = _sm64_normal_pair(st)
        st, n8, n9 = _sm64_normal_pair(st)
        st, n10, _ = _sm64_normal_pair(st)

        v0 = float(f_toxin_vec[pidx, 0]) + n0 * s_vec
        v1 = float(f_toxin_vec[pidx, 1]) + n1 * s_vec
        v2 = float(f_toxin_vec[pidx, 2]) + n2 * s_vec
        v3 = float(f_toxin_vec[pidx, 3]) + n3 * s_vec
        nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
        if nrm > 1e-8:
            inv = 1.0 / nrm
            v0 *= inv
            v1 *= inv
            v2 *= inv
            v3 *= inv
        else:
            v0 = 1.0
            v1 = 0.0
            v2 = 0.0
            v3 = 0.0

        cnt = _seed_bank_insert_one_numba(
            sx, sy, sr, sc, s_e, s_m,
            v0, v1, v2, v3,
            float(f_toxin_conc[pidx]) + n4 * mut_sigma,
            float(f_palatability[pidx]) + n5 * mut_sigma,
            float(f_growth_rate[pidx]) + n6 * (mut_sigma * 0.8),
            float(f_t_opt[pidx]) + n7 * (mut_sigma * 14.0),
            float(f_dormancy_temp[pidx]) + n8 * (mut_sigma * 8.0),
            float(f_canopy[pidx]) + n9 * mut_sigma,
            float(f_dispersal[pidx]) + n10 * mut_sigma,
            int(f_strain_id[pidx]),
            SEED_DEFAULT_MAX_AGE,
            ny, nx, k_seed, sb_capacity, cnt,
            tile_slots, tile_write_ptr, tile_counts,
            sb_x, sb_y, sb_energy, sb_mineral, sb_tile_row, sb_tile_col, sb_ring_slot,
            sb_age, sb_max_age, sb_toxin_vec, sb_toxin_conc, sb_palatability,
            sb_growth_rate, sb_t_opt, sb_dormancy_temp, sb_canopy, sb_dispersal, sb_strain_id,
            soil_detritus, soil_mineral_org,
        )

    return cnt


def drop_seeds_batch_numba(
    n_drops: int,
    seed_idx_buf: np.ndarray,
    seed_e_buf: np.ndarray,
    seed_m_buf: np.ndarray,
    tile_size: float,
    inv_ts: float,
    world_width: float,
    world_height: float,
    mut_sigma: float,
    rng_seed: np.uint64,
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_toxin_vec: np.ndarray,
    f_toxin_conc: np.ndarray,
    f_palatability: np.ndarray,
    f_growth_rate: np.ndarray,
    f_t_opt: np.ndarray,
    f_dormancy_temp: np.ndarray,
    f_canopy: np.ndarray,
    f_dispersal: np.ndarray,
    f_strain_id: np.ndarray,
    ny: int,
    nx: int,
    k_seed: int,
    sb_capacity: int,
    sb_count: int,
    tile_slots: np.ndarray,
    tile_write_ptr: np.ndarray,
    tile_counts: np.ndarray,
    sb_x: np.ndarray,
    sb_y: np.ndarray,
    sb_energy: np.ndarray,
    sb_mineral: np.ndarray,
    sb_tile_row: np.ndarray,
    sb_tile_col: np.ndarray,
    sb_ring_slot: np.ndarray,
    sb_age: np.ndarray,
    sb_max_age: np.ndarray,
    sb_toxin_vec: np.ndarray,
    sb_toxin_conc: np.ndarray,
    sb_palatability: np.ndarray,
    sb_growth_rate: np.ndarray,
    sb_t_opt: np.ndarray,
    sb_dormancy_temp: np.ndarray,
    sb_canopy: np.ndarray,
    sb_dispersal: np.ndarray,
    sb_strain_id: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    rock_x1: Optional[np.ndarray] = None,
    rock_y1: Optional[np.ndarray] = None,
    rock_dx: Optional[np.ndarray] = None,
    rock_dy: Optional[np.ndarray] = None,
    rock_inv_len_sq: Optional[np.ndarray] = None,
    rock_r: Optional[np.ndarray] = None,
    rock_offsets: Optional[np.ndarray] = None,
    rock_indices: Optional[np.ndarray] = None,
    rock_inv_cell: float = 0.0,
    rock_gw: int = 0,
    rock_gh: int = 0,
    rock_pad: float = 6.0,
) -> int:
    """Ballistic/wind seed-drop mutation & SeedBankSoA insertion with optional rock-CSR avoidance."""
    return int(
        _drop_seeds_batch_kernel_numba(
            int(n_drops),
            seed_idx_buf, seed_e_buf, seed_m_buf,
            float(tile_size), float(inv_ts), float(world_width), float(world_height),
            float(mut_sigma), np.uint64(rng_seed),
            f_x, f_y, f_toxin_vec, f_toxin_conc, f_palatability, f_growth_rate,
            f_t_opt, f_dormancy_temp, f_canopy, f_dispersal, f_strain_id,
            int(ny), int(nx), int(k_seed), int(sb_capacity), int(sb_count),
            tile_slots, tile_write_ptr, tile_counts,
            sb_x, sb_y, sb_energy, sb_mineral, sb_tile_row, sb_tile_col, sb_ring_slot,
            sb_age, sb_max_age, sb_toxin_vec, sb_toxin_conc, sb_palatability,
            sb_growth_rate, sb_t_opt, sb_dormancy_temp, sb_canopy, sb_dispersal, sb_strain_id,
            soil_detritus, soil_mineral_org,
            _EMPTY_F32_1D if rock_x1 is None else rock_x1,
            _EMPTY_F32_1D if rock_y1 is None else rock_y1,
            _EMPTY_F32_1D if rock_dx is None else rock_dx,
            _EMPTY_F32_1D if rock_dy is None else rock_dy,
            _EMPTY_F32_1D if rock_inv_len_sq is None else rock_inv_len_sq,
            _EMPTY_F32_1D if rock_r is None else rock_r,
            _EMPTY_I32_1D if rock_offsets is None else rock_offsets,
            _EMPTY_I32_1D if rock_indices is None else rock_indices,
            float(rock_inv_cell), int(rock_gw), int(rock_gh), float(rock_pad),
        )
    )


@njit(nogil=True, cache=True)
def _germinate_seeds_batch_kernel_numba(
    n_germ: int,
    germ_idx_buf: np.ndarray,
    tile_fruit_cap: int,
    sprout_target_energy: float,
    rng_seed: np.uint64,
    next_food_id: int,
    start_food_count: int,
    tile_fruit_counts: np.ndarray,
    # SeedBankSoA read-only arrays
    sb_x: np.ndarray,
    sb_y: np.ndarray,
    sb_energy: np.ndarray,
    sb_mineral: np.ndarray,
    sb_tile_row: np.ndarray,
    sb_tile_col: np.ndarray,
    sb_toxin_vec: np.ndarray,
    sb_toxin_conc: np.ndarray,
    sb_palatability: np.ndarray,
    sb_growth_rate: np.ndarray,
    sb_t_opt: np.ndarray,
    sb_dormancy_temp: np.ndarray,
    sb_canopy: np.ndarray,
    sb_dispersal: np.ndarray,
    sb_strain_id: np.ndarray,
    # FoodSoA write buffers (pre-grown to >= start_food_count + n_germ)
    kind_counts: np.ndarray,
    f_id: np.ndarray,
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_energy: np.ndarray,
    f_max_energy: np.ndarray,
    f_mineral: np.ndarray,
    f_kind: np.ndarray,
    f_golden: np.ndarray,
    f_age: np.ndarray,
    f_max_age: np.ndarray,
    f_rot_progress: np.ndarray,
    f_tile_row: np.ndarray,
    f_tile_col: np.ndarray,
    f_on_soil_tile: np.ndarray,
    f_creator_id: np.ndarray,
    f_inf_strain: np.ndarray,
    f_inf_ttl: np.ndarray,
    f_toxin_vec: np.ndarray,
    f_toxin_conc: np.ndarray,
    f_palatability: np.ndarray,
    f_growth_rate: np.ndarray,
    f_t_opt: np.ndarray,
    f_dormancy_temp: np.ndarray,
    f_canopy: np.ndarray,
    f_dispersal: np.ndarray,
    f_strain_id: np.ndarray,
    # Output strictly-ascending indices of actually-germinated seeds
    out_actual_germ_idx: np.ndarray,
    # Rock CSR grid & tile bounds for rock-free germination
    tile_size: float,
    world_width: float,
    world_height: float,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_len_sq: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    rock_pad: float,
) -> Tuple[int, int, int]:
    """
    Compiled germination-to-sprout batch kernel transferring exact float64 (E, M)
    from germinating seeds into FoodSoA sprouts with rock-CSR collision guard.
    Returns (new_food_count, new_next_food_id, n_actual_germ).
    """
    st = rng_seed
    fcnt = start_food_count
    fid = next_food_id
    n_act = 0
    tgt_e = sprout_target_energy if sprout_target_energy > 0.0 else 0.0
    check_rocks = rock_x1.shape[0] > 0
    max_fx = world_width - 15.0 if world_width > 30.0 else world_width - 1.0
    max_fy = world_height - 15.0 if world_height > 30.0 else world_height - 1.0
    ts = tile_size if tile_size > 1.0 else 100.0

    for i in range(n_germ):
        sidx = int(germ_idx_buf[i])
        sr = int(sb_tile_row[sidx])
        sc = int(sb_tile_col[sidx])
        if int(tile_fruit_counts[sr, sc]) >= tile_fruit_cap:
            continue

        gx = float(sb_x[sidx])
        gy = float(sb_y[sidx])
        if check_rocks and _point_hits_rock_csr_numba(
            gx, gy, rock_pad,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_len_sq, rock_r,
            rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
        ):
            # Re-jitter within the seed's own tile; skip germination cleanly if tile is rock-covered
            clear_spot = False
            tx_base = float(sc) * ts
            ty_base = float(sr) * ts
            for _att in range(4):
                st, jx = _sm64_u01(st)
                st, jy = _sm64_u01(st)
                cx_try = _clamp_f(tx_base + (0.12 + 0.76 * jx) * ts, 15.0, max_fx)
                cy_try = _clamp_f(ty_base + (0.12 + 0.76 * jy) * ts, 15.0, max_fy)
                if not _point_hits_rock_csr_numba(
                    cx_try, cy_try, rock_pad,
                    rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_len_sq, rock_r,
                    rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
                ):
                    gx = cx_try
                    gy = cy_try
                    clear_spot = True
                    break
            if not clear_spot:
                continue

        s_e = float(sb_energy[sidx])
        s_m = float(sb_mineral[sidx])

        st, n0, n1 = _sm64_normal_pair(st)
        st, n2, n3 = _sm64_normal_pair(st)
        st, n4, n5 = _sm64_normal_pair(st)
        st, n6, n7 = _sm64_normal_pair(st)
        st, n8, n9 = _sm64_normal_pair(st)
        st, n10, _ = _sm64_normal_pair(st)

        v0 = float(sb_toxin_vec[sidx, 0]) + n0 * 0.04
        v1 = float(sb_toxin_vec[sidx, 1]) + n1 * 0.04
        v2 = float(sb_toxin_vec[sidx, 2]) + n2 * 0.04
        v3 = float(sb_toxin_vec[sidx, 3]) + n3 * 0.04
        nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
        if nrm > 1e-8:
            inv = 1.0 / nrm
            v0 *= inv
            v1 *= inv
            v2 *= inv
            v3 *= inv
        else:
            v0 = 1.0
            v1 = 0.0
            v2 = 0.0
            v3 = 0.0

        idx = fcnt
        f_id[idx] = np.int32(fid)
        f_x[idx] = np.float32(gx)
        f_y[idx] = np.float32(gy)
        f_energy[idx] = s_e if s_e > 0.0 else 0.0
        f_max_energy[idx] = tgt_e
        f_mineral[idx] = s_m if s_m > 0.0 else 0.0
        f_kind[idx] = np.int8(2)  # FOOD_KIND_SPROUT
        f_golden[idx] = False
        f_age[idx] = np.int32(0)
        f_max_age[idx] = np.int32(600)
        f_rot_progress[idx] = np.float32(0.0)
        f_tile_row[idx] = np.int32(sr)
        f_tile_col[idx] = np.int32(sc)
        f_on_soil_tile[idx] = True
        f_creator_id[idx] = np.int32(0)
        f_inf_strain[idx] = np.int32(-1)
        f_inf_ttl[idx] = np.int32(0)
        f_toxin_vec[idx, 0] = np.float32(v0)
        f_toxin_vec[idx, 1] = np.float32(v1)
        f_toxin_vec[idx, 2] = np.float32(v2)
        f_toxin_vec[idx, 3] = np.float32(v3)
        f_toxin_conc[idx] = np.float32(_clamp_f(float(sb_toxin_conc[sidx]) + n4 * 0.03, 0.0, 1.0))
        f_palatability[idx] = np.float32(_clamp_f(float(sb_palatability[sidx]) + n5 * 0.03, 0.0, 1.0))
        f_growth_rate[idx] = np.float32(_clamp_f(float(sb_growth_rate[sidx]) + n6 * 0.03, 0.5, 1.8))
        f_t_opt[idx] = np.float32(_clamp_f(float(sb_t_opt[sidx]) + n7 * 0.5, 0.0, 46.0))
        f_dormancy_temp[idx] = np.float32(_clamp_f(float(sb_dormancy_temp[sidx]) + n8 * 0.4, 2.0, 26.0))
        f_canopy[idx] = np.float32(_clamp_f(float(sb_canopy[sidx]) + n9 * 0.03, 0.0, 1.0))
        f_dispersal[idx] = np.float32(_clamp_f(float(sb_dispersal[sidx]) + n10 * 0.03, 0.0, 1.0))
        f_strain_id[idx] = sb_strain_id[sidx]

        kind_counts[2] += np.int32(1)
        tile_fruit_counts[sr, sc] += 1
        out_actual_germ_idx[n_act] = np.int32(sidx)
        n_act += 1
        fcnt += 1
        fid += 1

    return fcnt, fid, n_act


def germinate_seeds_batch_numba(
    n_germ: int,
    germ_idx_buf: np.ndarray,
    tile_fruit_cap: int,
    sprout_target_energy: float,
    rng_seed: np.uint64,
    next_food_id: int,
    start_food_count: int,
    tile_fruit_counts: np.ndarray,
    sb_x: np.ndarray,
    sb_y: np.ndarray,
    sb_energy: np.ndarray,
    sb_mineral: np.ndarray,
    sb_tile_row: np.ndarray,
    sb_tile_col: np.ndarray,
    sb_toxin_vec: np.ndarray,
    sb_toxin_conc: np.ndarray,
    sb_palatability: np.ndarray,
    sb_growth_rate: np.ndarray,
    sb_t_opt: np.ndarray,
    sb_dormancy_temp: np.ndarray,
    sb_canopy: np.ndarray,
    sb_dispersal: np.ndarray,
    sb_strain_id: np.ndarray,
    kind_counts: np.ndarray,
    f_id: np.ndarray,
    f_x: np.ndarray,
    f_y: np.ndarray,
    f_energy: np.ndarray,
    f_max_energy: np.ndarray,
    f_mineral: np.ndarray,
    f_kind: np.ndarray,
    f_golden: np.ndarray,
    f_age: np.ndarray,
    f_max_age: np.ndarray,
    f_rot_progress: np.ndarray,
    f_tile_row: np.ndarray,
    f_tile_col: np.ndarray,
    f_on_soil_tile: np.ndarray,
    f_creator_id: np.ndarray,
    f_inf_strain: np.ndarray,
    f_inf_ttl: np.ndarray,
    f_toxin_vec: np.ndarray,
    f_toxin_conc: np.ndarray,
    f_palatability: np.ndarray,
    f_growth_rate: np.ndarray,
    f_t_opt: np.ndarray,
    f_dormancy_temp: np.ndarray,
    f_canopy: np.ndarray,
    f_dispersal: np.ndarray,
    f_strain_id: np.ndarray,
    out_actual_germ_idx: np.ndarray,
    tile_size: float = 100.0,
    world_width: float = 8000.0,
    world_height: float = 6000.0,
    rock_x1: Optional[np.ndarray] = None,
    rock_y1: Optional[np.ndarray] = None,
    rock_dx: Optional[np.ndarray] = None,
    rock_dy: Optional[np.ndarray] = None,
    rock_inv_len_sq: Optional[np.ndarray] = None,
    rock_r: Optional[np.ndarray] = None,
    rock_offsets: Optional[np.ndarray] = None,
    rock_indices: Optional[np.ndarray] = None,
    rock_inv_cell: float = 0.0,
    rock_gw: int = 0,
    rock_gh: int = 0,
    rock_pad: float = 6.0,
) -> Tuple[int, int, int]:
    """Germination-to-sprout batch helper with optional rock-CSR avoidance."""
    return _germinate_seeds_batch_kernel_numba(
        int(n_germ),
        germ_idx_buf,
        int(tile_fruit_cap),
        float(sprout_target_energy),
        np.uint64(rng_seed),
        int(next_food_id),
        int(start_food_count),
        tile_fruit_counts,
        sb_x, sb_y, sb_energy, sb_mineral, sb_tile_row, sb_tile_col,
        sb_toxin_vec, sb_toxin_conc, sb_palatability, sb_growth_rate,
        sb_t_opt, sb_dormancy_temp, sb_canopy, sb_dispersal, sb_strain_id,
        kind_counts, f_id, f_x, f_y, f_energy, f_max_energy, f_mineral,
        f_kind, f_golden, f_age, f_max_age, f_rot_progress,
        f_tile_row, f_tile_col, f_on_soil_tile, f_creator_id,
        f_inf_strain, f_inf_ttl, f_toxin_vec, f_toxin_conc, f_palatability,
        f_growth_rate, f_t_opt, f_dormancy_temp, f_canopy, f_dispersal, f_strain_id,
        out_actual_germ_idx,
        float(tile_size), float(world_width), float(world_height),
        _EMPTY_F32_1D if rock_x1 is None else rock_x1,
        _EMPTY_F32_1D if rock_y1 is None else rock_y1,
        _EMPTY_F32_1D if rock_dx is None else rock_dx,
        _EMPTY_F32_1D if rock_dy is None else rock_dy,
        _EMPTY_F32_1D if rock_inv_len_sq is None else rock_inv_len_sq,
        _EMPTY_F32_1D if rock_r is None else rock_r,
        _EMPTY_I32_1D if rock_offsets is None else rock_offsets,
        _EMPTY_I32_1D if rock_indices is None else rock_indices,
        float(rock_inv_cell), int(rock_gw), int(rock_gh), float(rock_pad),
    )


@njit(nogil=True, cache=True)
def batch_remove_seeds_two_sorted_numba(
    idx_a: np.ndarray,
    n_a: int,
    idx_b: np.ndarray,
    n_b: int,
    sb_count: int,
    tile_slots: np.ndarray,
    tile_counts: np.ndarray,
    sb_x: np.ndarray,
    sb_y: np.ndarray,
    sb_energy: np.ndarray,
    sb_mineral: np.ndarray,
    sb_tile_row: np.ndarray,
    sb_tile_col: np.ndarray,
    sb_ring_slot: np.ndarray,
    sb_age: np.ndarray,
    sb_max_age: np.ndarray,
    sb_toxin_vec: np.ndarray,
    sb_toxin_conc: np.ndarray,
    sb_palatability: np.ndarray,
    sb_growth_rate: np.ndarray,
    sb_t_opt: np.ndarray,
    sb_dormancy_temp: np.ndarray,
    sb_canopy: np.ndarray,
    sb_dispersal: np.ndarray,
    sb_strain_id: np.ndarray,
) -> int:
    """
    O(n_a + n_b) zero-alloc descending merge swap-remove over two strictly ascending
    seed index arrays (germinated + expired). Deduplicates safely if equal.
    """
    pa = n_a - 1
    pb = n_b - 1
    cnt = sb_count
    while pa >= 0 or pb >= 0:
        if pa >= 0 and pb >= 0:
            va = int(idx_a[pa])
            vb = int(idx_b[pb])
            if va > vb:
                rem = va
                pa -= 1
            elif vb > va:
                rem = vb
                pb -= 1
            else:
                rem = va
                pa -= 1
                pb -= 1
        elif pa >= 0:
            rem = int(idx_a[pa])
            pa -= 1
        else:
            rem = int(idx_b[pb])
            pb -= 1
        if 0 <= rem < cnt:
            cnt = _seed_bank_remove_at_numba(
                rem, cnt, tile_slots, tile_counts,
                sb_x, sb_y, sb_energy, sb_mineral, sb_tile_row, sb_tile_col, sb_ring_slot,
                sb_age, sb_max_age, sb_toxin_vec, sb_toxin_conc, sb_palatability,
                sb_growth_rate, sb_t_opt, sb_dormancy_temp, sb_canopy, sb_dispersal, sb_strain_id,
            )
    return cnt


@njit(nogil=True, cache=True)
def _gut_tick_and_find_due_numba(
    n: int,
    dt: int,
    ticks_remaining: np.ndarray,
    out_due_idx: np.ndarray,
) -> int:
    """Decrement gut transit timers in-place and collect strictly ascending indices with rem <= 0."""
    n_due = 0
    for i in range(n):
        rem = int(ticks_remaining[i]) - dt
        ticks_remaining[i] = np.int32(rem)
        if rem <= 0:
            out_due_idx[n_due] = np.int32(i)
            n_due += 1
    return n_due


@njit(nogil=True, cache=True)
def _find_blob_id_linear_numba(target_id: int, blob_ids: np.ndarray, n_blobs: int) -> int:
    """Fallback linear ID search when caller omits id_to_idx dict."""
    for i in range(n_blobs):
        if int(blob_ids[i]) == target_id:
            return i
    return -1


# ---------------------------------------------------------------------------
# FoodSoA: O(1) Swap-Remove Contiguous Structure-of-Arrays Store
# ---------------------------------------------------------------------------
class FoodSoA:
    """
    High-performance contiguous Structure-of-Arrays backing store for all world foods
    (fruits, golden fruits, sprouts, carcasses, fungi, and stashes) with O(1) swap-remove
    and exact `float64` energy & mineral accounting.
    """

    def __init__(self, initial_cap: int = 2048) -> None:
        cap = max(64, int(initial_cap))
        self.capacity: int = cap
        self.count: int = 0
        self._next_id: int = 1
        self._id_to_idx_dict: Dict[int, int] = {}
        self._id_map_dirty: bool = False
        self._bound_items: Dict[int, Any] = {}  # Optional legacy FoodItem refs injected by tests
        self.kind_counts = np.zeros(6, dtype=np.int32)  # O(1) exact counts per FOOD_KIND_CODES 0..5

        # Core identity & kinematics
        self.id = np.zeros(cap, dtype=np.int32)
        self.x = np.zeros(cap, dtype=np.float32)
        self.y = np.zeros(cap, dtype=np.float32)
        self.energy = np.zeros(cap, dtype=np.float64)       # Exact conserved E_food
        self.max_energy = np.zeros(cap, dtype=np.float64)   # Target nutrition
        self.mineral = np.zeros(cap, dtype=np.float64)      # Exact conserved M_std
        self.kind = np.zeros(cap, dtype=np.int8)            # Exact FOOD_KIND_CODES 0..5
        self.golden = np.zeros(cap, dtype=np.bool_)
        self.age = np.zeros(cap, dtype=np.int32)
        self.max_age = np.full(cap, 600, dtype=np.int32)
        self.rot_progress = np.zeros(cap, dtype=np.float32)
        self.tile_row = np.full(cap, -1, dtype=np.int32)
        self.tile_col = np.full(cap, -1, dtype=np.int32)
        self.on_soil_tile = np.zeros(cap, dtype=np.bool_)
        self.creator_id = np.zeros(cap, dtype=np.int32)

        # Pillar 4 infectious carcass bridge
        self.infectious_strain = np.full(cap, -1, dtype=np.int32)
        self.infectious_ttl = np.zeros(cap, dtype=np.int32)

        # Pillar 3 evolvable flora genome (active on kind in {0, 1, 2, 4})
        self.toxin_vec = np.zeros((cap, CHEM_DIM), dtype=np.float32)
        self.toxin_vec[:, 0] = 1.0
        self.toxin_conc = np.zeros(cap, dtype=np.float32)       # c in [0, 1]
        self.palatability = np.full(cap, 0.5, dtype=np.float32) # p in [0, 1]
        self.growth_rate = np.ones(cap, dtype=np.float32)       # [0.5, 1.8]
        self.t_opt = np.full(cap, 20.0, dtype=np.float32)       # [0, 46] C
        self.dormancy_temp = np.full(cap, 8.0, dtype=np.float32)# [2, 26] C
        self.canopy = np.full(cap, 0.35, dtype=np.float32)      # h_canopy in [0, 1]
        self.dispersal = np.full(cap, 0.30, dtype=np.float32)   # s_disp in [0, 1]
        self.strain_id = np.zeros(cap, dtype=np.int32)          # Flora lineage ID

        # Scratch output buffers for lifecycle stepping
        self._rem_idx_buf = np.empty(cap, dtype=np.int32)
        self._seed_idx_buf = np.empty(cap, dtype=np.int32)
        self._seed_e_buf = np.empty(cap, dtype=np.float64)
        self._seed_m_buf = np.empty(cap, dtype=np.float64)
        self._lc_action_buf = np.empty(cap, dtype=np.int8)
        self._lc_rate_buf = np.empty(cap, dtype=np.float64)
        self._lc_tr_buf = np.empty(cap, dtype=np.int32)
        self._lc_tc_buf = np.empty(cap, dtype=np.int32)

    @property
    def _id_to_idx(self) -> Dict[int, int]:
        """Lazy O(1) ID -> slot-index map rebuilt on demand after Numba batch mutations."""
        if self._id_map_dirty:
            n = self.count
            ids = self.id[:n].tolist()
            self._id_to_idx_dict = {fid: i for i, fid in enumerate(ids)}
            self._id_map_dirty = False
        return self._id_to_idx_dict

    @_id_to_idx.setter
    def _id_to_idx(self, value: Dict[int, int]) -> None:
        self._id_to_idx_dict = value
        self._id_map_dirty = False

    def sync_kind_counts(self) -> np.ndarray:
        """Recompute exact `kind_counts[6]` from `self.kind[:self.count]` if mutated externally."""
        if self.count > 0:
            self.kind_counts = np.bincount(self.kind[: self.count], minlength=6)[:6].astype(np.int32)
        else:
            self.kind_counts.fill(0)
        return self.kind_counts

    # --- Backward-compatibility & alias array properties ---
    @property
    def n(self) -> int:
        return self.count

    @property
    def nutrition(self) -> np.ndarray:
        return self.energy

    @property
    def target_nutrition(self) -> np.ndarray:
        return self.max_energy

    @property
    def kind_code(self) -> np.ndarray:
        return self.kind

    @property
    def age_ticks(self) -> np.ndarray:
        return self.age

    @property
    def lineage_id(self) -> np.ndarray:
        return self.strain_id

    @property
    def fruit_reward(self) -> np.ndarray:
        return self.palatability

    @property
    def toxin_inv(self) -> np.ndarray:
        """Realized toxin energy investment fraction d_tox = 0.35 * toxin_conc in [0, 0.35]."""
        return np.clip(self.toxin_conc[: self.count] * np.float32(TOXIN_ENERGY_FRACTION), 0.0, TOXIN_INV_MAX)

    def __len__(self) -> int:
        return self.count

    def _grow(self, min_cap: int) -> None:
        new_cap = self.capacity
        while new_cap < min_cap:
            new_cap *= 2
        old = self.count

        def _realloc(arr: np.ndarray, fill: Any = 0) -> np.ndarray:
            shape = (new_cap,) + arr.shape[1:]
            out = np.full(shape, fill, dtype=arr.dtype)
            if old > 0:
                out[:old] = arr[:old]
            return out

        self.id = _realloc(self.id, 0)
        self.x = _realloc(self.x, 0.0)
        self.y = _realloc(self.y, 0.0)
        self.energy = _realloc(self.energy, 0.0)
        self.max_energy = _realloc(self.max_energy, 0.0)
        self.mineral = _realloc(self.mineral, 0.0)
        self.kind = _realloc(self.kind, 0)
        self.golden = _realloc(self.golden, False)
        self.age = _realloc(self.age, 0)
        self.max_age = _realloc(self.max_age, 600)
        self.rot_progress = _realloc(self.rot_progress, 0.0)
        self.tile_row = _realloc(self.tile_row, -1)
        self.tile_col = _realloc(self.tile_col, -1)
        self.on_soil_tile = _realloc(self.on_soil_tile, False)
        self.creator_id = _realloc(self.creator_id, 0)
        self.infectious_strain = _realloc(self.infectious_strain, -1)
        self.infectious_ttl = _realloc(self.infectious_ttl, 0)

        new_tv = np.zeros((new_cap, CHEM_DIM), dtype=np.float32)
        new_tv[:, 0] = 1.0
        if old > 0:
            new_tv[:old] = self.toxin_vec[:old]
        self.toxin_vec = new_tv

        self.toxin_conc = _realloc(self.toxin_conc, 0.0)
        self.palatability = _realloc(self.palatability, 0.5)
        self.growth_rate = _realloc(self.growth_rate, 1.0)
        self.t_opt = _realloc(self.t_opt, 20.0)
        self.dormancy_temp = _realloc(self.dormancy_temp, 8.0)
        self.canopy = _realloc(self.canopy, 0.35)
        self.dispersal = _realloc(self.dispersal, 0.30)
        self.strain_id = _realloc(self.strain_id, 0)

        self._rem_idx_buf = np.empty(new_cap, dtype=np.int32)
        self._seed_idx_buf = np.empty(new_cap, dtype=np.int32)
        self._seed_e_buf = np.empty(new_cap, dtype=np.float64)
        self._seed_m_buf = np.empty(new_cap, dtype=np.float64)
        self._lc_action_buf = np.empty(new_cap, dtype=np.int8)
        self._lc_rate_buf = np.empty(new_cap, dtype=np.float64)
        self._lc_tr_buf = np.empty(new_cap, dtype=np.int32)
        self._lc_tc_buf = np.empty(new_cap, dtype=np.int32)
        self.capacity = new_cap

    @staticmethod
    def resolve_kind_code(kind: Union[int, str], golden: bool = False) -> Tuple[int, bool]:
        """Resolve kind string or int code into canonical `(kind_code in 0..5, golden)`.

        Preserves `golden=True` on golden sprouts (`FOOD_KIND_SPROUT`) so they ripen into golden fruits.
        """
        if isinstance(kind, (int, np.integer)):
            kc = int(kind)
            if kc < 0 or kc > 5:
                raise ValueError(f"Invalid food kind_code: {kc} (expected 0..5)")
            if kc == FOOD_KIND_FRUIT and golden:
                return FOOD_KIND_GOLDEN, True
            if kc == FOOD_KIND_SPROUT:
                return FOOD_KIND_SPROUT, bool(golden)
            return kc, (kc == FOOD_KIND_GOLDEN)
        k_str = str(kind).lower()
        if k_str == "golden":
            return FOOD_KIND_GOLDEN, True
        kc = FOOD_KIND_CODES.get(k_str, -1)
        if kc < 0:
            raise ValueError(f"Unknown food kind: {kind!r}")
        if kc == FOOD_KIND_FRUIT and golden:
            return FOOD_KIND_GOLDEN, True
        if kc == FOOD_KIND_SPROUT:
            return FOOD_KIND_SPROUT, bool(golden)
        return kc, (kc == FOOD_KIND_GOLDEN)

    def add_food(
        self,
        x: float,
        y: float,
        energy: Optional[float] = None,
        *,
        nutrition: Optional[float] = None,
        mineral: float = 0.0,
        kind: Union[int, str] = 0,
        kind_code: Optional[int] = None,
        golden: bool = False,
        food_id: Optional[int] = None,
        max_energy: Optional[float] = None,
        target_nutrition: Optional[float] = None,
        age: Optional[int] = None,
        age_ticks: Optional[int] = None,
        max_age: int = 600,
        tile_row: Optional[int] = None,
        tile_col: Optional[int] = None,
        on_soil_tile: bool = False,
        creator_id: int = 0,
        infectious_strain: int = -1,
        infectious_ttl: int = 0,
        toxin_vec: Optional[Iterable[float]] = None,
        toxin_conc: Optional[float] = None,
        toxin_inv: Optional[float] = None,
        palatability: Optional[float] = None,
        fruit_reward: Optional[float] = None,
        growth_rate: float = 1.0,
        t_opt: float = 20.0,
        dormancy_temp: float = 8.0,
        canopy: float = 0.35,
        dispersal: float = 0.30,
        strain_id: Optional[int] = None,
        lineage_id: Optional[int] = None,
    ) -> int:
        """Append a food item in O(1) amortized time and return its slot index."""
        if self.count >= self.capacity:
            self._grow(self.count + 1)

        idx = self.count
        if food_id is None:
            fid = self._next_id
            self._next_id += 1
        else:
            fid = int(food_id)
            if fid >= self._next_id:
                self._next_id = fid + 1
            if fid in self._id_to_idx:
                # Overwrite existing slot with same id if re-inserted
                old_idx = self._id_to_idx[fid]
                self.remove_at(old_idx)
                idx = self.count

        k_in: Union[int, str] = kind_code if kind_code is not None else kind
        kc, is_gold = self.resolve_kind_code(k_in, golden=golden)

        e_val = float(energy if energy is not None else (nutrition if nutrition is not None else 0.6))
        tgt_val = float(
            max_energy
            if max_energy is not None
            else (target_nutrition if target_nutrition is not None else max(1.0, e_val))
        )
        age_val = int(age if age is not None else (age_ticks if age_ticks is not None else 0))

        if toxin_conc is not None:
            tc_val = _clamp(toxin_conc, 0.0, 1.0)
        elif toxin_inv is not None:
            tc_val = _clamp(float(toxin_inv) / TOXIN_ENERGY_FRACTION, 0.0, 1.0)
        else:
            tc_val = 0.0

        pal_in = palatability if palatability is not None else (fruit_reward if fruit_reward is not None else 0.5)
        pal_val = _clamp(pal_in, 0.0, 1.0)
        sid_val = int(strain_id if strain_id is not None else (lineage_id if lineage_id is not None else 0))

        self.id[idx] = fid
        self.x[idx] = float(x)
        self.y[idx] = float(y)
        self.energy[idx] = e_val if e_val > 0.0 else 0.0
        self.max_energy[idx] = tgt_val if tgt_val > 0.0 else 0.0
        m_f = float(mineral)
        self.mineral[idx] = m_f if m_f > 0.0 else 0.0
        self.kind[idx] = kc
        self.golden[idx] = bool(is_gold)
        self.age[idx] = age_val
        self.max_age[idx] = max_age if max_age > 1 else 1
        self.rot_progress[idx] = float(age_val)
        self.tile_row[idx] = -1 if tile_row is None else int(tile_row)
        self.tile_col[idx] = -1 if tile_col is None else int(tile_col)
        self.on_soil_tile[idx] = bool(on_soil_tile)
        self.creator_id[idx] = int(creator_id)
        self.infectious_strain[idx] = int(infectious_strain)
        self.infectious_ttl[idx] = infectious_ttl if infectious_ttl > 0 else 0

        if toxin_vec is not None:
            tv = normalize_s3(toxin_vec)
            self.toxin_vec[idx] = tv
        else:
            self.toxin_vec[idx, 0] = 1.0
            self.toxin_vec[idx, 1] = 0.0
            self.toxin_vec[idx, 2] = 0.0
            self.toxin_vec[idx, 3] = 0.0

        self.toxin_conc[idx] = tc_val
        self.palatability[idx] = pal_val
        self.growth_rate[idx] = _clamp(growth_rate, 0.5, 1.8)
        self.t_opt[idx] = _clamp(t_opt, 0.0, 46.0)
        self.dormancy_temp[idx] = _clamp(dormancy_temp, 2.0, 26.0)
        self.canopy[idx] = _clamp(canopy, 0.0, 1.0)
        self.dispersal[idx] = _clamp(dispersal, 0.0, 1.0)
        self.strain_id[idx] = sid_val

        self.kind_counts[kc] += np.int32(1)
        if not self._id_map_dirty:
            self._id_to_idx_dict[fid] = idx
        self.count = idx + 1
        return idx

    def add_food_item(self, item: Any, mineral: float = 0.0) -> int:
        """Add a legacy `FoodItem` dataclass (or `FoodView`) and bind shadow updates if needed."""
        idx = self.add_food(
            x=float(item.x),
            y=float(item.y),
            energy=float(getattr(item, "nutrition", getattr(item, "energy", 0.6))),
            mineral=float(getattr(item, "mineral", mineral)),
            kind=getattr(item, "kind", "fruit"),
            golden=bool(getattr(item, "golden", False)),
            food_id=int(item.id),
            max_energy=float(getattr(item, "target_nutrition", getattr(item, "max_energy", 1.0))),
            age=int(getattr(item, "age_ticks", getattr(item, "age", 0))),
            tile_row=getattr(item, "tile_row", None),
            tile_col=getattr(item, "tile_col", None),
            on_soil_tile=bool(getattr(item, "on_soil_tile", False)),
            creator_id=int(getattr(item, "creator_id", 0)),
            infectious_strain=int(getattr(item, "infectious_strain", -1)),
            infectious_ttl=int(getattr(item, "infectious_ttl", 0)),
            toxin_vec=getattr(item, "toxin_vec", None),
            toxin_conc=getattr(item, "toxin_conc", None),
            palatability=getattr(item, "palatability", None),
            growth_rate=float(getattr(item, "growth_rate", 1.0)),
            t_opt=float(getattr(item, "t_opt", 20.0)),
            dormancy_temp=float(getattr(item, "dormancy_temp", 8.0)),
            canopy=float(getattr(item, "canopy", 0.35)),
            dispersal=float(getattr(item, "dispersal", 0.30)),
            strain_id=int(getattr(item, "strain_id", 0)),
        )
        if FoodItem is not None and isinstance(item, FoodItem):
            self._bound_items[int(item.id)] = item
        return idx

    def index_of_id(self, food_id: int) -> int:
        """Return current O(1) slot index of `food_id`, or -1 if absent."""
        return self._id_to_idx.get(int(food_id), -1)

    def remove_at(self, idx: int) -> int:
        """
        O(1) swap-remove of food at slot `idx`.
        Returns the removed food's `id`.
        """
        n = self.count
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"FoodSoA index {idx} out of range (count={n})")

        removed_id = int(self.id[idx])
        kc_rem = int(self.kind[idx])
        if 0 <= kc_rem < 6 and self.kind_counts[kc_rem] > 0:
            self.kind_counts[kc_rem] -= np.int32(1)
        if not self._id_map_dirty:
            self._id_to_idx_dict.pop(removed_id, None)
        bound = self._bound_items.pop(removed_id, None)
        if bound is not None:
            bound.nutrition = 0.0

        last = n - 1
        if idx != last:
            moved_id = int(self.id[last])
            self.id[idx] = self.id[last]
            self.x[idx] = self.x[last]
            self.y[idx] = self.y[last]
            self.energy[idx] = self.energy[last]
            self.max_energy[idx] = self.max_energy[last]
            self.mineral[idx] = self.mineral[last]
            self.kind[idx] = self.kind[last]
            self.golden[idx] = self.golden[last]
            self.age[idx] = self.age[last]
            self.max_age[idx] = self.max_age[last]
            self.rot_progress[idx] = self.rot_progress[last]
            self.tile_row[idx] = self.tile_row[last]
            self.tile_col[idx] = self.tile_col[last]
            self.on_soil_tile[idx] = self.on_soil_tile[last]
            self.creator_id[idx] = self.creator_id[last]
            self.infectious_strain[idx] = self.infectious_strain[last]
            self.infectious_ttl[idx] = self.infectious_ttl[last]
            self.toxin_vec[idx] = self.toxin_vec[last]
            self.toxin_conc[idx] = self.toxin_conc[last]
            self.palatability[idx] = self.palatability[last]
            self.growth_rate[idx] = self.growth_rate[last]
            self.t_opt[idx] = self.t_opt[last]
            self.dormancy_temp[idx] = self.dormancy_temp[last]
            self.canopy[idx] = self.canopy[last]
            self.dispersal[idx] = self.dispersal[last]
            self.strain_id[idx] = self.strain_id[last]
            if not self._id_map_dirty:
                self._id_to_idx_dict[moved_id] = idx

        # Clear tail conserved fields to eliminate any stale-memory accumulation
        self.energy[last] = 0.0
        self.mineral[last] = 0.0
        self.id[last] = 0
        self.count = last
        return removed_id

    def remove_by_id(self, food_id: int) -> bool:
        """O(1) swap-remove by food ID. Returns True if found and removed."""
        idx = self._id_to_idx.get(int(food_id), -1)
        if idx < 0:
            return False
        self.remove_at(idx)
        return True

    def _clear_bound_items_for_indices(self, rem_indices: np.ndarray, n_rem: int) -> None:
        if not self._bound_items:
            return
        n = self.count
        for k in range(n_rem):
            idx = int(rem_indices[k])
            if 0 <= idx < n:
                bound = self._bound_items.pop(int(self.id[idx]), None)
                if bound is not None:
                    bound.nutrition = 0.0

    def remove_indices_ascending(self, rem_indices: np.ndarray, n_rem: int) -> None:
        """Remove a strictly ascending array of slot indices in compiled O(n_rem) via reverse swap-remove."""
        nr = int(n_rem)
        if nr <= 0 or self.count <= 0:
            return
        if self._bound_items:
            self._clear_bound_items_for_indices(rem_indices, nr)
        self.count = int(
            batch_remove_foods_numba(
                rem_indices, nr, False, self.count, self.kind_counts,
                self.id, self.x, self.y, self.energy, self.max_energy, self.mineral,
                self.kind, self.golden, self.age, self.max_age, self.rot_progress,
                self.tile_row, self.tile_col, self.on_soil_tile, self.creator_id,
                self.infectious_strain, self.infectious_ttl, self.toxin_vec,
                self.toxin_conc, self.palatability, self.growth_rate, self.t_opt,
                self.dormancy_temp, self.canopy, self.dispersal, self.strain_id,
            )
        )
        self._id_map_dirty = True

    def remove_indices_descending(self, rem_indices: np.ndarray, n_rem: int) -> None:
        """Remove a strictly descending array of slot indices in compiled O(n_rem) swap-remove."""
        nr = int(n_rem)
        if nr <= 0 or self.count <= 0:
            return
        if self._bound_items:
            self._clear_bound_items_for_indices(rem_indices, nr)
        self.count = int(
            batch_remove_foods_numba(
                rem_indices, nr, True, self.count, self.kind_counts,
                self.id, self.x, self.y, self.energy, self.max_energy, self.mineral,
                self.kind, self.golden, self.age, self.max_age, self.rot_progress,
                self.tile_row, self.tile_col, self.on_soil_tile, self.creator_id,
                self.infectious_strain, self.infectious_ttl, self.toxin_vec,
                self.toxin_conc, self.palatability, self.growth_rate, self.t_opt,
                self.dormancy_temp, self.canopy, self.dispersal, self.strain_id,
            )
        )
        self._id_map_dirty = True

    def spawn_sprouts_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        n_in: Optional[int] = None,
        *,
        deducted_energy: float = 0.25,
        fruit_energy: float = 1.0,
        gold_prob: float = 0.0,
        as_ripe: bool = False,
        flora_on: bool = True,
        stoich_on: bool = True,
        rng: Optional[np.random.Generator] = None,
        next_strain_id: int = 1,
        soil_nutrients: Optional[np.ndarray] = None,
        soil_mineral_inorg: Optional[np.ndarray] = None,
        soil_last_flora_vec: Optional[np.ndarray] = None,
        tile_fruit_counts: Optional[np.ndarray] = None,
        temp_field: Optional[np.ndarray] = None,
        rock_x1: Optional[np.ndarray] = None,
        rock_y1: Optional[np.ndarray] = None,
        rock_dx: Optional[np.ndarray] = None,
        rock_dy: Optional[np.ndarray] = None,
        rock_inv_len_sq: Optional[np.ndarray] = None,
        rock_r: Optional[np.ndarray] = None,
        rock_offsets: Optional[np.ndarray] = None,
        rock_indices: Optional[np.ndarray] = None,
        rock_inv_cell: float = 0.0,
        rock_gw: int = 0,
        rock_gh: int = 0,
        rock_pad: float = 6.0,
        autotroph_mineral_km: float = AUTOTROPH_KM,
        autotroph_mineral_base_ratio: float = 0.22,
        autotroph_mineral_toxin_slope: float = 0.28,
        autotroph_mineral_min_ratio: float = AUTOTROPH_RM_MIN,
        autotroph_mineral_max_ratio: float = AUTOTROPH_RM_MAX,
    ) -> Tuple[int, int]:
        """
        Compiled zero-Python batch sprout/fruit spawner with rock-CSR checks, strict-float64
        rock-blocked refunds + inorganic mineral uptake, and in-kernel flora trait RNG.
        Returns `(n_added, new_next_strain_id)`.
        """
        count_in = int(len(xs) if n_in is None else n_in)
        if count_in <= 0:
            return 0, int(next_strain_id)
        if self.count + count_in > self.capacity:
            self._grow(self.count + count_in)

        has_soil = (
            soil_nutrients is not None
            and soil_mineral_inorg is not None
            and soil_last_flora_vec is not None
            and tile_fruit_counts is not None
        )
        has_climate = temp_field is not None
        rng_seed = _draw_rng_seed_u64(rng)

        new_cnt, new_fid, new_sid, n_added = spawn_sprouts_batch_numba(
            count_in,
            xs,
            ys,
            rows,
            cols,
            float(deducted_energy),
            float(fruit_energy),
            float(gold_prob),
            bool(as_ripe),
            bool(flora_on),
            bool(stoich_on),
            float(rock_pad),
            rng_seed,
            int(self._next_id),
            int(next_strain_id),
            int(self.count),
            has_soil,
            has_climate,
            _EMPTY_F32_1D if rock_x1 is None else rock_x1,
            _EMPTY_F32_1D if rock_y1 is None else rock_y1,
            _EMPTY_F32_1D if rock_dx is None else rock_dx,
            _EMPTY_F32_1D if rock_dy is None else rock_dy,
            _EMPTY_F32_1D if rock_inv_len_sq is None else rock_inv_len_sq,
            _EMPTY_F32_1D if rock_r is None else rock_r,
            _EMPTY_I32_1D if rock_offsets is None else rock_offsets,
            _EMPTY_I32_1D if rock_indices is None else rock_indices,
            float(rock_inv_cell),
            int(rock_gw),
            int(rock_gh),
            _EMPTY_F64_2D if soil_nutrients is None else soil_nutrients,
            _EMPTY_F64_2D if soil_mineral_inorg is None else soil_mineral_inorg,
            _EMPTY_F32_3D if soil_last_flora_vec is None else soil_last_flora_vec,
            _EMPTY_I32_2D if tile_fruit_counts is None else tile_fruit_counts,
            _EMPTY_F32_2D if temp_field is None else temp_field,
            self.kind_counts,
            self.id, self.x, self.y, self.energy, self.max_energy, self.mineral,
            self.kind, self.golden, self.age, self.max_age, self.rot_progress,
            self.tile_row, self.tile_col, self.on_soil_tile, self.creator_id,
            self.infectious_strain, self.infectious_ttl, self.toxin_vec,
            self.toxin_conc, self.palatability, self.growth_rate, self.t_opt,
            self.dormancy_temp, self.canopy, self.dispersal, self.strain_id,
            float(autotroph_mineral_km),
            float(autotroph_mineral_base_ratio),
            float(autotroph_mineral_toxin_slope),
            float(autotroph_mineral_min_ratio),
            float(autotroph_mineral_max_ratio),
        )
        self.count = int(new_cnt)
        self._next_id = int(new_fid)
        if n_added > 0:
            self._id_map_dirty = True
        return int(n_added), int(new_sid)

    def spawn_fungus_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        n_in: Optional[int] = None,
        *,
        fungus_energy: float = 0.6,
        stoich_on: bool = True,
        soil_detritus: Optional[np.ndarray] = None,
        soil_mineral_org: Optional[np.ndarray] = None,
        tile_fruit_counts: Optional[np.ndarray] = None,
        rock_x1: Optional[np.ndarray] = None,
        rock_y1: Optional[np.ndarray] = None,
        rock_dx: Optional[np.ndarray] = None,
        rock_dy: Optional[np.ndarray] = None,
        rock_inv_len_sq: Optional[np.ndarray] = None,
        rock_r: Optional[np.ndarray] = None,
        rock_offsets: Optional[np.ndarray] = None,
        rock_indices: Optional[np.ndarray] = None,
        rock_inv_cell: float = 0.0,
        rock_gw: int = 0,
        rock_gh: int = 0,
        rock_pad: float = 6.0,
    ) -> int:
        """
        Compiled zero-Python batch saprotrophic fungus spawner with rock-CSR checks,
        strict-float64 rock-blocked detritus refund, and organic mineral uptake.
        Returns `n_added`.
        """
        count_in = int(len(xs) if n_in is None else n_in)
        if count_in <= 0:
            return 0
        if self.count + count_in > self.capacity:
            self._grow(self.count + count_in)

        has_soil = (
            soil_detritus is not None
            and soil_mineral_org is not None
            and tile_fruit_counts is not None
        )

        new_cnt, new_fid, n_added = spawn_fungus_batch_numba(
            count_in,
            xs,
            ys,
            rows,
            cols,
            float(fungus_energy),
            bool(stoich_on),
            float(rock_pad),
            int(self._next_id),
            int(self.count),
            has_soil,
            _EMPTY_F32_1D if rock_x1 is None else rock_x1,
            _EMPTY_F32_1D if rock_y1 is None else rock_y1,
            _EMPTY_F32_1D if rock_dx is None else rock_dx,
            _EMPTY_F32_1D if rock_dy is None else rock_dy,
            _EMPTY_F32_1D if rock_inv_len_sq is None else rock_inv_len_sq,
            _EMPTY_F32_1D if rock_r is None else rock_r,
            _EMPTY_I32_1D if rock_offsets is None else rock_offsets,
            _EMPTY_I32_1D if rock_indices is None else rock_indices,
            float(rock_inv_cell),
            int(rock_gw),
            int(rock_gh),
            _EMPTY_F64_2D if soil_detritus is None else soil_detritus,
            _EMPTY_F64_2D if soil_mineral_org is None else soil_mineral_org,
            _EMPTY_I32_2D if tile_fruit_counts is None else tile_fruit_counts,
            self.kind_counts,
            self.id, self.x, self.y, self.energy, self.max_energy, self.mineral,
            self.kind, self.golden, self.age, self.max_age, self.rot_progress,
            self.tile_row, self.tile_col, self.on_soil_tile, self.creator_id,
            self.infectious_strain, self.infectious_ttl, self.toxin_vec,
            self.toxin_conc, self.palatability, self.growth_rate, self.t_opt,
            self.dormancy_temp, self.canopy, self.dispersal, self.strain_id,
        )
        self.count = int(new_cnt)
        self._next_id = int(new_fid)
        if n_added > 0:
            self._id_map_dirty = True
        return int(n_added)

    def clear(self) -> None:
        """Remove all foods in O(1) (zeroing active conserved buffers)."""
        if self.count > 0:
            self.energy[: self.count] = 0.0
            self.mineral[: self.count] = 0.0
            self.id[: self.count] = 0
        self.count = 0
        self.kind_counts.fill(0)
        self._id_to_idx_dict.clear()
        self._id_map_dirty = False
        self._bound_items.clear()

    def sync_bound_items(self) -> None:
        """Mirror mutated SoA fields back onto externally-held test `FoodItem` objects."""
        if not self._bound_items:
            return
        for fid, item in list(self._bound_items.items()):
            idx = self._id_to_idx.get(fid, -1)
            if idx < 0:
                self._bound_items.pop(fid, None)
                continue
            item.x = float(self.x[idx])
            item.y = float(self.y[idx])
            item.nutrition = float(self.energy[idx])
            item.target_nutrition = float(self.max_energy[idx])
            kc = int(self.kind[idx])
            item.kind = KIND_CODE_TO_NAME[kc]
            item.golden = bool(self.golden[idx])
            item.age_ticks = int(self.age[idx])
            item.on_soil_tile = bool(self.on_soil_tile[idx])
            tr = int(self.tile_row[idx])
            tc = int(self.tile_col[idx])
            item.tile_row = None if tr < 0 else tr
            item.tile_col = None if tc < 0 else tc
            item.creator_id = int(self.creator_id[idx])
            if _DetachedFoodSnapshot is not None and isinstance(item, _DetachedFoodSnapshot):
                item.mineral = float(self.mineral[idx])
                item.infectious_strain = int(self.infectious_strain[idx])
                item.infectious_ttl = int(self.infectious_ttl[idx])
                item.toxin_vec = self.toxin_vec[idx].copy()
                item.toxin_conc = float(self.toxin_conc[idx])
                item.palatability = float(self.palatability[idx])
                item.growth_rate = float(self.growth_rate[idx])
                item.t_opt = float(self.t_opt[idx])
                item.dormancy_temp = float(self.dormancy_temp[idx])
                item.canopy = float(self.canopy[idx])
                item.dispersal = float(self.dispersal[idx])
                item.strain_id = int(self.strain_id[idx])

    def total_energy(self) -> float:
        """Total conserved food energy in E_food (float64)."""
        return float(np.sum(self.energy[: self.count], dtype=np.float64)) if self.count > 0 else 0.0

    def total_mineral(self) -> float:
        """Total conserved food mineral in M_std (float64)."""
        return float(np.sum(self.mineral[: self.count], dtype=np.float64)) if self.count > 0 else 0.0

    def energy_by_kind(self) -> Dict[str, float]:
        """Exact float64 breakdown matching v4 `energy_ledger()` keys."""
        if self.count == 0:
            return {
                "sprouts_energy": 0.0,
                "ripe_fruits_energy": 0.0,
                "carcasses_energy": 0.0,
                "fungi_energy": 0.0,
                "stashes_energy": 0.0,
                "fruits_energy": 0.0,
            }
        k = self.kind[: self.count]
        e = self.energy[: self.count]
        sprouts = float(np.sum(e[k == FOOD_KIND_SPROUT], dtype=np.float64))
        ripe = float(np.sum(e[(k == FOOD_KIND_FRUIT) | (k == FOOD_KIND_GOLDEN)], dtype=np.float64))
        carcasses = float(np.sum(e[k == FOOD_KIND_CARCASS], dtype=np.float64))
        fungi = float(np.sum(e[k == FOOD_KIND_FUNGUS], dtype=np.float64))
        stashes = float(np.sum(e[k == FOOD_KIND_STASH], dtype=np.float64))
        return {
            "sprouts_energy": sprouts,
            "ripe_fruits_energy": ripe,
            "carcasses_energy": carcasses,
            "fungi_energy": fungi,
            "stashes_energy": stashes,
            "fruits_energy": sprouts + ripe + carcasses + fungi + stashes,
        }

    def view_at(self, idx: int) -> "FoodView":
        """Return a lightweight `FoodView` bound to the food currently at slot `idx`."""
        n = self.count
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"FoodSoA index {idx} out of range (count={n})")
        return FoodView(self, int(self.id[idx]))

    def mutate_genome_from_slot(
        self,
        src_idx: int,
        rng: np.random.Generator,
        mut_sigma: float = 0.08,
    ) -> Tuple[np.ndarray, float, float, float, float, float, float, float, int]:
        """Return mutated flora genome tuple from slot `src_idx`."""
        noise = rng.normal(0.0, 1.0, size=11)
        s_vec = mut_sigma * 1.4
        v0 = float(self.toxin_vec[src_idx, 0]) + float(noise[0]) * s_vec
        v1 = float(self.toxin_vec[src_idx, 1]) + float(noise[1]) * s_vec
        v2 = float(self.toxin_vec[src_idx, 2]) + float(noise[2]) * s_vec
        v3 = float(self.toxin_vec[src_idx, 3]) + float(noise[3]) * s_vec
        nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
        if nrm > 1e-8:
            inv = 1.0 / nrm
            tv = np.array((v0 * inv, v1 * inv, v2 * inv, v3 * inv), dtype=np.float32)
        else:
            tv = np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float32)
        tc = _clamp(float(self.toxin_conc[src_idx]) + float(noise[4]) * mut_sigma, 0.0, 1.0)
        pal = _clamp(float(self.palatability[src_idx]) + float(noise[5]) * mut_sigma, 0.0, 1.0)
        gr = _clamp(float(self.growth_rate[src_idx]) + float(noise[6]) * (mut_sigma * 0.8), 0.5, 1.8)
        topt = _clamp(float(self.t_opt[src_idx]) + float(noise[7]) * (mut_sigma * 14.0), 0.0, 46.0)
        dtmp = _clamp(float(self.dormancy_temp[src_idx]) + float(noise[8]) * (mut_sigma * 8.0), 2.0, 26.0)
        can = _clamp(float(self.canopy[src_idx]) + float(noise[9]) * mut_sigma, 0.0, 1.0)
        disp = _clamp(float(self.dispersal[src_idx]) + float(noise[10]) * mut_sigma, 0.0, 1.0)
        sid = int(self.strain_id[src_idx])
        return tv, tc, pal, gr, topt, dtmp, can, disp, sid

    def __getstate__(self) -> Dict[str, Any]:
        # Strip transient scratch buffers and bound test refs on pickle
        state = self.__dict__.copy()
        state["_rem_idx_buf"] = None
        state["_seed_idx_buf"] = None
        state["_seed_e_buf"] = None
        state["_seed_m_buf"] = None
        state["_lc_action_buf"] = None
        state["_lc_rate_buf"] = None
        state["_lc_tr_buf"] = None
        state["_lc_tc_buf"] = None
        state["_id_to_idx_dict"] = None
        state["_bound_items"] = {}
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Backward compat with older checkpoints that stored `_id_to_idx` directly in __dict__
        state.pop("_id_to_idx", None)
        self.__dict__.update(state)
        cap = max(64, int(self.capacity))
        self._rem_idx_buf = np.empty(cap, dtype=np.int32)
        self._seed_idx_buf = np.empty(cap, dtype=np.int32)
        self._seed_e_buf = np.empty(cap, dtype=np.float64)
        self._seed_m_buf = np.empty(cap, dtype=np.float64)
        self._lc_action_buf = np.empty(cap, dtype=np.int8)
        self._lc_rate_buf = np.empty(cap, dtype=np.float64)
        self._lc_tr_buf = np.empty(cap, dtype=np.int32)
        self._lc_tc_buf = np.empty(cap, dtype=np.int32)
        if not hasattr(self, "_bound_items") or self._bound_items is None:
            self._bound_items = {}
        # Rebuild ID index map & kind_counts[6] cleanly
        self._id_to_idx_dict = {int(self.id[i]): i for i in range(self.count)}
        self._id_map_dirty = False
        if self.count > 0:
            self.kind_counts = np.bincount(self.kind[: self.count], minlength=6)[:6].astype(np.int32)
        else:
            self.kind_counts = np.zeros(6, dtype=np.int32)


# ---------------------------------------------------------------------------
# FoodView & FoodListProxy: Backward-Compatible List-Like Interface
# ---------------------------------------------------------------------------
class FoodView:
    """
    Lightweight live view over a single food entry inside `FoodSoA`.
    Resolves its slot dynamically by `id` (safe across O(1) swap-removes!) and
    exposes full `FoodItem` + P3 flora attribute compatibility.
    """

    __slots__ = ("_soa", "_food_id")

    def __init__(self, soa: FoodSoA, food_id: int) -> None:
        self._soa = soa
        self._food_id = int(food_id)

    def _idx(self) -> int:
        idx = self._soa._id_to_idx.get(self._food_id, -1)
        if idx < 0:
            raise LookupError(f"FoodView(id={self._food_id}) refers to a removed food item")
        return idx

    @property
    def alive(self) -> bool:
        return self._food_id in self._soa._id_to_idx

    @property
    def id(self) -> int:
        return self._food_id

    @property
    def x(self) -> float:
        return float(self._soa.x[self._idx()])

    @x.setter
    def x(self, val: float) -> None:
        self._soa.x[self._idx()] = np.float32(val)

    @property
    def y(self) -> float:
        return float(self._soa.y[self._idx()])

    @y.setter
    def y(self, val: float) -> None:
        self._soa.y[self._idx()] = np.float32(val)

    @property
    def energy(self) -> float:
        idx = self._soa._id_to_idx.get(self._food_id, -1)
        return 0.0 if idx < 0 else float(self._soa.energy[idx])

    @energy.setter
    def energy(self, val: float) -> None:
        self._soa.energy[self._idx()] = max(0.0, float(val))

    @property
    def nutrition(self) -> float:
        return self.energy

    @nutrition.setter
    def nutrition(self, val: float) -> None:
        self.energy = val

    @property
    def max_energy(self) -> float:
        return float(self._soa.max_energy[self._idx()])

    @max_energy.setter
    def max_energy(self, val: float) -> None:
        self._soa.max_energy[self._idx()] = max(0.0, float(val))

    @property
    def target_nutrition(self) -> float:
        return self.max_energy

    @target_nutrition.setter
    def target_nutrition(self, val: float) -> None:
        self.max_energy = val

    @property
    def mineral(self) -> float:
        idx = self._soa._id_to_idx.get(self._food_id, -1)
        return 0.0 if idx < 0 else float(self._soa.mineral[idx])

    @mineral.setter
    def mineral(self, val: float) -> None:
        self._soa.mineral[self._idx()] = max(0.0, float(val))

    @property
    def kind_code(self) -> int:
        return int(self._soa.kind[self._idx()])

    @kind_code.setter
    def kind_code(self, val: int) -> None:
        idx = self._idx()
        val_i = int(val)
        keep_gold = bool(self._soa.golden[idx]) if val_i == FOOD_KIND_SPROUT else False
        kc, is_gold = FoodSoA.resolve_kind_code(val_i, golden=keep_gold)
        old_kc = int(self._soa.kind[idx])
        if old_kc != kc:
            if 0 <= old_kc < 6 and self._soa.kind_counts[old_kc] > 0:
                self._soa.kind_counts[old_kc] -= np.int32(1)
            self._soa.kind_counts[kc] += np.int32(1)
        self._soa.kind[idx] = np.int8(kc)
        self._soa.golden[idx] = is_gold

    @property
    def kind(self) -> str:
        return KIND_CODE_TO_NAME[int(self._soa.kind[self._idx()])]

    @kind.setter
    def kind(self, val: str) -> None:
        idx = self._idx()
        old_kc = int(self._soa.kind[idx])
        kc, is_gold = FoodSoA.resolve_kind_code(val, golden=bool(self._soa.golden[idx]))
        if old_kc != kc:
            if 0 <= old_kc < 6 and self._soa.kind_counts[old_kc] > 0:
                self._soa.kind_counts[old_kc] -= np.int32(1)
            self._soa.kind_counts[kc] += np.int32(1)
        self._soa.kind[idx] = np.int8(kc)
        self._soa.golden[idx] = is_gold

    @property
    def golden(self) -> bool:
        return bool(self._soa.golden[self._idx()])

    @golden.setter
    def golden(self, val: bool) -> None:
        idx = self._idx()
        g = bool(val)
        self._soa.golden[idx] = g
        kc = int(self._soa.kind[idx])
        if kc == FOOD_KIND_FRUIT and g:
            self._soa.kind[idx] = np.int8(FOOD_KIND_GOLDEN)
            if self._soa.kind_counts[FOOD_KIND_FRUIT] > 0:
                self._soa.kind_counts[FOOD_KIND_FRUIT] -= np.int32(1)
            self._soa.kind_counts[FOOD_KIND_GOLDEN] += np.int32(1)
        elif kc == FOOD_KIND_GOLDEN and not g:
            self._soa.kind[idx] = np.int8(FOOD_KIND_FRUIT)
            if self._soa.kind_counts[FOOD_KIND_GOLDEN] > 0:
                self._soa.kind_counts[FOOD_KIND_GOLDEN] -= np.int32(1)
            self._soa.kind_counts[FOOD_KIND_FRUIT] += np.int32(1)

    @property
    def age(self) -> int:
        return int(self._soa.age[self._idx()])

    @age.setter
    def age(self, val: int) -> None:
        idx = self._idx()
        self._soa.age[idx] = np.int32(val)

    @property
    def age_ticks(self) -> int:
        return self.age

    @age_ticks.setter
    def age_ticks(self, val: int) -> None:
        self.age = val

    @property
    def max_age(self) -> int:
        return int(self._soa.max_age[self._idx()])

    @max_age.setter
    def max_age(self, val: int) -> None:
        self._soa.max_age[self._idx()] = np.int32(val)

    @property
    def tile_row(self) -> Optional[int]:
        v = int(self._soa.tile_row[self._idx()])
        return None if v < 0 else v

    @tile_row.setter
    def tile_row(self, val: Optional[int]) -> None:
        self._soa.tile_row[self._idx()] = np.int32(-1 if val is None else int(val))

    @property
    def tile_col(self) -> Optional[int]:
        v = int(self._soa.tile_col[self._idx()])
        return None if v < 0 else v

    @tile_col.setter
    def tile_col(self, val: Optional[int]) -> None:
        self._soa.tile_col[self._idx()] = np.int32(-1 if val is None else int(val))

    @property
    def on_soil_tile(self) -> bool:
        return bool(self._soa.on_soil_tile[self._idx()])

    @on_soil_tile.setter
    def on_soil_tile(self, val: bool) -> None:
        self._soa.on_soil_tile[self._idx()] = bool(val)

    @property
    def creator_id(self) -> int:
        return int(self._soa.creator_id[self._idx()])

    @creator_id.setter
    def creator_id(self, val: int) -> None:
        self._soa.creator_id[self._idx()] = np.int32(val)

    @property
    def infectious_strain(self) -> int:
        return int(self._soa.infectious_strain[self._idx()])

    @infectious_strain.setter
    def infectious_strain(self, val: int) -> None:
        self._soa.infectious_strain[self._idx()] = np.int32(val)

    @property
    def infectious_ttl(self) -> int:
        return int(self._soa.infectious_ttl[self._idx()])

    @infectious_ttl.setter
    def infectious_ttl(self, val: int) -> None:
        self._soa.infectious_ttl[self._idx()] = np.int32(val)

    @property
    def toxin_vec(self) -> np.ndarray:
        return self._soa.toxin_vec[self._idx()].copy()

    @toxin_vec.setter
    def toxin_vec(self, val: Iterable[float]) -> None:
        self._soa.toxin_vec[self._idx()] = normalize_s3(val)

    @property
    def toxin_conc(self) -> float:
        return float(self._soa.toxin_conc[self._idx()])

    @toxin_conc.setter
    def toxin_conc(self, val: float) -> None:
        self._soa.toxin_conc[self._idx()] = _clamp(val, 0.0, 1.0)

    @property
    def toxin_inv(self) -> float:
        return float(self._soa.toxin_conc[self._idx()]) * TOXIN_ENERGY_FRACTION

    @toxin_inv.setter
    def toxin_inv(self, val: float) -> None:
        self._soa.toxin_conc[self._idx()] = _clamp(float(val) / TOXIN_ENERGY_FRACTION, 0.0, 1.0)

    @property
    def palatability(self) -> float:
        return float(self._soa.palatability[self._idx()])

    @palatability.setter
    def palatability(self, val: float) -> None:
        self._soa.palatability[self._idx()] = _clamp(val, 0.0, 1.0)

    @property
    def fruit_reward(self) -> float:
        return self.palatability

    @fruit_reward.setter
    def fruit_reward(self, val: float) -> None:
        self.palatability = val

    @property
    def growth_rate(self) -> float:
        return float(self._soa.growth_rate[self._idx()])

    @growth_rate.setter
    def growth_rate(self, val: float) -> None:
        self._soa.growth_rate[self._idx()] = _clamp(val, 0.5, 1.8)

    @property
    def t_opt(self) -> float:
        return float(self._soa.t_opt[self._idx()])

    @t_opt.setter
    def t_opt(self, val: float) -> None:
        self._soa.t_opt[self._idx()] = _clamp(val, 0.0, 46.0)

    @property
    def dormancy_temp(self) -> float:
        return float(self._soa.dormancy_temp[self._idx()])

    @dormancy_temp.setter
    def dormancy_temp(self, val: float) -> None:
        self._soa.dormancy_temp[self._idx()] = _clamp(val, 2.0, 26.0)

    @property
    def canopy(self) -> float:
        return float(self._soa.canopy[self._idx()])

    @canopy.setter
    def canopy(self, val: float) -> None:
        self._soa.canopy[self._idx()] = _clamp(val, 0.0, 1.0)

    @property
    def dispersal(self) -> float:
        return float(self._soa.dispersal[self._idx()])

    @dispersal.setter
    def dispersal(self, val: float) -> None:
        self._soa.dispersal[self._idx()] = _clamp(val, 0.0, 1.0)

    @property
    def strain_id(self) -> int:
        return int(self._soa.strain_id[self._idx()])

    @strain_id.setter
    def strain_id(self, val: int) -> None:
        self._soa.strain_id[self._idx()] = np.int32(val)

    @property
    def lineage_id(self) -> int:
        return self.strain_id

    @lineage_id.setter
    def lineage_id(self, val: int) -> None:
        self.strain_id = val

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": int(self.id),
            "x": round(float(self.x), 1),
            "y": round(float(self.y), 1),
            "nutrition": round(float(self.nutrition), 3),
            "mineral": round(float(self.mineral), 4),
            "golden": bool(self.golden),
            "kind": self.kind,
            "kind_code": int(self.kind_code),
            "age_ticks": int(self.age_ticks),
            "creator_id": int(self.creator_id),
            "toxin_conc": round(float(self.toxin_conc), 3),
            "palatability": round(float(self.palatability), 3),
            "infectious_strain": int(self.infectious_strain),
        }

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FoodView):
            return self._soa is other._soa and self._food_id == other._food_id
        if FoodItem is not None and isinstance(other, FoodItem):
            return self._food_id == int(other.id)
        return False

    def __repr__(self) -> str:
        if not self.alive:
            return f"FoodView(id={self._food_id}, removed=True)"
        return (
            f"FoodView(id={self._food_id}, kind={self.kind!r}, "
            f"x={self.x:.1f}, y={self.y:.1f}, energy={self.energy:.3f}, mineral={self.mineral:.3f})"
        )


class FoodListProxy(MutableSequence):
    """
    Sequence/list-like compatibility proxy over `FoodSoA`.
    Allows existing tests & callers iterating, indexing, mutating, clearing,
    or checking membership on `world.foods` to operate seamlessly on `FoodSoA`.
    """

    __slots__ = ("_soa",)

    def __init__(self, soa: FoodSoA) -> None:
        self._soa = soa

    @property
    def soa(self) -> FoodSoA:
        return self._soa

    def __len__(self) -> int:
        return self._soa.count

    def __bool__(self) -> bool:
        return self._soa.count > 0

    def __getitem__(self, index: Union[int, slice]) -> Any:
        if isinstance(index, slice):
            start, stop, step = index.indices(self._soa.count)
            return [self._soa.view_at(i) for i in range(start, stop, step)]
        return self._soa.view_at(int(index))

    def __setitem__(self, index: Union[int, slice], value: Any) -> None:
        if isinstance(index, slice):
            start, stop, step = index.indices(self._soa.count)
            if step == 1 and start == 0 and stop == self._soa.count:
                self.replace_from(value)
                return
            raise NotImplementedError("FoodListProxy only supports full-slice assignment or single-index replacement")
        idx = int(index)
        if idx < 0:
            idx += self._soa.count
        if idx < 0 or idx >= self._soa.count:
            raise IndexError(f"FoodListProxy index {index} out of range")
        self._soa.remove_at(idx)
        self.append(value)

    def __delitem__(self, index: Union[int, slice]) -> None:
        if isinstance(index, slice):
            start, stop, step = index.indices(self._soa.count)
            idxs = sorted(range(start, stop, step), reverse=True)
            for i in idxs:
                self._soa.remove_at(i)
            return
        self._soa.remove_at(int(index))

    def insert(self, index: int, value: Any) -> None:
        # FoodSoA is order-agnostic for O(1) swap-remove performance
        self.append(value)

    def append(self, value: Any) -> None:
        if isinstance(value, FoodView) and value._soa is self._soa and value.alive:
            return
        self._soa.add_food_item(value)

    def extend(self, values: Iterable[Any]) -> None:
        for v in values:
            self.append(v)

    def clear(self) -> None:
        self._soa.clear()

    def pop(self, index: int = -1) -> FoodView:
        n = self._soa.count
        if n == 0:
            raise IndexError("pop from empty FoodListProxy")
        idx = int(index)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"FoodListProxy pop index {index} out of range")
        # Return detached snapshot FoodItem preserving ALL P1/P3/P4 fields, else FoodView before removal
        fid = int(self._soa.id[idx])
        if _DetachedFoodSnapshot is not None:
            snap = _DetachedFoodSnapshot(
                id=fid,
                x=float(self._soa.x[idx]),
                y=float(self._soa.y[idx]),
                nutrition=float(self._soa.energy[idx]),
                golden=bool(self._soa.golden[idx]),
                tile_row=None if int(self._soa.tile_row[idx]) < 0 else int(self._soa.tile_row[idx]),
                tile_col=None if int(self._soa.tile_col[idx]) < 0 else int(self._soa.tile_col[idx]),
                kind=KIND_CODE_TO_NAME[int(self._soa.kind[idx])],
                age_ticks=int(self._soa.age[idx]),
                target_nutrition=float(self._soa.max_energy[idx]),
                on_soil_tile=bool(self._soa.on_soil_tile[idx]),
                creator_id=int(self._soa.creator_id[idx]),
            )
            snap.mineral = float(self._soa.mineral[idx])
            snap.infectious_strain = int(self._soa.infectious_strain[idx])
            snap.infectious_ttl = int(self._soa.infectious_ttl[idx])
            snap.toxin_vec = self._soa.toxin_vec[idx].copy()
            snap.toxin_conc = float(self._soa.toxin_conc[idx])
            snap.palatability = float(self._soa.palatability[idx])
            snap.growth_rate = float(self._soa.growth_rate[idx])
            snap.t_opt = float(self._soa.t_opt[idx])
            snap.dormancy_temp = float(self._soa.dormancy_temp[idx])
            snap.canopy = float(self._soa.canopy[idx])
            snap.dispersal = float(self._soa.dispersal[idx])
            snap.strain_id = int(self._soa.strain_id[idx])
        else:
            snap = FoodView(self._soa, fid)
        self._soa.remove_at(idx)
        return snap  # type: ignore[return-value]

    def remove(self, value: Any) -> None:
        fid = getattr(value, "id", None)
        if fid is not None and self._soa.remove_by_id(int(fid)):
            return
        raise ValueError(f"{value!r} not in FoodListProxy")

    def __contains__(self, value: object) -> bool:
        fid = getattr(value, "id", None)
        if fid is None:
            return False
        return int(fid) in self._soa._id_to_idx

    def __iter__(self) -> Iterator[FoodView]:
        ids = self._soa.id[: self._soa.count].copy()
        for fid in ids:
            yield FoodView(self._soa, int(fid))

    def replace_from(self, items: Iterable[Any]) -> None:
        """Replace all contents of the underlying `FoodSoA` with `items`."""
        self._soa.clear()
        for item in items:
            self._soa.add_food_item(item)

    def copy(self) -> List[FoodView]:
        return list(self)


# ---------------------------------------------------------------------------
# SeedBankSoA: Per-Tile Ring-Buffer Dormant Seed Bank with O(1) Swap-Remove
# ---------------------------------------------------------------------------
class SeedBankSoA:
    """
    Compact dormant seed bank combining:
    - Contiguous flat SoA arrays (`energy[:count]`, `mineral[:count]`, ...) with O(1) swap-remove
      for O(N_active) stepping and exact `neumaier_sum(seed_soa.energy[:n_seeds])` ledger reads.
    - Per-tile ring-buffer slot table `(ny, nx, k_seed)` (default `60 x 80 x 4`) enforcing
      bounded local seed density with exact 1st-Law energy & zero-loss mineral eviction back
      to `(soil_detritus, soil_mineral_org)`.
    """

    def __init__(
        self,
        ny: int = 60,
        nx: int = 80,
        k_seed: int = 4,
        cap: int = 4096,
    ) -> None:
        self.ny: int = int(ny)
        self.nx: int = int(nx)
        self.k_seed: int = max(1, int(k_seed))
        self.capacity: int = max(64, int(cap))
        self.count: int = 0

        # Per-tile ring buffer mapping -> flat SoA index (-1 = empty); int16 supports k_seed up to 32767
        self.tile_slots = np.full((self.ny, self.nx, self.k_seed), -1, dtype=np.int32)
        self.tile_write_ptr = np.zeros((self.ny, self.nx), dtype=np.int16)
        self.tile_counts = np.zeros((self.ny, self.nx), dtype=np.int16)

        # Flat contiguous SoA arrays
        c = self.capacity
        self.x = np.zeros(c, dtype=np.float32)
        self.y = np.zeros(c, dtype=np.float32)
        self.energy = np.zeros(c, dtype=np.float64)
        self.mineral = np.zeros(c, dtype=np.float64)
        self.tile_row = np.zeros(c, dtype=np.int32)
        self.tile_col = np.zeros(c, dtype=np.int32)
        self.ring_slot = np.zeros(c, dtype=np.int16)
        self.age = np.zeros(c, dtype=np.int32)
        self.max_age = np.full(c, SEED_DEFAULT_MAX_AGE, dtype=np.int32)

        # Dormant flora genome
        self.toxin_vec = np.zeros((c, CHEM_DIM), dtype=np.float32)
        self.toxin_vec[:, 0] = 1.0
        self.toxin_conc = np.zeros(c, dtype=np.float32)
        self.palatability = np.full(c, 0.5, dtype=np.float32)
        self.growth_rate = np.ones(c, dtype=np.float32)
        self.t_opt = np.full(c, 20.0, dtype=np.float32)
        self.dormancy_temp = np.full(c, 8.0, dtype=np.float32)
        self.canopy = np.full(c, 0.35, dtype=np.float32)
        self.dispersal = np.full(c, 0.30, dtype=np.float32)
        self.strain_id = np.zeros(c, dtype=np.int32)

        # Scratch output arrays
        self._germ_idx_buf = np.empty(c, dtype=np.int32)
        self._dead_idx_buf = np.empty(c, dtype=np.int32)
        self._actual_germ_idx_buf = np.empty(c, dtype=np.int32)

    @property
    def n_seeds(self) -> int:
        return self.count

    def __len__(self) -> int:
        return self.count

    def add_seed(
        self,
        x: float,
        y: float,
        tile_row: int,
        tile_col: int,
        energy: float,
        mineral: float,
        *,
        toxin_vec: Optional[Iterable[float]] = None,
        toxin_conc: float = 0.0,
        palatability: float = 0.5,
        growth_rate: float = 1.0,
        t_opt: float = 20.0,
        dormancy_temp: float = 8.0,
        canopy: float = 0.35,
        dispersal: float = 0.30,
        strain_id: int = 0,
        max_age: int = SEED_DEFAULT_MAX_AGE,
        soil_detritus: Optional[np.ndarray] = None,
        soil_mineral_org: Optional[np.ndarray] = None,
    ) -> Tuple[int, float, float]:
        """
        Insert a dormant seed into tile `(tile_row, tile_col)`'s ring buffer.

        If the tile ring slot is occupied or the global bank is full, the evicted seed's
        EXACT `(evicted_E, evicted_M)` is deposited directly into `(soil_detritus, soil_mineral_org)`
        (if provided) AND returned as `(slot_idx, evicted_E, evicted_M)`.
        """
        r = max(0, min(self.ny - 1, int(tile_row)))
        c = max(0, min(self.nx - 1, int(tile_col)))
        e_val = max(0.0, float(energy))
        m_val = max(0.0, float(mineral))

        evicted_e = 0.0
        evicted_m = 0.0

        ptr = int(self.tile_write_ptr[r, c]) % self.k_seed
        existing_idx = int(self.tile_slots[r, c, ptr])
        if existing_idx >= 0 and int(self.tile_counts[r, c]) < self.k_seed:
            for off in range(1, self.k_seed):
                cand = (ptr + off) % self.k_seed
                if int(self.tile_slots[r, c, cand]) < 0:
                    ptr = cand
                    existing_idx = -1
                    break

        if existing_idx >= 0:
            # Per-tile ring overwrite: return exact old seed E & M before reusing slot
            evicted_e = float(self.energy[existing_idx])
            evicted_m = float(self.mineral[existing_idx])
            if soil_detritus is not None:
                soil_detritus[r, c] += evicted_e
            if soil_mineral_org is not None:
                soil_mineral_org[r, c] += evicted_m
            idx = existing_idx
        else:
            if self.count >= self.capacity:
                # Global cap reached: evict oldest seed in bank and return exact E & M to its tile
                oldest_idx = int(np.argmax(self.age[: self.count]))
                old_r = int(self.tile_row[oldest_idx])
                old_c = int(self.tile_col[oldest_idx])
                ev_e, ev_m = self.remove_at(oldest_idx)
                evicted_e += ev_e
                evicted_m += ev_m
                if soil_detritus is not None:
                    soil_detritus[old_r, old_c] += ev_e
                if soil_mineral_org is not None:
                    soil_mineral_org[old_r, old_c] += ev_m
            idx = self.count
            self.count += 1
            self.tile_slots[r, c, ptr] = np.int32(idx)
            self.tile_counts[r, c] = np.int16(min(self.k_seed, int(self.tile_counts[r, c]) + 1))

        self.tile_write_ptr[r, c] = np.int16((ptr + 1) % self.k_seed)

        self.x[idx] = np.float32(x)
        self.y[idx] = np.float32(y)
        self.energy[idx] = e_val
        self.mineral[idx] = m_val
        self.tile_row[idx] = np.int32(r)
        self.tile_col[idx] = np.int32(c)
        self.ring_slot[idx] = np.int16(ptr)
        self.age[idx] = np.int32(0)
        self.max_age[idx] = np.int32(max(1, int(max_age)))
        if toxin_vec is not None:
            self.toxin_vec[idx] = normalize_s3(toxin_vec)
        else:
            self.toxin_vec[idx, 0] = 1.0
            self.toxin_vec[idx, 1] = 0.0
            self.toxin_vec[idx, 2] = 0.0
            self.toxin_vec[idx, 3] = 0.0
        self.toxin_conc[idx] = _clamp(toxin_conc, 0.0, 1.0)
        self.palatability[idx] = _clamp(palatability, 0.0, 1.0)
        self.growth_rate[idx] = _clamp(growth_rate, 0.5, 1.8)
        self.t_opt[idx] = _clamp(t_opt, 0.0, 46.0)
        self.dormancy_temp[idx] = _clamp(dormancy_temp, 2.0, 26.0)
        self.canopy[idx] = _clamp(canopy, 0.0, 1.0)
        self.dispersal[idx] = _clamp(dispersal, 0.0, 1.0)
        self.strain_id[idx] = int(strain_id)

        return idx, evicted_e, evicted_m

    def remove_at(self, idx: int) -> Tuple[float, float]:
        """O(1) swap-remove of seed at slot `idx`. Returns `(removed_E, removed_M)`."""
        n = self.count
        if idx < 0 or idx >= n:
            raise IndexError(f"SeedBankSoA index {idx} out of range (count={n})")

        rem_e = float(self.energy[idx])
        rem_m = float(self.mineral[idx])
        r_rem = int(self.tile_row[idx])
        c_rem = int(self.tile_col[idx])
        slot_rem = int(self.ring_slot[idx])

        if self.tile_slots[r_rem, c_rem, slot_rem] == idx:
            self.tile_slots[r_rem, c_rem, slot_rem] = np.int32(-1)
            if self.tile_counts[r_rem, c_rem] > 0:
                self.tile_counts[r_rem, c_rem] -= np.int16(1)

        last = n - 1
        if idx != last:
            r_last = int(self.tile_row[last])
            c_last = int(self.tile_col[last])
            slot_last = int(self.ring_slot[last])

            self.x[idx] = self.x[last]
            self.y[idx] = self.y[last]
            self.energy[idx] = self.energy[last]
            self.mineral[idx] = self.mineral[last]
            self.tile_row[idx] = self.tile_row[last]
            self.tile_col[idx] = self.tile_col[last]
            self.ring_slot[idx] = self.ring_slot[last]
            self.age[idx] = self.age[last]
            self.max_age[idx] = self.max_age[last]
            self.toxin_vec[idx] = self.toxin_vec[last]
            self.toxin_conc[idx] = self.toxin_conc[last]
            self.palatability[idx] = self.palatability[last]
            self.growth_rate[idx] = self.growth_rate[last]
            self.t_opt[idx] = self.t_opt[last]
            self.dormancy_temp[idx] = self.dormancy_temp[last]
            self.canopy[idx] = self.canopy[last]
            self.dispersal[idx] = self.dispersal[last]
            self.strain_id[idx] = self.strain_id[last]

            self.tile_slots[r_last, c_last, slot_last] = np.int32(idx)

        self.energy[last] = 0.0
        self.mineral[last] = 0.0
        self.count = last
        return rem_e, rem_m

    def clear(self) -> None:
        if self.count > 0:
            self.energy[: self.count] = 0.0
            self.mineral[: self.count] = 0.0
        self.count = 0
        self.tile_slots.fill(-1)
        self.tile_write_ptr.fill(0)
        self.tile_counts.fill(0)

    def total_energy(self) -> float:
        return float(np.sum(self.energy[: self.count], dtype=np.float64)) if self.count > 0 else 0.0

    def total_mineral(self) -> float:
        return float(np.sum(self.mineral[: self.count], dtype=np.float64)) if self.count > 0 else 0.0

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_germ_idx_buf"] = None
        state["_dead_idx_buf"] = None
        state["_actual_germ_idx_buf"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        c = max(64, int(self.capacity))
        if getattr(self, "tile_write_ptr", None) is not None and self.tile_write_ptr.dtype != np.int16:
            self.tile_write_ptr = np.ascontiguousarray(self.tile_write_ptr, dtype=np.int16)
        if getattr(self, "tile_counts", None) is not None and self.tile_counts.dtype != np.int16:
            self.tile_counts = np.ascontiguousarray(self.tile_counts, dtype=np.int16)
        if getattr(self, "ring_slot", None) is not None and self.ring_slot.dtype != np.int16:
            self.ring_slot = np.ascontiguousarray(self.ring_slot, dtype=np.int16)
        self._germ_idx_buf = np.empty(c, dtype=np.int32)
        self._dead_idx_buf = np.empty(c, dtype=np.int32)
        self._actual_germ_idx_buf = np.empty(c, dtype=np.int32)


# ---------------------------------------------------------------------------
# GutSeedBuffer: Palatability-Gated Endozoochory Dispersal Buffer
# ---------------------------------------------------------------------------
class GutSeedBuffer:
    """
    Compact SoA buffer tracking intact seeds riding inside blob guts (`80..220` ticks)
    for palatability-gated endozoochory (mutualistic animal-mediated seed dispersal).

    Every gut seed carries exact `(energy, mineral)` subtracted from the ingested fruit
    and transfers 100% of `(energy, mineral)` to `SeedBankSoA` upon defecation (or
    to `SeedBankSoA` / soil upon host death).
    """

    def __init__(self, initial_cap: int = 512) -> None:
        cap = max(64, int(initial_cap))
        self.capacity: int = cap
        self.count: int = 0

        self.blob_id = np.zeros(cap, dtype=np.int32)
        self.ticks_remaining = np.zeros(cap, dtype=np.int32)
        self.energy = np.zeros(cap, dtype=np.float64)
        self.mineral = np.zeros(cap, dtype=np.float64)
        self.toxin_vec = np.zeros((cap, CHEM_DIM), dtype=np.float32)
        self.toxin_vec[:, 0] = 1.0
        self.toxin_conc = np.zeros(cap, dtype=np.float32)
        self.palatability = np.full(cap, 0.5, dtype=np.float32)
        self.growth_rate = np.ones(cap, dtype=np.float32)
        self.t_opt = np.full(cap, 20.0, dtype=np.float32)
        self.dormancy_temp = np.full(cap, 8.0, dtype=np.float32)
        self.canopy = np.full(cap, 0.35, dtype=np.float32)
        self.dispersal = np.full(cap, 0.30, dtype=np.float32)
        self.strain_id = np.zeros(cap, dtype=np.int32)
        self._due_idx_buf = np.empty(cap, dtype=np.int32)

    def __len__(self) -> int:
        return self.count

    def _grow(self, min_cap: int) -> None:
        new_cap = self.capacity
        while new_cap < min_cap:
            new_cap *= 2
        old = self.count

        def _realloc(arr: np.ndarray, fill: Any = 0) -> np.ndarray:
            shape = (new_cap,) + arr.shape[1:]
            out = np.full(shape, fill, dtype=arr.dtype)
            if old > 0:
                out[:old] = arr[:old]
            return out

        self.blob_id = _realloc(self.blob_id, 0)
        self.ticks_remaining = _realloc(self.ticks_remaining, 0)
        self.energy = _realloc(self.energy, 0.0)
        self.mineral = _realloc(self.mineral, 0.0)
        new_tv = np.zeros((new_cap, CHEM_DIM), dtype=np.float32)
        new_tv[:, 0] = 1.0
        if old > 0:
            new_tv[:old] = self.toxin_vec[:old]
        self.toxin_vec = new_tv
        self.toxin_conc = _realloc(self.toxin_conc, 0.0)
        self.palatability = _realloc(self.palatability, 0.5)
        self.growth_rate = _realloc(self.growth_rate, 1.0)
        self.t_opt = _realloc(self.t_opt, 20.0)
        self.dormancy_temp = _realloc(self.dormancy_temp, 8.0)
        self.canopy = _realloc(self.canopy, 0.35)
        self.dispersal = _realloc(self.dispersal, 0.30)
        self.strain_id = _realloc(self.strain_id, 0)
        self._due_idx_buf = np.empty(new_cap, dtype=np.int32)
        self.capacity = new_cap

    def try_ingest_from_food(
        self,
        blob_id: int,
        food_soa: FoodSoA,
        food_idx: int,
        consumed_energy: float,
        consumed_mineral: float,
        rng: np.random.Generator,
        seed_energy_target: float = SEED_DEFAULT_ENERGY,
    ) -> Tuple[bool, float, float]:
        """
        Palatability-gated endozoochory check (`p_gut_survive = palatability`).
        If a seed survives ingestion, sequesters exact `(seed_E, seed_M)` into gut buffer
        for `80..220` ticks and returns `(True, seed_E, seed_M)` to subtract from meal.
        """
        kc = int(food_soa.kind[food_idx])
        if kc != FOOD_KIND_FRUIT and kc != FOOD_KIND_GOLDEN:
            return False, 0.0, 0.0
        pal = float(food_soa.palatability[food_idx])
        if pal <= 0.0 or consumed_energy <= seed_energy_target + 0.02:
            return False, 0.0, 0.0
        if float(rng.random()) >= pal:
            return False, 0.0, 0.0

        seed_e = min(float(seed_energy_target), 0.25 * float(consumed_energy))
        seed_m = float(consumed_mineral) * (seed_e / float(consumed_energy)) if consumed_energy > 0.0 else 0.0
        seed_m = min(float(consumed_mineral), max(0.0, seed_m))

        if self.count >= self.capacity:
            self._grow(self.count + 1)
        idx = self.count
        self.blob_id[idx] = np.int32(blob_id)
        self.ticks_remaining[idx] = np.int32(rng.integers(GUT_TRANSIT_MIN_TICKS, GUT_TRANSIT_MAX_TICKS + 1))
        self.energy[idx] = seed_e
        self.mineral[idx] = seed_m
        self.toxin_vec[idx] = food_soa.toxin_vec[food_idx]
        self.toxin_conc[idx] = food_soa.toxin_conc[food_idx]
        self.palatability[idx] = food_soa.palatability[food_idx]
        self.growth_rate[idx] = food_soa.growth_rate[food_idx]
        self.t_opt[idx] = food_soa.t_opt[food_idx]
        self.dormancy_temp[idx] = food_soa.dormancy_temp[food_idx]
        self.canopy[idx] = food_soa.canopy[food_idx]
        self.dispersal[idx] = food_soa.dispersal[food_idx]
        self.strain_id[idx] = food_soa.strain_id[food_idx]
        self.count = idx + 1
        return True, seed_e, seed_m

    def _swap_remove(self, idx: int) -> None:
        last = self.count - 1
        if idx != last:
            self.blob_id[idx] = self.blob_id[last]
            self.ticks_remaining[idx] = self.ticks_remaining[last]
            self.energy[idx] = self.energy[last]
            self.mineral[idx] = self.mineral[last]
            self.toxin_vec[idx] = self.toxin_vec[last]
            self.toxin_conc[idx] = self.toxin_conc[last]
            self.palatability[idx] = self.palatability[last]
            self.growth_rate[idx] = self.growth_rate[last]
            self.t_opt[idx] = self.t_opt[last]
            self.dormancy_temp[idx] = self.dormancy_temp[last]
            self.canopy[idx] = self.canopy[last]
            self.dispersal[idx] = self.dispersal[last]
            self.strain_id[idx] = self.strain_id[last]
        self.energy[last] = 0.0
        self.mineral[last] = 0.0
        self.count = last

    def step_and_defecate(
        self,
        dt: int,
        blob_positions: Dict[int, Tuple[float, float]],
        seed_bank: SeedBankSoA,
        tile_size: float,
        soil_detritus: np.ndarray,
        soil_mineral_org: np.ndarray,
    ) -> int:
        """
        Advance transit timers; deposit due seeds (or seeds of dead/missing hosts)
        conservatively into `seed_bank` (with exact eviction overflow to soil).
        Returns number of seeds deposited.
        """
        n = self.count
        if n == 0:
            return 0
        inv_ts = 1.0 / max(1e-6, float(tile_size))
        deposited = 0
        i = n - 1
        while i >= 0:
            bid = int(self.blob_id[i])
            pos = blob_positions.get(bid)
            rem = int(self.ticks_remaining[i]) - int(dt)
            self.ticks_remaining[i] = np.int32(rem)
            if pos is None:
                # Host vanished without explicit death hook: deposit at origin tile (0, 0) to guarantee zero leak
                soil_detritus[0, 0] += float(self.energy[i])
                soil_mineral_org[0, 0] += float(self.mineral[i])
                self._swap_remove(i)
            elif rem <= 0:
                bx, by = pos
                tc = max(0, min(seed_bank.nx - 1, int(bx * inv_ts)))
                tr = max(0, min(seed_bank.ny - 1, int(by * inv_ts)))
                seed_bank.add_seed(
                    x=bx,
                    y=by,
                    tile_row=tr,
                    tile_col=tc,
                    energy=float(self.energy[i]),
                    mineral=float(self.mineral[i]),
                    toxin_vec=self.toxin_vec[i],
                    toxin_conc=float(self.toxin_conc[i]),
                    palatability=float(self.palatability[i]),
                    growth_rate=float(self.growth_rate[i]),
                    t_opt=float(self.t_opt[i]),
                    dormancy_temp=float(self.dormancy_temp[i]),
                    canopy=float(self.canopy[i]),
                    dispersal=float(self.dispersal[i]),
                    strain_id=int(self.strain_id[i]),
                    soil_detritus=soil_detritus,
                    soil_mineral_org=soil_mineral_org,
                )
                self._swap_remove(i)
                deposited += 1
            i -= 1
        return deposited

    def step_and_defecate_soa(
        self,
        dt: int,
        blob_ids: np.ndarray,
        blob_xs: np.ndarray,
        blob_ys: np.ndarray,
        n_blobs: int,
        id_to_idx: Optional[Dict[int, int]],
        seed_bank: SeedBankSoA,
        tile_size: float,
        soil_detritus: np.ndarray,
        soil_mineral_org: np.ndarray,
        *,
        blob_alive: Optional[np.ndarray] = None,
    ) -> int:
        """
        Zero-dict SoA-direct endozoochory transit & defecation step.
        Decrements all gut transit timers in Numba and looks up host coordinates ONLY
        for due seeds (`ticks_remaining <= 0`, typically 0..2/tick). Preserves exact
        (E, M) conservation even if a host vanished without invoking `release_for_dead_blob`.
        """
        n = self.count
        if n == 0:
            return 0
        nb = int(n_blobs)
        if nb <= 0:
            # Whole population extinct: flush all gut seeds conservatively to tile (0, 0)
            soil_detritus[0, 0] += float(np.sum(self.energy[:n], dtype=np.float64))
            soil_mineral_org[0, 0] += float(np.sum(self.mineral[:n], dtype=np.float64))
            self.energy[:n] = 0.0
            self.mineral[:n] = 0.0
            self.count = 0
            return 0

        due_buf = getattr(self, "_due_idx_buf", None)
        if due_buf is None or len(due_buf) < n:
            due_buf = np.empty(max(self.capacity, n), dtype=np.int32)
            self._due_idx_buf = due_buf

        n_due = int(_gut_tick_and_find_due_numba(n, int(dt), self.ticks_remaining, due_buf))
        if n_due == 0:
            return 0

        inv_ts = 1.0 / max(1e-6, float(tile_size))
        deposited = 0
        nx_m1 = seed_bank.nx - 1
        ny_m1 = seed_bank.ny - 1
        for k in range(n_due - 1, -1, -1):
            i = int(due_buf[k])
            bid = int(self.blob_id[i])
            if id_to_idx is not None:
                bidx = id_to_idx.get(bid, -1)
            else:
                bidx = int(_find_blob_id_linear_numba(bid, blob_ids, nb))
            if bidx < 0 or bidx >= nb or (blob_alive is not None and not bool(blob_alive[bidx])):
                soil_detritus[0, 0] += float(self.energy[i])
                soil_mineral_org[0, 0] += float(self.mineral[i])
                self._swap_remove(i)
                continue

            bx = float(blob_xs[bidx])
            by = float(blob_ys[bidx])
            tc = int(bx * inv_ts)
            tc = 0 if tc < 0 else (nx_m1 if tc > nx_m1 else tc)
            tr = int(by * inv_ts)
            tr = 0 if tr < 0 else (ny_m1 if tr > ny_m1 else tr)
            seed_bank.count = int(
                _seed_bank_insert_one_numba(
                    bx, by, tr, tc,
                    float(self.energy[i]), float(self.mineral[i]),
                    float(self.toxin_vec[i, 0]), float(self.toxin_vec[i, 1]),
                    float(self.toxin_vec[i, 2]), float(self.toxin_vec[i, 3]),
                    float(self.toxin_conc[i]), float(self.palatability[i]),
                    float(self.growth_rate[i]), float(self.t_opt[i]),
                    float(self.dormancy_temp[i]), float(self.canopy[i]),
                    float(self.dispersal[i]), int(self.strain_id[i]),
                    SEED_DEFAULT_MAX_AGE,
                    seed_bank.ny, seed_bank.nx, seed_bank.k_seed, seed_bank.capacity, seed_bank.count,
                    seed_bank.tile_slots, seed_bank.tile_write_ptr, seed_bank.tile_counts,
                    seed_bank.x, seed_bank.y, seed_bank.energy, seed_bank.mineral,
                    seed_bank.tile_row, seed_bank.tile_col, seed_bank.ring_slot,
                    seed_bank.age, seed_bank.max_age, seed_bank.toxin_vec,
                    seed_bank.toxin_conc, seed_bank.palatability, seed_bank.growth_rate,
                    seed_bank.t_opt, seed_bank.dormancy_temp, seed_bank.canopy,
                    seed_bank.dispersal, seed_bank.strain_id,
                    soil_detritus, soil_mineral_org,
                )
            )
            self._swap_remove(i)
            deposited += 1
        return deposited

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_due_idx_buf"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        cap = max(64, int(self.capacity))
        self._due_idx_buf = np.empty(cap, dtype=np.int32)

    def release_for_dead_blob(
        self,
        blob_id: int,
        x: float,
        y: float,
        seed_bank: SeedBankSoA,
        tile_size: float,
        soil_detritus: np.ndarray,
        soil_mineral_org: np.ndarray,
    ) -> int:
        """Deposit all gut seeds carried by a dying blob directly at its death site."""
        inv_ts = 1.0 / max(1e-6, float(tile_size))
        tc = max(0, min(seed_bank.nx - 1, int(float(x) * inv_ts)))
        tr = max(0, min(seed_bank.ny - 1, int(float(y) * inv_ts)))
        released = 0
        i = self.count - 1
        while i >= 0:
            if int(self.blob_id[i]) == int(blob_id):
                seed_bank.add_seed(
                    x=float(x),
                    y=float(y),
                    tile_row=tr,
                    tile_col=tc,
                    energy=float(self.energy[i]),
                    mineral=float(self.mineral[i]),
                    toxin_vec=self.toxin_vec[i],
                    toxin_conc=float(self.toxin_conc[i]),
                    palatability=float(self.palatability[i]),
                    growth_rate=float(self.growth_rate[i]),
                    t_opt=float(self.t_opt[i]),
                    dormancy_temp=float(self.dormancy_temp[i]),
                    canopy=float(self.canopy[i]),
                    dispersal=float(self.dispersal[i]),
                    strain_id=int(self.strain_id[i]),
                    soil_detritus=soil_detritus,
                    soil_mineral_org=soil_mineral_org,
                )
                self._swap_remove(i)
                released += 1
            i -= 1
        return released

    def total_energy(self) -> float:
        return float(np.sum(self.energy[: self.count], dtype=np.float64)) if self.count > 0 else 0.0

    def total_mineral(self) -> float:
        return float(np.sum(self.mineral[: self.count], dtype=np.float64)) if self.count > 0 else 0.0


# ---------------------------------------------------------------------------
# High-Level Orchestration Helper: Flora + Seed Bank Step
# ---------------------------------------------------------------------------
def step_flora_and_seeds_numba(
    food_soa: FoodSoA,
    seed_bank: SeedBankSoA,
    *,
    dt: int,
    is_day: bool,
    run_germination: bool,
    base_ripen_rate: float,
    fruit_rot_ticks: int,
    carcass_rate: float,
    fungus_rot_ticks: int,
    stash_rot_ticks: int,
    tile_size: float,
    world_width: float,
    world_height: float,
    soil_nutrients: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_inorg: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_chem_toxin_energy: np.ndarray,
    soil_chem_toxin_vec: np.ndarray,
    soil_last_flora_vec: np.ndarray,
    soil_jc_fouling: np.ndarray,
    soil_swamp: np.ndarray,
    tile_fruit_counts: np.ndarray,
    temp_field: np.ndarray,
    moisture_field: np.ndarray,
    shelter_buffer: np.ndarray,
    rng: np.random.Generator,
    base_germ_prob: float = 0.08,
    tile_fruit_cap: int = 3,
    enable_seed_drop: bool = True,
    seed_drop_energy: float = SEED_DEFAULT_ENERGY,
    sprout_target_energy: float = 1.0,
    stoichiometry_enabled: bool = True,
    seed_dormant_decay_per_tick: float = SEED_DORMANT_DECAY_RATE,
    seed_germination_min_moisture: float = SEED_GERMINATION_MOISTURE_MIN,
    jc_conspecific_dot_threshold: float = JC_CONSPECIFIC_DOT_THRESH,
    jc_germination_penalty_coeff: float = JC_FOULING_EXP_COEFF,
    flora_toxin_growth_penalty: float = TOXIN_GROWTH_PENALTY_COEFF,
    flora_toxin_convex_exp: float = TOXIN_GROWTH_PENALTY_EXP,
    flora_toxin_energy_lock_frac: float = TOXIN_ENERGY_FRACTION,
    autotroph_mineral_km: float = AUTOTROPH_KM,
    autotroph_mineral_base_ratio: float = 0.22,
    autotroph_mineral_toxin_slope: float = 0.28,
    autotroph_mineral_min_ratio: float = AUTOTROPH_RM_MIN,
    autotroph_mineral_max_ratio: float = AUTOTROPH_RM_MAX,
    rock_x1: Optional[np.ndarray] = None,
    rock_y1: Optional[np.ndarray] = None,
    rock_dx: Optional[np.ndarray] = None,
    rock_dy: Optional[np.ndarray] = None,
    rock_inv_len_sq: Optional[np.ndarray] = None,
    rock_r: Optional[np.ndarray] = None,
    rock_offsets: Optional[np.ndarray] = None,
    rock_indices: Optional[np.ndarray] = None,
    rock_inv_cell: float = 0.0,
    rock_gw: int = 0,
    rock_gh: int = 0,
    rock_pad: float = 6.0,
) -> Dict[str, int]:
    """
    Orchestrate one full Pillar 3 tick over `FoodSoA` and `SeedBankSoA` with
    exact 1st-Law Energy (float64) and Zero-Loss Mineral (float64) conservation.
    """
    inv_ts = 1.0 / max(1e-6, float(tile_size))
    n_foods = food_soa.count
    n_rem = 0
    n_trans = 0
    n_seed_drops = 0
    stoich_on = bool(stoichiometry_enabled)
    tox_gp = float(flora_toxin_growth_penalty)
    tox_exp = float(flora_toxin_convex_exp)
    tox_lock = float(flora_toxin_energy_lock_frac)
    a_km = float(autotroph_mineral_km)
    a_base = float(autotroph_mineral_base_ratio)
    a_slope = float(autotroph_mineral_toxin_slope)
    a_rmin = float(autotroph_mineral_min_ratio)
    a_rmax = float(autotroph_mineral_max_ratio)

    if n_foods > 0:
        if n_foods < PARALLEL_FLORA_THRESHOLD:
            n_rem, n_trans, n_seed_drops = _step_flora_lifecycle_serial_with_counts(
                n_foods,
                int(dt),
                bool(is_day),
                float(base_ripen_rate),
                int(fruit_rot_ticks),
                float(carcass_rate),
                int(fungus_rot_ticks),
                int(stash_rot_ticks),
                inv_ts,
                food_soa.x,
                food_soa.y,
                food_soa.energy,
                food_soa.max_energy,
                food_soa.mineral,
                food_soa.kind,
                food_soa.golden,
                food_soa.age,
                food_soa.rot_progress,
                food_soa.tile_row,
                food_soa.tile_col,
                food_soa.on_soil_tile,
                food_soa.creator_id,
                food_soa.infectious_strain,
                food_soa.infectious_ttl,
                food_soa.toxin_vec,
                food_soa.toxin_conc,
                food_soa.growth_rate,
                food_soa.t_opt,
                food_soa.canopy,
                food_soa.kind_counts,
                soil_nutrients,
                soil_humus,
                soil_detritus,
                soil_mineral_inorg,
                soil_mineral_org,
                soil_chem_toxin_energy,
                soil_chem_toxin_vec,
                soil_last_flora_vec,
                soil_jc_fouling,
                soil_swamp,
                tile_fruit_counts,
                temp_field,
                moisture_field,
                shelter_buffer,
                food_soa._rem_idx_buf,
                food_soa._seed_idx_buf,
                food_soa._seed_e_buf,
                food_soa._seed_m_buf,
                bool(enable_seed_drop),
                float(seed_drop_energy),
                stoich_on,
                tox_gp,
                tox_exp,
                tox_lock,
                a_km,
                a_base,
                a_slope,
                a_rmin,
                a_rmax,
            )
        else:
            ny, nx = soil_nutrients.shape
            _step_flora_lifecycle_phase1_parallel(
                n_foods,
                int(dt),
                bool(is_day),
                float(base_ripen_rate),
                int(fruit_rot_ticks),
                int(fungus_rot_ticks),
                int(stash_rot_ticks),
                inv_ts,
                ny,
                nx,
                food_soa.x,
                food_soa.y,
                food_soa.energy,
                food_soa.max_energy,
                food_soa.kind,
                food_soa.age,
                food_soa.rot_progress,
                food_soa.tile_row,
                food_soa.tile_col,
                food_soa.infectious_strain,
                food_soa.infectious_ttl,
                food_soa.toxin_conc,
                food_soa.growth_rate,
                food_soa.t_opt,
                food_soa.canopy,
                soil_nutrients,
                soil_detritus,
                soil_swamp,
                temp_field,
                moisture_field,
                shelter_buffer,
                food_soa._lc_action_buf,
                food_soa._lc_rate_buf,
                food_soa._lc_tr_buf,
                food_soa._lc_tc_buf,
                tox_gp,
                tox_exp,
            )
            n_rem, n_trans, n_seed_drops = _step_flora_lifecycle_phase2_scatter(
                n_foods,
                int(dt),
                float(carcass_rate),
                int(stash_rot_ticks),
                food_soa.energy,
                food_soa.max_energy,
                food_soa.mineral,
                food_soa.kind,
                food_soa.golden,
                food_soa.age,
                food_soa.rot_progress,
                food_soa.on_soil_tile,
                food_soa.creator_id,
                food_soa.toxin_vec,
                food_soa.toxin_conc,
                food_soa.kind_counts,
                food_soa._lc_action_buf,
                food_soa._lc_rate_buf,
                food_soa._lc_tr_buf,
                food_soa._lc_tc_buf,
                soil_nutrients,
                soil_humus,
                soil_detritus,
                soil_mineral_inorg,
                soil_mineral_org,
                soil_chem_toxin_energy,
                soil_chem_toxin_vec,
                soil_last_flora_vec,
                soil_jc_fouling,
                soil_swamp,
                tile_fruit_counts,
                food_soa._rem_idx_buf,
                food_soa._seed_idx_buf,
                food_soa._seed_e_buf,
                food_soa._seed_m_buf,
                bool(enable_seed_drop),
                float(seed_drop_energy),
                stoich_on,
                tox_lock,
                a_km,
                a_base,
                a_slope,
                a_rmin,
                a_rmax,
            )

        # Deposit wind/ballistic seeds BEFORE swap-removing parent slots (compiled zero-alloc + rock CSR check)
        if n_seed_drops > 0:
            seed_bank.count = int(
                drop_seeds_batch_numba(
                    int(n_seed_drops),
                    food_soa._seed_idx_buf,
                    food_soa._seed_e_buf,
                    food_soa._seed_m_buf,
                    float(tile_size),
                    inv_ts,
                    float(world_width),
                    float(world_height),
                    0.06,
                    _draw_rng_seed_u64(rng),
                    food_soa.x,
                    food_soa.y,
                    food_soa.toxin_vec,
                    food_soa.toxin_conc,
                    food_soa.palatability,
                    food_soa.growth_rate,
                    food_soa.t_opt,
                    food_soa.dormancy_temp,
                    food_soa.canopy,
                    food_soa.dispersal,
                    food_soa.strain_id,
                    seed_bank.ny,
                    seed_bank.nx,
                    seed_bank.k_seed,
                    seed_bank.capacity,
                    seed_bank.count,
                    seed_bank.tile_slots,
                    seed_bank.tile_write_ptr,
                    seed_bank.tile_counts,
                    seed_bank.x,
                    seed_bank.y,
                    seed_bank.energy,
                    seed_bank.mineral,
                    seed_bank.tile_row,
                    seed_bank.tile_col,
                    seed_bank.ring_slot,
                    seed_bank.age,
                    seed_bank.max_age,
                    seed_bank.toxin_vec,
                    seed_bank.toxin_conc,
                    seed_bank.palatability,
                    seed_bank.growth_rate,
                    seed_bank.t_opt,
                    seed_bank.dormancy_temp,
                    seed_bank.canopy,
                    seed_bank.dispersal,
                    seed_bank.strain_id,
                    soil_detritus,
                    soil_mineral_org,
                    rock_x1=rock_x1,
                    rock_y1=rock_y1,
                    rock_dx=rock_dx,
                    rock_dy=rock_dy,
                    rock_inv_len_sq=rock_inv_len_sq,
                    rock_r=rock_r,
                    rock_offsets=rock_offsets,
                    rock_indices=rock_indices,
                    rock_inv_cell=rock_inv_cell,
                    rock_gw=rock_gw,
                    rock_gh=rock_gh,
                    rock_pad=rock_pad,
                )
            )

        if n_rem > 0:
            food_soa.remove_indices_ascending(food_soa._rem_idx_buf, n_rem)
        if food_soa._bound_items:
            food_soa.sync_bound_items()

    # Step dormant seeds & periodic germination (compiled zero-alloc + in-kernel SplitMix64 RNG)
    n_seeds = seed_bank.count
    n_germ = 0
    n_dead_seeds = 0
    if n_seeds > 0:
        seed_rng = _draw_rng_seed_u64(rng) if run_germination else np.uint64(0)
        n_germ_cand, n_dead_seeds = step_seeds_dormancy_fast_numba(
            n_seeds,
            int(dt),
            float(seed_dormant_decay_per_tick),
            bool(run_germination),
            float(base_germ_prob),
            int(tile_fruit_cap),
            seed_rng,
            seed_bank.energy,
            seed_bank.mineral,
            seed_bank.age,
            seed_bank.max_age,
            seed_bank.tile_row,
            seed_bank.tile_col,
            seed_bank.toxin_vec,
            seed_bank.dormancy_temp,
            soil_nutrients,
            soil_detritus,
            soil_mineral_org,
            soil_chem_toxin_energy,
            soil_last_flora_vec,
            soil_jc_fouling,
            tile_fruit_counts,
            temp_field,
            moisture_field,
            seed_bank._germ_idx_buf,
            seed_bank._dead_idx_buf,
            float(seed_germination_min_moisture),
            float(jc_conspecific_dot_threshold),
            float(jc_germination_penalty_coeff),
        )

        # Spawn sprouts for germinating seeds in one compiled pass (exact seed E & M + rock CSR check)
        if n_germ_cand > 0:
            if food_soa.count + n_germ_cand > food_soa.capacity:
                food_soa._grow(food_soa.count + n_germ_cand)
            new_fcnt, new_fid, n_germ = germinate_seeds_batch_numba(
                int(n_germ_cand),
                seed_bank._germ_idx_buf,
                int(tile_fruit_cap),
                float(sprout_target_energy),
                _draw_rng_seed_u64(rng),
                int(food_soa._next_id),
                int(food_soa.count),
                tile_fruit_counts,
                seed_bank.x,
                seed_bank.y,
                seed_bank.energy,
                seed_bank.mineral,
                seed_bank.tile_row,
                seed_bank.tile_col,
                seed_bank.toxin_vec,
                seed_bank.toxin_conc,
                seed_bank.palatability,
                seed_bank.growth_rate,
                seed_bank.t_opt,
                seed_bank.dormancy_temp,
                seed_bank.canopy,
                seed_bank.dispersal,
                seed_bank.strain_id,
                food_soa.kind_counts,
                food_soa.id,
                food_soa.x,
                food_soa.y,
                food_soa.energy,
                food_soa.max_energy,
                food_soa.mineral,
                food_soa.kind,
                food_soa.golden,
                food_soa.age,
                food_soa.max_age,
                food_soa.rot_progress,
                food_soa.tile_row,
                food_soa.tile_col,
                food_soa.on_soil_tile,
                food_soa.creator_id,
                food_soa.infectious_strain,
                food_soa.infectious_ttl,
                food_soa.toxin_vec,
                food_soa.toxin_conc,
                food_soa.palatability,
                food_soa.growth_rate,
                food_soa.t_opt,
                food_soa.dormancy_temp,
                food_soa.canopy,
                food_soa.dispersal,
                food_soa.strain_id,
                seed_bank._actual_germ_idx_buf,
                tile_size=float(tile_size),
                world_width=float(world_width),
                world_height=float(world_height),
                rock_x1=rock_x1,
                rock_y1=rock_y1,
                rock_dx=rock_dx,
                rock_dy=rock_dy,
                rock_inv_len_sq=rock_inv_len_sq,
                rock_r=rock_r,
                rock_offsets=rock_offsets,
                rock_indices=rock_indices,
                rock_inv_cell=rock_inv_cell,
                rock_gw=rock_gw,
                rock_gh=rock_gh,
                rock_pad=rock_pad,
            )
            food_soa.count = int(new_fcnt)
            food_soa._next_id = int(new_fid)
            if n_germ > 0:
                food_soa._id_map_dirty = True

        # Remove both dead and germinated seeds via O(k) two-pointer descending merge swap-remove
        if n_germ > 0 or n_dead_seeds > 0:
            seed_bank.count = int(
                batch_remove_seeds_two_sorted_numba(
                    seed_bank._actual_germ_idx_buf,
                    int(n_germ),
                    seed_bank._dead_idx_buf,
                    int(n_dead_seeds),
                    seed_bank.count,
                    seed_bank.tile_slots,
                    seed_bank.tile_counts,
                    seed_bank.x,
                    seed_bank.y,
                    seed_bank.energy,
                    seed_bank.mineral,
                    seed_bank.tile_row,
                    seed_bank.tile_col,
                    seed_bank.ring_slot,
                    seed_bank.age,
                    seed_bank.max_age,
                    seed_bank.toxin_vec,
                    seed_bank.toxin_conc,
                    seed_bank.palatability,
                    seed_bank.growth_rate,
                    seed_bank.t_opt,
                    seed_bank.dormancy_temp,
                    seed_bank.canopy,
                    seed_bank.dispersal,
                    seed_bank.strain_id,
                )
            )

    return {
        "foods_removed": int(n_rem),
        "foods_transitioned": int(n_trans),
        "seeds_dropped": int(n_seed_drops),
        "seeds_germinated": int(n_germ),
        "seeds_expired": int(n_dead_seeds),
    }


__all__ = [
    "ENERGY_PER_FOOD",
    "CHEM_DIM",
    "FOOD_KIND_CODES",
    "FOOD_KIND_FRUIT",
    "FOOD_KIND_GOLDEN",
    "FOOD_KIND_SPROUT",
    "FOOD_KIND_CARCASS",
    "FOOD_KIND_FUNGUS",
    "FOOD_KIND_STASH",
    "KIND_CODE_TO_NAME",
    "TOXIN_GROWTH_PENALTY_COEFF",
    "TOXIN_GROWTH_PENALTY_EXP",
    "TOXIN_ENERGY_FRACTION",
    "TOXIN_INV_MAX",
    "PALATABILITY_TOXIN_DISCOUNT",
    "SEED_DEFAULT_ENERGY",
    "SEED_DORMANT_DECAY_RATE",
    "GUT_TRANSIT_MIN_TICKS",
    "GUT_TRANSIT_MAX_TICKS",
    "STASH_CREATOR_GRACE_TICKS",
    "STASH_KIN_GRACE_TICKS",
    "STASH_BASE_ROT_TICKS",
    "normalize_s3",
    "autotroph_mineral_ratio",
    "autotroph_mineral_ratio_numba",
    "flora_growth_multiplier_numba",
    "compute_toxin_energy_split_numba",
    "effective_toxicity_numba",
    "detox_match_4d_numba",
    "detox_residual_4d_numba",
    "detox_match_batch_numba",
    "janzen_connell_germination_mult_numba",
    "stash_rot_multiplier_numba",
    "can_eat_stash",
    "evaluate_forage_toxin_intake",
    "step_flora_lifecycle_numba",
    "step_seeds_dormancy_numba",
    "step_seeds_dormancy_fast_numba",
    "step_flora_and_seeds_numba",
    "batch_remove_foods_numba",
    "spawn_sprouts_batch_numba",
    "spawn_fungus_batch_numba",
    "drop_seeds_batch_numba",
    "germinate_seeds_batch_numba",
    "batch_remove_seeds_two_sorted_numba",
    "FoodSoA",
    "FoodView",
    "FoodListProxy",
    "SeedBankSoA",
    "GutSeedBuffer",
]
