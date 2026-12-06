"""
Pillar 4: Co-Evolving Pathogens, 6D S^5 Shape-Space Immunity & Endosymbiont Bridge.

Provides:
- `PathogenPool`: Bounded strain registry (`MAX_STRAINS=512`) with 6D antigenic epitopes
  strictly normalized on hypersphere S^5 (radius `1.6`), calibrated Anderson-May
  virulence-transmission trade-off (`nu_s in [0.0001, 0.006]/tick`, `nu_50 = 0.0012`),
  3-route transmission simplex (`contact`, `env`, `vert`), `60x80` environmental spore
  layer, zoonotic spillover, and vertical parasite (`nu_s < 0.0008`, `trans_vert > 0.45`)
  -> mutualistic endosymbiont transition bridge.
- `HostImmuneState`: Optional standalone contiguous SoA host immune/infection buffer
  (diploid MHC `mhc_a`/`mhc_b` on S^5, 3-slot somatic adaptive memory `imm_mem`,
  active `inf_strain`/`inf_load`/`inf_energy`/`inf_mineral`, and `symb_strain`/`symb_strength`)
  matching `BlobSoA`'s exact layout for zero-copy Wave 2 integration.
- Numba-jitted kernels (with `if n < 128: serial` guard and deterministic race-free
  two-phase scatter for exact float64 E & M conservation using the `/44.0` unit bridge):
  `mhc_affinity_numba`, `mhc_affinity_batch_numba`, `hamilton_zuk_cue_numba`,
  `hamilton_zuk_batch_numba`, `step_env_spores_numba`,
  `step_pathogens_and_immunity_numba`, `pathogen_contact_transmission_numba`,
  `pathogen_env_transmission_numba`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
from numba import njit, prange

try:
    from .thermodynamics import ENERGY_PER_FOOD
except ImportError:  # Wave 1 parallel build safety
    ENERGY_PER_FOOD = 44.0


# ---------------------------------------------------------------------------
# Canonical Constants (Architecture Spec v5 §2.0–2.2 & §3.5)
# ---------------------------------------------------------------------------
ANTIGEN_DIM: int = 6
HYPERSPHERE_RADIUS: float = 1.6
MAX_STRAINS: int = 512
IMMUNE_MEM_SLOTS: int = 3

# Anderson-May virulence-transmission trade-off
NU_MIN: float = 0.0001
NU_MAX: float = 0.006
NU_50: float = 0.0012
BETA_0: float = 0.18

# Environmental persistence (ticks)
ENV_PERSIST_MIN: float = 60.0
ENV_PERSIST_MAX: float = 900.0
ENV_SPORE_MAX_LOAD: float = 2.0

# Endosymbiont transition gate & helper traits (P4 -> P7 bridge)
ENDOSYMB_NU_MAX: float = 0.0008
ENDOSYMB_VERT_MIN: float = 0.45
HELPER_STRENGTH_MAX: float = 0.25
ENDOSYMB_STIPEND_E_COEFF: float = 0.003  # blob-E / tick per unit symb_strength

HELPER_NONE: int = 0
HELPER_FLORA_DIGEST: int = 1      # Flora / fungus digestion bonus
HELPER_MINERAL_RECYCLE: int = 2   # Mineral retention / recycling bonus
HELPER_TOXIN_DETOX: int = 3       # Secondary metabolite / venom detox bonus
HELPER_THERMAL_BUFFER: int = 4    # Thermal stress buffering bonus

HELPER_TRAIT_NAMES: Tuple[str, ...] = (
    "none",
    "flora_digest",
    "mineral_recycle",
    "toxin_detox",
    "thermal_buffer",
)

# Host immunity & exact conservation coefficients
IMMUNE_SIGMA: float = 0.65             # Gaussian binding width on S^5 (R=1.6)
IMMUNE_BASAL_E_COEFF: float = 0.004    # blob-E / tick * g_imm
IMMUNE_ACTIVE_E_COEFF: float = 0.025   # blob-E / tick * g_imm * L_i
IMMUNE_ACTIVE_M_COEFF: float = 0.005   # blob-E-equiv / 44.0 -> M_std / tick * g_imm * L_i
PATHOGEN_MINERAL_RATIO: float = 0.20   # dM_p = (0.20 / 44.0) * dE_p
IMMUNE_CLEARANCE_RATE: float = 0.026   # dL_clr = Affinity * g_imm * 0.026 * L_i
CLEARANCE_DETRITUS_FRAC: float = 0.40  # 40% cleared pathogen E -> soil.detritus, 60% -> dissipation
LOAD_GROWTH_SCALE: float = 12.0        # Logistic load growth coefficient scaled by nu_s
LOAD_CLEAR_THRESH: float = 0.005
INITIAL_INF_LOAD: float = 0.05

# Contact / colony / armor modifiers
ARMOR_CONTACT_SHIELD: float = 0.55     # Contact p *= (1 - 0.55 * g_armor)
COLONY_TRANSMISSION_MULT: float = 2.0  # 2x intra-colony bonded transmission (P7)
IMMUNE_TX_BLOCK_SCALE: float = 0.85    # Resistance reduces transmission prob by up to 85%
ZOONOTIC_DAILY_RATE: float = 0.015     # Endemic spillover from foul detritus (3x boost when active_strains==0)

PARALLEL_GUARD_THRESHOLD: int = 128
_FAST_STEP_PARALLEL_THRESHOLD: int = 2048  # Tuned empirically: single-launch serial beats TBB barrier below ~2048 hosts
_EMPTY_I8 = np.zeros(1, dtype=np.int8)
_EMPTY_I32 = np.zeros(1, dtype=np.int32)


def _draw_rng_seed_u64(rng: Optional[np.random.Generator]) -> np.uint64:
    """Draw a deterministic uint64 seed from a NumPy Generator in O(1) with zero array allocs."""
    if rng is None:
        return np.uint64(0x243F6A8885A308D3)
    bg = getattr(rng, "bit_generator", None)
    if bg is not None:
        return np.uint64(int(bg.random_raw()) & 0xFFFFFFFFFFFFFFFF)
    return np.uint64(int(rng.integers(0, 1 << 63)) & 0xFFFFFFFFFFFFFFFF)


@njit(nogil=True, inline="always", cache=True)
def _sm64_hash_u01(seed: np.uint64, idx: int) -> float:
    """Deterministic, race-free, thread-invariant uniform [0, 1) draw for index `idx`."""
    z = seed ^ (np.uint64(idx + 1) * np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


# ---------------------------------------------------------------------------
# Pure Math & S^5 Geometry Helpers
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _normalize_s5_row_inplace(arr: np.ndarray, row: int, radius: float = 1.6) -> None:
    """Normalize 6D vector arr[row, 0..5] strictly onto hypersphere S^5 of `radius`."""
    s = 0.0
    for d in range(6):
        v = float(arr[row, d])
        s += v * v
    nrm = math.sqrt(s)
    if nrm > 1e-8:
        scale = radius / nrm
        for d in range(6):
            arr[row, d] = np.float32(float(arr[row, d]) * scale)
    else:
        arr[row, 0] = np.float32(radius)
        for d in range(1, 6):
            arr[row, d] = np.float32(0.0)


@njit(nogil=True, inline="always", cache=True)
def _normalize_s5_slot_inplace(arr3d: np.ndarray, i: int, slot: int, radius: float = 1.6) -> None:
    """Normalize 6D adaptive memory slot arr3d[i, slot, 0..5] strictly onto S^5 of `radius`."""
    s = 0.0
    for d in range(6):
        v = float(arr3d[i, slot, d])
        s += v * v
    nrm = math.sqrt(s)
    if nrm > 1e-8:
        scale = radius / nrm
        for d in range(6):
            arr3d[i, slot, d] = np.float32(float(arr3d[i, slot, d]) * scale)
    else:
        arr3d[i, slot, 0] = np.float32(radius)
        for d in range(1, 6):
            arr3d[i, slot, d] = np.float32(0.0)


def normalize_s5(
    vec: Union[np.ndarray, Iterable[float]],
    radius: float = HYPERSPHERE_RADIUS,
) -> np.ndarray:
    """Normalize a 6D vector (or batch [..., 6]) onto hypersphere S^5 of radius `1.6`."""
    arr = np.asarray(vec, dtype=np.float32)
    r = np.float32(radius)
    if arr.ndim == 1:
        if arr.shape[0] != ANTIGEN_DIM:
            raise ValueError(f"Expected 6D antigenic vector, got shape {arr.shape}")
        nrm = float(np.linalg.norm(arr))
        if nrm > 1e-8:
            return (arr * np.float32(radius / nrm)).astype(np.float32, copy=False)
        out = np.zeros(ANTIGEN_DIM, dtype=np.float32)
        out[0] = r
        return out
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    out = np.empty_like(arr, dtype=np.float32)
    valid = norms[..., 0] > 1e-8
    out[valid] = arr[valid] * (r / norms[valid])
    if not np.all(valid):
        fallback = np.zeros(ANTIGEN_DIM, dtype=np.float32)
        fallback[0] = r
        out[~valid] = fallback
    return out


def random_s5(
    rng: np.random.Generator,
    shape: Tuple[int, ...] = (),
    radius: float = HYPERSPHERE_RADIUS,
) -> np.ndarray:
    """Sample uniformly on the 6D hypersphere S^5 of radius `1.6`."""
    raw = rng.normal(0.0, 1.0, size=shape + (ANTIGEN_DIM,)).astype(np.float32)
    return normalize_s5(raw, radius=radius)


def normalize_route_simplex(
    contact: float,
    env: float,
    vert: float,
) -> Tuple[float, float, float]:
    """Normalize the 3-route transmission simplex (contact, env, vert) >= 0 summing to 1.0."""
    c = max(0.0, float(contact))
    e = max(0.0, float(env))
    v = max(0.0, float(vert))
    tot = c + e + v
    if tot <= 1e-12:
        return (0.50, 0.35, 0.15)
    inv = 1.0 / tot
    return (c * inv, e * inv, v * inv)


@njit(nogil=True, inline="always", cache=True)
def anderson_may_beta_numba(
    nu_s: float,
    beta_0: float = 0.18,
    nu_50: float = 0.0012,
    nu_min: float = 0.0001,
    nu_max: float = 0.006,
) -> float:
    """Calibrated Anderson-May saturating virulence-transmission trade-off: beta_0 * nu / (nu + nu_50)."""
    nu = nu_min if nu_s < nu_min else (nu_max if nu_s > nu_max else nu_s)
    return beta_0 * (nu / (nu + nu_50))


@njit(nogil=True, inline="always", cache=True)
def endosymbiont_bonus_for_trait_numba(
    symb_trait_i: int,
    symb_strength_i: float,
    target_trait: int,
) -> float:
    """Fast O(1) inline lookup of a host's endosymbiont helper bonus for `target_trait` (1..4)."""
    if symb_trait_i != target_trait or target_trait <= 0:
        return 0.0
    if symb_strength_i <= 0.0:
        return 0.0
    if symb_strength_i > 0.25:
        return 0.25
    return symb_strength_i


@njit(nogil=True, cache=True)
def _compute_endosymbiont_bonuses_batch_numba(
    n: int,
    blob_symb_strain: np.ndarray,
    blob_symb_strength: np.ndarray,
    has_symb_trait: bool,
    blob_symb_trait: np.ndarray,
    strain_active: np.ndarray,
    strain_virulence: np.ndarray,
    strain_trans_vert: np.ndarray,
    strain_helper_trait: np.ndarray,
    endosymb_nu_max: float,
    endosymb_vert_min: float,
    out_flora: np.ndarray,
    out_mineral: np.ndarray,
    out_detox: np.ndarray,
    out_thermal: np.ndarray,
) -> None:
    """Populate 4 per-blob endosymbiont bonus arrays `(flora, mineral, detox, thermal)` in one pass."""
    max_s = strain_helper_trait.shape[0]
    for i in range(n):
        out_flora[i] = np.float32(0.0)
        out_mineral[i] = np.float32(0.0)
        out_detox[i] = np.float32(0.0)
        out_thermal[i] = np.float32(0.0)
        s = float(blob_symb_strength[i])
        if s <= 0.0:
            continue
        if s > 0.25:
            s = 0.25
        ht = 0
        sid = int(blob_symb_strain[i])
        if 0 <= sid < max_s and strain_active[sid]:
            if float(strain_virulence[sid]) < endosymb_nu_max and float(strain_trans_vert[sid]) > endosymb_vert_min:
                ht = int(strain_helper_trait[sid])
        elif has_symb_trait and sid < 0:
            ht = 0
        if ht == 0 and has_symb_trait and 0 <= sid < max_s:
            ht = int(blob_symb_trait[i])
        if ht == 1:
            out_flora[i] = np.float32(s)
        elif ht == 2:
            out_mineral[i] = np.float32(s)
        elif ht == 3:
            out_detox[i] = np.float32(s)
        elif ht == 4:
            out_thermal[i] = np.float32(s)


@njit(nogil=True, cache=True)
def hamilton_zuk_cue_numba(inf_load: float) -> float:
    """
    Hamilton-Zuk health/symptom cue for sensory Ch 39 (`[-1, 1]`):
      cue = clip((1.0 - 1.2 * inf_load) * 2.0 - 1.0, -1.0, 1.0)
    Healthy (L=0) -> +1.0; heavily infected (L >= 0.833) -> -1.0.
    """
    val = (1.0 - 1.2 * inf_load) * 2.0 - 1.0
    if val < -1.0:
        return -1.0
    if val > 1.0:
        return 1.0
    return val


@njit(nogil=True, cache=True)
def _hamilton_zuk_batch_serial(n: int, inf_load: np.ndarray, out_cue: np.ndarray) -> None:
    for i in range(n):
        out_cue[i] = np.float32(hamilton_zuk_cue_numba(float(inf_load[i])))


@njit(nogil=True, parallel=True, cache=True)
def _hamilton_zuk_batch_parallel(n: int, inf_load: np.ndarray, out_cue: np.ndarray) -> None:
    for i in prange(n):
        out_cue[i] = np.float32(hamilton_zuk_cue_numba(float(inf_load[i])))


def hamilton_zuk_batch_numba(
    inf_load: np.ndarray,
    out_cue: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Batch Hamilton-Zuk health cue with `if n < 128: serial` guard."""
    n = int(len(inf_load))
    if out_cue is None or len(out_cue) < n:
        out_cue = np.empty(n, dtype=np.float32)
    if n == 0:
        return out_cue[:0]
    if n < PARALLEL_GUARD_THRESHOLD:
        _hamilton_zuk_batch_serial(n, inf_load, out_cue)
    else:
        _hamilton_zuk_batch_parallel(n, inf_load, out_cue)
    return out_cue[:n]


@njit(nogil=True, inline="always", cache=True)
def _mhc_affinity_indexed_numba(
    i: int,
    sid: int,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_w: np.ndarray,
    strain_epitope: np.ndarray,
    sigma_i: float,
) -> float:
    """Zero-slice-view indexed 6D S^5 diploid MHC + 3-slot adaptive memory affinity."""
    inv_2s2 = 1.0 / (2.0 * sigma_i * sigma_i)
    d2_a = 0.0
    d2_b = 0.0
    for d in range(6):
        ep = float(strain_epitope[sid, d])
        da = float(mhc_a[i, d]) - ep
        db = float(mhc_b[i, d]) - ep
        d2_a += da * da
        d2_b += db * db
    best = math.exp(-d2_a * inv_2s2)
    aff_b = math.exp(-d2_b * inv_2s2)
    if aff_b > best:
        best = aff_b
    n_slots = imm_mem_w.shape[1]
    for m in range(n_slots):
        w = float(imm_mem_w[i, m])
        if w <= 1e-6:
            continue
        d2_m = 0.0
        for d in range(6):
            dm = float(imm_mem[i, m, d]) - float(strain_epitope[sid, d])
            d2_m += dm * dm
        aff_m = w * math.exp(-d2_m * inv_2s2)
        if aff_m > best:
            best = aff_m
    if best < 0.0:
        return 0.0
    if best > 1.0:
        return 1.0
    return best


@njit(nogil=True, inline="always", cache=True)
def _mature_immune_memory_lru_numba(
    i: int,
    sid: int,
    g_imm: float,
    load: float,
    dt_f: float,
    radius: float,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    strain_epitope: np.ndarray,
) -> None:
    """
    Clonal affinity maturation on S^5 with true LRU eviction across the 3 somatic memory slots.
    Slots are maintained in MRU -> LRU order (slot 0 = most recently used, slot n_slots-1 = LRU).
    """
    n_slots = blob_imm_mem_w.shape[1]
    if n_slots <= 0:
        return
    target_slot = 0
    best_match_d2 = 1e9
    found_close = False
    min_w = 2.0
    min_w_slot = n_slots - 1
    for m in range(n_slots):
        wm = float(blob_imm_mem_w[i, m])
        # Break ties toward the highest index (true LRU) without drifting min_w
        if wm < min_w - 1e-6:
            min_w = wm
            min_w_slot = m
        elif wm <= min_w + 1e-6:
            min_w_slot = m
        if wm > 1e-4:
            d2 = 0.0
            for d in range(6):
                diff = float(blob_imm_mem[i, m, d]) - float(strain_epitope[sid, d])
                d2 += diff * diff
            if d2 < 1.44 and d2 < best_match_d2:
                best_match_d2 = d2
                target_slot = m
                found_close = True
    if not found_close:
        target_slot = min_w_slot

    alpha_mat = 0.08 * g_imm * (0.30 + 0.70 * load) * dt_f
    if alpha_mat > 0.5:
        alpha_mat = 0.5
    dw = 0.035 * g_imm * (0.30 + 0.70 * load) * dt_f
    cur_w = float(blob_imm_mem_w[i, target_slot])
    if (not found_close) or cur_w <= 1e-4:
        # Seed empty or evicted LRU slot cleanly at the new epitope
        for d in range(6):
            blob_imm_mem[i, target_slot, d] = strain_epitope[sid, d]
        new_w = dw if dw <= 1.0 else 1.0
    else:
        one_m = 1.0 - alpha_mat
        for d in range(6):
            blob_imm_mem[i, target_slot, d] = np.float32(
                one_m * float(blob_imm_mem[i, target_slot, d]) + alpha_mat * float(strain_epitope[sid, d])
            )
        _normalize_s5_slot_inplace(blob_imm_mem, i, target_slot, radius)
        new_w = cur_w + dw
        if new_w > 1.0:
            new_w = 1.0
    blob_imm_mem_w[i, target_slot] = np.float32(new_w)

    # Promote `target_slot` to MRU position (slot 0), shifting [0..target_slot-1] right by 1
    if target_slot > 0:
        tmp_w = blob_imm_mem_w[i, target_slot]
        t0 = blob_imm_mem[i, target_slot, 0]
        t1 = blob_imm_mem[i, target_slot, 1]
        t2 = blob_imm_mem[i, target_slot, 2]
        t3 = blob_imm_mem[i, target_slot, 3]
        t4 = blob_imm_mem[i, target_slot, 4]
        t5 = blob_imm_mem[i, target_slot, 5]
        for s in range(target_slot, 0, -1):
            blob_imm_mem_w[i, s] = blob_imm_mem_w[i, s - 1]
            for d in range(6):
                blob_imm_mem[i, s, d] = blob_imm_mem[i, s - 1, d]
        blob_imm_mem_w[i, 0] = tmp_w
        blob_imm_mem[i, 0, 0] = t0
        blob_imm_mem[i, 0, 1] = t1
        blob_imm_mem[i, 0, 2] = t2
        blob_imm_mem[i, 0, 3] = t3
        blob_imm_mem[i, 0, 4] = t4
        blob_imm_mem[i, 0, 5] = t5


@njit(nogil=True, cache=True)
def mhc_affinity_numba(
    mhc_a_i: np.ndarray,
    mhc_b_i: np.ndarray,
    imm_mem_i: np.ndarray,
    imm_mem_w_i: np.ndarray,
    epitope_s: np.ndarray,
    sigma_i: float = 0.65,
) -> float:
    """
    Compute host immune affinity on 6D S^5 shape space:
      max(exp(-||r_a - a_s||^2 / 2s^2),
          exp(-||r_b - a_s||^2 / 2s^2),
          max_m w_m * exp(-||m_m - a_s||^2 / 2s^2))
    Diploid heterozygotes (r_a != r_b) cover twice the antigenic volume of homozygotes.
    """
    inv_2s2 = 1.0 / (2.0 * sigma_i * sigma_i)

    d2_a = 0.0
    d2_b = 0.0
    for d in range(6):
        ep = float(epitope_s[d])
        da = float(mhc_a_i[d]) - ep
        db = float(mhc_b_i[d]) - ep
        d2_a += da * da
        d2_b += db * db

    best = math.exp(-d2_a * inv_2s2)
    aff_b = math.exp(-d2_b * inv_2s2)
    if aff_b > best:
        best = aff_b

    n_slots = imm_mem_w_i.shape[0]
    for m in range(n_slots):
        w = float(imm_mem_w_i[m])
        if w <= 1e-6:
            continue
        d2_m = 0.0
        for d in range(6):
            dm = float(imm_mem_i[m, d]) - float(epitope_s[d])
            d2_m += dm * dm
        aff_m = w * math.exp(-d2_m * inv_2s2)
        if aff_m > best:
            best = aff_m

    if best < 0.0:
        return 0.0
    if best > 1.0:
        return 1.0
    return best


@njit(nogil=True, cache=True)
def _mhc_affinity_batch_serial(
    n: int,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_w: np.ndarray,
    strain_ids: np.ndarray,
    epitopes: np.ndarray,
    sigma_i: float,
    out_aff: np.ndarray,
) -> None:
    max_s = epitopes.shape[0]
    for i in range(n):
        sid = int(strain_ids[i])
        if 0 <= sid < max_s:
            out_aff[i] = np.float32(
                mhc_affinity_numba(mhc_a[i], mhc_b[i], imm_mem[i], imm_mem_w[i], epitopes[sid], sigma_i)
            )
        else:
            out_aff[i] = np.float32(0.0)


@njit(nogil=True, parallel=True, cache=True)
def _mhc_affinity_batch_parallel(
    n: int,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_w: np.ndarray,
    strain_ids: np.ndarray,
    epitopes: np.ndarray,
    sigma_i: float,
    out_aff: np.ndarray,
) -> None:
    max_s = epitopes.shape[0]
    for i in prange(n):
        sid = int(strain_ids[i])
        if 0 <= sid < max_s:
            out_aff[i] = np.float32(
                mhc_affinity_numba(mhc_a[i], mhc_b[i], imm_mem[i], imm_mem_w[i], epitopes[sid], sigma_i)
            )
        else:
            out_aff[i] = np.float32(0.0)


def mhc_affinity_batch_numba(
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_w: np.ndarray,
    strain_ids: np.ndarray,
    epitopes: np.ndarray,
    sigma_i: float = IMMUNE_SIGMA,
    out_aff: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Batch diploid MHC + 3-slot adaptive memory affinity with `if n < 128: serial` guard."""
    n = int(mhc_a.shape[0])
    if out_aff is None or len(out_aff) < n:
        out_aff = np.empty(n, dtype=np.float32)
    if n == 0:
        return out_aff[:0]
    if n < PARALLEL_GUARD_THRESHOLD:
        _mhc_affinity_batch_serial(n, mhc_a, mhc_b, imm_mem, imm_mem_w, strain_ids, epitopes, sigma_i, out_aff)
    else:
        _mhc_affinity_batch_parallel(n, mhc_a, mhc_b, imm_mem, imm_mem_w, strain_ids, epitopes, sigma_i, out_aff)
    return out_aff[:n]


def mhc_heterozygosity(mhc_a: np.ndarray, mhc_b: np.ndarray, radius: float = HYPERSPHERE_RADIUS) -> float:
    """Normalized S^5 distance between diploid MHC alleles in [0, 1] (0=homozygous, 1=antipodal)."""
    dist = float(np.linalg.norm(np.asarray(mhc_a, dtype=np.float64) - np.asarray(mhc_b, dtype=np.float64)))
    return float(np.clip(dist / (2.0 * radius), 0.0, 1.0))


def mhc_dissimilarity(
    a1: np.ndarray,
    b1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    radius: float = HYPERSPHERE_RADIUS,
) -> float:
    """Mean pairwise S^5 MHC dissimilarity between two candidate mates in [0, 1]."""
    p1 = (np.asarray(a1, dtype=np.float64), np.asarray(b1, dtype=np.float64))
    p2 = (np.asarray(a2, dtype=np.float64), np.asarray(b2, dtype=np.float64))
    total = 0.0
    for x in p1:
        for y in p2:
            total += float(np.linalg.norm(x - y))
    return float(np.clip(total / (4.0 * 2.0 * radius), 0.0, 1.0))


def inherit_mhc_diploid(
    parent1_a: np.ndarray,
    parent1_b: np.ndarray,
    parent2_a: Optional[np.ndarray],
    parent2_b: Optional[np.ndarray],
    rng: np.random.Generator,
    mut_sigma: float = 0.08,
    mut_prob: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mendelian diploid MHC inheritance on S^5 (radius 1.6):
    - Sexual reproduction: inherits 1 randomly sampled allele from parent 1 and 1 from parent 2.
    - Asexual reproduction (`parent2_a is None`): copies both alleles from parent 1.
    - Applies small Gaussian drift on S^5 with probability `mut_prob`.
    """
    if parent2_a is not None and parent2_b is not None:
        child_a = (parent1_a if rng.random() < 0.5 else parent1_b).astype(np.float32, copy=True)
        child_b = (parent2_a if rng.random() < 0.5 else parent2_b).astype(np.float32, copy=True)
    else:
        child_a = np.asarray(parent1_a, dtype=np.float32).copy()
        child_b = np.asarray(parent1_b, dtype=np.float32).copy()

    if float(rng.random()) < mut_prob and mut_sigma > 0.0:
        child_a = normalize_s5(child_a + rng.normal(0.0, mut_sigma, size=ANTIGEN_DIM).astype(np.float32))
    else:
        child_a = normalize_s5(child_a)
    if float(rng.random()) < mut_prob and mut_sigma > 0.0:
        child_b = normalize_s5(child_b + rng.normal(0.0, mut_sigma, size=ANTIGEN_DIM).astype(np.float32))
    else:
        child_b = normalize_s5(child_b)
    return child_a, child_b


# ---------------------------------------------------------------------------
# Numba Kernels: Environmental Spores, Intra-Host Dynamics & Transmission
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def step_env_spores_numba(
    dt: int,
    env_spore_load: np.ndarray,
    env_spore_strain: np.ndarray,
    env_spore_ttl: np.ndarray,
    strain_env_persistence: np.ndarray,
) -> int:
    """Decay 60x80 environmental spore layer; returns count of active contaminated tiles."""
    ny, nx = env_spore_load.shape
    max_s = strain_env_persistence.shape[0]
    active_tiles = 0
    dt_f = float(dt)

    for r in range(ny):
        for c in range(nx):
            sid = int(env_spore_strain[r, c])
            if sid < 0:
                continue
            ttl = float(env_spore_ttl[r, c]) - dt_f
            load = float(env_spore_load[r, c])
            pers = float(strain_env_persistence[sid]) if sid < max_s else 180.0
            if pers < 60.0:
                pers = 60.0
            # Exponential decay matched to persistence timescale
            decay = math.exp(-dt_f / pers)
            load *= decay
            if ttl <= 0.0 or load < 1e-4:
                env_spore_load[r, c] = np.float32(0.0)
                env_spore_strain[r, c] = np.int32(-1)
                env_spore_ttl[r, c] = np.float32(0.0)
            else:
                env_spore_load[r, c] = np.float32(load)
                env_spore_ttl[r, c] = np.float32(ttl)
                active_tiles += 1

    return active_tiles


@njit(nogil=True, cache=True)
def _step_host_immunity_body(
    i: int,
    dt: int,
    inv_ts: float,
    ny: int,
    nx: int,
    energy_per_food: float,
    beta_0: float,
    nu_50: float,
    sigma_i: float,
    nu_min: float,
    nu_max: float,
    endosymb_nu_max: float,
    endosymb_vert_min: float,
    imm_basal_e_coeff: float,
    imm_active_e_coeff: float,
    imm_active_m_coeff: float,
    clearance_rate: float,
    radius: float,
    # Host arrays
    blob_alive: np.ndarray,
    blob_x: np.ndarray,
    blob_y: np.ndarray,
    blob_energy: np.ndarray,
    blob_mineral: np.ndarray,
    blob_g_imm: np.ndarray,
    blob_mhc_a: np.ndarray,
    blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray,
    blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray,
    blob_inf_mineral: np.ndarray,
    blob_symb_strain: np.ndarray,
    blob_symb_strength: np.ndarray,
    has_symb_trait: bool,
    blob_symb_trait: np.ndarray,
    # Strain arrays
    strain_epitope: np.ndarray,
    strain_virulence: np.ndarray,
    strain_trans_env: np.ndarray,
    strain_trans_vert: np.ndarray,
    strain_env_persistence: np.ndarray,
    strain_helper_trait: np.ndarray,
    strain_helper_strength: np.ndarray,
    # Per-blob race-free outputs
    out_det_e_food: np.ndarray,
    out_diss_e_blob: np.ndarray,
    out_min_org: np.ndarray,
    out_shed_load: np.ndarray,
    out_shed_strain: np.ndarray,
    out_shed_ttl: np.ndarray,
    out_tile_r: np.ndarray,
    out_tile_c: np.ndarray,
    out_cleared: np.ndarray,
    out_symb_converted: np.ndarray,
) -> None:
    """Single-host step (race-free) with exact float64 E (E_blob) & M (M_std) conservation."""
    out_det_e_food[i] = 0.0
    out_diss_e_blob[i] = 0.0
    out_min_org[i] = 0.0
    out_shed_load[i] = np.float32(0.0)
    out_shed_strain[i] = np.int32(-1)
    out_shed_ttl[i] = np.float32(0.0)
    out_cleared[i] = np.int8(0)
    out_symb_converted[i] = np.int8(0)

    if not blob_alive[i]:
        out_tile_r[i] = np.int32(0)
        out_tile_c[i] = np.int32(0)
        return

    c = int(float(blob_x[i]) * inv_ts)
    if c < 0:
        c = 0
    elif c >= nx:
        c = nx - 1
    r = int(float(blob_y[i]) * inv_ts)
    if r < 0:
        r = 0
    elif r >= ny:
        r = ny - 1
    out_tile_r[i] = np.int32(r)
    out_tile_c[i] = np.int32(c)

    dt_f = float(dt)
    inv_epf = 1.0 / energy_per_food
    g_imm = float(blob_g_imm[i])
    if g_imm < 0.0:
        g_imm = 0.0
    elif g_imm > 1.0:
        g_imm = 1.0

    sid = int(blob_inf_strain[i])
    max_s = strain_virulence.shape[0]
    load = float(blob_inf_load[i]) if (0 <= sid < max_s) else 0.0
    if load < 0.0:
        load = 0.0
    elif load > 1.0:
        load = 1.0

    # 1. Explicit Host Immune Metabolic & Mineral Costs (Spec §3.5, exact /44.0 bridge)
    e_host = float(blob_energy[i])
    m_host = float(blob_mineral[i])
    diss_blob_e = 0.0
    det_e_food = 0.0
    min_org_add = 0.0

    dE_imm = (imm_basal_e_coeff * g_imm + imm_active_e_coeff * g_imm * load) * dt_f
    if dE_imm > 0.0 and e_host > 0.0:
        act_e = dE_imm if dE_imm <= e_host else e_host
        e_host -= act_e
        diss_blob_e += act_e

    dM_imm = (imm_active_m_coeff * inv_epf) * g_imm * load * dt_f
    if dM_imm > 0.0 and m_host > 0.0:
        act_m = dM_imm if dM_imm <= m_host else m_host
        m_host -= act_m
        min_org_add += act_m

    # 2. Active Endosymbiont Stipend (1st-Law exact) + symbiont_trait sync
    symb_sid = int(blob_symb_strain[i])
    if 0 <= symb_sid < max_s:
        if has_symb_trait:
            ht_s = strain_helper_trait[symb_sid]
            if blob_symb_trait[i] != ht_s:
                blob_symb_trait[i] = ht_s
        s_str = float(blob_symb_strength[i])
        if s_str > 0.0 and e_host > 0.0:
            stip = 0.003 * s_str * dt_f
            act_stip = stip if stip <= e_host else e_host
            e_host -= act_stip
            diss_blob_e += act_stip
    elif has_symb_trait and int(blob_symb_trait[i]) != 0:
        blob_symb_trait[i] = np.int8(0)

    # 3. Active Infection: Siphoning, Affinity Maturation, Clearance & Shedding
    if 0 <= sid < max_s and load > 0.0:
        nu_s = float(strain_virulence[sid])
        if nu_s < nu_min:
            nu_s = nu_min
        elif nu_s > nu_max:
            nu_s = nu_max

        # 3a. Exact 1st-Law Pathogen Siphoning (blob-E -> inf_energy; (0.20/44.0)*dE -> inf_mineral)
        dE_p = nu_s * load * e_host * dt_f
        if dE_p > e_host:
            dE_p = e_host
        if dE_p < 0.0:
            dE_p = 0.0
        dM_p = (0.20 * inv_epf) * dE_p
        if dM_p > m_host:
            dM_p = m_host
        if dM_p < 0.0:
            dM_p = 0.0

        e_host -= dE_p
        m_host -= dM_p
        inf_e = float(blob_inf_energy[i]) + dE_p
        inf_m = float(blob_inf_mineral[i]) + dM_p

        # 3b. Evaluate Diploid MHC + 3-Slot Somatic Memory Affinity
        aff = _mhc_affinity_indexed_numba(
            i, sid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            strain_epitope, sigma_i,
        )

        # 3c. Clonal Affinity Maturation on S^5 with true LRU eviction (retained for life!)
        if g_imm > 0.01:
            _mature_immune_memory_lru_numba(
                i, sid, g_imm, load, dt_f, radius, blob_imm_mem, blob_imm_mem_w, strain_epitope
            )

        # 3d. Immune Clearance & Exact Energy/Mineral Recycling
        dL_grow = nu_s * 12.0 * load * (1.0 - load) * dt_f
        dL_clr = aff * g_imm * clearance_rate * load * dt_f
        frac_clr = dL_clr / load if load > 1e-8 else 1.0
        if frac_clr > 1.0:
            frac_clr = 1.0
        elif frac_clr < 0.0:
            frac_clr = 0.0

        clr_e = inf_e * frac_clr
        clr_m = inf_m * frac_clr
        inf_e -= clr_e
        inf_m -= clr_m
        clr_det_food = (0.40 * clr_e) * inv_epf
        clr_diss_blob = clr_e - (clr_det_food * energy_per_food)
        det_e_food += clr_det_food
        min_org_add += clr_m

        # 3e. Environmental Spore Shedding (non-energy infectivity cue)
        t_env = float(strain_trans_env[sid])
        if t_env > 0.05 and load > 0.05:
            beta_s = anderson_may_beta_numba(nu_s, beta_0, nu_50, nu_min, nu_max)
            shed = beta_s * t_env * load * dt_f * 2.5
            if shed > 0.0:
                out_shed_load[i] = np.float32(shed)
                out_shed_strain[i] = np.int32(sid)
                out_shed_ttl[i] = strain_env_persistence[sid]

        # 3f. Vertical Parasite -> Mutualistic Endosymbiont Conversion Check
        #     Gate: nu_s < endosymb_nu_max AND trans_vert > endosymb_vert_min AND helper_trait > 0
        if (
            symb_sid < 0
            and nu_s < endosymb_nu_max
            and float(strain_trans_vert[sid]) > endosymb_vert_min
            and int(strain_helper_trait[sid]) > 0
            and float(strain_helper_strength[sid]) > 0.0
            and load >= 0.05
        ):
            # Convert mild chronic vertical infection into stably inherited mutualistic organelle;
            # recycle residual acute pathogen biomass cleanly (exact E & M conservation).
            rem_det_food = (0.40 * inf_e) * inv_epf
            rem_diss_blob = inf_e - (rem_det_food * energy_per_food)
            det_e_food += rem_det_food
            out_diss_e_blob[i] = diss_blob_e + clr_diss_blob + rem_diss_blob
            min_org_add += inf_m
            blob_inf_energy[i] = 0.0
            blob_inf_mineral[i] = 0.0
            blob_inf_load[i] = np.float32(0.0)
            blob_inf_strain[i] = np.int32(-1)
            blob_symb_strain[i] = np.int32(sid)
            blob_symb_strength[i] = strain_helper_strength[sid]
            if has_symb_trait:
                blob_symb_trait[i] = strain_helper_trait[sid]
            blob_energy[i] = e_host
            blob_mineral[i] = m_host
            out_det_e_food[i] = det_e_food
            out_min_org[i] = min_org_add
            out_symb_converted[i] = np.int8(1)
            return

        new_load = load + dL_grow - dL_clr
        if new_load <= 0.005:
            # Complete clearance: return 100% of remaining inf_energy & inf_mineral conservatively
            rem_det_food = (0.40 * inf_e) * inv_epf
            rem_diss_blob = inf_e - (rem_det_food * energy_per_food)
            det_e_food += rem_det_food
            clr_diss_blob += rem_diss_blob
            min_org_add += inf_m
            inf_e = 0.0
            inf_m = 0.0
            blob_inf_load[i] = np.float32(0.0)
            blob_inf_strain[i] = np.int32(-1)
            out_cleared[i] = np.int8(1)
        else:
            if new_load > 1.0:
                new_load = 1.0
            blob_inf_load[i] = np.float32(new_load)

        blob_inf_energy[i] = inf_e
        blob_inf_mineral[i] = inf_m
        out_diss_e_blob[i] = diss_blob_e + clr_diss_blob
    else:
        # Clear stale inf_strain >= 0 with inf_load == 0 (or OOB sid) conservatively so superinfection isn't blocked
        if sid >= 0:
            rem_e = float(blob_inf_energy[i])
            rem_m = float(blob_inf_mineral[i])
            if rem_e > 0.0:
                rem_det_food = (0.40 * rem_e) * inv_epf
                rem_diss_blob = rem_e - (rem_det_food * energy_per_food)
                det_e_food += rem_det_food
                diss_blob_e += rem_diss_blob
                blob_inf_energy[i] = 0.0
            if rem_m > 0.0:
                min_org_add += rem_m
                blob_inf_mineral[i] = 0.0
            blob_inf_load[i] = np.float32(0.0)
            blob_inf_strain[i] = np.int32(-1)
        out_diss_e_blob[i] = diss_blob_e

    blob_energy[i] = e_host
    blob_mineral[i] = m_host
    out_det_e_food[i] = det_e_food
    out_min_org[i] = min_org_add


@njit(nogil=True, cache=True)
def _step_hosts_serial(
    n: int, dt: int, inv_ts: float, ny: int, nx: int,
    energy_per_food: float, beta_0: float, nu_50: float, sigma_i: float,
    nu_min: float, nu_max: float, endosymb_nu_max: float, endosymb_vert_min: float,
    imm_basal_e_coeff: float, imm_active_e_coeff: float, imm_active_m_coeff: float,
    clearance_rate: float, radius: float,
    blob_alive: np.ndarray, blob_x: np.ndarray, blob_y: np.ndarray,
    blob_energy: np.ndarray, blob_mineral: np.ndarray, blob_g_imm: np.ndarray,
    blob_mhc_a: np.ndarray, blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray, blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray, blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray, blob_inf_mineral: np.ndarray,
    blob_symb_strain: np.ndarray, blob_symb_strength: np.ndarray,
    has_symb_trait: bool, blob_symb_trait: np.ndarray,
    strain_epitope: np.ndarray, strain_virulence: np.ndarray,
    strain_trans_env: np.ndarray, strain_trans_vert: np.ndarray,
    strain_env_persistence: np.ndarray, strain_helper_trait: np.ndarray,
    strain_helper_strength: np.ndarray,
    out_det_e_food: np.ndarray, out_diss_e_blob: np.ndarray, out_min_org: np.ndarray,
    out_shed_load: np.ndarray, out_shed_strain: np.ndarray, out_shed_ttl: np.ndarray,
    out_tile_r: np.ndarray, out_tile_c: np.ndarray,
    out_cleared: np.ndarray, out_symb_converted: np.ndarray,
) -> None:
    for i in range(n):
        _step_host_immunity_body(
            i, dt, inv_ts, ny, nx, energy_per_food, beta_0, nu_50, sigma_i,
            nu_min, nu_max, endosymb_nu_max, endosymb_vert_min,
            imm_basal_e_coeff, imm_active_e_coeff, imm_active_m_coeff, clearance_rate, radius,
            blob_alive, blob_x, blob_y, blob_energy, blob_mineral, blob_g_imm,
            blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            blob_symb_strain, blob_symb_strength, has_symb_trait, blob_symb_trait,
            strain_epitope, strain_virulence, strain_trans_env, strain_trans_vert,
            strain_env_persistence, strain_helper_trait, strain_helper_strength,
            out_det_e_food, out_diss_e_blob, out_min_org,
            out_shed_load, out_shed_strain, out_shed_ttl,
            out_tile_r, out_tile_c, out_cleared, out_symb_converted,
        )


@njit(nogil=True, parallel=True, cache=True)
def _step_hosts_parallel(
    n: int, dt: int, inv_ts: float, ny: int, nx: int,
    energy_per_food: float, beta_0: float, nu_50: float, sigma_i: float,
    nu_min: float, nu_max: float, endosymb_nu_max: float, endosymb_vert_min: float,
    imm_basal_e_coeff: float, imm_active_e_coeff: float, imm_active_m_coeff: float,
    clearance_rate: float, radius: float,
    blob_alive: np.ndarray, blob_x: np.ndarray, blob_y: np.ndarray,
    blob_energy: np.ndarray, blob_mineral: np.ndarray, blob_g_imm: np.ndarray,
    blob_mhc_a: np.ndarray, blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray, blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray, blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray, blob_inf_mineral: np.ndarray,
    blob_symb_strain: np.ndarray, blob_symb_strength: np.ndarray,
    has_symb_trait: bool, blob_symb_trait: np.ndarray,
    strain_epitope: np.ndarray, strain_virulence: np.ndarray,
    strain_trans_env: np.ndarray, strain_trans_vert: np.ndarray,
    strain_env_persistence: np.ndarray, strain_helper_trait: np.ndarray,
    strain_helper_strength: np.ndarray,
    out_det_e_food: np.ndarray, out_diss_e_blob: np.ndarray, out_min_org: np.ndarray,
    out_shed_load: np.ndarray, out_shed_strain: np.ndarray, out_shed_ttl: np.ndarray,
    out_tile_r: np.ndarray, out_tile_c: np.ndarray,
    out_cleared: np.ndarray, out_symb_converted: np.ndarray,
) -> None:
    for i in prange(n):
        _step_host_immunity_body(
            i, dt, inv_ts, ny, nx, energy_per_food, beta_0, nu_50, sigma_i,
            nu_min, nu_max, endosymb_nu_max, endosymb_vert_min,
            imm_basal_e_coeff, imm_active_e_coeff, imm_active_m_coeff, clearance_rate, radius,
            blob_alive, blob_x, blob_y, blob_energy, blob_mineral, blob_g_imm,
            blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            blob_symb_strain, blob_symb_strength, has_symb_trait, blob_symb_trait,
            strain_epitope, strain_virulence, strain_trans_env, strain_trans_vert,
            strain_env_persistence, strain_helper_trait, strain_helper_strength,
            out_det_e_food, out_diss_e_blob, out_min_org,
            out_shed_load, out_shed_strain, out_shed_ttl,
            out_tile_r, out_tile_c, out_cleared, out_symb_converted,
        )


@njit(nogil=True, cache=True)
def _scatter_host_fluxes_serial(
    n: int,
    out_det_e_food: np.ndarray,
    out_diss_e_blob: np.ndarray,
    out_min_org: np.ndarray,
    out_shed_load: np.ndarray,
    out_shed_strain: np.ndarray,
    out_shed_ttl: np.ndarray,
    out_tile_r: np.ndarray,
    out_tile_c: np.ndarray,
    out_cleared: np.ndarray,
    out_symb_converted: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    env_spore_load: np.ndarray,
    env_spore_strain: np.ndarray,
    env_spore_ttl: np.ndarray,
) -> Tuple[float, int, int]:
    """Deterministic Neumaier-compensated scatter to soil & environmental spore grid."""
    diss_total = 0.0
    diss_comp = 0.0
    cleared_total = 0
    symb_total = 0

    for i in range(n):
        r = int(out_tile_r[i])
        c = int(out_tile_c[i])
        de = float(out_det_e_food[i])
        if de > 0.0:
            soil_detritus[r, c] += de
        dm = float(out_min_org[i])
        if dm > 0.0:
            soil_mineral_org[r, c] += dm
        dv = float(out_diss_e_blob[i])
        if dv != 0.0:
            t = diss_total + dv
            if abs(diss_total) >= abs(dv):
                diss_comp += (diss_total - t) + dv
            else:
                diss_comp += (dv - t) + diss_total
            diss_total = t

        shed = float(out_shed_load[i])
        if shed > 0.0:
            ssid = int(out_shed_strain[i])
            cur_l = float(env_spore_load[r, c])
            cur_s = int(env_spore_strain[r, c])
            if cur_s < 0 or cur_s == ssid or shed > cur_l:
                new_l = (cur_l + shed) if cur_s == ssid else shed
                if new_l > 2.0:
                    new_l = 2.0
                env_spore_load[r, c] = np.float32(new_l)
                env_spore_strain[r, c] = np.int32(ssid)
                env_spore_ttl[r, c] = out_shed_ttl[i]

        cleared_total += int(out_cleared[i])
        symb_total += int(out_symb_converted[i])

    return diss_total + diss_comp, cleared_total, symb_total


@njit(nogil=True, cache=True)
def pathogen_contact_transmission_numba(
    n_pairs: int,
    pair_src: np.ndarray,
    pair_dst: np.ndarray,
    pair_bonded: np.ndarray,
    pair_rand_u: np.ndarray,
    pair_mut_u: np.ndarray,
    p_mut_tx: float,
    beta_0: float,
    nu_50: float,
    sigma_i: float,
    # Host arrays
    blob_alive: np.ndarray,
    blob_g_armor: np.ndarray,
    blob_mhc_a: np.ndarray,
    blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray,
    blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray,
    blob_inf_mineral: np.ndarray,
    # Strain arrays
    strain_epitope: np.ndarray,
    strain_virulence: np.ndarray,
    strain_trans_contact: np.ndarray,
    # Outputs
    out_mut_dst_idx: np.ndarray,
    out_mut_parent_strain: np.ndarray,
    colony_tx_mult: float = COLONY_TRANSMISSION_MULT,
    nu_min: float = NU_MIN,
    nu_max: float = NU_MAX,
    n_hosts: int = -1,
) -> Tuple[int, int]:
    """
    Evaluate candidate host-host contact transmission pairs with:
    - Calibrated Anderson-May beta(nu_s) = beta_0 * nu_s / (nu_s + 0.0012)
    - 3-route simplex `trans_contact`
    - P6 armor shield `(1 - 0.55 * g_armor)`
    - P7 `2.0x` intra-colony bonded transmission boost
    - Diploid MHC + adaptive memory resistance `(1 - 0.85 * Affinity)`
    Zero conservation jump on transmission (inoculum inf_energy=0, inf_mineral=0).
    Returns `(n_transmissions, n_mut_requests)`.
    """
    max_s = strain_virulence.shape[0]
    host_lim = blob_alive.shape[0]
    if n_hosts >= 0 and n_hosts < host_lim:
        host_lim = n_hosts
    n_tx = 0
    n_mut = 0

    for k in range(n_pairs):
        src = int(pair_src[k])
        dst = int(pair_dst[k])
        if src < 0 or dst < 0 or src >= host_lim or dst >= host_lim or src == dst:
            continue
        if not blob_alive[src] or not blob_alive[dst]:
            continue
        sid = int(blob_inf_strain[src])
        if sid < 0 or sid >= max_s:
            continue
        if int(blob_inf_strain[dst]) >= 0:
            continue  # Already infected (superinfection exclusion)

        load_src = float(blob_inf_load[src])
        if load_src <= 0.01:
            continue
        t_contact = float(strain_trans_contact[sid])
        if t_contact <= 0.0:
            continue

        nu_s = float(strain_virulence[sid])
        beta_s = anderson_may_beta_numba(nu_s, beta_0, nu_50, nu_min, nu_max)
        armor = float(blob_g_armor[dst])
        if armor < 0.0:
            armor = 0.0
        elif armor > 1.0:
            armor = 1.0
        armor_mult = 1.0 - 0.55 * armor
        bond_mult = colony_tx_mult if pair_bonded[k] else 1.0

        aff = _mhc_affinity_indexed_numba(
            dst, sid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            strain_epitope, sigma_i,
        )
        resist_mult = 1.0 - 0.85 * aff
        if resist_mult < 0.05:
            resist_mult = 0.05

        p_tx = beta_s * t_contact * load_src * armor_mult * bond_mult * resist_mult
        if p_tx > 1.0:
            p_tx = 1.0

        if float(pair_rand_u[k]) < p_tx:
            blob_inf_strain[dst] = np.int32(sid)
            blob_inf_load[dst] = np.float32(0.05)
            blob_inf_energy[dst] = 0.0
            blob_inf_mineral[dst] = 0.0
            n_tx += 1
            if p_mut_tx > 0.0 and float(pair_mut_u[k]) < p_mut_tx and n_mut < out_mut_dst_idx.shape[0]:
                out_mut_dst_idx[n_mut] = np.int32(dst)
                out_mut_parent_strain[n_mut] = np.int32(sid)
                n_mut += 1

    return n_tx, n_mut


@njit(nogil=True, cache=True)
def _env_tx_body(
    i: int, dt: int, inv_ts: float, ny: int, nx: int, beta_0: float, nu_50: float, sigma_i: float,
    nu_min: float, nu_max: float,
    blob_alive: np.ndarray, blob_x: np.ndarray, blob_y: np.ndarray,
    blob_mhc_a: np.ndarray, blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray, blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray, blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray, blob_inf_mineral: np.ndarray,
    env_spore_load: np.ndarray, env_spore_strain: np.ndarray,
    strain_epitope: np.ndarray, strain_virulence: np.ndarray,
    rand_u: np.ndarray,
) -> int:
    if not blob_alive[i] or int(blob_inf_strain[i]) >= 0:
        return 0
    c = int(float(blob_x[i]) * inv_ts)
    if c < 0:
        c = 0
    elif c >= nx:
        c = nx - 1
    r = int(float(blob_y[i]) * inv_ts)
    if r < 0:
        r = 0
    elif r >= ny:
        r = ny - 1
    sid = int(env_spore_strain[r, c])
    if sid < 0 or sid >= strain_virulence.shape[0]:
        return 0
    spore_l = float(env_spore_load[r, c])
    if spore_l <= 0.01:
        return 0
    beta_s = anderson_may_beta_numba(float(strain_virulence[sid]), beta_0, nu_50, nu_min, nu_max)
    aff = _mhc_affinity_indexed_numba(
        i, sid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w, strain_epitope, sigma_i
    )
    resist_mult = 1.0 - 0.85 * aff
    if resist_mult < 0.05:
        resist_mult = 0.05
    p_tx = beta_s * spore_l * resist_mult
    if p_tx >= 1.0:
        p_tx = 1.0
    elif dt > 1 and p_tx > 0.0:
        p_tx = 1.0 - math.pow(1.0 - p_tx, float(dt))
    if float(rand_u[i]) < p_tx:
        blob_inf_strain[i] = np.int32(sid)
        blob_inf_load[i] = np.float32(0.05)
        blob_inf_energy[i] = 0.0
        blob_inf_mineral[i] = 0.0
        return 1
    return 0


@njit(nogil=True, cache=True)
def _env_tx_serial(
    n: int, dt: int, inv_ts: float, ny: int, nx: int, beta_0: float, nu_50: float, sigma_i: float,
    nu_min: float, nu_max: float,
    blob_alive: np.ndarray, blob_x: np.ndarray, blob_y: np.ndarray,
    blob_mhc_a: np.ndarray, blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray, blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray, blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray, blob_inf_mineral: np.ndarray,
    env_spore_load: np.ndarray, env_spore_strain: np.ndarray,
    strain_epitope: np.ndarray, strain_virulence: np.ndarray,
    rand_u: np.ndarray,
) -> int:
    cnt = 0
    for i in range(n):
        cnt += _env_tx_body(
            i, dt, inv_ts, ny, nx, beta_0, nu_50, sigma_i, nu_min, nu_max,
            blob_alive, blob_x, blob_y, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            env_spore_load, env_spore_strain, strain_epitope, strain_virulence, rand_u,
        )
    return cnt


@njit(nogil=True, parallel=True, cache=True)
def _env_tx_parallel(
    n: int, dt: int, inv_ts: float, ny: int, nx: int, beta_0: float, nu_50: float, sigma_i: float,
    nu_min: float, nu_max: float,
    blob_alive: np.ndarray, blob_x: np.ndarray, blob_y: np.ndarray,
    blob_mhc_a: np.ndarray, blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray, blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray, blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray, blob_inf_mineral: np.ndarray,
    env_spore_load: np.ndarray, env_spore_strain: np.ndarray,
    strain_epitope: np.ndarray, strain_virulence: np.ndarray,
    rand_u: np.ndarray,
) -> int:
    cnt = 0
    for i in prange(n):
        cnt += _env_tx_body(
            i, dt, inv_ts, ny, nx, beta_0, nu_50, sigma_i, nu_min, nu_max,
            blob_alive, blob_x, blob_y, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            env_spore_load, env_spore_strain, strain_epitope, strain_virulence, rand_u,
        )
    return cnt


def pathogen_env_transmission_numba(
    n: int,
    tile_size: float,
    blob_alive: np.ndarray,
    blob_x: np.ndarray,
    blob_y: np.ndarray,
    blob_mhc_a: np.ndarray,
    blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray,
    blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray,
    blob_inf_mineral: np.ndarray,
    env_spore_load: np.ndarray,
    env_spore_strain: np.ndarray,
    strain_epitope: np.ndarray,
    strain_virulence: np.ndarray,
    rand_u: np.ndarray,
    beta_0: float = BETA_0,
    nu_50: float = NU_50,
    sigma_i: float = IMMUNE_SIGMA,
    dt: int = 1,
    nu_min: float = NU_MIN,
    nu_max: float = NU_MAX,
) -> int:
    """Environmental/fecal-oral transmission from 60x80 spore grid with `if n < 128: serial` guard."""
    if n <= 0:
        return 0
    ny, nx = env_spore_load.shape
    inv_ts = 1.0 / max(1e-6, float(tile_size))
    dt_i = max(1, int(dt))
    if n < PARALLEL_GUARD_THRESHOLD:
        return int(
            _env_tx_serial(
                n, dt_i, inv_ts, ny, nx, beta_0, nu_50, sigma_i, nu_min, nu_max,
                blob_alive, blob_x, blob_y, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
                env_spore_load, env_spore_strain, strain_epitope, strain_virulence, rand_u,
            )
        )
    return int(
        _env_tx_parallel(
            n, dt_i, inv_ts, ny, nx, beta_0, nu_50, sigma_i, nu_min, nu_max,
            blob_alive, blob_x, blob_y, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            env_spore_load, env_spore_strain, strain_epitope, strain_virulence, rand_u,
        )
    )


# ---------------------------------------------------------------------------
# Wave P2A Fused Strict-Float64 Host + Environmental Transmission Kernels
# (fastmath=False STRICTLY for exact E & M conservation)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _step_host_and_env_tx_body(
    i: int,
    dt: int,
    inv_ts: float,
    ny: int,
    nx: int,
    energy_per_food: float,
    beta_0: float,
    nu_50: float,
    sigma_i: float,
    nu_min: float,
    nu_max: float,
    endosymb_nu_max: float,
    endosymb_vert_min: float,
    imm_basal_e_coeff: float,
    imm_active_e_coeff: float,
    imm_active_m_coeff: float,
    clearance_rate: float,
    radius: float,
    do_env_tx: bool,
    rng_seed: np.uint64,
    # Host arrays
    blob_alive: np.ndarray,
    blob_x: np.ndarray,
    blob_y: np.ndarray,
    blob_energy: np.ndarray,
    blob_mineral: np.ndarray,
    blob_g_imm: np.ndarray,
    blob_mhc_a: np.ndarray,
    blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray,
    blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray,
    blob_inf_mineral: np.ndarray,
    blob_symb_strain: np.ndarray,
    blob_symb_strength: np.ndarray,
    has_symb_trait: bool,
    blob_symb_trait: np.ndarray,
    # Spore grid (read-only during host pass)
    env_spore_load: np.ndarray,
    env_spore_strain: np.ndarray,
    # Strain arrays
    strain_epitope: np.ndarray,
    strain_virulence: np.ndarray,
    strain_trans_env: np.ndarray,
    strain_trans_vert: np.ndarray,
    strain_env_persistence: np.ndarray,
    strain_helper_trait: np.ndarray,
    strain_helper_strength: np.ndarray,
    # Per-blob race-free outputs
    out_det_e_food: np.ndarray,
    out_diss_e_blob: np.ndarray,
    out_min_org: np.ndarray,
    out_shed_load: np.ndarray,
    out_shed_strain: np.ndarray,
    out_shed_ttl: np.ndarray,
    out_tile_r: np.ndarray,
    out_tile_c: np.ndarray,
    out_cleared: np.ndarray,
    out_symb_converted: np.ndarray,
    out_old_strain: np.ndarray,
    out_new_env_strain: np.ndarray,
) -> int:
    """
    Fused single-host immunity + environmental spore exposure step (race-free, fastmath=False).
    Returns `1` if the host acquired a new environmental infection, else `0`.
    """
    out_det_e_food[i] = 0.0
    out_diss_e_blob[i] = 0.0
    out_min_org[i] = 0.0
    out_shed_load[i] = np.float32(0.0)
    out_shed_strain[i] = np.int32(-1)
    out_shed_ttl[i] = np.float32(0.0)
    out_cleared[i] = np.int8(0)
    out_symb_converted[i] = np.int8(0)
    out_old_strain[i] = np.int32(-1)
    out_new_env_strain[i] = np.int32(-1)

    if not blob_alive[i]:
        return 0

    dt_f = float(dt)
    g_imm = float(blob_g_imm[i])
    if g_imm < 0.0:
        g_imm = 0.0
    elif g_imm > 1.0:
        g_imm = 1.0

    sid = int(blob_inf_strain[i])
    max_s = strain_virulence.shape[0]
    symb_sid = int(blob_symb_strain[i])

    # Keep symbiont_trait in sync with strain_helper_trait
    if has_symb_trait:
        if 0 <= symb_sid < max_s:
            ht_s = strain_helper_trait[symb_sid]
            if blob_symb_trait[i] != ht_s:
                blob_symb_trait[i] = ht_s
        elif int(blob_symb_trait[i]) != 0:
            blob_symb_trait[i] = np.int8(0)

    # Clear corrupt out-of-range sid defensively
    if sid >= max_s:
        blob_inf_strain[i] = np.int32(-1)
        blob_inf_load[i] = np.float32(0.0)
        sid = -1

    # Ultra-fast path for uninfected hosts (majority of population)
    if sid < 0:
        e_host = float(blob_energy[i])
        diss_blob_e = 0.0
        dE_imm = imm_basal_e_coeff * g_imm * dt_f
        if dE_imm > 0.0 and e_host > 0.0:
            act_e = dE_imm if dE_imm <= e_host else e_host
            e_host -= act_e
            diss_blob_e += act_e
        if 0 <= symb_sid < max_s:
            s_str = float(blob_symb_strength[i])
            if s_str > 0.0 and e_host > 0.0:
                stip = 0.003 * s_str * dt_f
                act_stip = stip if stip <= e_host else e_host
                e_host -= act_stip
                diss_blob_e += act_stip
        blob_energy[i] = e_host
        out_diss_e_blob[i] = diss_blob_e

        if do_env_tx:
            c = int(float(blob_x[i]) * inv_ts)
            c = 0 if c < 0 else ((nx - 1) if c >= nx else c)
            r = int(float(blob_y[i]) * inv_ts)
            r = 0 if r < 0 else ((ny - 1) if r >= ny else r)
            esid = int(env_spore_strain[r, c])
            if 0 <= esid < max_s:
                spore_l = float(env_spore_load[r, c])
                if spore_l > 0.01:
                    beta_s = anderson_may_beta_numba(float(strain_virulence[esid]), beta_0, nu_50, nu_min, nu_max)
                    aff = _mhc_affinity_indexed_numba(
                        i, esid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                        strain_epitope, sigma_i,
                    )
                    resist_mult = 1.0 - 0.85 * aff
                    if resist_mult < 0.05:
                        resist_mult = 0.05
                    p_tx = beta_s * spore_l * resist_mult
                    if p_tx >= 1.0:
                        p_tx = 1.0
                    elif dt > 1 and p_tx > 0.0:
                        p_tx = 1.0 - math.pow(1.0 - p_tx, dt_f)
                    if _sm64_hash_u01(rng_seed, i) < p_tx:
                        blob_inf_strain[i] = np.int32(esid)
                        blob_inf_load[i] = np.float32(0.05)
                        blob_inf_energy[i] = 0.0
                        blob_inf_mineral[i] = 0.0
                        out_new_env_strain[i] = np.int32(esid)
                        return 1
        return 0

    c = int(float(blob_x[i]) * inv_ts)
    c = 0 if c < 0 else ((nx - 1) if c >= nx else c)
    r = int(float(blob_y[i]) * inv_ts)
    r = 0 if r < 0 else ((ny - 1) if r >= ny else r)
    out_tile_r[i] = np.int32(r)
    out_tile_c[i] = np.int32(c)

    inv_epf = 1.0 / energy_per_food
    load = float(blob_inf_load[i])
    if load < 0.0:
        load = 0.0
    elif load > 1.0:
        load = 1.0

    e_host = float(blob_energy[i])
    m_host = float(blob_mineral[i])
    diss_blob_e = 0.0
    det_e_food = 0.0
    min_org_add = 0.0

    # 1. Explicit Host Immune Metabolic & Mineral Costs
    dE_imm = (imm_basal_e_coeff * g_imm + imm_active_e_coeff * g_imm * load) * dt_f
    if dE_imm > 0.0 and e_host > 0.0:
        act_e = dE_imm if dE_imm <= e_host else e_host
        e_host -= act_e
        diss_blob_e += act_e

    dM_imm = (imm_active_m_coeff * inv_epf) * g_imm * load * dt_f
    if dM_imm > 0.0 and m_host > 0.0:
        act_m = dM_imm if dM_imm <= m_host else m_host
        m_host -= act_m
        min_org_add += act_m

    # 2. Active Endosymbiont Stipend
    if 0 <= symb_sid < max_s:
        s_str = float(blob_symb_strength[i])
        if s_str > 0.0 and e_host > 0.0:
            stip = 0.003 * s_str * dt_f
            act_stip = stip if stip <= e_host else e_host
            e_host -= act_stip
            diss_blob_e += act_stip

    # 3. Active Infection: Siphoning, Affinity Maturation, Clearance & Shedding
    if load > 0.0:
        nu_s = float(strain_virulence[sid])
        if nu_s < nu_min:
            nu_s = nu_min
        elif nu_s > nu_max:
            nu_s = nu_max

        dE_p = nu_s * load * e_host * dt_f
        if dE_p > e_host:
            dE_p = e_host
        if dE_p < 0.0:
            dE_p = 0.0
        dM_p = (0.20 * inv_epf) * dE_p
        if dM_p > m_host:
            dM_p = m_host
        if dM_p < 0.0:
            dM_p = 0.0

        e_host -= dE_p
        m_host -= dM_p
        inf_e = float(blob_inf_energy[i]) + dE_p
        inf_m = float(blob_inf_mineral[i]) + dM_p

        aff = _mhc_affinity_indexed_numba(
            i, sid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            strain_epitope, sigma_i,
        )

        if g_imm > 0.01:
            _mature_immune_memory_lru_numba(
                i, sid, g_imm, load, dt_f, radius, blob_imm_mem, blob_imm_mem_w, strain_epitope
            )

        dL_grow = nu_s * 12.0 * load * (1.0 - load) * dt_f
        dL_clr = aff * g_imm * clearance_rate * load * dt_f
        frac_clr = dL_clr / load if load > 1e-8 else 1.0
        if frac_clr > 1.0:
            frac_clr = 1.0
        elif frac_clr < 0.0:
            frac_clr = 0.0

        clr_e = inf_e * frac_clr
        clr_m = inf_m * frac_clr
        inf_e -= clr_e
        inf_m -= clr_m
        clr_det_food = (0.40 * clr_e) * inv_epf
        clr_diss_blob = clr_e - (clr_det_food * energy_per_food)
        det_e_food += clr_det_food
        min_org_add += clr_m

        t_env = float(strain_trans_env[sid])
        if t_env > 0.05 and load > 0.05:
            beta_s = anderson_may_beta_numba(nu_s, beta_0, nu_50, nu_min, nu_max)
            shed = beta_s * t_env * load * dt_f * 2.5
            if shed > 0.0:
                out_shed_load[i] = np.float32(shed)
                out_shed_strain[i] = np.int32(sid)
                out_shed_ttl[i] = strain_env_persistence[sid]

        if (
            symb_sid < 0
            and nu_s < endosymb_nu_max
            and float(strain_trans_vert[sid]) > endosymb_vert_min
            and int(strain_helper_trait[sid]) > 0
            and float(strain_helper_strength[sid]) > 0.0
            and load >= 0.05
        ):
            rem_det_food = (0.40 * inf_e) * inv_epf
            rem_diss_blob = inf_e - (rem_det_food * energy_per_food)
            det_e_food += rem_det_food
            out_diss_e_blob[i] = diss_blob_e + clr_diss_blob + rem_diss_blob
            min_org_add += inf_m
            blob_inf_energy[i] = 0.0
            blob_inf_mineral[i] = 0.0
            blob_inf_load[i] = np.float32(0.0)
            blob_inf_strain[i] = np.int32(-1)
            blob_symb_strain[i] = np.int32(sid)
            blob_symb_strength[i] = strain_helper_strength[sid]
            if has_symb_trait:
                blob_symb_trait[i] = strain_helper_trait[sid]
            blob_energy[i] = e_host
            blob_mineral[i] = m_host
            out_det_e_food[i] = det_e_food
            out_min_org[i] = min_org_add
            out_symb_converted[i] = np.int8(1)
            out_old_strain[i] = np.int32(sid)
            return 0

        new_load = load + dL_grow - dL_clr
        if new_load <= 0.005:
            rem_det_food = (0.40 * inf_e) * inv_epf
            rem_diss_blob = inf_e - (rem_det_food * energy_per_food)
            det_e_food += rem_det_food
            clr_diss_blob += rem_diss_blob
            min_org_add += inf_m
            inf_e = 0.0
            inf_m = 0.0
            blob_inf_load[i] = np.float32(0.0)
            blob_inf_strain[i] = np.int32(-1)
            out_cleared[i] = np.int8(1)
            out_old_strain[i] = np.int32(sid)
        else:
            if new_load > 1.0:
                new_load = 1.0
            blob_inf_load[i] = np.float32(new_load)

        blob_inf_energy[i] = inf_e
        blob_inf_mineral[i] = inf_m
        out_diss_e_blob[i] = diss_blob_e + clr_diss_blob
    else:
        # Clear stale inf_strain >= 0 with inf_load == 0 conservatively so superinfection isn't blocked
        rem_e = float(blob_inf_energy[i])
        rem_m = float(blob_inf_mineral[i])
        if rem_e > 0.0:
            rem_det_food = (0.40 * rem_e) * inv_epf
            rem_diss_blob = rem_e - (rem_det_food * energy_per_food)
            det_e_food += rem_det_food
            diss_blob_e += rem_diss_blob
            blob_inf_energy[i] = 0.0
        if rem_m > 0.0:
            min_org_add += rem_m
            blob_inf_mineral[i] = 0.0
        blob_inf_load[i] = np.float32(0.0)
        blob_inf_strain[i] = np.int32(-1)
        out_old_strain[i] = np.int32(sid)
        out_diss_e_blob[i] = diss_blob_e

    blob_energy[i] = e_host
    blob_mineral[i] = m_host
    out_det_e_food[i] = det_e_food
    out_min_org[i] = min_org_add

    # If freshly cleared (or load==0) and env transmission active, evaluate spore pickup
    if do_env_tx and int(blob_inf_strain[i]) < 0:
        esid = int(env_spore_strain[r, c])
        if 0 <= esid < max_s:
            spore_l = float(env_spore_load[r, c])
            if spore_l > 0.01:
                beta_s = anderson_may_beta_numba(float(strain_virulence[esid]), beta_0, nu_50, nu_min, nu_max)
                aff_e = _mhc_affinity_indexed_numba(
                    i, esid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                    strain_epitope, sigma_i,
                )
                resist_mult = 1.0 - 0.85 * aff_e
                if resist_mult < 0.05:
                    resist_mult = 0.05
                p_tx = beta_s * spore_l * resist_mult
                if p_tx >= 1.0:
                    p_tx = 1.0
                elif dt > 1 and p_tx > 0.0:
                    p_tx = 1.0 - math.pow(1.0 - p_tx, dt_f)
                if _sm64_hash_u01(rng_seed, i) < p_tx:
                    blob_inf_strain[i] = np.int32(esid)
                    blob_inf_load[i] = np.float32(0.05)
                    blob_inf_energy[i] = 0.0
                    blob_inf_mineral[i] = 0.0
                    out_new_env_strain[i] = np.int32(esid)
                    return 1
    return 0


@njit(nogil=True, parallel=True, cache=True)
def _step_hosts_and_env_tx_parallel(
    n: int, dt: int, inv_ts: float, ny: int, nx: int,
    energy_per_food: float, beta_0: float, nu_50: float, sigma_i: float,
    nu_min: float, nu_max: float, endosymb_nu_max: float, endosymb_vert_min: float,
    imm_basal_e_coeff: float, imm_active_e_coeff: float, imm_active_m_coeff: float,
    clearance_rate: float, radius: float,
    do_env_tx: bool, rng_seed: np.uint64,
    blob_alive: np.ndarray, blob_x: np.ndarray, blob_y: np.ndarray,
    blob_energy: np.ndarray, blob_mineral: np.ndarray, blob_g_imm: np.ndarray,
    blob_mhc_a: np.ndarray, blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray, blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray, blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray, blob_inf_mineral: np.ndarray,
    blob_symb_strain: np.ndarray, blob_symb_strength: np.ndarray,
    has_symb_trait: bool, blob_symb_trait: np.ndarray,
    env_spore_load: np.ndarray, env_spore_strain: np.ndarray,
    strain_epitope: np.ndarray, strain_virulence: np.ndarray,
    strain_trans_env: np.ndarray, strain_trans_vert: np.ndarray,
    strain_env_persistence: np.ndarray, strain_helper_trait: np.ndarray,
    strain_helper_strength: np.ndarray,
    out_det_e_food: np.ndarray, out_diss_e_blob: np.ndarray, out_min_org: np.ndarray,
    out_shed_load: np.ndarray, out_shed_strain: np.ndarray, out_shed_ttl: np.ndarray,
    out_tile_r: np.ndarray, out_tile_c: np.ndarray,
    out_cleared: np.ndarray, out_symb_converted: np.ndarray,
    out_old_strain: np.ndarray, out_new_env_strain: np.ndarray,
) -> int:
    env_tx = 0
    for i in prange(n):
        env_tx += _step_host_and_env_tx_body(
            i, dt, inv_ts, ny, nx, energy_per_food, beta_0, nu_50, sigma_i,
            nu_min, nu_max, endosymb_nu_max, endosymb_vert_min,
            imm_basal_e_coeff, imm_active_e_coeff, imm_active_m_coeff, clearance_rate, radius,
            do_env_tx, rng_seed,
            blob_alive, blob_x, blob_y, blob_energy, blob_mineral, blob_g_imm,
            blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            blob_symb_strain, blob_symb_strength, has_symb_trait, blob_symb_trait,
            env_spore_load, env_spore_strain,
            strain_epitope, strain_virulence, strain_trans_env, strain_trans_vert,
            strain_env_persistence, strain_helper_trait, strain_helper_strength,
            out_det_e_food, out_diss_e_blob, out_min_org,
            out_shed_load, out_shed_strain, out_shed_ttl,
            out_tile_r, out_tile_c, out_cleared, out_symb_converted,
            out_old_strain, out_new_env_strain,
        )
    return env_tx


@njit(nogil=True, cache=True)
def _scatter_host_fluxes_serial_v2(
    n: int,
    out_det_e_food: np.ndarray,
    out_diss_e_blob: np.ndarray,
    out_min_org: np.ndarray,
    out_shed_load: np.ndarray,
    out_shed_strain: np.ndarray,
    out_shed_ttl: np.ndarray,
    out_tile_r: np.ndarray,
    out_tile_c: np.ndarray,
    out_cleared: np.ndarray,
    out_symb_converted: np.ndarray,
    out_old_strain: np.ndarray,
    out_new_env_strain: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    env_spore_load: np.ndarray,
    env_spore_strain: np.ndarray,
    env_spore_ttl: np.ndarray,
    strain_host_count: np.ndarray,
    strain_symb_host_count: np.ndarray,
) -> Tuple[float, int, int, int]:
    """
    Deterministic Neumaier-compensated scatter returning
    (total_diss_blob_e, cleared_total, symb_total, newly_contaminated_tiles).
    """
    diss_total = 0.0
    diss_comp = 0.0
    cleared_total = 0
    symb_total = 0
    new_spore_tiles = 0
    max_s = strain_host_count.shape[0]

    for i in range(n):
        dv = float(out_diss_e_blob[i])
        if dv != 0.0:
            t = diss_total + dv
            if abs(diss_total) >= abs(dv):
                diss_comp += (diss_total - t) + dv
            else:
                diss_comp += (dv - t) + diss_total
            diss_total = t

        de = float(out_det_e_food[i])
        dm = float(out_min_org[i])
        shed = float(out_shed_load[i])
        if de > 0.0 or dm > 0.0 or shed > 0.0:
            r = int(out_tile_r[i])
            c = int(out_tile_c[i])
            if de > 0.0:
                soil_detritus[r, c] += de
            if dm > 0.0:
                soil_mineral_org[r, c] += dm
            if shed > 0.0:
                ssid = int(out_shed_strain[i])
                cur_s = int(env_spore_strain[r, c])
                cur_l = float(env_spore_load[r, c])
                if cur_s < 0:
                    new_l = shed if shed <= 2.0 else 2.0
                    env_spore_load[r, c] = np.float32(new_l)
                    env_spore_strain[r, c] = np.int32(ssid)
                    env_spore_ttl[r, c] = out_shed_ttl[i]
                    new_spore_tiles += 1
                elif cur_s == ssid or shed > cur_l:
                    new_l = (cur_l + shed) if cur_s == ssid else shed
                    if new_l > 2.0:
                        new_l = 2.0
                    env_spore_load[r, c] = np.float32(new_l)
                    env_spore_strain[r, c] = np.int32(ssid)
                    env_spore_ttl[r, c] = out_shed_ttl[i]

        old_s = int(out_old_strain[i])
        if 0 <= old_s < max_s:
            if int(strain_host_count[old_s]) > 0:
                strain_host_count[old_s] -= np.int32(1)
            if int(out_symb_converted[i]) != 0:
                strain_symb_host_count[old_s] += np.int32(1)
        new_es = int(out_new_env_strain[i])
        if 0 <= new_es < max_s:
            strain_host_count[new_es] += np.int32(1)

        cleared_total += int(out_cleared[i])
        symb_total += int(out_symb_converted[i])

    return diss_total + diss_comp, cleared_total, symb_total, new_spore_tiles


@njit(nogil=True, cache=True)
def _step_hosts_env_and_scatter_serial(
    n: int, dt: int, inv_ts: float, ny: int, nx: int,
    energy_per_food: float, beta_0: float, nu_50: float, sigma_i: float,
    nu_min: float, nu_max: float, endosymb_nu_max: float, endosymb_vert_min: float,
    imm_basal_e_coeff: float, imm_active_e_coeff: float, imm_active_m_coeff: float,
    clearance_rate: float, radius: float,
    do_env_tx: bool, rng_seed: np.uint64,
    blob_alive: np.ndarray, blob_x: np.ndarray, blob_y: np.ndarray,
    blob_energy: np.ndarray, blob_mineral: np.ndarray, blob_g_imm: np.ndarray,
    blob_mhc_a: np.ndarray, blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray, blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray, blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray, blob_inf_mineral: np.ndarray,
    blob_symb_strain: np.ndarray, blob_symb_strength: np.ndarray,
    has_symb_trait: bool, blob_symb_trait: np.ndarray,
    soil_detritus: np.ndarray, soil_mineral_org: np.ndarray,
    env_spore_load: np.ndarray, env_spore_strain: np.ndarray, env_spore_ttl: np.ndarray,
    strain_epitope: np.ndarray, strain_virulence: np.ndarray,
    strain_trans_env: np.ndarray, strain_trans_vert: np.ndarray,
    strain_env_persistence: np.ndarray, strain_helper_trait: np.ndarray,
    strain_helper_strength: np.ndarray,
    strain_host_count: np.ndarray, strain_symb_host_count: np.ndarray,
    shed_load_buf: np.ndarray, shed_strain_buf: np.ndarray, shed_ttl_buf: np.ndarray,
    shed_r_buf: np.ndarray, shed_c_buf: np.ndarray,
) -> Tuple[float, int, int, int, int]:
    """
    Single-launch fused serial host immunity + env_tx + Neumaier scatter kernel (strict fastmath=False).
    Zero O(n) scratch traffic for uninfected hosts; defers compact spore shedding to end-of-kernel
    loop so env_tx reads only pre-shed spore tiles (zero same-tick self-shedding bias).
    Returns (diss_blob_e, cleared_total, symb_total, env_tx_total, new_spore_tiles).
    """
    dt_f = float(dt)
    inv_epf = 1.0 / energy_per_food
    max_s = strain_virulence.shape[0]
    diss_total = 0.0
    diss_comp = 0.0
    cleared_total = 0
    symb_total = 0
    env_tx_total = 0
    n_shed = 0

    for i in range(n):
        if not blob_alive[i]:
            continue

        g_imm = float(blob_g_imm[i])
        if g_imm < 0.0:
            g_imm = 0.0
        elif g_imm > 1.0:
            g_imm = 1.0

        sid = int(blob_inf_strain[i])
        symb_sid = int(blob_symb_strain[i])

        if has_symb_trait:
            if 0 <= symb_sid < max_s:
                ht_s = strain_helper_trait[symb_sid]
                if blob_symb_trait[i] != ht_s:
                    blob_symb_trait[i] = ht_s
            elif int(blob_symb_trait[i]) != 0:
                blob_symb_trait[i] = np.int8(0)

        if sid >= max_s:
            blob_inf_strain[i] = np.int32(-1)
            blob_inf_load[i] = np.float32(0.0)
            sid = -1

        # Ultra-fast path for uninfected hosts
        if sid < 0:
            e_host = float(blob_energy[i])
            dv = 0.0
            dE_imm = imm_basal_e_coeff * g_imm * dt_f
            if dE_imm > 0.0 and e_host > 0.0:
                act_e = dE_imm if dE_imm <= e_host else e_host
                e_host -= act_e
                dv += act_e
            if 0 <= symb_sid < max_s:
                s_str = float(blob_symb_strength[i])
                if s_str > 0.0 and e_host > 0.0:
                    stip = 0.003 * s_str * dt_f
                    act_stip = stip if stip <= e_host else e_host
                    e_host -= act_stip
                    dv += act_stip
            if dv != 0.0:
                blob_energy[i] = e_host
                t = diss_total + dv
                if abs(diss_total) >= abs(dv):
                    diss_comp += (diss_total - t) + dv
                else:
                    diss_comp += (dv - t) + diss_total
                diss_total = t

            if do_env_tx:
                c = int(float(blob_x[i]) * inv_ts)
                c = 0 if c < 0 else ((nx - 1) if c >= nx else c)
                r = int(float(blob_y[i]) * inv_ts)
                r = 0 if r < 0 else ((ny - 1) if r >= ny else r)
                esid = int(env_spore_strain[r, c])
                if 0 <= esid < max_s:
                    spore_l = float(env_spore_load[r, c])
                    if spore_l > 0.01:
                        beta_s = anderson_may_beta_numba(float(strain_virulence[esid]), beta_0, nu_50, nu_min, nu_max)
                        aff = _mhc_affinity_indexed_numba(
                            i, esid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                            strain_epitope, sigma_i,
                        )
                        resist_mult = 1.0 - 0.85 * aff
                        if resist_mult < 0.05:
                            resist_mult = 0.05
                        p_tx = beta_s * spore_l * resist_mult
                        if p_tx >= 1.0:
                            p_tx = 1.0
                        elif dt > 1 and p_tx > 0.0:
                            p_tx = 1.0 - math.pow(1.0 - p_tx, dt_f)
                        if _sm64_hash_u01(rng_seed, i) < p_tx:
                            blob_inf_strain[i] = np.int32(esid)
                            blob_inf_load[i] = np.float32(0.05)
                            blob_inf_energy[i] = 0.0
                            blob_inf_mineral[i] = 0.0
                            strain_host_count[esid] += np.int32(1)
                            env_tx_total += 1
            continue

        c = int(float(blob_x[i]) * inv_ts)
        c = 0 if c < 0 else ((nx - 1) if c >= nx else c)
        r = int(float(blob_y[i]) * inv_ts)
        r = 0 if r < 0 else ((ny - 1) if r >= ny else r)

        load = float(blob_inf_load[i])
        if load < 0.0:
            load = 0.0
        elif load > 1.0:
            load = 1.0

        e_host = float(blob_energy[i])
        m_host = float(blob_mineral[i])
        dv = 0.0
        det_e_food = 0.0
        min_org_add = 0.0

        dE_imm = (imm_basal_e_coeff * g_imm + imm_active_e_coeff * g_imm * load) * dt_f
        if dE_imm > 0.0 and e_host > 0.0:
            act_e = dE_imm if dE_imm <= e_host else e_host
            e_host -= act_e
            dv += act_e

        dM_imm = (imm_active_m_coeff * inv_epf) * g_imm * load * dt_f
        if dM_imm > 0.0 and m_host > 0.0:
            act_m = dM_imm if dM_imm <= m_host else m_host
            m_host -= act_m
            min_org_add += act_m

        if 0 <= symb_sid < max_s:
            s_str = float(blob_symb_strength[i])
            if s_str > 0.0 and e_host > 0.0:
                stip = 0.003 * s_str * dt_f
                act_stip = stip if stip <= e_host else e_host
                e_host -= act_stip
                dv += act_stip

        if load > 0.0:
            nu_s = float(strain_virulence[sid])
            if nu_s < nu_min:
                nu_s = nu_min
            elif nu_s > nu_max:
                nu_s = nu_max

            dE_p = nu_s * load * e_host * dt_f
            if dE_p > e_host:
                dE_p = e_host
            if dE_p < 0.0:
                dE_p = 0.0
            dM_p = (0.20 * inv_epf) * dE_p
            if dM_p > m_host:
                dM_p = m_host
            if dM_p < 0.0:
                dM_p = 0.0

            e_host -= dE_p
            m_host -= dM_p
            inf_e = float(blob_inf_energy[i]) + dE_p
            inf_m = float(blob_inf_mineral[i]) + dM_p

            aff = _mhc_affinity_indexed_numba(
                i, sid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                strain_epitope, sigma_i,
            )

            if g_imm > 0.01:
                _mature_immune_memory_lru_numba(
                    i, sid, g_imm, load, dt_f, radius, blob_imm_mem, blob_imm_mem_w, strain_epitope
                )

            dL_grow = nu_s * 12.0 * load * (1.0 - load) * dt_f
            dL_clr = aff * g_imm * clearance_rate * load * dt_f
            frac_clr = dL_clr / load if load > 1e-8 else 1.0
            if frac_clr > 1.0:
                frac_clr = 1.0
            elif frac_clr < 0.0:
                frac_clr = 0.0

            clr_e = inf_e * frac_clr
            clr_m = inf_m * frac_clr
            inf_e -= clr_e
            inf_m -= clr_m
            clr_det_food = (0.40 * clr_e) * inv_epf
            clr_diss_blob = clr_e - (clr_det_food * energy_per_food)
            det_e_food += clr_det_food
            min_org_add += clr_m

            t_env = float(strain_trans_env[sid])
            if t_env > 0.05 and load > 0.05:
                beta_s = anderson_may_beta_numba(nu_s, beta_0, nu_50, nu_min, nu_max)
                shed = beta_s * t_env * load * dt_f * 2.5
                if shed > 0.0:
                    shed_load_buf[n_shed] = np.float32(shed)
                    shed_strain_buf[n_shed] = np.int32(sid)
                    shed_ttl_buf[n_shed] = strain_env_persistence[sid]
                    shed_r_buf[n_shed] = np.int32(r)
                    shed_c_buf[n_shed] = np.int32(c)
                    n_shed += 1

            if (
                symb_sid < 0
                and nu_s < endosymb_nu_max
                and float(strain_trans_vert[sid]) > endosymb_vert_min
                and int(strain_helper_trait[sid]) > 0
                and float(strain_helper_strength[sid]) > 0.0
                and load >= 0.05
            ):
                rem_det_food = (0.40 * inf_e) * inv_epf
                rem_diss_blob = inf_e - (rem_det_food * energy_per_food)
                det_e_food += rem_det_food
                dv += clr_diss_blob + rem_diss_blob
                min_org_add += inf_m
                blob_inf_energy[i] = 0.0
                blob_inf_mineral[i] = 0.0
                blob_inf_load[i] = np.float32(0.0)
                blob_inf_strain[i] = np.int32(-1)
                blob_symb_strain[i] = np.int32(sid)
                blob_symb_strength[i] = strain_helper_strength[sid]
                if has_symb_trait:
                    blob_symb_trait[i] = strain_helper_trait[sid]
                if int(strain_host_count[sid]) > 0:
                    strain_host_count[sid] -= np.int32(1)
                strain_symb_host_count[sid] += np.int32(1)
                blob_energy[i] = e_host
                blob_mineral[i] = m_host
                if det_e_food > 0.0:
                    soil_detritus[r, c] += det_e_food
                if min_org_add > 0.0:
                    soil_mineral_org[r, c] += min_org_add
                if dv != 0.0:
                    t = diss_total + dv
                    if abs(diss_total) >= abs(dv):
                        diss_comp += (diss_total - t) + dv
                    else:
                        diss_comp += (dv - t) + diss_total
                    diss_total = t
                symb_total += 1
                continue

            new_load = load + dL_grow - dL_clr
            if new_load <= 0.005:
                rem_det_food = (0.40 * inf_e) * inv_epf
                rem_diss_blob = inf_e - (rem_det_food * energy_per_food)
                det_e_food += rem_det_food
                clr_diss_blob += rem_diss_blob
                min_org_add += inf_m
                inf_e = 0.0
                inf_m = 0.0
                blob_inf_load[i] = np.float32(0.0)
                blob_inf_strain[i] = np.int32(-1)
                if int(strain_host_count[sid]) > 0:
                    strain_host_count[sid] -= np.int32(1)
                cleared_total += 1
            else:
                if new_load > 1.0:
                    new_load = 1.0
                blob_inf_load[i] = np.float32(new_load)

            blob_inf_energy[i] = inf_e
            blob_inf_mineral[i] = inf_m
            dv += clr_diss_blob
        else:
            # Clear stale inf_strain >= 0 with inf_load == 0 conservatively so superinfection isn't blocked
            rem_e = float(blob_inf_energy[i])
            rem_m = float(blob_inf_mineral[i])
            if rem_e > 0.0:
                rem_det_food = (0.40 * rem_e) * inv_epf
                rem_diss_blob = rem_e - (rem_det_food * energy_per_food)
                det_e_food += rem_det_food
                dv += rem_diss_blob
                blob_inf_energy[i] = 0.0
            if rem_m > 0.0:
                min_org_add += rem_m
                blob_inf_mineral[i] = 0.0
            blob_inf_load[i] = np.float32(0.0)
            blob_inf_strain[i] = np.int32(-1)
            if int(strain_host_count[sid]) > 0:
                strain_host_count[sid] -= np.int32(1)

        blob_energy[i] = e_host
        blob_mineral[i] = m_host
        if det_e_food > 0.0:
            soil_detritus[r, c] += det_e_food
        if min_org_add > 0.0:
            soil_mineral_org[r, c] += min_org_add
        if dv != 0.0:
            t = diss_total + dv
            if abs(diss_total) >= abs(dv):
                diss_comp += (diss_total - t) + dv
            else:
                diss_comp += (dv - t) + diss_total
            diss_total = t

        if do_env_tx and int(blob_inf_strain[i]) < 0:
            esid = int(env_spore_strain[r, c])
            if 0 <= esid < max_s:
                spore_l = float(env_spore_load[r, c])
                if spore_l > 0.01:
                    beta_s = anderson_may_beta_numba(float(strain_virulence[esid]), beta_0, nu_50, nu_min, nu_max)
                    aff_e = _mhc_affinity_indexed_numba(
                        i, esid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                        strain_epitope, sigma_i,
                    )
                    resist_mult = 1.0 - 0.85 * aff_e
                    if resist_mult < 0.05:
                        resist_mult = 0.05
                    p_tx = beta_s * spore_l * resist_mult
                    if p_tx >= 1.0:
                        p_tx = 1.0
                    elif dt > 1 and p_tx > 0.0:
                        p_tx = 1.0 - math.pow(1.0 - p_tx, dt_f)
                    if _sm64_hash_u01(rng_seed, i) < p_tx:
                        blob_inf_strain[i] = np.int32(esid)
                        blob_inf_load[i] = np.float32(0.05)
                        blob_inf_energy[i] = 0.0
                        blob_inf_mineral[i] = 0.0
                        strain_host_count[esid] += np.int32(1)
                        env_tx_total += 1

    # Flush compact spore shedding buffer after host loop (zero same-tick self-shedding bias)
    new_spore_tiles = 0
    for k in range(n_shed):
        r = int(shed_r_buf[k])
        c = int(shed_c_buf[k])
        shed = float(shed_load_buf[k])
        ssid = int(shed_strain_buf[k])
        cur_s = int(env_spore_strain[r, c])
        cur_l = float(env_spore_load[r, c])
        if cur_s < 0:
            new_l = shed if shed <= 2.0 else 2.0
            env_spore_load[r, c] = np.float32(new_l)
            env_spore_strain[r, c] = np.int32(ssid)
            env_spore_ttl[r, c] = shed_ttl_buf[k]
            new_spore_tiles += 1
        elif cur_s == ssid or shed > cur_l:
            new_l = (cur_l + shed) if cur_s == ssid else shed
            if new_l > 2.0:
                new_l = 2.0
            env_spore_load[r, c] = np.float32(new_l)
            env_spore_strain[r, c] = np.int32(ssid)
            env_spore_ttl[r, c] = shed_ttl_buf[k]

    return diss_total + diss_comp, cleared_total, symb_total, env_tx_total, new_spore_tiles


@njit(nogil=True, cache=True)
def _pathogen_contact_transmission_fast_tracked_numba(
    n_pairs: int,
    n_hosts: int,
    pair_src: np.ndarray,
    pair_dst: np.ndarray,
    pair_bonded: np.ndarray,
    rng_seed: np.uint64,
    p_mut_tx: float,
    beta_0: float,
    nu_50: float,
    sigma_i: float,
    nu_min: float,
    nu_max: float,
    colony_tx_mult: float,
    blob_alive: np.ndarray,
    blob_g_armor: np.ndarray,
    blob_mhc_a: np.ndarray,
    blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray,
    blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray,
    blob_inf_mineral: np.ndarray,
    strain_epitope: np.ndarray,
    strain_virulence: np.ndarray,
    strain_trans_contact: np.ndarray,
    update_refcounts: bool,
    strain_host_count: np.ndarray,
    out_mut_dst_idx: np.ndarray,
    out_mut_parent_strain: np.ndarray,
) -> Tuple[int, int]:
    """Bounds-checked zero-allocation contact transmission kernel with live host refcount tracking."""
    max_s = strain_virulence.shape[0]
    host_lim = blob_alive.shape[0]
    if n_hosts >= 0 and n_hosts < host_lim:
        host_lim = n_hosts
    n_tx = 0
    n_mut = 0
    max_mut = out_mut_dst_idx.shape[0]

    for k in range(n_pairs):
        src = int(pair_src[k])
        dst = int(pair_dst[k])
        if src < 0 or dst < 0 or src >= host_lim or dst >= host_lim or src == dst:
            continue
        if not blob_alive[src] or not blob_alive[dst]:
            continue
        sid = int(blob_inf_strain[src])
        if sid < 0 or sid >= max_s:
            continue
        if int(blob_inf_strain[dst]) >= 0:
            continue

        load_src = float(blob_inf_load[src])
        if load_src <= 0.01:
            continue
        t_contact = float(strain_trans_contact[sid])
        if t_contact <= 0.0:
            continue

        nu_s = float(strain_virulence[sid])
        beta_s = anderson_may_beta_numba(nu_s, beta_0, nu_50, nu_min, nu_max)
        armor = float(blob_g_armor[dst])
        if armor < 0.0:
            armor = 0.0
        elif armor > 1.0:
            armor = 1.0
        armor_mult = 1.0 - 0.55 * armor
        bond_mult = colony_tx_mult if pair_bonded[k] else 1.0

        aff = _mhc_affinity_indexed_numba(
            dst, sid, blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            strain_epitope, sigma_i,
        )
        resist_mult = 1.0 - 0.85 * aff
        if resist_mult < 0.05:
            resist_mult = 0.05

        p_tx = beta_s * t_contact * load_src * armor_mult * bond_mult * resist_mult
        if p_tx > 1.0:
            p_tx = 1.0

        if _sm64_hash_u01(rng_seed, k * 2) < p_tx:
            blob_inf_strain[dst] = np.int32(sid)
            blob_inf_load[dst] = np.float32(0.05)
            blob_inf_energy[dst] = 0.0
            blob_inf_mineral[dst] = 0.0
            if update_refcounts:
                strain_host_count[sid] += np.int32(1)
            n_tx += 1
            if p_mut_tx > 0.0 and _sm64_hash_u01(rng_seed, k * 2 + 1) < p_mut_tx and n_mut < max_mut:
                out_mut_dst_idx[n_mut] = np.int32(dst)
                out_mut_parent_strain[n_mut] = np.int32(sid)
                n_mut += 1

    return n_tx, n_mut


@njit(nogil=True, cache=True)
def pathogen_contact_transmission_fast_numba(
    n_pairs: int,
    pair_src: np.ndarray,
    pair_dst: np.ndarray,
    pair_bonded: np.ndarray,
    rng_seed: np.uint64,
    p_mut_tx: float,
    beta_0: float,
    nu_50: float,
    sigma_i: float,
    blob_alive: np.ndarray,
    blob_g_armor: np.ndarray,
    blob_mhc_a: np.ndarray,
    blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray,
    blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray,
    blob_inf_mineral: np.ndarray,
    strain_epitope: np.ndarray,
    strain_virulence: np.ndarray,
    strain_trans_contact: np.ndarray,
    out_mut_dst_idx: np.ndarray,
    out_mut_parent_strain: np.ndarray,
    colony_tx_mult: float = COLONY_TRANSMISSION_MULT,
    nu_min: float = NU_MIN,
    nu_max: float = NU_MAX,
    n_hosts: int = -1,
) -> Tuple[int, int]:
    """Zero-allocation bounds-checked contact transmission kernel using in-kernel SplitMix64 RNG."""
    return _pathogen_contact_transmission_fast_tracked_numba(
        n_pairs,
        n_hosts,
        pair_src,
        pair_dst,
        pair_bonded,
        rng_seed,
        p_mut_tx,
        beta_0,
        nu_50,
        sigma_i,
        nu_min,
        nu_max,
        colony_tx_mult,
        blob_alive,
        blob_g_armor,
        blob_mhc_a,
        blob_mhc_b,
        blob_imm_mem,
        blob_imm_mem_w,
        blob_inf_strain,
        blob_inf_load,
        blob_inf_energy,
        blob_inf_mineral,
        strain_epitope,
        strain_virulence,
        strain_trans_contact,
        False,
        _EMPTY_I32,
        out_mut_dst_idx,
        out_mut_parent_strain,
    )


# ---------------------------------------------------------------------------
# HostImmuneState: Standalone SoA Host Immune/Infection Buffer
# ---------------------------------------------------------------------------
class HostImmuneState:
    """
    Contiguous SoA buffer matching `BlobSoA`'s Pillar 4 host immune/infection layout.
    Can be used directly by `PathogenPool` in standalone tests or mirrored in `BlobSoA`.
    """

    def __init__(self, cap: int = 512, rng: Optional[np.random.Generator] = None) -> None:
        c = max(16, int(cap))
        self.capacity: int = c
        self.mhc_a = np.zeros((c, ANTIGEN_DIM), dtype=np.float32)
        self.mhc_b = np.zeros((c, ANTIGEN_DIM), dtype=np.float32)
        if rng is not None:
            self.mhc_a[:] = random_s5(rng, (c,))
            self.mhc_b[:] = random_s5(rng, (c,))
        else:
            self.mhc_a[:, 0] = np.float32(HYPERSPHERE_RADIUS)
            self.mhc_b[:, 1] = np.float32(HYPERSPHERE_RADIUS)
        self.imm_mem = np.zeros((c, IMMUNE_MEM_SLOTS, ANTIGEN_DIM), dtype=np.float32)
        self.imm_mem[:, :, 0] = np.float32(HYPERSPHERE_RADIUS)
        self.imm_mem_w = np.zeros((c, IMMUNE_MEM_SLOTS), dtype=np.float32)
        self.inf_strain = np.full(c, -1, dtype=np.int32)
        self.inf_load = np.zeros(c, dtype=np.float32)
        self.inf_energy = np.zeros(c, dtype=np.float64)    # blob-E
        self.inf_mineral = np.zeros(c, dtype=np.float64)   # M_std
        self.symb_strain = np.full(c, -1, dtype=np.int32)
        self.symb_strength = np.zeros(c, dtype=np.float32)
        self.symb_trait = np.zeros(c, dtype=np.int8)

    def ensure_capacity(self, needed: int, rng: Optional[np.random.Generator] = None) -> None:
        if needed <= self.capacity:
            return
        old = self.capacity
        new_cap = old
        while new_cap < needed:
            new_cap *= 2

        def _grow_arr(arr: np.ndarray, fill: Any = 0) -> np.ndarray:
            out = np.full((new_cap,) + arr.shape[1:], fill, dtype=arr.dtype)
            out[:old] = arr
            return out

        self.mhc_a = _grow_arr(self.mhc_a, 0.0)
        self.mhc_b = _grow_arr(self.mhc_b, 0.0)
        if rng is not None:
            self.mhc_a[old:] = random_s5(rng, (new_cap - old,))
            self.mhc_b[old:] = random_s5(rng, (new_cap - old,))
        else:
            self.mhc_a[old:, 0] = np.float32(HYPERSPHERE_RADIUS)
            self.mhc_b[old:, 1] = np.float32(HYPERSPHERE_RADIUS)
        self.imm_mem = _grow_arr(self.imm_mem, 0.0)
        self.imm_mem[old:, :, 0] = np.float32(HYPERSPHERE_RADIUS)
        self.imm_mem_w = _grow_arr(self.imm_mem_w, 0.0)
        self.inf_strain = _grow_arr(self.inf_strain, -1)
        self.inf_load = _grow_arr(self.inf_load, 0.0)
        self.inf_energy = _grow_arr(self.inf_energy, 0.0)
        self.inf_mineral = _grow_arr(self.inf_mineral, 0.0)
        self.symb_strain = _grow_arr(self.symb_strain, -1)
        self.symb_strength = _grow_arr(self.symb_strength, 0.0)
        self.symb_trait = _grow_arr(self.symb_trait, 0)
        self.capacity = new_cap

    def total_pathogen_energy_food(self, n: Optional[int] = None) -> float:
        lim = self.capacity if n is None else int(n)
        return float(np.sum(self.inf_energy[:lim], dtype=np.float64) / ENERGY_PER_FOOD) if lim > 0 else 0.0

    def total_pathogen_mineral(self, n: Optional[int] = None) -> float:
        lim = self.capacity if n is None else int(n)
        return float(np.sum(self.inf_mineral[:lim], dtype=np.float64)) if lim > 0 else 0.0


# ---------------------------------------------------------------------------
# PathogenPool: Bounded Co-Evolving Strain Registry + Environmental Spore Layer
# ---------------------------------------------------------------------------
class PathogenPool:
    """
    Compact vectorized strain registry (`MAX_STRAINS = 512`) & `60x80` environmental
    spore layer for Pillar 4 co-evolving pathogens, shape-space immunity, and
    vertical parasite -> mutualistic endosymbiont transitions.
    """

    def __init__(
        self,
        max_strains: int = MAX_STRAINS,
        ny: int = 60,
        nx: int = 80,
        beta_0: float = BETA_0,
        nu_50: float = NU_50,
        sigma_i: float = IMMUNE_SIGMA,
        host_cap: int = 0,
        rng: Optional[np.random.Generator] = None,
        *,
        hypersphere_radius: float = HYPERSPHERE_RADIUS,
        virulence_min: float = NU_MIN,
        virulence_max: float = NU_MAX,
        endosymbiont_nu_max: float = ENDOSYMB_NU_MAX,
        endosymbiont_vert_min: float = ENDOSYMB_VERT_MIN,
        immune_basal_e_cost: float = IMMUNE_BASAL_E_COEFF,
        immune_active_e_cost: float = IMMUNE_ACTIVE_E_COEFF,
        immune_active_m_cost_e_equiv: float = IMMUNE_ACTIVE_M_COEFF,
        clearance_rate: float = IMMUNE_CLEARANCE_RATE,
        colony_transmission_mult: float = COLONY_TRANSMISSION_MULT,
    ) -> None:
        self.max_strains: int = max(16, int(max_strains))
        self.ny: int = int(ny)
        self.nx: int = int(nx)
        self.beta_0: float = float(beta_0)
        self.nu_50: float = float(nu_50)
        self.sigma_i: float = float(sigma_i)
        self.hypersphere_radius: float = max(0.1, float(hypersphere_radius))
        self.virulence_min: float = max(1e-6, float(virulence_min))
        self.virulence_max: float = max(self.virulence_min, float(virulence_max))
        self.endosymbiont_nu_max: float = max(0.0, float(endosymbiont_nu_max))
        self.endosymbiont_vert_min: float = float(np.clip(endosymbiont_vert_min, 0.0, 1.0))
        self.immune_basal_e_cost: float = max(0.0, float(immune_basal_e_cost))
        self.immune_active_e_cost: float = max(0.0, float(immune_active_e_cost))
        self.immune_active_m_cost_e_equiv: float = max(0.0, float(immune_active_m_cost_e_equiv))
        self.clearance_rate: float = max(0.0, float(clearance_rate))
        self.colony_transmission_mult: float = max(0.0, float(colony_transmission_mult))
        self._next_uid: int = 1

        ms = self.max_strains
        # Strain genome arrays
        self.epitope = np.zeros((ms, ANTIGEN_DIM), dtype=np.float32)
        self.epitope[:, 0] = np.float32(self.hypersphere_radius)
        self.virulence = np.full(ms, float(np.clip(self.nu_50, self.virulence_min, self.virulence_max)), dtype=np.float32)
        self.trans_contact = np.full(ms, 0.50, dtype=np.float32)     # 3-route simplex[0]
        self.trans_env = np.full(ms, 0.35, dtype=np.float32)         # 3-route simplex[1]
        self.trans_vert = np.full(ms, 0.15, dtype=np.float32)        # 3-route simplex[2]
        self.trans_horiz = np.full(ms, 0.85, dtype=np.float32)       # contact + env == 1 - vert
        self.env_persistence = np.full(ms, 240.0, dtype=np.float32)  # [60, 900] ticks

        # Endosymbiont helper bridge (active ONLY when nu_s < 0.0008 & trans_vert > 0.45 by default)
        self.helper_trait = np.zeros(ms, dtype=np.int8)              # 0..4
        self.helper_strength = np.zeros(ms, dtype=np.float32)        # [0.0, 0.25]

        # Registry lifecycle bookkeeping (live refcounts across hosts, symbionts, spores & carcasses)
        self.active = np.zeros(ms, dtype=np.bool_)
        self.host_count = np.zeros(ms, dtype=np.int32)
        self.symb_host_count = np.zeros(ms, dtype=np.int32)
        self.env_spore_refcount = np.zeros(ms, dtype=np.int32)
        self.carcass_refcount = np.zeros(ms, dtype=np.int32)
        self._carcass_last_tick = np.zeros(ms, dtype=np.int64)
        self.parent_strain = np.full(ms, -1, dtype=np.int32)
        self.birth_tick = np.zeros(ms, dtype=np.int64)
        self.last_seen_tick = np.zeros(ms, dtype=np.int64)
        self.strain_uid = np.zeros(ms, dtype=np.int32)

        # 60x80 environmental / fecal-oral spore layer (non-energy infectivity cue)
        self.env_spore_load = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.env_spore_strain = np.full((self.ny, self.nx), -1, dtype=np.int32)
        self.env_spore_ttl = np.zeros((self.ny, self.nx), dtype=np.float32)
        self._active_spore_tiles: int = 0

        # Optional standalone per-blob host state
        self.hosts: Optional[HostImmuneState] = HostImmuneState(host_cap, rng=rng) if host_cap > 0 else None

        # Preallocated race-free per-blob scratch buffers (resized lazily)
        self._scratch_cap: int = 0
        self._out_det_e = np.empty(0, dtype=np.float64)
        self._out_diss_e = np.empty(0, dtype=np.float64)
        self._out_min_org = np.empty(0, dtype=np.float64)
        self._out_shed_l = np.empty(0, dtype=np.float32)
        self._out_shed_s = np.empty(0, dtype=np.int32)
        self._out_shed_ttl = np.empty(0, dtype=np.float32)
        self._out_tr = np.empty(0, dtype=np.int32)
        self._out_tc = np.empty(0, dtype=np.int32)
        self._out_cleared = np.empty(0, dtype=np.int8)
        self._out_symb_conv = np.empty(0, dtype=np.int8)
        self._out_old_strain = np.empty(0, dtype=np.int32)
        self._out_new_env_strain = np.empty(0, dtype=np.int32)
        self._mut_dst_buf = np.empty(64, dtype=np.int32)
        self._mut_parent_buf = np.empty(64, dtype=np.int32)

    @property
    def nu_s(self) -> np.ndarray:
        """Alias for `virulence` (`nu_s in [0.0001, 0.006]`)."""
        return self.virulence

    @property
    def route_simplex(self) -> np.ndarray:
        """Stacked `(max_strains, 3)` transmission simplex `[contact, env, vert]`."""
        return np.stack([self.trans_contact, self.trans_env, self.trans_vert], axis=1)

    @property
    def active_count(self) -> int:
        return int(np.sum(self.active))

    def _ensure_scratch(self, n: int) -> None:
        if n <= self._scratch_cap:
            return
        cap = max(256, self._scratch_cap * 2 if self._scratch_cap > 0 else 256)
        while cap < n:
            cap *= 2
        self._scratch_cap = cap
        self._out_det_e = np.empty(cap, dtype=np.float64)
        self._out_diss_e = np.empty(cap, dtype=np.float64)
        self._out_min_org = np.empty(cap, dtype=np.float64)
        self._out_shed_l = np.empty(cap, dtype=np.float32)
        self._out_shed_s = np.empty(cap, dtype=np.int32)
        self._out_shed_ttl = np.empty(cap, dtype=np.float32)
        self._out_tr = np.empty(cap, dtype=np.int32)
        self._out_tc = np.empty(cap, dtype=np.int32)
        self._out_cleared = np.empty(cap, dtype=np.int8)
        self._out_symb_conv = np.empty(cap, dtype=np.int8)
        self._out_old_strain = np.empty(cap, dtype=np.int32)
        self._out_new_env_strain = np.empty(cap, dtype=np.int32)

    def _ensure_mut_buf(self, needed: int) -> None:
        if len(self._mut_dst_buf) >= needed:
            return
        cap = max(64, len(self._mut_dst_buf) * 2)
        while cap < needed:
            cap *= 2
        self._mut_dst_buf = np.empty(cap, dtype=np.int32)
        self._mut_parent_buf = np.empty(cap, dtype=np.int32)

    def _allocate_slot(self, current_tick: int) -> int:
        """
        Find an inactive strain slot, or recycle the stalest completely unreferenced slot.
        Refuses to evict any slot actively referenced by live hosts, endosymbionts,
        environmental spores, or infectious carcasses (returns `-1` if saturated).
        """
        # Verify environmental spore presence directly from grid to avoid stale spore-ref eviction
        env_present = np.zeros(self.max_strains, dtype=np.bool_)
        if self._active_spore_tiles > 0:
            env_s = self.env_spore_strain[self.env_spore_strain >= 0]
            if len(env_s) > 0:
                env_present[env_s[env_s < self.max_strains]] = True

        unreferenced = (
            (self.host_count <= 0)
            & (self.symb_host_count <= 0)
            & (self.carcass_refcount <= 0)
            & (~env_present)
        )
        inactive = np.flatnonzero((~self.active) & unreferenced)
        if len(inactive) > 0:
            return int(inactive[0])

        extinct = np.flatnonzero(unreferenced)
        if len(extinct) > 0:
            return int(extinct[int(np.argmin(self.last_seen_tick[extinct]))])
        # Refuse to corrupt live hosts / endosymbionts / spores / carcasses by overwriting an active slot
        return -1

    def on_host_infected(self, strain_id: int, current_tick: int = 0) -> None:
        """Record a direct external host infection (e.g. carcass ingestion) so refcounts stay live."""
        sid = int(strain_id)
        if 0 <= sid < self.max_strains and self.active[sid]:
            self.host_count[sid] += np.int32(1)
            if current_tick > int(self.last_seen_tick[sid]):
                self.last_seen_tick[sid] = np.int64(current_tick)

    def register_strain(
        self,
        epitope: Optional[Iterable[float]] = None,
        *,
        virulence: float = 0.0012,
        trans_contact: float = 0.50,
        trans_env: float = 0.35,
        trans_vert: float = 0.15,
        env_persistence: float = 240.0,
        helper_trait: int = HELPER_NONE,
        helper_strength: float = 0.0,
        parent_strain: int = -1,
        current_tick: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """
        Register a new strain strictly normalized on S^5 (R=hypersphere_radius) and return its slot ID.
        Returns `-1` if all `max_strains` slots are actively referenced (refusing live slot corruption).
        """
        slot = self._allocate_slot(current_tick)
        if slot < 0:
            return -1
        rad = self.hypersphere_radius
        if epitope is not None:
            ep = normalize_s5(epitope, radius=rad)
        elif rng is not None:
            ep = random_s5(rng, radius=rad)
        else:
            ep = np.array([rad, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        nu = float(np.clip(virulence, self.virulence_min, self.virulence_max))
        tc, te, tv = normalize_route_simplex(trans_contact, trans_env, trans_vert)
        pers = float(np.clip(env_persistence, ENV_PERSIST_MIN, ENV_PERSIST_MAX))

        # Strictly enforce endosymbiont transition gate: nu_s < 0.0008 AND trans_vert > 0.45 (configurable)
        if nu < self.endosymbiont_nu_max and tv > self.endosymbiont_vert_min:
            ht = int(np.clip(helper_trait, HELPER_NONE, HELPER_THERMAL_BUFFER))
            hs = float(np.clip(helper_strength, 0.0, HELPER_STRENGTH_MAX)) if ht > HELPER_NONE else 0.0
        else:
            ht = HELPER_NONE
            hs = 0.0

        self.epitope[slot] = ep
        self.virulence[slot] = np.float32(nu)
        self.trans_contact[slot] = np.float32(tc)
        self.trans_env[slot] = np.float32(te)
        self.trans_vert[slot] = np.float32(tv)
        self.trans_horiz[slot] = np.float32(tc + te)
        self.env_persistence[slot] = np.float32(pers)
        self.helper_trait[slot] = np.int8(ht)
        self.helper_strength[slot] = np.float32(hs)
        self.active[slot] = True
        self.host_count[slot] = np.int32(0)
        self.symb_host_count[slot] = np.int32(0)
        self.env_spore_refcount[slot] = np.int32(0)
        self.carcass_refcount[slot] = np.int32(0)
        self._carcass_last_tick[slot] = np.int64(0)
        self.parent_strain[slot] = np.int32(parent_strain)
        self.birth_tick[slot] = np.int64(current_tick)
        self.last_seen_tick[slot] = np.int64(current_tick)
        self.strain_uid[slot] = np.int32(self._next_uid)
        self._next_uid += 1
        return slot

    def mutate_strain(
        self,
        parent_slot: int,
        rng: np.random.Generator,
        current_tick: int = 0,
        antigen_sigma: float = 0.22,
        virulence_sigma: float = 0.25,
        route_sigma: float = 0.12,
        helper_mut_prob: float = 0.18,
    ) -> int:
        """Spawn a mutated descendant strain on S^5 (checking the endosymbiont bridge gate)."""
        ps = int(parent_slot)
        if ps < 0 or ps >= self.max_strains or not self.active[ps]:
            return self.register_strain(rng=rng, current_tick=current_tick)

        ep_new = normalize_s5(
            self.epitope[ps] + rng.normal(0.0, antigen_sigma, size=ANTIGEN_DIM).astype(np.float32),
            radius=self.hypersphere_radius,
        )
        # Log-normal virulence drift clamped to [virulence_min, virulence_max]
        nu_new = float(
            np.clip(
                float(self.virulence[ps]) * math.exp(float(rng.normal(0.0, virulence_sigma))),
                self.virulence_min,
                self.virulence_max,
            )
        )
        tc, te, tv = normalize_route_simplex(
            float(self.trans_contact[ps]) + float(rng.normal(0.0, route_sigma)),
            float(self.trans_env[ps]) + float(rng.normal(0.0, route_sigma)),
            float(self.trans_vert[ps]) + float(rng.normal(0.0, route_sigma)),
        )
        pers_new = float(
            np.clip(float(self.env_persistence[ps]) * math.exp(float(rng.normal(0.0, 0.18))), ENV_PERSIST_MIN, ENV_PERSIST_MAX)
        )

        ht = int(self.helper_trait[ps])
        hs = float(self.helper_strength[ps])
        if nu_new < self.endosymbiont_nu_max and tv > self.endosymbiont_vert_min:
            if ht == HELPER_NONE and float(rng.random()) < helper_mut_prob:
                ht = int(rng.integers(HELPER_FLORA_DIGEST, HELPER_THERMAL_BUFFER + 1))
                hs = float(rng.uniform(0.04, 0.12))
            elif ht > HELPER_NONE:
                hs = float(np.clip(hs + float(rng.normal(0.0, 0.03)), 0.01, HELPER_STRENGTH_MAX))
        else:
            ht = HELPER_NONE
            hs = 0.0

        new_sid = self.register_strain(
            epitope=ep_new,
            virulence=nu_new,
            trans_contact=tc,
            trans_env=te,
            trans_vert=tv,
            env_persistence=pers_new,
            helper_trait=ht,
            helper_strength=hs,
            parent_strain=ps,
            current_tick=current_tick,
        )
        return new_sid if new_sid >= 0 else ps

    def can_become_endosymbiont(self, strain_id: int) -> bool:
        """Check Pillar 4 -> Pillar 7 mutualistic endosymbiont transition gate."""
        sid = int(strain_id)
        if sid < 0 or sid >= self.max_strains or not self.active[sid]:
            return False
        return bool(
            float(self.virulence[sid]) < self.endosymbiont_nu_max
            and float(self.trans_vert[sid]) > self.endosymbiont_vert_min
        )

    def compute_endosymbiont_bonuses(
        self,
        symb_strain: int,
        symb_strength: float,
    ) -> Tuple[float, float, float, float]:
        """
        Return `(flora_fungus_digest_bonus, mineral_recycle_bonus, toxin_detox_bonus, thermal_buffer_bonus)`
        for a host carrying mutualistic endosymbiont `symb_strain`.
        """
        sid = int(symb_strain)
        if sid < 0 or sid >= self.max_strains or not self.active[sid]:
            return (0.0, 0.0, 0.0, 0.0)
        if not self.can_become_endosymbiont(sid):
            return (0.0, 0.0, 0.0, 0.0)
        s = float(np.clip(symb_strength, 0.0, HELPER_STRENGTH_MAX))
        if s <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        ht = int(self.helper_trait[sid])
        if ht == HELPER_FLORA_DIGEST:
            return (s, 0.0, 0.0, 0.0)
        if ht == HELPER_MINERAL_RECYCLE:
            return (0.0, s, 0.0, 0.0)
        if ht == HELPER_TOXIN_DETOX:
            return (0.0, 0.0, s, 0.0)
        if ht == HELPER_THERMAL_BUFFER:
            return (0.0, 0.0, 0.0, s)
        return (0.0, 0.0, 0.0, 0.0)

    def compute_endosymbiont_bonuses_batch(
        self,
        n: int,
        blob_symb_strain: np.ndarray,
        blob_symb_strength: np.ndarray,
        *,
        blob_symb_trait: Optional[np.ndarray] = None,
        out_flora: Optional[np.ndarray] = None,
        out_mineral: Optional[np.ndarray] = None,
        out_detox: Optional[np.ndarray] = None,
        out_thermal: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fast vectorized helper-trait bonus lookup for `world.py` / `spatial.py` integration."""
        n_i = max(0, int(n))
        if out_flora is None or len(out_flora) < n_i:
            out_flora = np.zeros(n_i, dtype=np.float32)
        if out_mineral is None or len(out_mineral) < n_i:
            out_mineral = np.zeros(n_i, dtype=np.float32)
        if out_detox is None or len(out_detox) < n_i:
            out_detox = np.zeros(n_i, dtype=np.float32)
        if out_thermal is None or len(out_thermal) < n_i:
            out_thermal = np.zeros(n_i, dtype=np.float32)
        if n_i == 0:
            return out_flora[:0], out_mineral[:0], out_detox[:0], out_thermal[:0]
        has_trait = blob_symb_trait is not None
        _compute_endosymbiont_bonuses_batch_numba(
            n_i,
            blob_symb_strain,
            blob_symb_strength,
            has_trait,
            blob_symb_trait if has_trait else _EMPTY_I8,
            self.active,
            self.virulence,
            self.trans_vert,
            self.helper_trait,
            self.endosymbiont_nu_max,
            self.endosymbiont_vert_min,
            out_flora,
            out_mineral,
            out_detox,
            out_thermal,
        )
        return out_flora[:n_i], out_mineral[:n_i], out_detox[:n_i], out_thermal[:n_i]

    def vertical_transmission_on_birth(
        self,
        parent_inf_strain: int,
        parent_inf_load: float,
        parent_symb_strain: int,
        parent_symb_strength: float,
        rng: np.random.Generator,
        current_tick: int = 0,
        p_mut_vert: float = 0.05,
    ) -> Tuple[int, float, int, float]:
        """
        Resolve vertical pathogen & endosymbiont inheritance at birth.
        Returns `(child_inf_strain, child_inf_load, child_symb_strain, child_symb_strength)`.
        Zero conservation jump (child starts with `inf_energy=0.0, inf_mineral=0.0`).
        """
        child_inf_s = -1
        child_inf_l = 0.0
        child_symb_s = -1
        child_symb_str = 0.0

        # 1. Existing mutualistic endosymbiont vertical inheritance
        psymb = int(parent_symb_strain)
        if 0 <= psymb < self.max_strains and self.active[psymb] and self.can_become_endosymbiont(psymb):
            p_keep = max(0.85, float(self.trans_vert[psymb]))
            if float(rng.random()) < p_keep:
                child_symb_s = psymb
                child_symb_str = float(np.clip(parent_symb_strength, 0.0, HELPER_STRENGTH_MAX))

        # 2. Active pathogen vertical transmission (can also cross into endosymbiont bridge!)
        pinf = int(parent_inf_strain)
        if 0 <= pinf < self.max_strains and self.active[pinf] and float(parent_inf_load) > 0.01:
            tv = float(self.trans_vert[pinf])
            p_vert = tv * (0.40 + 0.60 * float(np.clip(parent_inf_load, 0.0, 1.0)))
            if float(rng.random()) < p_vert:
                tx_sid = (
                    self.mutate_strain(pinf, rng, current_tick=current_tick)
                    if float(rng.random()) < p_mut_vert
                    else pinf
                )
                if tx_sid < 0 or tx_sid >= self.max_strains:
                    tx_sid = pinf
                if (
                    child_symb_s < 0
                    and self.can_become_endosymbiont(tx_sid)
                    and int(self.helper_trait[tx_sid]) > HELPER_NONE
                    and float(self.helper_strength[tx_sid]) > 0.0
                ):
                    child_symb_s = tx_sid
                    child_symb_str = float(self.helper_strength[tx_sid])
                else:
                    child_inf_s = tx_sid
                    child_inf_l = INITIAL_INF_LOAD

        if 0 <= child_symb_s < self.max_strains:
            self.symb_host_count[child_symb_s] += np.int32(1)
            if current_tick > int(self.last_seen_tick[child_symb_s]):
                self.last_seen_tick[child_symb_s] = np.int64(current_tick)
        if 0 <= child_inf_s < self.max_strains:
            self.host_count[child_inf_s] += np.int32(1)
            if current_tick > int(self.last_seen_tick[child_inf_s]):
                self.last_seen_tick[child_inf_s] = np.int64(current_tick)

        return child_inf_s, child_inf_l, child_symb_s, child_symb_str

    def release_host_pathogen_on_death(
        self,
        inf_strain: int,
        inf_load: float,
        inf_energy_blob: float,
        inf_mineral: float,
        tile_row: int,
        tile_col: int,
        current_tick: int = 0,
    ) -> Tuple[float, float, int, int]:
        """
        Exact 1st-Law & Zero-Loss Mineral handoff when an infected host dies.
        Merges pathogen `(inf_energy / 44.0, inf_mineral)` cleanly into carcass
        (zero double counting in `energy_ledger()` / `mineral_ledger()`) and sheds
        environmental spores onto `(tile_row, tile_col)`.

        Returns `(carcass_extra_E_food, carcass_extra_M_std, carcass_infectious_strain, carcass_infectious_ttl)`.
        """
        extra_e_food = max(0.0, float(inf_energy_blob)) / ENERGY_PER_FOOD
        extra_m = max(0.0, float(inf_mineral))
        sid = int(inf_strain)
        if 0 <= sid < self.max_strains:
            if int(self.host_count[sid]) > 0:
                self.host_count[sid] -= np.int32(1)
        if 0 <= sid < self.max_strains and self.active[sid] and float(inf_load) > 0.02:
            ttl = int(round(float(self.env_persistence[sid])))
            r = max(0, min(self.ny - 1, int(tile_row)))
            c = max(0, min(self.nx - 1, int(tile_col)))
            shed = min(ENV_SPORE_MAX_LOAD, 0.35 + 0.65 * float(inf_load))
            prev_s = int(self.env_spore_strain[r, c])
            if prev_s == sid:
                self.env_spore_load[r, c] = np.float32(min(ENV_SPORE_MAX_LOAD, float(self.env_spore_load[r, c]) + shed))
            else:
                if prev_s < 0:
                    self._active_spore_tiles += 1
                self.env_spore_load[r, c] = np.float32(shed)
                self.env_spore_strain[r, c] = np.int32(sid)
            self.env_spore_ttl[r, c] = np.float32(float(ttl))
            self.carcass_refcount[sid] += np.int32(1)
            if current_tick > 0:
                self._carcass_last_tick[sid] = np.int64(current_tick)
                if current_tick > int(self.last_seen_tick[sid]):
                    self.last_seen_tick[sid] = np.int64(current_tick)
            return extra_e_food, extra_m, sid, ttl
        return extra_e_food, extra_m, -1, 0

    def deposit_env_spore(
        self,
        tile_row: int,
        tile_col: int,
        strain_id: int,
        load: float = 0.60,
        ttl: Optional[float] = None,
    ) -> None:
        """Deposit environmental spores onto `(tile_row, tile_col)` while maintaining `_active_spore_tiles`."""
        sid = int(strain_id)
        if sid < 0 or sid >= self.max_strains:
            return
        eff_load = min(ENV_SPORE_MAX_LOAD, max(0.0, float(load)))
        if eff_load <= 0.0:
            return
        eff_ttl = float(self.env_persistence[sid]) if ttl is None else float(ttl)
        if eff_ttl <= 0.0:
            return
        r = max(0, min(self.ny - 1, int(tile_row)))
        c = max(0, min(self.nx - 1, int(tile_col)))
        prev_s = int(self.env_spore_strain[r, c])
        if prev_s < 0:
            self._active_spore_tiles += 1
        if prev_s == sid:
            self.env_spore_load[r, c] = np.float32(min(ENV_SPORE_MAX_LOAD, float(self.env_spore_load[r, c]) + eff_load))
        else:
            self.env_spore_load[r, c] = np.float32(eff_load)
            self.env_spore_strain[r, c] = np.int32(sid)
        self.env_spore_ttl[r, c] = np.float32(eff_ttl)

    def sync_active_spore_tiles(self) -> int:
        """Recompute exact `_active_spore_tiles` if `env_spore_strain` was modified directly."""
        self._active_spore_tiles = int(np.count_nonzero(self.env_spore_strain >= 0))
        return self._active_spore_tiles

    @property
    def active_strain_count(self) -> int:
        """Number of currently active pathogen/symbiont strains in the registry."""
        return int(np.count_nonzero(self.active))

    def try_zoonotic_emergence(
        self,
        soil_detritus: np.ndarray,
        rng: np.random.Generator,
        current_tick: int = 0,
        daily_rate: float = ZOONOTIC_DAILY_RATE,
        ticks_per_day: int = 600,
        foul_threshold: float = 0.40,
    ) -> int:
        """
        Endemic zoonotic pathogen spillover (`~0.015 / day`, 3x boost when active_strains == 0)
        from foul detritus tiles. Deposits spores on a foul tile and returns new strain slot ID (or -1).
        """
        eff_rate = float(daily_rate)
        if self.active_strain_count == 0 and eff_rate > 0.0:
            eff_rate = min(0.25, eff_rate * 3.0)
        p_tick = eff_rate / max(1.0, float(ticks_per_day))
        if float(rng.random()) >= p_tick:
            return -1
        foul_ys, foul_xs = np.nonzero(soil_detritus >= foul_threshold)
        if len(foul_ys) == 0:
            return -1
        pick = int(rng.integers(0, len(foul_ys)))
        r = int(foul_ys[pick])
        c = int(foul_xs[pick])
        nu_lo = max(self.virulence_min, 0.0005)
        nu_hi = min(self.virulence_max, 0.0035)
        if nu_hi <= nu_lo:
            nu = nu_lo
        else:
            nu = float(np.exp(rng.uniform(math.log(nu_lo), math.log(nu_hi))))
        tc, te, tv = normalize_route_simplex(
            float(rng.uniform(0.25, 0.65)),
            float(rng.uniform(0.25, 0.65)),
            float(rng.uniform(0.05, 0.25)),
        )
        sid = self.register_strain(
            rng=rng,
            virulence=nu,
            trans_contact=tc,
            trans_env=te,
            trans_vert=tv,
            env_persistence=float(rng.uniform(120.0, 540.0)),
            current_tick=current_tick,
        )
        if sid < 0:
            return -1
        if int(self.env_spore_strain[r, c]) < 0:
            self._active_spore_tiles += 1
        self.env_spore_load[r, c] = np.float32(0.60)
        self.env_spore_strain[r, c] = np.int32(sid)
        self.env_spore_ttl[r, c] = self.env_persistence[sid]
        self.env_spore_refcount[sid] += np.int32(1)
        return sid

    def recount_hosts_and_gc(
        self,
        n: int,
        blob_alive: np.ndarray,
        blob_inf_strain: np.ndarray,
        blob_symb_strain: np.ndarray,
        current_tick: int,
        *,
        food_inf_strain: Optional[np.ndarray] = None,
        n_foods: Optional[int] = None,
    ) -> int:
        """
        Update exact strain refcounts across live hosts, endosymbionts, environmental spores,
        and infectious carcasses (`food_inf_strain`), and deactivate extinct unreferenced strains.
        """
        self.host_count.fill(0)
        self.symb_host_count.fill(0)
        self.env_spore_refcount.fill(0)
        if n > 0:
            alive_mask = blob_alive[:n]
            inf_s = blob_inf_strain[:n][alive_mask]
            valid_inf = inf_s[(inf_s >= 0) & (inf_s < self.max_strains)]
            if len(valid_inf) > 0:
                np.add.at(self.host_count, valid_inf, 1)
            symb_s = blob_symb_strain[:n][alive_mask]
            valid_symb = symb_s[(symb_s >= 0) & (symb_s < self.max_strains)]
            if len(valid_symb) > 0:
                np.add.at(self.symb_host_count, valid_symb, 1)

        env_s = self.env_spore_strain[self.env_spore_strain >= 0]
        self._active_spore_tiles = int(len(env_s))
        if len(env_s) > 0:
            valid_env = env_s[env_s < self.max_strains]
            if len(valid_env) > 0:
                np.add.at(self.env_spore_refcount, valid_env, 1)

        if food_inf_strain is not None:
            self.carcass_refcount.fill(0)
            nf = int(len(food_inf_strain)) if n_foods is None else max(0, min(int(n_foods), int(len(food_inf_strain))))
            if nf > 0:
                carc_s = food_inf_strain[:nf]
                valid_carc = carc_s[(carc_s >= 0) & (carc_s < self.max_strains)]
                if len(valid_carc) > 0:
                    np.add.at(self.carcass_refcount, valid_carc, 1)
        else:
            # Expire untracked carcass refcounts once past max carcass TTL (ENV_PERSIST_MAX=900 ticks)
            expired_carc = (self.carcass_refcount > 0) & (
                (np.int64(current_tick) - self._carcass_last_tick) > int(ENV_PERSIST_MAX)
            )
            self.carcass_refcount[expired_carc] = 0

        live_mask = (
            (self.host_count > 0)
            | (self.symb_host_count > 0)
            | (self.env_spore_refcount > 0)
            | (self.carcass_refcount > 0)
        )
        self.last_seen_tick[live_mask] = np.int64(current_tick)
        extinct = self.active & (~live_mask) & ((np.int64(current_tick) - self.last_seen_tick) > 600)
        self.active[extinct] = False
        return int(np.sum(self.active))

    def step_tick_fast(
        self,
        n: int,
        dt: int,
        tile_size: float,
        blob_alive: np.ndarray,
        blob_x: np.ndarray,
        blob_y: np.ndarray,
        blob_energy: np.ndarray,
        blob_mineral: np.ndarray,
        blob_g_imm: np.ndarray,
        blob_mhc_a: np.ndarray,
        blob_mhc_b: np.ndarray,
        blob_imm_mem: np.ndarray,
        blob_imm_mem_w: np.ndarray,
        blob_inf_strain: np.ndarray,
        blob_inf_load: np.ndarray,
        blob_inf_energy: np.ndarray,
        blob_inf_mineral: np.ndarray,
        blob_symb_strain: np.ndarray,
        blob_symb_strength: np.ndarray,
        soil_detritus: np.ndarray,
        soil_mineral_org: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        run_env_transmission: bool = True,
        blob_symb_trait: Optional[np.ndarray] = None,
    ) -> Tuple[float, int, int, int, int]:
        """
        Zero-allocation fused Pillar 4 tick (Opt #8, strict fastmath=False):
        1. Skips `step_env_spores_numba` in O(1) when `_active_spore_tiles == 0`.
        2. Runs ONE fused serial or parallel host + env_tx pass with in-kernel
           SplitMix64 RNG (zero `rng.random` array alloc!), updating `blob_symb_trait`
           when provided and tracking exact live refcounts.
        3. Updates `_active_spore_tiles` incrementally and returns post-shed tuple:
           `(diss_blob_e, cleared_count, symb_converted_count, env_infections, active_spore_tiles)`.
        """
        dt_i = max(1, int(dt))
        if self._active_spore_tiles > 0:
            active_spores = int(
                step_env_spores_numba(
                    dt_i,
                    self.env_spore_load,
                    self.env_spore_strain,
                    self.env_spore_ttl,
                    self.env_persistence,
                )
            )
        else:
            active_spores = 0

        diss_blob_e = 0.0
        cleared = 0
        symb_conv = 0
        env_tx = 0
        new_spore_tiles = 0

        if n > 0:
            self._ensure_scratch(n)
            ny, nx = soil_detritus.shape
            inv_ts = 1.0 / max(1e-6, float(tile_size))
            do_env_tx = bool(run_env_transmission and active_spores > 0 and rng is not None)
            rng_seed = _draw_rng_seed_u64(rng) if do_env_tx else np.uint64(0)
            has_symb_trait = blob_symb_trait is not None
            symb_trait_arr = blob_symb_trait if has_symb_trait else _EMPTY_I8

            if n < _FAST_STEP_PARALLEL_THRESHOLD:
                diss_blob_e, cleared, symb_conv, env_tx, new_spore_tiles = _step_hosts_env_and_scatter_serial(
                    n, dt_i, inv_ts, ny, nx,
                    float(ENERGY_PER_FOOD), self.beta_0, self.nu_50, self.sigma_i,
                    self.virulence_min, self.virulence_max, self.endosymbiont_nu_max, self.endosymbiont_vert_min,
                    self.immune_basal_e_cost, self.immune_active_e_cost, self.immune_active_m_cost_e_equiv,
                    self.clearance_rate, self.hypersphere_radius,
                    do_env_tx, rng_seed,
                    blob_alive, blob_x, blob_y, blob_energy, blob_mineral, blob_g_imm,
                    blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                    blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
                    blob_symb_strain, blob_symb_strength, has_symb_trait, symb_trait_arr,
                    soil_detritus, soil_mineral_org,
                    self.env_spore_load, self.env_spore_strain, self.env_spore_ttl,
                    self.epitope, self.virulence, self.trans_env, self.trans_vert,
                    self.env_persistence, self.helper_trait, self.helper_strength,
                    self.host_count, self.symb_host_count,
                    self._out_shed_l, self._out_shed_s, self._out_shed_ttl,
                    self._out_tr, self._out_tc,
                )
            else:
                env_tx = int(
                    _step_hosts_and_env_tx_parallel(
                        n, dt_i, inv_ts, ny, nx,
                        float(ENERGY_PER_FOOD), self.beta_0, self.nu_50, self.sigma_i,
                        self.virulence_min, self.virulence_max, self.endosymbiont_nu_max, self.endosymbiont_vert_min,
                        self.immune_basal_e_cost, self.immune_active_e_cost, self.immune_active_m_cost_e_equiv,
                        self.clearance_rate, self.hypersphere_radius,
                        do_env_tx, rng_seed,
                        blob_alive, blob_x, blob_y, blob_energy, blob_mineral, blob_g_imm,
                        blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
                        blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
                        blob_symb_strain, blob_symb_strength, has_symb_trait, symb_trait_arr,
                        self.env_spore_load, self.env_spore_strain,
                        self.epitope, self.virulence, self.trans_env, self.trans_vert,
                        self.env_persistence, self.helper_trait, self.helper_strength,
                        self._out_det_e, self._out_diss_e, self._out_min_org,
                        self._out_shed_l, self._out_shed_s, self._out_shed_ttl,
                        self._out_tr, self._out_tc, self._out_cleared, self._out_symb_conv,
                        self._out_old_strain, self._out_new_env_strain,
                    )
                )

                diss_blob_e, cleared, symb_conv, new_spore_tiles = _scatter_host_fluxes_serial_v2(
                    n,
                    self._out_det_e,
                    self._out_diss_e,
                    self._out_min_org,
                    self._out_shed_l,
                    self._out_shed_s,
                    self._out_shed_ttl,
                    self._out_tr,
                    self._out_tc,
                    self._out_cleared,
                    self._out_symb_conv,
                    self._out_old_strain,
                    self._out_new_env_strain,
                    soil_detritus,
                    soil_mineral_org,
                    self.env_spore_load,
                    self.env_spore_strain,
                    self.env_spore_ttl,
                    self.host_count,
                    self.symb_host_count,
                )

        self._active_spore_tiles = active_spores + int(new_spore_tiles)
        return float(diss_blob_e), int(cleared), int(symb_conv), int(env_tx), int(self._active_spore_tiles)

    def step_tick(
        self,
        n: int,
        dt: int,
        tile_size: float,
        blob_alive: np.ndarray,
        blob_x: np.ndarray,
        blob_y: np.ndarray,
        blob_energy: np.ndarray,
        blob_mineral: np.ndarray,
        blob_g_imm: np.ndarray,
        blob_mhc_a: np.ndarray,
        blob_mhc_b: np.ndarray,
        blob_imm_mem: np.ndarray,
        blob_imm_mem_w: np.ndarray,
        blob_inf_strain: np.ndarray,
        blob_inf_load: np.ndarray,
        blob_inf_energy: np.ndarray,
        blob_inf_mineral: np.ndarray,
        blob_symb_strain: np.ndarray,
        blob_symb_strength: np.ndarray,
        soil_detritus: np.ndarray,
        soil_mineral_org: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        run_env_transmission: bool = True,
        blob_symb_trait: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Execute one full Pillar 4 tick with exact dual conservation (delegating to `step_tick_fast`).

        Returns dict containing `dissipation_blob_e` (canonical v4/v5 E_blob, add directly to
        `DualConservationLedger.record_dissipation()`), `dissipation_food_e` (`= / 44.0`),
        `cleared_count`, `symb_converted_count`, `env_infections`, and `active_spore_tiles`.
        """
        diss_blob_e, cleared, symb_conv, env_tx, active_spores = self.step_tick_fast(
            n,
            dt,
            tile_size,
            blob_alive,
            blob_x,
            blob_y,
            blob_energy,
            blob_mineral,
            blob_g_imm,
            blob_mhc_a,
            blob_mhc_b,
            blob_imm_mem,
            blob_imm_mem_w,
            blob_inf_strain,
            blob_inf_load,
            blob_inf_energy,
            blob_inf_mineral,
            blob_symb_strain,
            blob_symb_strength,
            soil_detritus,
            soil_mineral_org,
            rng=rng,
            run_env_transmission=run_env_transmission,
            blob_symb_trait=blob_symb_trait,
        )
        return {
            "dissipation_blob_e": diss_blob_e,
            "dissipation_food_e": diss_blob_e / ENERGY_PER_FOOD,
            "cleared_count": cleared,
            "symb_converted_count": symb_conv,
            "env_infections": env_tx,
            "active_spore_tiles": active_spores,
        }

    def apply_contact_transmission(
        self,
        pair_src: np.ndarray,
        pair_dst: np.ndarray,
        pair_bonded: np.ndarray,
        blob_alive: np.ndarray,
        blob_g_armor: np.ndarray,
        blob_mhc_a: np.ndarray,
        blob_mhc_b: np.ndarray,
        blob_imm_mem: np.ndarray,
        blob_imm_mem_w: np.ndarray,
        blob_inf_strain: np.ndarray,
        blob_inf_load: np.ndarray,
        blob_inf_energy: np.ndarray,
        blob_inf_mineral: np.ndarray,
        rng: np.random.Generator,
        current_tick: int = 0,
        p_mut_tx: float = 0.04,
        n_blobs: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Run bounds-checked zero-alloc contact transmission kernel and apply antigenic drift mutations."""
        n_pairs = int(len(pair_src))
        if n_pairs == 0:
            return 0, 0
        self._ensure_mut_buf(n_pairs)
        mut_dst = self._mut_dst_buf
        mut_parent = self._mut_parent_buf
        n_hosts = int(len(blob_alive)) if n_blobs is None else min(int(n_blobs), int(len(blob_alive)))
        n_tx, n_mut = _pathogen_contact_transmission_fast_tracked_numba(
            n_pairs,
            n_hosts,
            pair_src,
            pair_dst,
            pair_bonded,
            _draw_rng_seed_u64(rng),
            float(p_mut_tx),
            self.beta_0,
            self.nu_50,
            self.sigma_i,
            self.virulence_min,
            self.virulence_max,
            self.colony_transmission_mult,
            blob_alive,
            blob_g_armor,
            blob_mhc_a,
            blob_mhc_b,
            blob_imm_mem,
            blob_imm_mem_w,
            blob_inf_strain,
            blob_inf_load,
            blob_inf_energy,
            blob_inf_mineral,
            self.epitope,
            self.virulence,
            self.trans_contact,
            True,
            self.host_count,
            mut_dst,
            mut_parent,
        )
        applied_mut = 0
        for k in range(n_mut):
            dst_i = int(mut_dst[k])
            ps = int(mut_parent[k])
            new_sid = self.mutate_strain(ps, rng, current_tick=current_tick)
            if 0 <= new_sid < self.max_strains and new_sid != ps:
                blob_inf_strain[dst_i] = np.int32(new_sid)
                if 0 <= ps < self.max_strains and int(self.host_count[ps]) > 0:
                    self.host_count[ps] -= np.int32(1)
                self.host_count[new_sid] += np.int32(1)
                self.last_seen_tick[new_sid] = np.int64(current_tick)
                applied_mut += 1
        return int(n_tx), int(applied_mut)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_scratch_cap"] = 0
        for key in (
            "_out_det_e", "_out_diss_e", "_out_min_org",
            "_out_shed_l", "_out_shed_s", "_out_shed_ttl",
            "_out_tr", "_out_tc", "_out_cleared", "_out_symb_conv",
            "_out_old_strain", "_out_new_env_strain",
            "_mut_dst_buf", "_mut_parent_buf",
        ):
            state[key] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        ms = int(getattr(self, "max_strains", MAX_STRAINS))
        # Backward-compatible defaults for older checkpoints
        self.hypersphere_radius = float(getattr(self, "hypersphere_radius", HYPERSPHERE_RADIUS))
        self.virulence_min = float(getattr(self, "virulence_min", NU_MIN))
        self.virulence_max = float(getattr(self, "virulence_max", NU_MAX))
        self.endosymbiont_nu_max = float(getattr(self, "endosymbiont_nu_max", ENDOSYMB_NU_MAX))
        self.endosymbiont_vert_min = float(getattr(self, "endosymbiont_vert_min", ENDOSYMB_VERT_MIN))
        self.immune_basal_e_cost = float(getattr(self, "immune_basal_e_cost", IMMUNE_BASAL_E_COEFF))
        self.immune_active_e_cost = float(getattr(self, "immune_active_e_cost", IMMUNE_ACTIVE_E_COEFF))
        self.immune_active_m_cost_e_equiv = float(getattr(self, "immune_active_m_cost_e_equiv", IMMUNE_ACTIVE_M_COEFF))
        self.clearance_rate = float(getattr(self, "clearance_rate", IMMUNE_CLEARANCE_RATE))
        self.colony_transmission_mult = float(getattr(self, "colony_transmission_mult", COLONY_TRANSMISSION_MULT))
        if not hasattr(self, "env_spore_refcount") or self.env_spore_refcount is None:
            self.env_spore_refcount = np.zeros(ms, dtype=np.int32)
        if not hasattr(self, "carcass_refcount") or self.carcass_refcount is None:
            self.carcass_refcount = np.zeros(ms, dtype=np.int32)
        if not hasattr(self, "_carcass_last_tick") or self._carcass_last_tick is None:
            self._carcass_last_tick = np.zeros(ms, dtype=np.int64)
        self._scratch_cap = 0
        self._out_det_e = np.empty(0, dtype=np.float64)
        self._out_diss_e = np.empty(0, dtype=np.float64)
        self._out_min_org = np.empty(0, dtype=np.float64)
        self._out_shed_l = np.empty(0, dtype=np.float32)
        self._out_shed_s = np.empty(0, dtype=np.int32)
        self._out_shed_ttl = np.empty(0, dtype=np.float32)
        self._out_tr = np.empty(0, dtype=np.int32)
        self._out_tc = np.empty(0, dtype=np.int32)
        self._out_cleared = np.empty(0, dtype=np.int8)
        self._out_symb_conv = np.empty(0, dtype=np.int8)
        self._out_old_strain = np.empty(0, dtype=np.int32)
        self._out_new_env_strain = np.empty(0, dtype=np.int32)
        self._mut_dst_buf = np.empty(64, dtype=np.int32)
        self._mut_parent_buf = np.empty(64, dtype=np.int32)
        self._active_spore_tiles = int(np.count_nonzero(self.env_spore_strain >= 0))


def step_pathogens_and_immunity_numba(
    n: int,
    dt: int,
    tile_size: float,
    blob_alive: np.ndarray,
    blob_x: np.ndarray,
    blob_y: np.ndarray,
    blob_energy: np.ndarray,
    blob_mineral: np.ndarray,
    blob_g_imm: np.ndarray,
    blob_mhc_a: np.ndarray,
    blob_mhc_b: np.ndarray,
    blob_imm_mem: np.ndarray,
    blob_imm_mem_w: np.ndarray,
    blob_inf_strain: np.ndarray,
    blob_inf_load: np.ndarray,
    blob_inf_energy: np.ndarray,
    blob_inf_mineral: np.ndarray,
    blob_symb_strain: np.ndarray,
    blob_symb_strength: np.ndarray,
    strain_epitope: np.ndarray,
    strain_virulence: np.ndarray,
    strain_trans_env: np.ndarray,
    strain_trans_vert: np.ndarray,
    strain_env_persistence: np.ndarray,
    strain_helper_trait: np.ndarray,
    strain_helper_strength: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    env_spore_load: np.ndarray,
    env_spore_strain: np.ndarray,
    env_spore_ttl: np.ndarray,
    out_det_e_food: Optional[np.ndarray] = None,
    out_diss_e_blob: Optional[np.ndarray] = None,
    out_min_org: Optional[np.ndarray] = None,
    out_shed_load: Optional[np.ndarray] = None,
    out_shed_strain: Optional[np.ndarray] = None,
    out_shed_ttl: Optional[np.ndarray] = None,
    out_tile_r: Optional[np.ndarray] = None,
    out_tile_c: Optional[np.ndarray] = None,
    out_cleared: Optional[np.ndarray] = None,
    out_symb_converted: Optional[np.ndarray] = None,
    *,
    blob_symb_trait: Optional[np.ndarray] = None,
    energy_per_food: float = ENERGY_PER_FOOD,
    beta_0: float = BETA_0,
    nu_50: float = NU_50,
    sigma_i: float = IMMUNE_SIGMA,
    nu_min: float = NU_MIN,
    nu_max: float = NU_MAX,
    endosymb_nu_max: float = ENDOSYMB_NU_MAX,
    endosymb_vert_min: float = ENDOSYMB_VERT_MIN,
    imm_basal_e_coeff: float = IMMUNE_BASAL_E_COEFF,
    imm_active_e_coeff: float = IMMUNE_ACTIVE_E_COEFF,
    imm_active_m_coeff: float = IMMUNE_ACTIVE_M_COEFF,
    clearance_rate: float = IMMUNE_CLEARANCE_RATE,
    radius: float = HYPERSPHERE_RADIUS,
) -> Tuple[float, int, int]:
    """
    Two-phase race-free host immunity & pathogen step with `if n < 128: serial` guard.
    Returns `(total_dissipation_blob_e, cleared_count, symb_converted_count)` where
    dissipation is natively in canonical v4/v5 `E_blob` units.
    """
    if n <= 0:
        return 0.0, 0, 0

    ny, nx = soil_detritus.shape
    inv_ts = 1.0 / max(1e-6, float(tile_size))
    has_symb_trait = blob_symb_trait is not None
    symb_trait_arr = blob_symb_trait if has_symb_trait else _EMPTY_I8

    if out_det_e_food is None or len(out_det_e_food) < n:
        out_det_e_food = np.empty(n, dtype=np.float64)
    if out_diss_e_blob is None or len(out_diss_e_blob) < n:
        out_diss_e_blob = np.empty(n, dtype=np.float64)
    if out_min_org is None or len(out_min_org) < n:
        out_min_org = np.empty(n, dtype=np.float64)
    if out_shed_load is None or len(out_shed_load) < n:
        out_shed_load = np.empty(n, dtype=np.float32)
    if out_shed_strain is None or len(out_shed_strain) < n:
        out_shed_strain = np.empty(n, dtype=np.int32)
    if out_shed_ttl is None or len(out_shed_ttl) < n:
        out_shed_ttl = np.empty(n, dtype=np.float32)
    if out_tile_r is None or len(out_tile_r) < n:
        out_tile_r = np.empty(n, dtype=np.int32)
    if out_tile_c is None or len(out_tile_c) < n:
        out_tile_c = np.empty(n, dtype=np.int32)
    if out_cleared is None or len(out_cleared) < n:
        out_cleared = np.empty(n, dtype=np.int8)
    if out_symb_converted is None or len(out_symb_converted) < n:
        out_symb_converted = np.empty(n, dtype=np.int8)

    if n < PARALLEL_GUARD_THRESHOLD:
        _step_hosts_serial(
            n, int(dt), inv_ts, ny, nx,
            float(energy_per_food), float(beta_0), float(nu_50), float(sigma_i),
            float(nu_min), float(nu_max), float(endosymb_nu_max), float(endosymb_vert_min),
            float(imm_basal_e_coeff), float(imm_active_e_coeff), float(imm_active_m_coeff),
            float(clearance_rate), float(radius),
            blob_alive, blob_x, blob_y, blob_energy, blob_mineral, blob_g_imm,
            blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            blob_symb_strain, blob_symb_strength, has_symb_trait, symb_trait_arr,
            strain_epitope, strain_virulence, strain_trans_env, strain_trans_vert,
            strain_env_persistence, strain_helper_trait, strain_helper_strength,
            out_det_e_food, out_diss_e_blob, out_min_org,
            out_shed_load, out_shed_strain, out_shed_ttl,
            out_tile_r, out_tile_c, out_cleared, out_symb_converted,
        )
    else:
        _step_hosts_parallel(
            n, int(dt), inv_ts, ny, nx,
            float(energy_per_food), float(beta_0), float(nu_50), float(sigma_i),
            float(nu_min), float(nu_max), float(endosymb_nu_max), float(endosymb_vert_min),
            float(imm_basal_e_coeff), float(imm_active_e_coeff), float(imm_active_m_coeff),
            float(clearance_rate), float(radius),
            blob_alive, blob_x, blob_y, blob_energy, blob_mineral, blob_g_imm,
            blob_mhc_a, blob_mhc_b, blob_imm_mem, blob_imm_mem_w,
            blob_inf_strain, blob_inf_load, blob_inf_energy, blob_inf_mineral,
            blob_symb_strain, blob_symb_strength, has_symb_trait, symb_trait_arr,
            strain_epitope, strain_virulence, strain_trans_env, strain_trans_vert,
            strain_env_persistence, strain_helper_trait, strain_helper_strength,
            out_det_e_food, out_diss_e_blob, out_min_org,
            out_shed_load, out_shed_strain, out_shed_ttl,
            out_tile_r, out_tile_c, out_cleared, out_symb_converted,
        )

    return _scatter_host_fluxes_serial(
        n,
        out_det_e_food,
        out_diss_e_blob,
        out_min_org,
        out_shed_load,
        out_shed_strain,
        out_shed_ttl,
        out_tile_r,
        out_tile_c,
        out_cleared,
        out_symb_converted,
        soil_detritus,
        soil_mineral_org,
        env_spore_load,
        env_spore_strain,
        env_spore_ttl,
    )


__all__ = [
    "ENERGY_PER_FOOD",
    "ANTIGEN_DIM",
    "HYPERSPHERE_RADIUS",
    "MAX_STRAINS",
    "IMMUNE_MEM_SLOTS",
    "NU_MIN",
    "NU_MAX",
    "NU_50",
    "BETA_0",
    "ENV_PERSIST_MIN",
    "ENV_PERSIST_MAX",
    "ENV_SPORE_MAX_LOAD",
    "ENDOSYMB_NU_MAX",
    "ENDOSYMB_VERT_MIN",
    "HELPER_STRENGTH_MAX",
    "ENDOSYMB_STIPEND_E_COEFF",
    "HELPER_NONE",
    "HELPER_FLORA_DIGEST",
    "HELPER_MINERAL_RECYCLE",
    "HELPER_TOXIN_DETOX",
    "HELPER_THERMAL_BUFFER",
    "HELPER_TRAIT_NAMES",
    "IMMUNE_SIGMA",
    "IMMUNE_BASAL_E_COEFF",
    "IMMUNE_ACTIVE_E_COEFF",
    "IMMUNE_ACTIVE_M_COEFF",
    "PATHOGEN_MINERAL_RATIO",
    "IMMUNE_CLEARANCE_RATE",
    "ARMOR_CONTACT_SHIELD",
    "COLONY_TRANSMISSION_MULT",
    "ZOONOTIC_DAILY_RATE",
    "normalize_s5",
    "random_s5",
    "normalize_route_simplex",
    "anderson_may_beta_numba",
    "endosymbiont_bonus_for_trait_numba",
    "hamilton_zuk_cue_numba",
    "hamilton_zuk_batch_numba",
    "mhc_affinity_numba",
    "mhc_affinity_batch_numba",
    "mhc_heterozygosity",
    "mhc_dissimilarity",
    "inherit_mhc_diploid",
    "step_env_spores_numba",
    "step_pathogens_and_immunity_numba",
    "pathogen_contact_transmission_numba",
    "pathogen_contact_transmission_fast_numba",
    "pathogen_env_transmission_numba",
    "HostImmuneState",
    "PathogenPool",
]
