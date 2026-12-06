"""Open-Ended Evolution v2 (Pillar 8): Century-Scale MODES, Coalescent Phylogeny,
Unbounded 64-Bit Bedau Class-3 Activity, and Operational MET / Red Queen Detectors.

The monitor *observes* a running ``SimulationWorld`` without mutating simulation physics.
Preserves full backward compatibility with v4 OEE telemetry keys, legacy ``__setstate__``,
and lazy ``@property archive`` while removing all finite-grid saturation ceilings and
eliminating O(T) memory/CPU growth over 100+ simulated years (36,500+ days).
"""

from __future__ import annotations

from collections import deque
import logging
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numba import njit

from ._json import dumps_bytes
from .neural import INPUT_DIM, OUTPUT_DIM, compute_batch_spectral_modularity_q

try:
    from .multicellular import compute_clonal_dol_metrics
except ImportError:  # pragma: no cover - defensive during bootstrap
    compute_clonal_dol_metrics = None  # type: ignore[assignment]

try:
    from .pathogens import HYPERSPHERE_RADIUS as _MHC_HYPERSPHERE_RADIUS
except ImportError:  # pragma: no cover - defensive during bootstrap
    _MHC_HYPERSPHERE_RADIUS = 1.6

_logger = logging.getLogger(__name__)

# Compact fixed-size Bloom filter constants for UnboundedBedauTracker (1.0 MB/side, ~0.11% FPR at 500k)
_BEDAU_BLOOM_BYTES: int = 1 << 20   # 1,048,576 bytes -> 8,388,608 bits (2^23)
_BEDAU_BLOOM_K: int = 5             # 5 Kirsch-Mitzenmacher probes from SplitMix64 key

_GENE_FIELDS = (
    "speed",
    "sense",
    "size",
    "drive_energy",
    "drive_pain",
    "drive_social",
    "plasticity_lr",
    "sigma_mut",
    "enz_flora",
    "enz_carrion",
    "enz_fungus",
)

# Fixed biophysical [lo, hi] bounds for the 11 genes + 6 log1p-compressed lifetime behavioral rates.
_SCALAR_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (0.45, 2.05),   # speed
    (0.45, 2.05),   # sense
    (0.55, 1.85),   # size
    (0.20, 3.00),   # drive_energy
    (0.20, 3.00),   # drive_pain
    (-1.00, 2.00),  # drive_social
    (0.10, 3.00),   # plasticity_lr
    (0.01, 0.25),   # sigma_mut
    (0.02, 0.96),   # enz_flora
    (0.02, 0.96),   # enz_carrion
    (0.02, 0.96),   # enz_fungus
    (0.00, 3.60),   # log1p(food_eaten_lifetime / age)
    (0.00, 2.20),   # log1p(distance_traveled / (age * 600))
    (0.00, 2.40),   # log1p(trophallaxis_count / age)
    (0.00, 2.40),   # log1p(bites_won / age)
    (0.00, 2.80),   # log1p((stashed + nests + mined) / age)
    (0.00, 1.80),   # log1p(children_count / age)
)
_N_SCALAR = len(_SCALAR_BOUNDS)
_POLICY_SCALE_SD = np.float32(0.65)
_POLICY_PROBE_REDUNDANCY = 6.0
_MILESTONE_LAG_DAYS = 5
_N_EPOCH_STRATA = 16
_LAG_WINDOW_DAYS = 45
_LAG_PER_DAY = 32
_SCALAR_PAIR_INDICES: Tuple[Tuple[int, int], ...] = (
    (0, 8),
    (1, 9),
    (2, 10),
    (0, 11),
    (1, 14),
    (2, 15),
    (6, 11),
    (8, 9),
    (8, 10),
    (9, 10),
    (0, 2),
    (1, 2),
    (3, 8),
    (4, 9),
    (5, 10),
)

# Spec §3.9 Persistence Filter Defaults: (age_days >= 15 and gen >= 3) or gen >= 8
DEFAULT_PERSIST_MIN_DAYS: int = 15
DEFAULT_PERSIST_MIN_GENS: int = 3
DEFAULT_PERSIST_ALT_GENS: int = 8

# SplitMix64 mixing constants for unbounded 64-bit phenotype/motif hashing
_MASK64 = (1 << 64) - 1
_SM64_A = 0x9E3779B97F4A7C15
_SM64_B = 0xBF58476D1CE4E5B9
_SM64_C = 0x94D049BB133111EB

_SM64_A_U64 = np.uint64(0x9E3779B97F4A7C15)
_SM64_B_U64 = np.uint64(0xBF58476D1CE4E5B9)
_SM64_C_U64 = np.uint64(0x94D049BB133111EB)
_SM64_SEED_U64 = np.uint64(0x243F6A8885A308D3)
_SCALAR_PAIR_ARR = np.asarray(_SCALAR_PAIR_INDICES, dtype=np.int32)
_EMPTY_F32_2D = np.zeros((1, 1), dtype=np.float32)
_EMPTY_F32_1D = np.zeros(1, dtype=np.float32)


def _mix64(x: int) -> int:
    z = (x + _SM64_A) & _MASK64
    z = ((z ^ (z >> 30)) * _SM64_B) & _MASK64
    z = ((z ^ (z >> 27)) * _SM64_C) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _hash_seq64(values: Sequence[int], seed: int = 0x243F6A8885A308D3) -> int:
    h = seed & _MASK64
    for v in values:
        h = _mix64(h ^ ((int(v) * _SM64_A) & _MASK64))
    return h


@njit(nogil=True, cache=True, inline="always")
def _mix64_u64(x: np.uint64) -> np.uint64:
    z = np.uint64(x + _SM64_A_U64)
    z = np.uint64((z ^ (z >> np.uint64(30))) * _SM64_B_U64)
    z = np.uint64((z ^ (z >> np.uint64(27))) * _SM64_C_U64)
    return np.uint64(z ^ (z >> np.uint64(31)))


@njit(nogil=True, cache=True, inline="always")
def _hash_step_i64(h: np.uint64, v: np.int64) -> np.uint64:
    return _mix64_u64(np.uint64(h ^ np.uint64(np.uint64(v) * _SM64_A_U64)))


@njit(nogil=True, cache=True, inline="always")
def _hash_step_u64(h: np.uint64, v: np.uint64) -> np.uint64:
    return _mix64_u64(np.uint64(h ^ np.uint64(v * _SM64_A_U64)))


@njit(nogil=True, cache=True, inline="always")
def _searchsorted_left_f32(arr: np.ndarray, val: np.float32) -> np.int32:
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return np.int32(lo)


@njit(nogil=True, cache=True)
def _extract_motifs_and_taxa_numba(
    Z_arr: np.ndarray,
    has_edges: bool,
    edges: np.ndarray,
    has_sub_edges: bool,
    sub_edges: np.ndarray,
    has_ext: bool,
    ext_arr: np.ndarray,
    want_taxa: bool,
    scalar_pairs: np.ndarray,
    n_scalar: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled bit-exact 64-bit SplitMix64 motif & taxon extractor (tags 11..14, 21..25).

    Strictly ``fastmath=False`` (exact integer uint64 & IEEE rint quantization) guaranteeing
    100% bit-identical hashes to the Python reference while eliminating ~131k Python calls/day.
    Returns ``(blob_hashes_u64, uniq_hashes_u64, uniq_counts_i32)``.
    """
    n_rows = Z_arr.shape[0]
    d_tot = Z_arr.shape[1]
    if n_rows <= 0 or d_tot <= 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.int32),
        )

    bins1 = np.empty((n_rows, d_tot), dtype=np.int32)
    bins2 = np.empty((n_rows, d_tot), dtype=np.int32)

    for i in range(n_rows):
        for j in range(d_tot):
            z = Z_arr[i, j]
            if has_edges:
                bins1[i, j] = _searchsorted_left_f32(edges[j], z)
            else:
                zc = np.float32(-4.0) if z < np.float32(-4.0) else (np.float32(4.0) if z > np.float32(4.0) else z)
                bins1[i, j] = np.int32(math.floor(float(zc) * 2.0))
            if has_sub_edges:
                bins2[i, j] = _searchsorted_left_f32(sub_edges, z)
            else:
                zc2 = np.float32(-4.0) if z < np.float32(-4.0) else (np.float32(4.0) if z > np.float32(4.0) else z)
                bins2[i, j] = np.int32(math.floor(float(zc2) * 3.0))

    # Count exact maximum emitted hashes and detect L1-histogram zero-sort fast path
    n_sp = 0
    for s in range(scalar_pairs.shape[0]):
        if scalar_pairs[s, 0] < d_tot and scalar_pairs[s, 1] < d_tot:
            n_sp += 1
    pol_dim = d_tot - n_scalar
    n_sc_pol = (n_scalar * 3) if pol_dim > 0 else 0
    n_pp = 0
    if pol_dim > 0:
        for t in range(24):
            jj = n_scalar + (t * 11) % pol_dim
            kk = n_scalar + (t * 11 + 5) % pol_dim
            if jj != kk:
                n_pp += 1

    b1_bins = (edges.shape[1] + 1) if has_edges else 0
    b2_bins = (sub_edges.shape[0] + 1) if has_sub_edges else 0
    pol_pairs_disjoint = (pol_dim <= 0) or (pol_dim >= 24 and (pol_dim % 11 != 0 or pol_dim >= 264))
    use_l1_hist = has_edges and has_sub_edges and (0 < b1_bins <= 32) and (0 < b2_bins <= 32) and pol_pairs_disjoint

    blob_hashes = np.empty(n_rows if (want_taxa and has_ext) else 0, dtype=np.uint64)

    if use_l1_hist:
        # Zero-sort O(1)-L1 histogram path for tags 11..14 (only sort the tiny 4*n_rows ext hashes!)
        max_z_out = (
            d_tot * b1_bins
            + (n_sp + n_sc_pol + n_pp) * (n_rows if n_rows < b2_bins * b2_bins else b2_bins * b2_bins)
        )
        max_ext_out = (n_rows * 4) if has_ext else 0
        out_h = np.empty(max_z_out + max_ext_out, dtype=np.uint64)
        out_c = np.empty(max_z_out + max_ext_out, dtype=np.int32)
        u = 0

        hist1 = np.zeros(32, dtype=np.int32)
        # Tag 11: Marginal 1D biophysical motifs
        h_t11 = _hash_step_i64(_SM64_SEED_U64, np.int64(11))
        for j in range(d_tot):
            for i in range(n_rows):
                hist1[bins1[i, j]] += 1
            h_t11_j = _hash_step_i64(h_t11, np.int64(j))
            for b in range(b1_bins):
                cnt_b = hist1[b]
                if cnt_b > 0:
                    out_h[u] = _hash_step_i64(h_t11_j, np.int64(b))
                    out_c[u] = cnt_b
                    u += 1
                    hist1[b] = 0

        # Reusable 2D L1 pair histogram (<= 32*32 = 1024 int32s = 4 KB) + touched list
        pair_hist = np.zeros(1024, dtype=np.int32)
        touched = np.empty(n_rows, dtype=np.int32)

        # Tag 12: Pairwise scalar-scalar motifs
        h_t12 = _hash_step_i64(_SM64_SEED_U64, np.int64(12))
        for s in range(scalar_pairs.shape[0]):
            ja = int(scalar_pairs[s, 0])
            jb = int(scalar_pairs[s, 1])
            if ja < d_tot and jb < d_tot:
                nt = 0
                for i in range(n_rows):
                    key = (bins2[i, ja] << 5) | bins2[i, jb]
                    if pair_hist[key] == 0:
                        touched[nt] = key
                        nt += 1
                    pair_hist[key] += 1
                h_p = _hash_step_i64(_hash_step_i64(h_t12, np.int64(ja)), np.int64(jb))
                for ti in range(nt):
                    key = touched[ti]
                    cnt_k = pair_hist[key]
                    pair_hist[key] = 0
                    pv = np.int64(key >> 5) * np.int64(1024) + np.int64(key & 31)
                    out_h[u] = _hash_step_i64(h_p, pv)
                    out_c[u] = cnt_k
                    u += 1

        # Tags 13 & 14: Scalar-policy and policy-policy syndrome motifs
        if pol_dim > 0:
            h_t13 = _hash_step_i64(_SM64_SEED_U64, np.int64(13))
            for j in range(n_scalar):
                h_13_j = _hash_step_i64(h_t13, np.int64(j))
                for o_idx in range(3):
                    off = 0 if o_idx == 0 else (4 if o_idx == 1 else 9)
                    k = n_scalar + (j * 7 + off) % pol_dim
                    nt = 0
                    for i in range(n_rows):
                        key = (bins2[i, j] << 5) | bins2[i, k]
                        if pair_hist[key] == 0:
                            touched[nt] = key
                            nt += 1
                        pair_hist[key] += 1
                    h_13_jk = _hash_step_i64(h_13_j, np.int64(k))
                    for ti in range(nt):
                        key = touched[ti]
                        cnt_k = pair_hist[key]
                        pair_hist[key] = 0
                        pv = np.int64(key >> 5) * np.int64(1024) + np.int64(key & 31)
                        out_h[u] = _hash_step_i64(h_13_jk, pv)
                        out_c[u] = cnt_k
                        u += 1

            h_t14 = _hash_step_i64(_SM64_SEED_U64, np.int64(14))
            for t in range(24):
                j = n_scalar + (t * 11) % pol_dim
                k = n_scalar + (t * 11 + 5) % pol_dim
                if j != k:
                    nt = 0
                    for i in range(n_rows):
                        key = (bins2[i, j] << 5) | bins2[i, k]
                        if pair_hist[key] == 0:
                            touched[nt] = key
                            nt += 1
                        pair_hist[key] += 1
                    h_14_jk = _hash_step_i64(_hash_step_i64(h_t14, np.int64(j)), np.int64(k))
                    for ti in range(nt):
                        key = touched[ti]
                        cnt_k = pair_hist[key]
                        pair_hist[key] = 0
                        pv = np.int64(key >> 5) * np.int64(1024) + np.int64(key & 31)
                        out_h[u] = _hash_step_i64(h_14_jk, pv)
                        out_c[u] = cnt_k
                        u += 1

        # Tags 21 & 22..25 (tiny 4*n_rows array -> sort takes < 0.03 ms!)
        if has_ext:
            ext_raw = np.empty(n_rows * 4, dtype=np.uint64)
            epos = 0
            h_t21 = _hash_step_i64(_SM64_SEED_U64, np.int64(21))
            h_t22 = _hash_step_i64(_SM64_SEED_U64, np.int64(22))
            h_t23 = _hash_step_i64(_SM64_SEED_U64, np.int64(23))
            h_t24 = _hash_step_i64(_SM64_SEED_U64, np.int64(24))
            h_t25 = _hash_step_i64(_SM64_SEED_U64, np.int64(25))

            for i in range(n_rows):
                ef_b = np.int64(np.rint(np.float64(ext_arr[i, 0]) * 16.0))
                ec_b = np.int64(np.rint(np.float64(ext_arr[i, 1]) * 16.0))
                em_b = np.int64(np.rint(np.float64(ext_arr[i, 2]) * 16.0))
                arm_b = np.int64(np.rint(np.float64(ext_arr[i, 3]) * 8.0))
                ven_b = np.int64(np.rint(np.float64(ext_arr[i, 4]) * 8.0))
                ins_b = np.int64(np.rint(np.float64(ext_arr[i, 5]) * 8.0))
                imm_b = np.int64(np.rint(np.float64(ext_arr[i, 6]) * 8.0))
                vasc_b = np.int64(np.rint(np.float64(ext_arr[i, 7]) * 8.0))
                topt_b = np.int64(np.rint(np.float64(ext_arr[i, 8]) * 0.5))
                sigt_b = np.int64(np.rint(np.float64(ext_arr[i, 9]) * 1.0))

                d0 = ext_arr[i, 10]
                d1 = ext_arr[i, 11]
                d2 = ext_arr[i, 12]
                d3 = ext_arr[i, 13]
                d_dot = np.float32(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
                if float(d_dot) > 1e-10:
                    dh = _SM64_SEED_U64
                    dh = _hash_step_i64(dh, np.int64(np.rint(np.float64(d0) * 4.0)))
                    dh = _hash_step_i64(dh, np.int64(np.rint(np.float64(d1) * 4.0)))
                    dh = _hash_step_i64(dh, np.int64(np.rint(np.float64(d2) * 4.0)))
                    detox_sig = _hash_step_i64(dh, np.int64(np.rint(np.float64(d3) * 4.0)))
                else:
                    detox_sig = np.uint64(0)

                m0 = ext_arr[i, 14]
                m1 = ext_arr[i, 15]
                m2 = ext_arr[i, 16]
                m3 = ext_arr[i, 17]
                m4 = ext_arr[i, 18]
                m5 = ext_arr[i, 19]
                m_dot = np.float32(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5)
                if float(m_dot) > 1e-10:
                    mh = _SM64_SEED_U64
                    mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m0) * 3.0)))
                    mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m1) * 3.0)))
                    mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m2) * 3.0)))
                    mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m3) * 3.0)))
                    mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m4) * 3.0)))
                    mhc_sig = _hash_step_i64(mh, np.int64(np.rint(np.float64(m5) * 3.0)))
                else:
                    mhc_sig = np.uint64(0)

                h_val = float(ext_arr[i, 20])
                s_val = float(ext_arr[i, 21])
                r_val = float(ext_arr[i, 22])
                h_tier = np.int64(int(h_val if h_val > 0.0 else 0.0) // 4)
                s_tier = np.int64(int(s_val if s_val > 0.0 else 0.0) // 64)
                r_tier = np.int64(int(r_val if r_val > 0.0 else 0.0) // 2)
                col_i = int(np.rint(np.float64(ext_arr[i, 23])))
                if col_i < 1:
                    col_i = 1
                col_tier = np.int64(int(math.log2(float(col_i))))
                epi_role = np.int64(np.rint(np.float64(ext_arr[i, 24])))
                has_symb = np.int64(1 if float(ext_arr[i, 25]) >= 0.5 else 0)

                if want_taxa:
                    ht = _hash_step_i64(h_t21, np.int64(bins1[i, 0]))
                    ht = _hash_step_i64(ht, np.int64(bins1[i, 1]))
                    ht = _hash_step_i64(ht, np.int64(bins1[i, 2]))
                    ht = _hash_step_i64(ht, ef_b)
                    ht = _hash_step_i64(ht, ec_b)
                    ht = _hash_step_i64(ht, em_b)
                    ht = _hash_step_i64(ht, arm_b)
                    ht = _hash_step_i64(ht, ven_b)
                    ht = _hash_step_i64(ht, ins_b)
                    ht = _hash_step_i64(ht, imm_b)
                    ht = _hash_step_i64(ht, vasc_b)
                    ht = _hash_step_i64(ht, topt_b)
                    ht = _hash_step_u64(ht, detox_sig)
                    ht = _hash_step_u64(ht, mhc_sig)
                    ht = _hash_step_i64(ht, h_tier)
                    ht = _hash_step_i64(ht, r_tier)
                    ht = _hash_step_i64(ht, col_tier)
                    ht = _hash_step_i64(ht, epi_role)
                    blob_hashes[i] = _hash_step_i64(ht, has_symb)

                ho = _hash_step_i64(h_t22, arm_b)
                ho = _hash_step_i64(ho, ven_b)
                ho = _hash_step_i64(ho, ins_b)
                ho = _hash_step_i64(ho, imm_b)
                ho = _hash_step_i64(ho, vasc_b)
                ho = _hash_step_i64(ho, topt_b)
                h_organ = _hash_step_i64(ho, sigt_b)

                hc = _hash_step_u64(h_t23, detox_sig)
                hc = _hash_step_u64(hc, mhc_sig)
                hc = _hash_step_i64(hc, ef_b)
                hc = _hash_step_i64(hc, ec_b)
                h_chem = _hash_step_i64(hc, em_b)

                hg = _hash_step_i64(h_t24, h_tier)
                hg = _hash_step_i64(hg, s_tier)
                hg = _hash_step_i64(hg, r_tier)
                hg = _hash_step_i64(hg, col_tier)
                hg = _hash_step_i64(hg, epi_role)
                h_cog = _hash_step_i64(hg, has_symb)

                hcb = _hash_step_u64(h_t25, h_organ)
                hcb = _hash_step_u64(hcb, h_chem)
                h_combo = _hash_step_u64(hcb, h_cog)

                ext_raw[epos] = h_organ
                ext_raw[epos + 1] = h_chem
                ext_raw[epos + 2] = h_cog
                ext_raw[epos + 3] = h_combo
                epos += 4

            ext_raw.sort()
            if epos > 0:
                cur = ext_raw[0]
                cnt_e = 1
                for k in range(1, epos):
                    v = ext_raw[k]
                    if v == cur:
                        cnt_e += 1
                    else:
                        out_h[u] = cur
                        out_c[u] = np.int32(cnt_e)
                        u += 1
                        cur = v
                        cnt_e = 1
                out_h[u] = cur
                out_c[u] = np.int32(cnt_e)
                u += 1

        return blob_hashes, out_h[:u], out_c[:u]

    n_ext_tags = 4 if has_ext else 0
    per_row = d_tot + n_sp + n_sc_pol + n_pp + n_ext_tags
    raw = np.empty(n_rows * per_row, dtype=np.uint64)
    pos = 0

    # Tag 11: Marginal 1D biophysical motifs
    h_t11 = _hash_step_i64(_SM64_SEED_U64, np.int64(11))
    for j in range(d_tot):
        h_t11_j = _hash_step_i64(h_t11, np.int64(j))
        for i in range(n_rows):
            raw[pos] = _hash_step_i64(h_t11_j, np.int64(bins1[i, j]))
            pos += 1

    # Tag 12: Pairwise scalar-scalar motifs
    h_t12 = _hash_step_i64(_SM64_SEED_U64, np.int64(12))
    for s in range(scalar_pairs.shape[0]):
        ja = int(scalar_pairs[s, 0])
        jb = int(scalar_pairs[s, 1])
        if ja < d_tot and jb < d_tot:
            h_p = _hash_step_i64(_hash_step_i64(h_t12, np.int64(ja)), np.int64(jb))
            for i in range(n_rows):
                pv = np.int64(bins2[i, ja]) * np.int64(1024) + np.int64(bins2[i, jb])
                raw[pos] = _hash_step_i64(h_p, pv)
                pos += 1

    # Tags 13 & 14: Scalar-policy and policy-policy syndrome motifs
    if pol_dim > 0:
        h_t13 = _hash_step_i64(_SM64_SEED_U64, np.int64(13))
        for j in range(n_scalar):
            h_13_j = _hash_step_i64(h_t13, np.int64(j))
            for o_idx in range(3):
                off = 0 if o_idx == 0 else (4 if o_idx == 1 else 9)
                k = n_scalar + (j * 7 + off) % pol_dim
                h_13_jk = _hash_step_i64(h_13_j, np.int64(k))
                for i in range(n_rows):
                    pv = np.int64(bins2[i, j]) * np.int64(1024) + np.int64(bins2[i, k])
                    raw[pos] = _hash_step_i64(h_13_jk, pv)
                    pos += 1

        h_t14 = _hash_step_i64(_SM64_SEED_U64, np.int64(14))
        for t in range(24):
            j = n_scalar + (t * 11) % pol_dim
            k = n_scalar + (t * 11 + 5) % pol_dim
            if j != k:
                h_14_jk = _hash_step_i64(_hash_step_i64(h_t14, np.int64(j)), np.int64(k))
                for i in range(n_rows):
                    pv = np.int64(bins2[i, j]) * np.int64(1024) + np.int64(bins2[i, k])
                    raw[pos] = _hash_step_i64(h_14_jk, pv)
                    pos += 1

    # Tags 21 (taxa) & 22..25 (P1-P7 extended motifs) — general fallback path
    if has_ext:
        h_t21 = _hash_step_i64(_SM64_SEED_U64, np.int64(21))
        h_t22 = _hash_step_i64(_SM64_SEED_U64, np.int64(22))
        h_t23 = _hash_step_i64(_SM64_SEED_U64, np.int64(23))
        h_t24 = _hash_step_i64(_SM64_SEED_U64, np.int64(24))
        h_t25 = _hash_step_i64(_SM64_SEED_U64, np.int64(25))

        for i in range(n_rows):
            ef_b = np.int64(np.rint(np.float64(ext_arr[i, 0]) * 16.0))
            ec_b = np.int64(np.rint(np.float64(ext_arr[i, 1]) * 16.0))
            em_b = np.int64(np.rint(np.float64(ext_arr[i, 2]) * 16.0))
            arm_b = np.int64(np.rint(np.float64(ext_arr[i, 3]) * 8.0))
            ven_b = np.int64(np.rint(np.float64(ext_arr[i, 4]) * 8.0))
            ins_b = np.int64(np.rint(np.float64(ext_arr[i, 5]) * 8.0))
            imm_b = np.int64(np.rint(np.float64(ext_arr[i, 6]) * 8.0))
            vasc_b = np.int64(np.rint(np.float64(ext_arr[i, 7]) * 8.0))
            topt_b = np.int64(np.rint(np.float64(ext_arr[i, 8]) * 0.5))
            sigt_b = np.int64(np.rint(np.float64(ext_arr[i, 9]) * 1.0))

            d0 = ext_arr[i, 10]
            d1 = ext_arr[i, 11]
            d2 = ext_arr[i, 12]
            d3 = ext_arr[i, 13]
            d_dot = np.float32(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
            if float(d_dot) > 1e-10:
                dh = _SM64_SEED_U64
                dh = _hash_step_i64(dh, np.int64(np.rint(np.float64(d0) * 4.0)))
                dh = _hash_step_i64(dh, np.int64(np.rint(np.float64(d1) * 4.0)))
                dh = _hash_step_i64(dh, np.int64(np.rint(np.float64(d2) * 4.0)))
                detox_sig = _hash_step_i64(dh, np.int64(np.rint(np.float64(d3) * 4.0)))
            else:
                detox_sig = np.uint64(0)

            m0 = ext_arr[i, 14]
            m1 = ext_arr[i, 15]
            m2 = ext_arr[i, 16]
            m3 = ext_arr[i, 17]
            m4 = ext_arr[i, 18]
            m5 = ext_arr[i, 19]
            m_dot = np.float32(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5)
            if float(m_dot) > 1e-10:
                mh = _SM64_SEED_U64
                mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m0) * 3.0)))
                mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m1) * 3.0)))
                mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m2) * 3.0)))
                mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m3) * 3.0)))
                mh = _hash_step_i64(mh, np.int64(np.rint(np.float64(m4) * 3.0)))
                mhc_sig = _hash_step_i64(mh, np.int64(np.rint(np.float64(m5) * 3.0)))
            else:
                mhc_sig = np.uint64(0)

            h_val = float(ext_arr[i, 20])
            s_val = float(ext_arr[i, 21])
            r_val = float(ext_arr[i, 22])
            h_tier = np.int64(int(h_val if h_val > 0.0 else 0.0) // 4)
            s_tier = np.int64(int(s_val if s_val > 0.0 else 0.0) // 64)
            r_tier = np.int64(int(r_val if r_val > 0.0 else 0.0) // 2)
            col_i = int(np.rint(np.float64(ext_arr[i, 23])))
            if col_i < 1:
                col_i = 1
            col_tier = np.int64(int(math.log2(float(col_i))))
            epi_role = np.int64(np.rint(np.float64(ext_arr[i, 24])))
            has_symb = np.int64(1 if float(ext_arr[i, 25]) >= 0.5 else 0)

            if want_taxa:
                ht = _hash_step_i64(h_t21, np.int64(bins1[i, 0]))
                ht = _hash_step_i64(ht, np.int64(bins1[i, 1]))
                ht = _hash_step_i64(ht, np.int64(bins1[i, 2]))
                ht = _hash_step_i64(ht, ef_b)
                ht = _hash_step_i64(ht, ec_b)
                ht = _hash_step_i64(ht, em_b)
                ht = _hash_step_i64(ht, arm_b)
                ht = _hash_step_i64(ht, ven_b)
                ht = _hash_step_i64(ht, ins_b)
                ht = _hash_step_i64(ht, imm_b)
                ht = _hash_step_i64(ht, vasc_b)
                ht = _hash_step_i64(ht, topt_b)
                ht = _hash_step_u64(ht, detox_sig)
                ht = _hash_step_u64(ht, mhc_sig)
                ht = _hash_step_i64(ht, h_tier)
                ht = _hash_step_i64(ht, r_tier)
                ht = _hash_step_i64(ht, col_tier)
                ht = _hash_step_i64(ht, epi_role)
                blob_hashes[i] = _hash_step_i64(ht, has_symb)

            ho = _hash_step_i64(h_t22, arm_b)
            ho = _hash_step_i64(ho, ven_b)
            ho = _hash_step_i64(ho, ins_b)
            ho = _hash_step_i64(ho, imm_b)
            ho = _hash_step_i64(ho, vasc_b)
            ho = _hash_step_i64(ho, topt_b)
            h_organ = _hash_step_i64(ho, sigt_b)

            hc = _hash_step_u64(h_t23, detox_sig)
            hc = _hash_step_u64(hc, mhc_sig)
            hc = _hash_step_i64(hc, ef_b)
            hc = _hash_step_i64(hc, ec_b)
            h_chem = _hash_step_i64(hc, em_b)

            hg = _hash_step_i64(h_t24, h_tier)
            hg = _hash_step_i64(hg, s_tier)
            hg = _hash_step_i64(hg, r_tier)
            hg = _hash_step_i64(hg, col_tier)
            hg = _hash_step_i64(hg, epi_role)
            h_cog = _hash_step_i64(hg, has_symb)

            hcb = _hash_step_u64(h_t25, h_organ)
            hcb = _hash_step_u64(hcb, h_chem)
            h_combo = _hash_step_u64(hcb, h_cog)

            raw[pos] = h_organ
            raw[pos + 1] = h_chem
            raw[pos + 2] = h_cog
            raw[pos + 3] = h_combo
            pos += 4

    # In-place sort + linear run-length compression (replaces ~150 np.unique calls + dict builds)
    raw_view = raw[:pos]
    raw_view.sort()
    uniq_h = np.empty(pos, dtype=np.uint64)
    uniq_c = np.empty(pos, dtype=np.int32)
    u = 0
    if pos > 0:
        cur = raw_view[0]
        cnt = 1
        for k in range(1, pos):
            v = raw_view[k]
            if v == cur:
                cnt += 1
            else:
                uniq_h[u] = cur
                uniq_c[u] = np.int32(cnt)
                u += 1
                cur = v
                cnt = 1
        uniq_h[u] = cur
        uniq_c[u] = np.int32(cnt)
        u += 1

    return blob_hashes, uniq_h[:u], uniq_c[:u]


def _act(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "relu":
        return np.maximum(np.float32(0.0), x)
    if kind == "gelu":
        return np.float32(0.5) * x * (
            np.float32(1.0)
            + np.tanh(np.float32(0.7978845608) * (x + np.float32(0.044715) * x * x * x))
        )
    if kind == "silu":
        return x / (np.float32(1.0) + np.exp(-np.clip(x, np.float32(-30.0), np.float32(30.0))))
    return np.tanh(x)


def _get_mem_alphas(brain: Any, rec_dim: int) -> np.ndarray:
    for attr in ("rec_decay", "_mem_alphas"):
        alphas = getattr(brain, attr, None)
        if alphas is not None:
            arr = np.asarray(alphas, dtype=np.float32).ravel()
            if arr.shape[0] == rec_dim:
                return arr
    return np.linspace(0.06, 0.50, rec_dim, dtype=np.float32)


def _infer_guild_name(genes: Any) -> str:
    guild_fn = getattr(genes, "guild_name", None)
    if callable(guild_fn):
        return str(guild_fn())
    ef = float(getattr(genes, "enz_flora", 0.42))
    ec = float(getattr(genes, "enz_carrion", 0.29))
    em = float(getattr(genes, "enz_fungus", 0.29))
    if ef >= 0.50 and ef >= ec and ef >= em:
        return "herbivore"
    if ec >= 0.48 and ec >= ef and ec >= em:
        return "scavenger"
    if em >= 0.50 and em >= ef and em >= ec:
        return "saprophyte"
    return "generalist"


@njit(nogil=True, cache=True)
def _bloom_test_and_add_batch_numba(
    hashes: np.ndarray,
    counts: np.ndarray,
    min_count: int,
    bits: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Filter `counts >= min_count`, test-and-set 5 Kirsch-Mitzenmacher bits in `bits`, return `(kept, n_new)`."""
    n = hashes.shape[0]
    kept = np.empty(n, dtype=np.uint64)
    n_kept = 0
    n_new = 0
    n_bits = np.uint64(bits.shape[0]) << np.uint64(3)
    bit_mask = n_bits - np.uint64(1)
    is_pow2 = (n_bits & bit_mask) == np.uint64(0)
    for i in range(n):
        if int(counts[i]) < min_count:
            continue
        key = np.uint64(hashes[i])
        kept[n_kept] = key
        n_kept += 1
        h1 = _mix64_u64(key)
        h2 = _mix64_u64(h1) | np.uint64(1)
        seen = True
        for r in range(5):
            raw_idx = np.uint64(h1 + np.uint64(r) * h2)
            bidx = (raw_idx & bit_mask) if is_pow2 else (raw_idx % n_bits)
            byte_i = int(bidx >> np.uint64(3))
            mask_b = np.uint8(1 << int(bidx & np.uint64(7)))
            if (bits[byte_i] & mask_b) == 0:
                seen = False
                bits[byte_i] = bits[byte_i] | mask_b
        if not seen:
            n_new += 1
    return kept[:n_kept], n_new


def _infer_brain_io_dims(brain: Any, in_dim: int, out_dim: int) -> Tuple[int, int, int]:
    """Infer `(base_in, base_out, rec_dim)` cleanly for both v5 (48x16+R) and legacy (32x12+R) brains."""
    rec_raw = getattr(brain, "recurrent_dim", None)
    if rec_raw is None:
        cfg = getattr(brain, "config", None)
        rec_raw = getattr(cfg, "recurrent_dim", None) if cfg is not None else None
    if rec_raw is not None:
        rec_dim = max(0, min(int(rec_raw), in_dim, out_dim))
    else:
        rec_dim = max(0, min(in_dim - INPUT_DIM, out_dim - OUTPUT_DIM))
    base_in = max(0, in_dim - rec_dim)
    base_out = max(0, out_dim - rec_dim)
    return base_in, base_out, rec_dim


def _probe_brain_weights(
    ws: Sequence[np.ndarray],
    bs: Sequence[np.ndarray],
    probes: np.ndarray,
    kind: str,
    mem_alphas: Optional[np.ndarray],
    node_masks: Optional[Sequence[np.ndarray]] = None,
    rec_mask: Optional[np.ndarray] = None,
    rec_dim_override: Optional[int] = None,
) -> np.ndarray:
    in_dim = ws[0].shape[0]
    out_dim = ws[-1].shape[1]
    n_p = probes.shape[0]
    if rec_dim_override is not None:
        rec_dim = max(0, min(int(rec_dim_override), in_dim, out_dim))
    else:
        rec_dim = max(0, min(in_dim - INPUT_DIM, out_dim - OUTPUT_DIM))
    base_in = max(0, in_dim - rec_dim)
    base_out = max(0, out_dim - rec_dim)
    take = min(probes.shape[1], INPUT_DIM, base_in)
    n_steps = 3 if rec_dim > 0 else 1

    h = np.zeros((n_p, rec_dim), dtype=np.float32) if rec_dim > 0 else None
    alphas_row = (
        mem_alphas[None, :rec_dim]
        if (rec_dim > 0 and mem_alphas is not None and mem_alphas.shape[0] >= rec_dim)
        else (np.linspace(0.06, 0.50, rec_dim, dtype=np.float32)[None, :] if rec_dim > 0 else None)
    )
    rm_row = (
        np.asarray(rec_mask, dtype=np.float32).ravel()[None, :rec_dim]
        if (rec_dim > 0 and rec_mask is not None)
        else None
    )
    out = np.zeros((n_p, out_dim), dtype=np.float32)
    n_layers = len(ws)
    for _ in range(n_steps):
        x = np.zeros((n_p, in_dim), dtype=np.float32)
        if take > 0:
            x[:, :take] = probes[:, :take]
        if h is not None:
            x[:, base_in : base_in + rec_dim] = h
        for i, (w, b) in enumerate(zip(ws, bs, strict=False)):
            x = x @ w + b
            if i == n_layers - 1:
                x = np.tanh(x)
                if rm_row is not None and x.shape[1] >= base_out + rec_dim:
                    x[:, base_out : base_out + rec_dim] *= rm_row
            else:
                x = _act(x, kind)
                if node_masks is not None and i < len(node_masks):
                    x = x * np.asarray(node_masks[i], dtype=np.float32)[None, :]
        out = x
        if h is not None and alphas_row is not None:
            h = (np.float32(1.0) - alphas_row) * h + alphas_row * out[:, base_out : base_out + rec_dim]
            if rm_row is not None:
                h = h * rm_row
    out_take = min(OUTPUT_DIM, base_out, out.shape[1])
    if out_take == OUTPUT_DIM:
        return np.asarray(out[:, :OUTPUT_DIM], dtype=np.float32).ravel()
    padded = np.zeros((n_p, OUTPUT_DIM), dtype=np.float32)
    if out_take > 0:
        padded[:, :out_take] = out[:, :out_take]
    return padded.ravel()


def probe_policy(brain: Any, probes: np.ndarray, *, use_innate: bool = False) -> np.ndarray:
    """Stateless forward pass of ``brain`` on ``probes`` (n, INPUT_DIM) -> (n * OUTPUT_DIM,).

    Supports masked supernets (``node_masks``, ``rec_mask``), gated recurrence (``rec_decay``),
    and legacy (<48x16) recurrent or feedforward topologies without mutating live ``hidden_state``.
    When ``use_innate=True``, probes germline ``innate_weights`` (masked by ``conn_masks`` if sparse)
    to isolate non-genetic somatic ``dW``.
    """
    sync_fn = getattr(brain, "_sync_from_pool", None)
    if callable(sync_fn):
        sync_fn()
    use_masks = not bool(getattr(brain, "_is_fully_dense", True))
    node_masks = getattr(brain, "node_masks", None) if use_masks else None
    rec_mask = getattr(brain, "rec_mask", None) if use_masks else None

    if use_innate and getattr(brain, "innate_weights", None):
        raw_ws = brain.innate_weights
        cm = getattr(brain, "conn_masks", None)
        if use_masks and cm is not None and len(cm) == len(raw_ws):
            ws = [np.asarray(w, dtype=np.float32) * np.asarray(m, dtype=np.float32) for w, m in zip(raw_ws, cm, strict=True)]
        else:
            ws = raw_ws
        bs = getattr(brain, "innate_biases", None) or brain.biases
    else:
        ws, bs = brain.weights, brain.biases

    in_dim = ws[0].shape[0]
    out_dim = ws[-1].shape[1]
    _, _, rec_dim = _infer_brain_io_dims(brain, in_dim, out_dim)
    kind = getattr(brain.config, "activation", "tanh")
    mem_alphas = _get_mem_alphas(brain, rec_dim) if rec_dim > 0 else None
    return _probe_brain_weights(
        ws,
        bs,
        probes,
        kind,
        mem_alphas,
        node_masks=node_masks,
        rec_mask=rec_mask,
        rec_dim_override=rec_dim,
    )


def probe_policies_batch(
    brains: Sequence[Any], probes: np.ndarray, *, use_innate: bool = False
) -> np.ndarray:
    """Batched stateless forward pass across ``brains`` on ``probes`` -> (m, n_probes * OUTPUT_DIM)."""
    m = len(brains)
    n_p = probes.shape[0]
    if m == 0:
        return np.empty((0, n_p * OUTPUT_DIM), dtype=np.float32)

    seen_pools: set[int] = set()
    for br in brains:
        pool = getattr(br, "_pool_ref", None)
        if pool is not None:
            pid = id(pool)
            if pid not in seen_pools:
                seen_pools.add(pid)
                flush_fn = getattr(pool, "flush_all", None) or getattr(pool, "flush_weights", None)
                if callable(flush_fn):
                    flush_fn()
        else:
            sync_fn = getattr(br, "_sync_from_pool", None)
            if callable(sync_fn):
                sync_fn()

    w0 = brains[0].weights
    n_layers = len(w0)
    if n_layers == 0:
        return np.stack([probe_policy(br, probes, use_innate=use_innate) for br in brains], axis=0)

    shapes = [w.shape for w in w0]
    kind = getattr(brains[0].config, "activation", "tanh")
    in_dim = shapes[0][0]
    out_dim = shapes[-1][1]
    base_in, base_out, rec_dim = _infer_brain_io_dims(brains[0], in_dim, out_dim)
    any_sparse = any(not bool(getattr(br, "_is_fully_dense", True)) for br in brains)
    uniform = all(
        len(br.weights) == n_layers
        and len(br.biases) == n_layers
        and all(br.weights[i].shape == shapes[i] for i in range(n_layers))
        and getattr(br.config, "activation", "tanh") == kind
        and _infer_brain_io_dims(br, in_dim, out_dim) == (base_in, base_out, rec_dim)
        and (not use_innate or (getattr(br, "innate_weights", None) is not None and len(br.innate_weights) == n_layers))
        for br in brains
    )
    if not uniform:
        return np.stack([probe_policy(br, probes, use_innate=use_innate) for br in brains], axis=0)

    take = min(probes.shape[1], INPUT_DIM, base_in)
    n_steps = 3 if rec_dim > 0 else 1

    if use_innate:
        ws_stacked = []
        for i in range(n_layers):
            arrs = []
            for br in brains:
                iw = br.innate_weights[i]
                cm = getattr(br, "conn_masks", None)
                if (not bool(getattr(br, "_is_fully_dense", True))) and cm is not None and i < len(cm):
                    arrs.append(np.asarray(iw, dtype=np.float32) * np.asarray(cm[i], dtype=np.float32))
                else:
                    arrs.append(iw)
            ws_stacked.append(np.stack(arrs, axis=0))
        bs_stacked = [
            np.stack([(br.innate_biases[i] if getattr(br, "innate_biases", None) else br.biases[i]) for br in brains], axis=0)[:, None, :]
            for i in range(n_layers)
        ]
    else:
        ws_stacked = [np.stack([br.weights[i] for br in brains], axis=0) for i in range(n_layers)]
        bs_stacked = [np.stack([br.biases[i] for br in brains], axis=0)[:, None, :] for i in range(n_layers)]

    nm_stacked: Optional[List[np.ndarray]] = None
    rm_stacked: Optional[np.ndarray] = None
    if any_sparse:
        nm_stacked = []
        for i in range(n_layers - 1):
            w_h = shapes[i][1]
            nm_stacked.append(
                np.stack(
                    [
                        (
                            np.asarray(br.node_masks[i], dtype=np.float32)
                            if (not bool(getattr(br, "_is_fully_dense", True)) and getattr(br, "node_masks", None) and i < len(br.node_masks))
                            else np.ones(w_h, dtype=np.float32)
                        )
                        for br in brains
                    ],
                    axis=0,
                )[:, None, :]
            )
        if rec_dim > 0:
            rm_stacked = np.stack(
                [
                    (
                        np.asarray(br.rec_mask, dtype=np.float32)[:rec_dim]
                        if (not bool(getattr(br, "_is_fully_dense", True)) and getattr(br, "rec_mask", None) is not None)
                        else np.ones(rec_dim, dtype=np.float32)
                    )
                    for br in brains
                ],
                axis=0,
            )[:, None, :]

    x_base = np.zeros((m, n_p, in_dim), dtype=np.float32)
    if take > 0:
        x_base[:, :, :take] = probes[None, :, :take]

    if rec_dim > 0:
        h: Optional[np.ndarray] = np.zeros((m, n_p, rec_dim), dtype=np.float32)
        mem_alphas: Optional[np.ndarray] = np.stack(
            [_get_mem_alphas(br, rec_dim) for br in brains], axis=0
        )[:, None, :]
    else:
        h = None
        mem_alphas = None

    out = np.zeros((m, n_p, out_dim), dtype=np.float32)
    for _ in range(n_steps):
        x = x_base.copy()
        if h is not None:
            x[:, :, base_in : base_in + rec_dim] = h
        for i in range(n_layers):
            x = np.matmul(x, ws_stacked[i]) + bs_stacked[i]
            if i == n_layers - 1:
                x = np.tanh(x)
                if rm_stacked is not None and x.shape[2] >= base_out + rec_dim:
                    x[:, :, base_out : base_out + rec_dim] *= rm_stacked
            else:
                x = _act(x, kind)
                if nm_stacked is not None:
                    x *= nm_stacked[i]
        out = x
        if h is not None and mem_alphas is not None:
            h = (np.float32(1.0) - mem_alphas) * h + mem_alphas * out[:, :, base_out : base_out + rec_dim]
            if rm_stacked is not None:
                h *= rm_stacked

    out_take = min(OUTPUT_DIM, base_out, out.shape[2])
    if out_take == OUTPUT_DIM:
        return np.ascontiguousarray(out[:, :, :OUTPUT_DIM], dtype=np.float32).reshape(m, n_p * OUTPUT_DIM)
    padded = np.zeros((m, n_p, OUTPUT_DIM), dtype=np.float32)
    if out_take > 0:
        padded[:, :, :out_take] = out[:, :, :out_take]
    return padded.reshape(m, n_p * OUTPUT_DIM)


# ---------------------------------------------------------------------------
# O(N) Coalescent Phylogenetic Tree & Strict Multi-Generation Persistence
# ---------------------------------------------------------------------------
class _PhyloNode:
    __slots__ = (
        "node_id",
        "parent_id",
        "birth_day",
        "last_seen_day",
        "extinct_day",
        "birth_gen",
        "max_gen",
        "children",
        "alive",
        "is_persistent",
        "taxon_hash",
        "guild",
    )

    def __init__(
        self,
        node_id: int,
        parent_id: int,
        birth_day: int,
        birth_gen: int,
        taxon_hash: int = 0,
        guild: str = "generalist",
    ) -> None:
        self.node_id: int = int(node_id)
        self.parent_id: int = int(parent_id)
        self.birth_day: int = int(birth_day)
        self.last_seen_day: int = int(birth_day)
        self.extinct_day: int = -1
        self.birth_gen: int = int(birth_gen)
        self.max_gen: int = int(birth_gen)
        self.children: Set[int] = set()
        self.alive: bool = True
        self.is_persistent: bool = False
        self.taxon_hash: int = int(taxon_hash)
        self.guild: str = str(guild)

    def __getstate__(self) -> Tuple[Any, ...]:
        return (
            self.node_id,
            self.parent_id,
            self.birth_day,
            self.last_seen_day,
            self.extinct_day,
            self.birth_gen,
            self.max_gen,
            list(self.children),
            self.alive,
            self.is_persistent,
            self.taxon_hash,
            self.guild,
        )

    def __setstate__(self, st: Tuple[Any, ...]) -> None:
        (
            self.node_id,
            self.parent_id,
            self.birth_day,
            self.last_seen_day,
            self.extinct_day,
            self.birth_gen,
            self.max_gen,
            ch,
            self.alive,
            self.is_persistent,
            self.taxon_hash,
            self.guild,
        ) = st
        self.children = set(ch)


class CoalescentPhylogeny:
    """Century-scale O(N) coalescent phylogeny with strict persistence filtering & fossil compaction.

    - Prunes extinct non-persistent tips immediately every day.
    - Collapses unbranched degree-1 dead pass-through internal nodes (preserving exact branch span).
    - Compacts extinct persistent clades older than ``2 * days_per_year`` into ``< 64 B`` fossil
      tuples capped at ``max_fossils = 4096`` so century memory & checkpoint size stays ``< 1 MB``.
    """

    def __init__(
        self,
        persist_min_days: int = DEFAULT_PERSIST_MIN_DAYS,
        persist_min_gens: int = DEFAULT_PERSIST_MIN_GENS,
        persist_alt_gens: int = DEFAULT_PERSIST_ALT_GENS,
        max_fossils: int = 4096,
        fossil_age_years: int = 2,
    ) -> None:
        self.persist_min_days: int = int(persist_min_days)
        self.persist_min_gens: int = int(persist_min_gens)
        self.persist_alt_gens: int = int(persist_alt_gens)
        self.max_fossils: int = int(max_fossils)
        self.fossil_age_years: int = int(fossil_age_years)

        self.nodes: Dict[int, _PhyloNode] = {}
        self.alive_ids: Set[int] = set()
        # Compact 6-int fossil tuples: (node_id, parent_id, birth_day, extinct_day, max_gen, taxon_hash)
        self.fossils: List[Tuple[int, int, int, int, int, int]] = []
        self._speciation_ema: float = 0.0
        self._extinction_ema: float = 0.0
        self._pending_speciations: int = 0
        self._total_persistent_speciations: int = 0
        self._total_persistent_extinctions: int = 0
        self._last_day: int = 0

    def is_node_persistent(self, node: _PhyloNode, current_day: int) -> bool:
        """Strict Dolson et al. persistence filter: (age >= 15d & gens >= 3) OR gens >= 8."""
        end_day = node.extinct_day if node.extinct_day >= 0 else current_day
        age_days = max(0, end_day - node.birth_day)
        gens_spanned = max(0, node.max_gen - node.birth_gen)
        return (age_days >= self.persist_min_days and gens_spanned >= self.persist_min_gens) or (
            gens_spanned >= self.persist_alt_gens
        )

    def on_birth(
        self,
        child_id: int,
        parent_id: int,
        day: int,
        generation: int,
        taxon_hash: int = 0,
        guild: str = "generalist",
    ) -> None:
        """Optional direct birth hook for exact cladogenesis tracking (propagates max_gen upward)."""
        cid = int(child_id)
        pid = int(parent_id) if parent_id is not None else -1
        day_i = int(day)
        gen_i = int(generation)
        if cid in self.nodes:
            return
        if pid not in self.nodes:
            pid = -1
        node = _PhyloNode(cid, pid, day_i, gen_i, taxon_hash=taxon_hash, guild=guild)
        self.nodes[cid] = node
        self.alive_ids.add(cid)
        if pid >= 0:
            self.nodes[pid].children.add(cid)
            anc_id = pid
            steps = 0
            while anc_id >= 0 and anc_id in self.nodes and steps < 512:
                anc = self.nodes[anc_id]
                changed = False
                if gen_i > anc.max_gen:
                    anc.max_gen = gen_i
                    changed = True
                if day_i > anc.last_seen_day:
                    anc.last_seen_day = day_i
                    changed = True
                if (not anc.is_persistent) and self.is_node_persistent(anc, day_i):
                    anc.is_persistent = True
                    self._pending_speciations = int(getattr(self, "_pending_speciations", 0)) + 1
                if not changed:
                    break
                anc_id = anc.parent_id
                steps += 1

    def on_death(self, blob_id: int, day: int) -> None:
        """Optional direct death hook."""
        bid = int(blob_id)
        node = self.nodes.get(bid)
        if node is not None and node.alive:
            node.alive = False
            node.extinct_day = int(day)
        self.alive_ids.discard(bid)

    def update_from_living(
        self,
        living_blobs: Sequence[Any],
        taxon_hashes: Sequence[int],
        day: int,
        days_per_year: int = 120,
        *,
        sampled_blobs: Optional[Sequence[Any]] = None,
        sampled_taxon_hashes: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Update coalescent tree from the FULL living population in O(N) time and compute phylo metrics.

        When ``sampled_blobs`` / ``sampled_taxon_hashes`` are provided, every blob in ``living_blobs``
        (including age-0 newborns and pop > 160) is kept alive in the tree, taxon hashes are updated
        for sampled blobs, and ``persistent_indices`` is projected cleanly onto ``sampled_blobs``.
        """
        day = int(day)
        self._last_day = day
        nodes = self.nodes
        new_alive: Set[int] = set()
        persistent_blob_indices: List[int] = []

        sampled_hash_by_id: Optional[Dict[int, int]] = None
        if sampled_blobs is not None and sampled_taxon_hashes is not None:
            sampled_hash_by_id = {}
            n_sh = len(sampled_taxon_hashes)
            for s_idx, sb in enumerate(sampled_blobs):
                if s_idx < n_sh:
                    sbid = int(getattr(sb, "id", s_idx + 1))
                    sampled_hash_by_id[sbid] = int(sampled_taxon_hashes[s_idx])

        # 1. Register / refresh ALL living tips (never dropping age-0 newborns or pop > 160!)
        unresolved_links: List[Tuple[int, int]] = []
        for idx, b in enumerate(living_blobs):
            bid = int(getattr(b, "id", idx + 1))
            gen = int(getattr(b, "generation", 1))
            age = int(getattr(b, "age_days", 0))
            pid_raw = getattr(b, "parent_id", -1)
            pid = int(pid_raw) if (pid_raw is not None and int(pid_raw) >= 0 and int(pid_raw) != bid) else -1
            if sampled_hash_by_id is not None:
                has_thash = bid in sampled_hash_by_id
                thash = sampled_hash_by_id[bid] if has_thash else 0
            else:
                has_thash = idx < len(taxon_hashes)
                thash = int(taxon_hashes[idx]) if has_thash else 0
            guild = _infer_guild_name(b.genes) if hasattr(b, "genes") else "generalist"

            new_alive.add(bid)
            node = nodes.get(bid)
            if node is None:
                eff_pid = pid if pid in nodes else -1
                if pid >= 0 and eff_pid < 0:
                    unresolved_links.append((bid, pid))
                birth_day = max(0, day - age)
                birth_gen = max(1, gen)
                node = _PhyloNode(bid, eff_pid, birth_day, birth_gen, taxon_hash=thash, guild=guild)
                node.max_gen = gen
                node.last_seen_day = day
                nodes[bid] = node
                if eff_pid >= 0:
                    nodes[eff_pid].children.add(bid)
            else:
                node.alive = True
                node.extinct_day = -1
                node.last_seen_day = day
                if gen > node.max_gen:
                    node.max_gen = gen
                if has_thash:
                    node.taxon_hash = thash
                node.guild = guild

        # Resolve same-day parent-child links even if swap-remove reordered child before parent
        for cid, pid in unresolved_links:
            if pid != cid and pid in nodes and cid in nodes and nodes[cid].parent_id < 0:
                nodes[cid].parent_id = pid
                nodes[pid].children.add(cid)

        # 2. Mark newly dead tips
        newly_dead = self.alive_ids - new_alive
        for bid in newly_dead:
            nd = nodes.get(bid)
            if nd is not None:
                nd.alive = False
                if nd.extinct_day < 0:
                    nd.extinct_day = day
        self.alive_ids = new_alive

        # 3. Propagate lineage max_gen & last_seen_day upward in O(N) amortized
        visited_up: Set[int] = set()
        for bid in new_alive:
            cur = nodes[bid]
            gen_carry = cur.max_gen
            pid = cur.parent_id
            steps = 0
            while pid >= 0 and pid in nodes and steps < 512:
                parent = nodes[pid]
                changed = False
                if gen_carry > parent.max_gen:
                    parent.max_gen = gen_carry
                    changed = True
                if day > parent.last_seen_day:
                    parent.last_seen_day = day
                    changed = True
                if pid in visited_up and not changed:
                    break
                visited_up.add(pid)
                pid = parent.parent_id
                steps += 1

        # 4. Evaluate strict clade persistence + direct-leaf persistent extinctions
        speciations_today = int(getattr(self, "_pending_speciations", 0))
        self._pending_speciations = 0
        extinctions_today = 0
        for nd in nodes.values():
            was_pers = nd.is_persistent
            now_pers = was_pers or self.is_node_persistent(nd, day)
            if now_pers and not was_pers:
                nd.is_persistent = True
                speciations_today += 1
            if (not nd.alive) and (nd.extinct_day == day) and nd.is_persistent and not nd.children:
                extinctions_today += 1

        # Identify which target blobs belong to a genuinely persistent clade (strict clade persistence:
        # `nd.is_persistent` or an ancestor `pnd.is_persistent`, NO raw `gen_b >= persist_alt_gens` bypass!)
        target_blobs = sampled_blobs if sampled_blobs is not None else living_blobs
        pers_cache: Dict[int, bool] = {}
        for idx, b in enumerate(target_blobs):
            bid = int(getattr(b, "id", idx + 1))
            cached = pers_cache.get(bid)
            if cached is not None:
                if cached:
                    persistent_blob_indices.append(idx)
                continue
            nd = nodes.get(bid)
            if nd is None:
                pers_cache[bid] = False
                continue
            is_p = nd.is_persistent
            if not is_p:
                pid = nd.parent_id
                steps = 0
                while pid >= 0 and pid in nodes and steps < 512:
                    pc = pers_cache.get(pid)
                    if pc is not None:
                        is_p = pc
                        break
                    pnd = nodes[pid]
                    if pnd.is_persistent:
                        is_p = True
                        break
                    pid = pnd.parent_id
                    steps += 1
            pers_cache[bid] = is_p
            if is_p:
                persistent_blob_indices.append(idx)

        # 5. Immediate pruning of extinct non-persistent leaves + degree-1 internal chain contraction
        #    (also counts dead persistent clades whose last non-persistent descendant is pruned today!)
        extinctions_today += self._prune_and_compact(day, days_per_year=days_per_year)

        # 6. Compute O(N) phylogenetic metrics (MRCA depth, richness, non-overlapping Faith's PD, patristic)
        self._total_persistent_speciations += speciations_today
        self._total_persistent_extinctions += extinctions_today
        self._speciation_ema = 0.90 * self._speciation_ema + 0.10 * float(speciations_today)
        self._extinction_ema = 0.90 * self._extinction_ema + 0.10 * float(extinctions_today)

        metrics = self._compute_tree_metrics(day)
        metrics["persistent_indices"] = persistent_blob_indices
        metrics["speciations_today"] = speciations_today
        metrics["extinctions_today"] = extinctions_today
        metrics["speciation_rate"] = round(self._speciation_ema, 4)
        metrics["extinction_rate"] = round(self._extinction_ema, 4)
        metrics["fossil_count"] = len(self.fossils)
        metrics["tree_nodes"] = len(self.nodes)
        return metrics

    def _prune_and_compact(self, day: int, days_per_year: int = 120) -> int:
        nodes = self.nodes
        fossil_cutoff = day - max(30, self.fossil_age_years * max(16, int(days_per_year)))
        pruned_clade_extinctions = 0

        # Step A: Prune dead non-persistent leaves & compact old extinct persistent leaves to fossils
        queue = [
            nid
            for nid, nd in nodes.items()
            if (not nd.alive) and (not nd.children)
        ]
        while queue:
            nid = queue.pop()
            nd = nodes.get(nid)
            if nd is None or nd.alive or nd.children:
                continue
            pid = nd.parent_id
            if not nd.is_persistent:
                nodes.pop(nid, None)
                if pid >= 0 and pid in nodes:
                    p = nodes[pid]
                    p.children.discard(nid)
                    if (not p.alive) and (not p.children):
                        if p.is_persistent:
                            # Dead persistent clade just lost its last surviving descendant today!
                            pruned_clade_extinctions += 1
                            p.extinct_day = day
                        else:
                            queue.append(pid)
            elif nd.extinct_day >= 0 and nd.extinct_day <= fossil_cutoff:
                self.fossils.append(
                    (nd.node_id, nd.parent_id, nd.birth_day, nd.extinct_day, nd.max_gen, nd.taxon_hash)
                )
                nodes.pop(nid, None)
                if pid >= 0 and pid in nodes:
                    p = nodes[pid]
                    p.children.discard(nid)
                    if (not p.alive) and (not p.children):
                        queue.append(pid)

        # Step B: Contract dead degree-1 pass-through internal nodes (preserves root & branch points)
        to_contract = [
            nid
            for nid, nd in nodes.items()
            if (not nd.alive) and (nd.parent_id >= 0) and (len(nd.children) == 1)
        ]
        for nid in to_contract:
            nd = nodes.get(nid)
            if nd is None or nd.alive or len(nd.children) != 1 or nd.parent_id not in nodes:
                continue
            child_id = next(iter(nd.children))
            child = nodes.get(child_id)
            parent = nodes.get(nd.parent_id)
            if child is None or parent is None:
                continue
            # Keep parent -> child direct link; preserve persistence & earliest birth info if helpful
            parent.children.discard(nid)
            parent.children.add(child_id)
            child.parent_id = parent.node_id
            if nd.is_persistent:
                child.is_persistent = True
            nodes.pop(nid, None)

        # Step C: Hard bound on dead historical nodes & fossils for century < 5 MB guarantee
        if len(self.fossils) > self.max_fossils:
            # Keep stratified epochs across all fossils
            step = max(2, len(self.fossils) // (self.max_fossils // 2))
            kept = self.fossils[::step]
            tail = self.fossils[-(self.max_fossils - len(kept)) :]
            self.fossils = (kept + tail)[-self.max_fossils :]

        # Cap dead non-backbone nodes if extreme burst happens within 2-year window
        if len(nodes) > 4096:
            dead_leaves = sorted(
                (nd for nd in nodes.values() if not nd.alive and not nd.children),
                key=lambda x: x.extinct_day,
            )
            excess = len(nodes) - 3072
            for nd in dead_leaves[:excess]:
                self.fossils.append(
                    (nd.node_id, nd.parent_id, nd.birth_day, nd.extinct_day, nd.max_gen, nd.taxon_hash)
                )
                if nd.parent_id in nodes:
                    nodes[nd.parent_id].children.discard(nd.node_id)
                nodes.pop(nd.node_id, None)

        return pruned_clade_extinctions

    def _compute_tree_metrics(self, day: int) -> Dict[str, Any]:
        nodes = self.nodes
        alive_list = [nid for nid in self.alive_ids if nid in nodes]
        if not alive_list:
            return {
                "mrca_depth_days": 0.0,
                "mrca_depth_gens": 0.0,
                "phylo_richness": 0,
                "faith_pd_days": 0.0,
                "mean_patristic_dist": 0.0,
                "n_root_clades": 0,
            }

        # Sample up to 64 living tips for O(1) MRCA and patristic distance
        step = max(1, len(alive_list) // 64)
        sample_ids = alive_list[::step][:64]
        paths: List[List[int]] = []
        roots: Set[int] = set()
        max_gen_alive = 1
        for nid in sample_ids:
            nd = nodes[nid]
            if nd.max_gen > max_gen_alive:
                max_gen_alive = nd.max_gen
            chain: List[int] = []
            cur_id = nid
            guard = 0
            while cur_id >= 0 and cur_id in nodes and guard < 256:
                chain.append(cur_id)
                cur_id = nodes[cur_id].parent_id
                guard += 1
            chain.reverse()
            if chain:
                roots.add(chain[0])
                paths.append(chain)

        # Compute MRCA across sampled living paths
        if len(roots) == 1 and paths:
            min_len = min(len(p) for p in paths)
            lca_id = paths[0][0]
            for d_idx in range(min_len):
                cand = paths[0][d_idx]
                if all(p[d_idx] == cand for p in paths):
                    lca_id = cand
                else:
                    break
            mrca = nodes[lca_id]
            mrca_depth_days = float(max(0, day - mrca.birth_day))
            mrca_depth_gens = float(max(0, max_gen_alive - mrca.birth_gen))
        else:
            # Multiple independent founding root clades coexist
            earliest_root = min((nodes[r].birth_day for r in roots if r in nodes), default=day)
            earliest_gen = min((nodes[r].birth_gen for r in roots if r in nodes), default=1)
            mrca_depth_days = float(max(0, day - earliest_root))
            mrca_depth_gens = float(max(0, max_gen_alive - earliest_gen))

        # Mean pairwise patristic distance (in days) across sampled tips
        pair_dists: List[float] = []
        m_s = len(paths)
        for i in range(m_s):
            pi = paths[i]
            bi_day = day
            for j in range(i + 1, m_s):
                pj = paths[j]
                if pi[0] != pj[0]:
                    # Distinct founding clades: sum of depths to founding epoch
                    root_birth = min(nodes[pi[0]].birth_day, nodes[pj[0]].birth_day)
                    pair_dists.append(float(2 * max(0, bi_day - root_birth)))
                else:
                    k = 0
                    lim = min(len(pi), len(pj))
                    while k < lim and pi[k] == pj[k]:
                        k += 1
                    lca_nd = nodes[pi[max(0, k - 1)]]
                    pair_dists.append(float(2 * max(0, bi_day - lca_nd.birth_day)))

        mean_patristic = float(np.mean(pair_dists)) if pair_dists else 0.0

        # Active persistent clades + non-overlapping Faith's phylogenetic diversity over living spanning tree
        active_ids: Set[int] = set()
        max_active_child_birth: Dict[int, int] = {}
        for nid in alive_list:
            cur_id = nid
            guard = 0
            while cur_id >= 0 and cur_id in nodes and guard < 512:
                already_seen = cur_id in active_ids
                active_ids.add(cur_id)
                cur_nd = nodes[cur_id]
                pid = cur_nd.parent_id
                if pid >= 0 and pid in nodes:
                    prev_b = max_active_child_birth.get(pid, -1)
                    if cur_nd.birth_day > prev_b:
                        max_active_child_birth[pid] = cur_nd.birth_day
                if already_seen:
                    break
                cur_id = pid
                guard += 1

        phylo_richness = 0
        faith_pd = 0.0
        for nid in active_ids:
            nd = nodes[nid]
            if nd.is_persistent:
                phylo_richness += 1
            # Non-overlapping own branch span: birth_day -> day (if living) else max active child birth_day
            end_d = day if nd.alive else max_active_child_birth.get(nid, nd.birth_day)
            faith_pd += float(max(0, end_d - nd.birth_day))

        return {
            "mrca_depth_days": round(mrca_depth_days, 2),
            "mrca_depth_gens": round(mrca_depth_gens, 2),
            "phylo_richness": int(phylo_richness),
            "faith_pd_days": round(faith_pd, 1),
            "mean_patristic_dist": round(mean_patristic, 2),
            "n_root_clades": int(len(roots)),
        }

    def export_phylogeny_tree(self, max_nodes: int = 400) -> Dict[str, Any]:
        """Return a bounded JSON-ready coalescent phylogeny + fossil summary (<= ``max_nodes``)."""
        cap = max(16, int(max_nodes))
        # Prioritize living tips + persistent internal branch nodes + recent fossils
        selected: List[_PhyloNode] = []
        living_nodes = [nd for nd in self.nodes.values() if nd.alive]
        internal_nodes = [nd for nd in self.nodes.values() if (not nd.alive) and (nd.is_persistent or nd.children)]

        # Always include internal backbone up to half cap, then sampled living tips
        internal_nodes.sort(key=lambda n: (not n.is_persistent, n.birth_day))
        keep_int = internal_nodes[: cap // 2]
        selected.extend(keep_int)
        rem = cap - len(selected)
        if living_nodes and rem > 0:
            step = max(1, len(living_nodes) // rem)
            selected.extend(living_nodes[::step][:rem])

        sel_ids = {nd.node_id for nd in selected}
        out_nodes = [
            {
                "id": nd.node_id,
                "parent": nd.parent_id if nd.parent_id in sel_ids else -1,
                "birth_day": nd.birth_day,
                "extinct_day": nd.extinct_day,
                "birth_gen": nd.birth_gen,
                "max_gen": nd.max_gen,
                "alive": nd.alive,
                "persistent": nd.is_persistent,
                "guild": nd.guild,
            }
            for nd in selected
        ]
        metrics = self._compute_tree_metrics(self._last_day)
        fossil_sample = self.fossils[-min(64, len(self.fossils)) :]
        return {
            "day": self._last_day,
            "total_nodes": len(self.nodes),
            "total_fossils": len(self.fossils),
            "total_persistent_speciations": self._total_persistent_speciations,
            "total_persistent_extinctions": self._total_persistent_extinctions,
            "speciation_rate": round(self._speciation_ema, 4),
            "extinction_rate": round(self._extinction_ema, 4),
            **metrics,
            "nodes": out_nodes,
            "fossils": [
                {
                    "id": f[0],
                    "parent": f[1],
                    "birth_day": f[2],
                    "extinct_day": f[3],
                    "max_gen": f[4],
                }
                for f in fossil_sample
            ],
        }


# ---------------------------------------------------------------------------
# Unbounded 64-Bit Hashed Bedau-Packard-Channon Class-3 Activity Tracker
# ---------------------------------------------------------------------------
class UnboundedBedauTracker:
    """Retires the finite 16,498-cell grid ceiling via open-ended 64-bit motif hashing.

    Tracks cumulative activity ``A_cum``, mean cumulative activity ``A_bar``, daily novelty
    ``A_new``, total unique components (> 10^15 reachable 64-bit motifs), neutral Wright-Fisher
    shadow comparison, and automatic Bedau Class (1 / 2 / 3) detection while keeping century
    RAM & checkpoint footprint strictly constant via fixed-size Bloom filter bitarrays (1 MB/side).
    """

    def __init__(
        self,
        min_count: int = 3,
        active_ttl_days: int = 180,
        max_seen_hashes: int = 500_000,
        bloom_bytes: int = _BEDAU_BLOOM_BYTES,
    ) -> None:
        self.min_count: int = int(min_count)
        self.active_ttl_days: int = int(active_ttl_days)
        self.max_seen_hashes: int = int(max_seen_hashes)
        # Ensure power-of-two byte length >= 64 KB for fast bitmask probing
        bb = 1 << 16
        target_bb = max(bb, int(bloom_bytes))
        while bb < target_bb:
            bb <<= 1
        self.bloom_bytes: int = bb

        # Active persistence maps: motif_hash64 -> (cumulative_days, last_active_day)
        self.real_active: Dict[int, List[int]] = {}
        self.null_active: Dict[int, List[int]] = {}
        # Fixed-size compact Bloom filter bitarrays (1.0 MB each, pickle & zstd friendly)
        self.real_bloom: np.ndarray = np.zeros(bb, dtype=np.uint8)
        self.null_bloom: np.ndarray = np.zeros(bb, dtype=np.uint8)
        self.real_total_unique: int = 0
        self.null_total_unique: int = 0

        self._recent_a_new_excess: Deque[float] = deque(maxlen=30)
        self._recent_a_cum_excess: Deque[float] = deque(maxlen=30)
        self._recent_diversity: Deque[int] = deque(maxlen=30)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        st = dict(state)
        legacy_real_seen = st.pop("real_seen", None)
        legacy_null_seen = st.pop("null_seen", None)
        self.__dict__.update(st)
        if not hasattr(self, "bloom_bytes") or int(getattr(self, "bloom_bytes", 0)) < (1 << 16):
            self.bloom_bytes = _BEDAU_BLOOM_BYTES
        if not hasattr(self, "real_bloom") or self.real_bloom is None:
            self.real_bloom = np.zeros(self.bloom_bytes, dtype=np.uint8)
            if legacy_real_seen:
                arr = np.fromiter((int(k) & _MASK64 for k in legacy_real_seen), dtype=np.uint64, count=len(legacy_real_seen))
                ones = np.ones(arr.shape[0], dtype=np.int32)
                _bloom_test_and_add_batch_numba(arr, ones, 1, self.real_bloom)
        if not hasattr(self, "null_bloom") or self.null_bloom is None:
            self.null_bloom = np.zeros(self.bloom_bytes, dtype=np.uint8)
            if legacy_null_seen:
                arr = np.fromiter((int(k) & _MASK64 for k in legacy_null_seen), dtype=np.uint64, count=len(legacy_null_seen))
                ones = np.ones(arr.shape[0], dtype=np.int32)
                _bloom_test_and_add_batch_numba(arr, ones, 1, self.null_bloom)

    def _step_side(
        self,
        motif_counts: Dict[int, int],
        day: int,
        active_map: Dict[int, List[int]],
        bloom_bits: np.ndarray,
        is_real: bool,
    ) -> Tuple[int, int, float, float]:
        if not motif_counts:
            return self._step_side_arrays(
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.int32),
                day,
                active_map,
                bloom_bits,
                is_real,
            )
        n = len(motif_counts)
        hashes = np.fromiter((int(k) & _MASK64 for k in motif_counts.keys()), dtype=np.uint64, count=n)
        counts = np.fromiter((int(v) for v in motif_counts.values()), dtype=np.int32, count=n)
        return self._step_side_arrays(hashes, counts, day, active_map, bloom_bits, is_real)

    def _step_side_arrays(
        self,
        hashes: np.ndarray,
        counts: np.ndarray,
        day: int,
        active_map: Dict[int, List[int]],
        bloom_bits: np.ndarray,
        is_real: bool,
    ) -> Tuple[int, int, float, float]:
        new_cnt = 0
        active_cnt = 0
        a_cum = 0.0
        mc = self.min_count

        if counts.size > 0:
            kept, n_new = _bloom_test_and_add_batch_numba(hashes, counts, mc, bloom_bits)
            new_cnt = int(n_new)
            if is_real:
                self.real_total_unique += new_cnt
            else:
                self.null_total_unique += new_cnt
            for key in kept.tolist():
                active_cnt += 1
                entry = active_map.get(key)
                if entry is None:
                    active_map[key] = [1, day]
                    a_cum += 1.0
                else:
                    entry[0] += 1
                    entry[1] = day
                    a_cum += float(entry[0])

        if day % 30 == 0 and len(active_map) > 8192:
            cutoff = day - self.active_ttl_days
            stale = [k for k, v in active_map.items() if v[1] < cutoff]
            for k in stale:
                del active_map[k]

        a_bar = a_cum / float(max(1, active_cnt))
        return new_cnt, active_cnt, a_cum, a_bar

    def observe_motifs_arrays(
        self,
        real_hashes: np.ndarray,
        real_counts: np.ndarray,
        null_hashes: np.ndarray,
        null_counts: np.ndarray,
        day: int,
    ) -> Dict[str, Any]:
        """Zero-dict-overhead Bedau observation directly from Numba-compressed uint64/int32 arrays."""
        r_new, r_act, r_cum, r_bar = self._step_side_arrays(
            real_hashes, real_counts, day, self.real_active, self.real_bloom, True
        )
        n_new, n_act, n_cum, n_bar = self._step_side_arrays(
            null_hashes, null_counts, day, self.null_active, self.null_bloom, False
        )
        return self._finalize_bedau_step(r_new, r_act, r_cum, r_bar, n_new, n_act, n_cum, n_bar)

    def observe_motifs(
        self,
        real_counts: Dict[int, int],
        null_counts: Dict[int, int],
        day: int,
    ) -> Dict[str, Any]:
        r_new, r_act, r_cum, r_bar = self._step_side(real_counts, day, self.real_active, self.real_bloom, True)
        n_new, n_act, n_cum, n_bar = self._step_side(null_counts, day, self.null_active, self.null_bloom, False)
        return self._finalize_bedau_step(r_new, r_act, r_cum, r_bar, n_new, n_act, n_cum, n_bar)

    def _finalize_bedau_step(
        self,
        r_new: int,
        r_act: int,
        r_cum: float,
        r_bar: float,
        n_new: int,
        n_act: int,
        n_cum: float,
        n_bar: float,
    ) -> Dict[str, Any]:
        a_new_excess = float(r_new - n_new)
        a_cum_excess = float(r_cum - n_cum)
        self._recent_a_new_excess.append(a_new_excess)
        self._recent_a_cum_excess.append(a_cum_excess)
        self._recent_diversity.append(r_act)

        mean_new_exc = float(np.mean(self._recent_a_new_excess)) if self._recent_a_new_excess else 0.0
        mean_cum_exc = float(np.mean(self._recent_a_cum_excess)) if self._recent_a_cum_excess else 0.0

        # Bedau, Snyder & Packard (1998) Classification:
        # Class 1: Zero / vanishing activity
        # Class 2: Bounded adaptive activity (excess novelty drops <= 0 or stagnates)
        # Class 3: Unbounded OEE (sustained positive excess discovery + active diversity)
        if r_act == 0 or (r_new == 0 and mean_cum_exc <= 0.0):
            bedau_class = 1
        elif mean_new_exc > 0.05 and r_act >= 2 and (mean_cum_exc >= 0.0 or r_new > n_new):
            bedau_class = 3
        else:
            bedau_class = 2

        return {
            "bedau_a_new": float(r_new),
            "bedau_a_new_null": float(n_new),
            "bedau_a_new_excess": round(a_new_excess, 3),
            "bedau_a_cum": round(r_cum, 2),
            "bedau_a_cum_null": round(n_cum, 2),
            "bedau_a_bar": round(r_bar, 3),
            "bedau_a_bar_null": round(n_bar, 3),
            "bedau_active_motifs": int(r_act),
            "total_unique_components": int(self.real_total_unique),
            "null_total_unique_components": int(self.null_total_unique),
            "bedau_class": int(bedau_class),
        }


_EXT_TRAIT_DIM: int = 26


def _get_blob_pathogen_state(b: Any, soa: Any = None) -> Tuple[int, float, int, float]:
    """Read canonical `(inf_strain, inf_load, symb_strain, symb_strength)` from SoA or Blob properties."""
    if soa is not None:
        bd = getattr(b, "__dict__", None)
        if bd is not None and bd.get("_soa_ref") is soa:
            sl = bd.get("_soa_idx", -1)
            if isinstance(sl, int) and 0 <= sl < int(soa.count):
                return (
                    int(soa.infection_strain[sl]),
                    float(soa.infection_load[sl]),
                    int(soa.symbiont_strain[sl]),
                    float(soa.symbiont_strength[sl]),
                )
    if hasattr(b, "infection_strain"):
        inf_s = int(getattr(b, "infection_strain", -1))
        inf_l = float(getattr(b, "infection_load", 0.0))
    else:
        inf_s = int(getattr(b, "inf_strain", -1))
        inf_l = float(getattr(b, "inf_load", 0.0))
    if hasattr(b, "symbiont_strain"):
        symb_s = int(getattr(b, "symbiont_strain", -1))
        symb_str = float(getattr(b, "symbiont_strength", 0.0))
    else:
        symb_s = int(getattr(b, "symb_strain", -1))
        symb_str = float(getattr(b, "symb_strength", 0.0))
    return inf_s, inf_l, symb_s, symb_str


def _extract_extended_trait_matrix(living: Sequence[Any], world: Any) -> np.ndarray:
    """Extract matched 26-D P1-P7 extended trait matrix for symmetric real vs. null Bedau hashing."""
    n_rows = len(living)
    ext = np.zeros((n_rows, _EXT_TRAIT_DIM), dtype=np.float32)
    if n_rows == 0:
        return ext
    multicell = getattr(world, "multicell", None)
    soa = getattr(world, "blob_soa", None)
    if soa is not None and int(getattr(soa, "count", 0)) >= n_rows:
        # Fast vectorized SoA slice path when all sampled blobs are live-bound to BlobSoA
        slots = np.empty(n_rows, dtype=np.intp)
        all_bound = True
        soa_cnt = int(soa.count)
        for idx, b in enumerate(living):
            d = b.__dict__
            if d.get("_soa_ref") is soa:
                s = d.get("_soa_idx", -1)
                if 0 <= s < soa_cnt:
                    slots[idx] = s
                    continue
            all_bound = False
            break
        if all_bound:
            ext[:, 0] = soa.enz_flora[slots]
            ext[:, 1] = soa.enz_carrion[slots]
            ext[:, 2] = soa.enz_fungus[slots]
            ext[:, 3] = soa.armor[slots]
            ext[:, 4] = soa.venom[slots]
            ext[:, 5] = soa.insulation[slots]
            ext[:, 6] = soa.imm_invest[slots]
            ext[:, 7] = soa.vasc_conductance[slots]
            ext[:, 8] = soa.t_opt[slots]
            ext[:, 9] = soa.t_breadth[slots]
            ext[:, 10:14] = soa.detox_vec[slots, :4]
            ext[:, 14:20] = soa.mhc_1[slots, :6]
            ext[:, 25] = (soa.symbiont_strain[slots] >= 0).astype(np.float32)
            if multicell is not None and int(multicell.capacity) >= soa_cnt:
                ext[:, 23] = np.maximum(1, multicell.colony_size[slots]).astype(np.float32)
                ext[:, 24] = multicell.epigenetic_role[slots].astype(np.float32)
            else:
                ext[:, 23] = 1.0
            for idx, b in enumerate(living):
                br = getattr(b, "brain", None)
                if br is not None:
                    ext[idx, 20] = float(getattr(br, "active_hidden_count", 0) or 0)
                    ext[idx, 21] = float(getattr(br, "active_synapse_count", 0) or 0)
                    ext[idx, 22] = float(getattr(br, "active_recurrent_dim", 0) or 0)
            return ext

    for idx, b in enumerate(living):
        g = b.genes
        ext[idx, 0] = float(getattr(g, "enz_flora", 0.33))
        ext[idx, 1] = float(getattr(g, "enz_carrion", 0.33))
        ext[idx, 2] = float(getattr(g, "enz_fungus", 0.33))
        ext[idx, 3] = float(getattr(g, "g_armor", 0.0))
        ext[idx, 4] = float(getattr(g, "g_venom", 0.0))
        ext[idx, 5] = float(getattr(g, "g_insul", 0.0))
        ext[idx, 6] = float(getattr(g, "g_imm", 0.0))
        ext[idx, 7] = float(getattr(g, "g_vasc", 0.0))
        ext[idx, 8] = float(getattr(g, "t_opt", 20.0))
        ext[idx, 9] = float(getattr(g, "sigma_t", 8.0))

        dvec = getattr(b, "detox_vec", getattr(g, "detox_vec", None))
        if dvec is not None and len(dvec) >= 4:
            for d in range(4):
                ext[idx, 10 + d] = float(dvec[d])

        mhc_a = getattr(b, "mhc_a", getattr(g, "mhc_a", None))
        if mhc_a is not None and len(mhc_a) >= 6:
            for d in range(6):
                ext[idx, 14 + d] = float(mhc_a[d])

        br = getattr(b, "brain", None)
        ext[idx, 20] = float(getattr(br, "active_hidden_count", 0) or 0) if br is not None else 0.0
        ext[idx, 21] = float(getattr(br, "active_synapse_count", 0) or 0) if br is not None else 0.0
        ext[idx, 22] = float(getattr(br, "active_recurrent_dim", 0) or 0) if br is not None else 0.0

        col_sz = int(getattr(b, "colony_size", 1) or 1)
        epi_role = int(getattr(b, "epigenetic_role", 0) or 0)
        if multicell is not None:
            slot = getattr(b, "_soa_idx", -1)
            if isinstance(slot, int) and 0 <= slot < multicell.capacity:
                col_sz = int(multicell.colony_size[slot])
                epi_role = int(multicell.epigenetic_role[slot])
        ext[idx, 23] = float(max(1, col_sz))
        ext[idx, 24] = float(epi_role)
        _, _, symb_s, _ = _get_blob_pathogen_state(b, soa)
        ext[idx, 25] = 1.0 if symb_s >= 0 else 0.0
    return ext


def _step_null_extended_traits(
    null_ext: np.ndarray,
    par: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Advance Wright-Fisher neutral shadow extended traits with matched unbiased mutation drift."""
    ext = null_ext[par].copy()
    n = ext.shape[0]
    if n == 0:
        return ext

    # Enzymes [0..2]: neutral Gaussian drift + simplex renormalization
    enz = np.clip(ext[:, 0:3] + 0.025 * rng.standard_normal((n, 3)).astype(np.float32), 0.01, 1.0)
    enz /= np.maximum(1e-6, enz.sum(axis=1, keepdims=True))
    ext[:, 0:3] = enz

    # Organs [3..7] (armor, venom, insul, imm, vasc) in [0, 1]
    ext[:, 3:8] = np.clip(ext[:, 3:8] + 0.020 * rng.standard_normal((n, 5)).astype(np.float32), 0.0, 1.0)

    # Thermal traits [8..9]: t_opt in [0, 46], sigma_t in [4, 16]
    ext[:, 8] = np.clip(ext[:, 8] + 0.35 * rng.standard_normal(n).astype(np.float32), 0.0, 46.0)
    ext[:, 9] = np.clip(ext[:, 9] + 0.15 * rng.standard_normal(n).astype(np.float32), 4.0, 16.0)

    # 4D detox vector [10..13] on S^3 (only drift rows with non-zero initial vector)
    d_norm = np.linalg.norm(ext[:, 10:14], axis=1, keepdims=True)
    has_d = (d_norm[:, 0] > 1e-5)
    if np.any(has_d):
        dv = ext[has_d, 10:14] + 0.06 * rng.standard_normal((int(np.sum(has_d)), 4)).astype(np.float32)
        dv /= np.maximum(1e-6, np.linalg.norm(dv, axis=1, keepdims=True))
        ext[has_d, 10:14] = dv

    # 6D MHC allele vector [14..19] on S^5 (radius HYPERSPHERE_RADIUS = 1.6, matching pathogens.py)
    m_norm = np.linalg.norm(ext[:, 14:20], axis=1, keepdims=True)
    has_m = (m_norm[:, 0] > 1e-5)
    if np.any(has_m):
        rad = np.float32(_MHC_HYPERSPHERE_RADIUS)
        sigma_m = np.float32(0.06 * _MHC_HYPERSPHERE_RADIUS)
        mv = ext[has_m, 14:20] + sigma_m * rng.standard_normal((int(np.sum(has_m)), 6)).astype(np.float32)
        mv *= rad / np.maximum(np.float32(1e-6), np.linalg.norm(mv, axis=1, keepdims=True))
        ext[has_m, 14:20] = mv

    # Cognitive & structural tiers [20..22] (h_act, s_act, r_act): small neutral walk
    ext[:, 20] = np.clip(ext[:, 20] + np.rint(0.6 * rng.standard_normal(n)).astype(np.float32), 4.0, 256.0)
    ext[:, 21] = np.clip(ext[:, 21] + np.rint(12.0 * rng.standard_normal(n)).astype(np.float32), 16.0, 65536.0)
    ext[:, 22] = np.clip(ext[:, 22] + np.rint(0.25 * rng.standard_normal(n)).astype(np.float32), 0.0, 64.0)

    # Colony / role / symbiont tiers [23..25]: rare neutral flips to preserve symmetric support
    ext[:, 23] = np.clip(ext[:, 23] + np.rint(0.15 * rng.standard_normal(n)).astype(np.float32), 1.0, 12.0)
    flip_role = rng.random(n) < 0.015
    if np.any(flip_role):
        ext[flip_role, 24] = rng.integers(0, 4, size=int(np.sum(flip_role))).astype(np.float32)
    flip_symb = rng.random(n) < 0.005
    if np.any(flip_symb):
        ext[flip_symb, 25] = 1.0 - ext[flip_symb, 25]
    return ext


def _extract_blob_motif_arrays(
    living: Sequence[Any],
    Z: np.ndarray,
    world: Any,
    edges: Optional[np.ndarray] = None,
    sub_edges: Optional[np.ndarray] = None,
    ext_arr: Optional[np.ndarray] = None,
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Compiled zero-dict 64-bit motif & taxon extraction returning ``(blob_hashes, uniq_h, uniq_c)``."""
    z32 = np.ascontiguousarray(Z, dtype=np.float32)
    ext = np.ascontiguousarray(
        ext_arr if ext_arr is not None else _extract_extended_trait_matrix(living, world),
        dtype=np.float32,
    )
    has_edges = edges is not None and edges.shape[0] == z32.shape[1]
    e_arr = np.ascontiguousarray(edges, dtype=np.float32) if has_edges else _EMPTY_F32_2D
    has_sub = sub_edges is not None
    s_arr = np.ascontiguousarray(sub_edges, dtype=np.float32) if has_sub else _EMPTY_F32_1D
    taxa_u64, uniq_h, uniq_c = _extract_motifs_and_taxa_numba(
        z32, has_edges, e_arr, has_sub, s_arr, True, ext, True, _SCALAR_PAIR_ARR, _N_SCALAR
    )
    return taxa_u64.tolist(), uniq_h, uniq_c


def _extract_null_motif_arrays(
    null_Z: np.ndarray,
    edges: Optional[np.ndarray] = None,
    sub_edges: Optional[np.ndarray] = None,
    null_ext: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compiled zero-dict tag-symmetric 64-bit motif extraction for the Wright-Fisher shadow."""
    z32 = np.ascontiguousarray(null_Z, dtype=np.float32)
    has_edges = edges is not None and edges.shape[0] == z32.shape[1]
    e_arr = np.ascontiguousarray(edges, dtype=np.float32) if has_edges else _EMPTY_F32_2D
    has_sub = sub_edges is not None
    s_arr = np.ascontiguousarray(sub_edges, dtype=np.float32) if has_sub else _EMPTY_F32_1D
    has_ext = null_ext is not None and null_ext.shape[0] > 0
    ext = np.ascontiguousarray(null_ext, dtype=np.float32) if has_ext else _EMPTY_F32_2D
    _, uniq_h, uniq_c = _extract_motifs_and_taxa_numba(
        z32, has_edges, e_arr, has_sub, s_arr, has_ext, ext, False, _SCALAR_PAIR_ARR, _N_SCALAR
    )
    return uniq_h, uniq_c


def _extract_blob_motif_hashes(
    living: Sequence[Any],
    Z: np.ndarray,
    world: Any,
    edges: Optional[np.ndarray] = None,
    sub_edges: Optional[np.ndarray] = None,
    ext_arr: Optional[np.ndarray] = None,
) -> Tuple[List[int], Dict[int, int]]:
    """Compute unbounded 64-bit phenotype/genotype/cognitive/ecological motif hashes per blob.

    Uses the exact same shared tag set ``{11, 12, 13, 14, 22, 23, 24, 25}`` as the Wright-Fisher
    neutral shadow (``_extract_null_motif_hashes``) for strictly symmetric Bedau Class-3 testing.
    """
    blob_hashes, uniq_h, uniq_c = _extract_blob_motif_arrays(
        living, Z, world, edges=edges, sub_edges=sub_edges, ext_arr=ext_arr
    )
    motif_counts = dict(zip(uniq_h.tolist(), uniq_c.tolist(), strict=False))
    return blob_hashes, motif_counts


def _extract_null_motif_hashes(
    null_Z: np.ndarray,
    edges: Optional[np.ndarray] = None,
    sub_edges: Optional[np.ndarray] = None,
    null_ext: Optional[np.ndarray] = None,
) -> Dict[int, int]:
    """Extract strictly tag-symmetric 64-bit motif hashes from the Wright-Fisher neutral shadow."""
    uniq_h, uniq_c = _extract_null_motif_arrays(
        null_Z, edges=edges, sub_edges=sub_edges, null_ext=null_ext
    )
    return dict(zip(uniq_h.tolist(), uniq_c.tolist(), strict=False))


# ---------------------------------------------------------------------------
# Operational MET & Red Queen Metric Helpers
# ---------------------------------------------------------------------------
def _octant_hist_4d(vecs: np.ndarray) -> np.ndarray:
    """16-bin 4D octant probability histogram (excludes zero-norm vectors so uninitialized/non-toxic rows don't skew octant 15)."""
    hist = np.zeros(16, dtype=np.float64)
    if vecs.size == 0:
        return hist
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4:
        return hist
    v4 = arr[:, :4]
    valid = (v4 * v4).sum(axis=1) > 1e-10
    if not np.any(valid):
        return hist
    v4 = v4[valid]
    bits = (
        ((v4[:, 0] >= 0.0).astype(np.int32))
        | (((v4[:, 1] >= 0.0).astype(np.int32)) << 1)
        | (((v4[:, 2] >= 0.0).astype(np.int32)) << 2)
        | (((v4[:, 3] >= 0.0).astype(np.int32)) << 3)
    )
    cnts = np.bincount(bits, minlength=16).astype(np.float64)
    tot = float(cnts.sum())
    return cnts / tot if tot > 0.0 else hist


def _octant_hist_6d(vecs: np.ndarray) -> np.ndarray:
    """64-bin 6D S^5 octant probability histogram (excludes zero-norm vectors)."""
    hist = np.zeros(64, dtype=np.float64)
    if vecs.size == 0:
        return hist
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 6:
        return hist
    v6 = arr[:, :6]
    valid = (v6 * v6).sum(axis=1) > 1e-10
    if not np.any(valid):
        return hist
    v6 = v6[valid]
    bits = np.zeros(v6.shape[0], dtype=np.int32)
    for d in range(6):
        bits |= ((v6[:, d] >= 0.0).astype(np.int32)) << d
    cnts = np.bincount(bits, minlength=64).astype(np.float64)
    tot = float(cnts.sum())
    return cnts / tot if tot > 0.0 else hist


def _hist_l1_wasserstein(p: np.ndarray, q: np.ndarray) -> float:
    """Normalized L1 / Earth-Mover shift in [0, 1] between discrete octant histograms."""
    if p.sum() <= 0.0 or q.sum() <= 0.0:
        return 0.0
    return float(0.5 * np.sum(np.abs(p - q)))


def _hist_corr(p: np.ndarray, q: np.ndarray) -> float:
    """Pearson correlation between two octant histograms in [-1, 1]."""
    if p.sum() <= 0.0 or q.sum() <= 0.0:
        return 0.0
    dp = p - p.mean()
    dq = q - q.mean()
    denom = float(np.linalg.norm(dp) * np.linalg.norm(dq))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(dp, dq) / denom)


def _cosine_sim_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = np.maximum(na * nb, np.float32(1e-8))
    return np.sum(a * b, axis=1) / denom


# ---------------------------------------------------------------------------
# OEEMonitor v2 (Backward-Compatible + Century-Scale)
# ---------------------------------------------------------------------------
class OEEMonitor:
    def __init__(
        self,
        seed: int = 0,
        sample_size: int = 160,
        n_probes: int = 12,
        k_neighbors: int = 5,
        archive_cap: int = 4000,
        n_bins: int = 8,
        min_component_count: int = 3,
        season_period_days: float = 16.0,
        alarm_window_days: int = 50,
        alarm_novelty_eps: float = 0.02,
        bounds_scale: Optional[float] = None,
        persist_min_days: int = DEFAULT_PERSIST_MIN_DAYS,
        persist_min_gens: int = DEFAULT_PERSIST_MIN_GENS,
        persist_alt_gens: int = DEFAULT_PERSIST_ALT_GENS,
        modularity_stride_days: int = 5,
        history_cap: int = 1024,
        pop_series_cap: int = 2048,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.sample_size = int(sample_size)
        self.k = int(k_neighbors)
        self.archive_cap = int(archive_cap)
        self.n_bins = int(n_bins)
        self.min_component_count = int(min_component_count)
        self.season_period_days = float(season_period_days)
        self.alarm_window_days = int(alarm_window_days)
        self.alarm_novelty_eps = float(alarm_novelty_eps)
        self.bounds_scale: Optional[float] = float(bounds_scale) if bounds_scale is not None else None
        self.persist_min_days = int(persist_min_days)
        self.persist_min_gens = int(persist_min_gens)
        self.persist_alt_gens = int(persist_alt_gens)
        self.modularity_stride_days = max(1, int(modularity_stride_days))
        self.history_cap = max(64, int(history_cap))
        self.pop_series_cap = max(256, int(pop_series_cap))

        self.probes = self.rng.standard_normal((n_probes, INPUT_DIM)).astype(np.float32)

        # Stratified milestones + recent archive (NO duplicated materialized `self.archive`!)
        self._milestones: Optional[np.ndarray] = None
        self._milestone_days: Optional[np.ndarray] = None
        self._recent_archive: Optional[np.ndarray] = None
        self._recent_days: Optional[np.ndarray] = None
        self._lag_archive: Optional[np.ndarray] = None
        self._lag_days: Optional[np.ndarray] = None
        self._last_milestone_day: int = -(10 ** 9)

        self._mu: Optional[np.ndarray] = None
        self._sd: Optional[np.ndarray] = None
        self._edges: Optional[np.ndarray] = None
        self._sub_edges: Optional[np.ndarray] = None
        self._leader_radius: float = 0.0

        self._null_pop: Optional[np.ndarray] = None
        self.pop_series: List[float] = []
        self.history: List[Dict[str, Any]] = []
        self._rho: float = 0.0

        # O(1) sliding convergence tail buffer
        self._recent_non_skipped: Deque[Tuple[float, float, float, float]] = deque(
            maxlen=max(1, self.alarm_window_days)
        )

        # P8 Century-Scale OEE v2 Subsystems
        self._init_v2_subsystems()

        self._init_biophysical_scales(
            _N_SCALAR + n_probes * OUTPUT_DIM,
            bounds_scale=self.bounds_scale or 1.0,
        )

    def _init_v2_subsystems(self) -> None:
        self.phylogeny = CoalescentPhylogeny(
            persist_min_days=self.persist_min_days,
            persist_min_gens=self.persist_min_gens,
            persist_alt_gens=self.persist_alt_gens,
        )
        self.bedau = UnboundedBedauTracker(min_count=self.min_component_count)
        self._pers_taxon_history: Deque[Tuple[int, Set[int]]] = deque(maxlen=64)
        self._seen_pers_taxa: Set[int] = set()
        self._last_spectral_q: float = 0.0
        self._last_spectral_q_day: int = -(10 ** 9)
        self._days_per_year: int = 120

        # Red Queen lagged octant histogram history (flora/detox 4D, pathogen/MHC 6D)
        self._rq_hist_flora: Deque[Tuple[int, np.ndarray, np.ndarray]] = deque(maxlen=32)
        self._rq_hist_pathogen: Deque[Tuple[int, np.ndarray, np.ndarray]] = deque(maxlen=32)

        # Immutable Paleontological Chronicle + triggered milestone keys
        self.paleo_chronicle: List[Dict[str, Any]] = []
        self._milestones_triggered: Set[str] = set()
        self._peak_h_act_tier: int = 16
        self._class3_streak: int = 0
        self._null_ext: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ lazy archive property
    @property
    def archive(self) -> Optional[np.ndarray]:
        """Lazy concatenated view of stratified milestones + recent novelty buffer (zero RAM duplication)."""
        ms = self._milestones
        rc = self._recent_archive
        if ms is None and (rc is None or len(rc) == 0):
            return None
        if ms is None:
            return rc[: self.archive_cap] if rc is not None else None
        if rc is None or len(rc) == 0:
            return ms[: self.archive_cap]
        comb = np.concatenate([ms, rc], axis=0)
        return comb[: self.archive_cap]

    @archive.setter
    def archive(self, value: Optional[np.ndarray]) -> None:
        if value is None:
            self._milestones = None
            self._milestone_days = None
            self._recent_archive = None
            self._recent_days = None
        else:
            arr = np.asarray(value, dtype=np.float32)
            self._milestones = arr[: self.archive_cap].copy()
            day_fb = int(self.history[-1]["day"]) if self.history else 0
            self._milestone_days = np.full(len(self._milestones), day_fb, dtype=np.int32)
            self._recent_archive = np.empty((0, arr.shape[1]), dtype=np.float32) if arr.ndim == 2 else None
            self._recent_days = np.empty((0,), dtype=np.int32)

    @property
    def _archive_days(self) -> Optional[np.ndarray]:
        md = self._milestone_days
        rd = self._recent_days
        if md is None and (rd is None or len(rd) == 0):
            return None
        if md is None:
            return rd[: self.archive_cap] if rd is not None else None
        if rd is None or len(rd) == 0:
            return md[: self.archive_cap]
        return np.concatenate([md, rd])[: self.archive_cap]

    def _archive_len(self) -> int:
        m_len = len(self._milestones) if self._milestones is not None else 0
        r_len = len(self._recent_archive) if self._recent_archive is not None else 0
        return min(self.archive_cap, m_len + r_len)

    def _init_biophysical_scales(self, desc_dim: int, bounds_scale: float = 1.0) -> None:
        """Initialize fixed biophysical standardization scales, uniform grid edges, and leader radius."""
        bs = max(1.0, float(bounds_scale))
        mu = np.zeros(desc_dim, dtype=np.float32)
        sd = np.full(desc_dim, _POLICY_SCALE_SD, dtype=np.float32)
        for j, (lo, hi) in enumerate(_SCALAR_BOUNDS):
            if j >= desc_dim:
                break
            if j == 5:
                lo_s, hi_s = lo * bs, hi * bs
            elif j <= 7:
                lo_s, hi_s = lo / bs, hi * bs
            else:
                lo_s, hi_s = lo, hi
            mu[j] = np.float32(0.5 * (lo_s + hi_s))
            sd[j] = np.float32(max(1e-3, 0.25 * (hi_s - lo_s)))
        self._mu = mu
        self._sd = sd

        if self.n_bins >= 3:
            grid_1d = np.linspace(-1.5, 1.5, self.n_bins - 1, dtype=np.float32)
        else:
            grid_1d = np.linspace(-1.5, 1.5, max(2, self.n_bins) + 1, dtype=np.float32)[1:-1]
        self._edges = np.broadcast_to(grid_1d[None, :], (desc_dim, len(grid_1d))).copy()
        sub_bins = max(12, self.n_bins + 4)
        self._sub_edges = np.linspace(-1.5, 1.5, sub_bins - 1, dtype=np.float32)
        pol_dims = max(0, desc_dim - _N_SCALAR)
        n_probes = max(1.0, float(pol_dims) / float(OUTPUT_DIM))
        eff_pol = float(pol_dims) / max(1.0, n_probes * _POLICY_PROBE_REDUNDANCY)
        eff_dim = float(min(_N_SCALAR, desc_dim)) + eff_pol
        self._leader_radius = math.sqrt(max(1.0, eff_dim)) * 0.385

    def __getstate__(self) -> Dict[str, Any]:
        st = dict(self.__dict__)
        # Ensure zero duplicated materialized archive in checkpoints
        st.pop("archive", None)
        st.pop("_archive_days", None)
        return st

    def __setstate__(self, state: Dict[str, Any]) -> None:
        st = dict(state)
        legacy_archive = st.pop("archive", None)
        legacy_archive_days = st.pop("_archive_days", None)
        self.__dict__.update(st)

        if not hasattr(self, "bounds_scale"):
            self.bounds_scale = None
        if not hasattr(self, "persist_min_days"):
            self.persist_min_days = DEFAULT_PERSIST_MIN_DAYS
        if not hasattr(self, "persist_min_gens"):
            self.persist_min_gens = DEFAULT_PERSIST_MIN_GENS
        if not hasattr(self, "persist_alt_gens"):
            self.persist_alt_gens = DEFAULT_PERSIST_ALT_GENS
        if not hasattr(self, "modularity_stride_days"):
            self.modularity_stride_days = 5
        if not hasattr(self, "history_cap"):
            self.history_cap = 1024
        if not hasattr(self, "pop_series_cap"):
            self.pop_series_cap = 2048

        # Upgrade legacy 32-dim probes cleanly to 48-dim INPUT_DIM
        if hasattr(self, "probes") and self.probes is not None and self.probes.shape[1] != INPUT_DIM:
            n_p = int(self.probes.shape[0])
            new_p = self.rng.standard_normal((n_p, INPUT_DIM)).astype(np.float32)
            copy_c = min(int(self.probes.shape[1]), INPUT_DIM)
            new_p[:, :copy_c] = self.probes[:, :copy_c]
            self.probes = new_p
            # Descriptor dimension changed (32x12 -> 48x16), so reset legacy dim-mismatched archives
            legacy_archive = None
            self._milestones = None
            self._milestone_days = None
            self._recent_archive = None
            self._recent_days = None
            self._lag_archive = None
            self._lag_days = None
            self._null_pop = None
            self._null_ext = None

        desc_dim = _N_SCALAR + int(self.probes.shape[0]) * OUTPUT_DIM
        if (
            self._mu is None
            or self._sd is None
            or self._edges is None
            or not hasattr(self, "_sub_edges")
            or self._sub_edges is None
            or len(self._mu) != desc_dim
            or (
                desc_dim > _N_SCALAR
                and not math.isclose(float(self._sd[-1]), float(_POLICY_SCALE_SD), rel_tol=1e-4)
            )
        ):
            self._init_biophysical_scales(desc_dim, bounds_scale=self.bounds_scale or 1.0)

        if not hasattr(self, "_milestones") or self._milestones is None:
            if legacy_archive is not None and len(legacy_archive) > 0 and legacy_archive.shape[1] == desc_dim:
                self._milestones = np.asarray(legacy_archive, dtype=np.float32).copy()
                if legacy_archive_days is not None and len(legacy_archive_days) == len(self._milestones):
                    self._milestone_days = np.asarray(legacy_archive_days, dtype=np.int32).copy()
                else:
                    fb_day = int(self.history[0]["day"]) if self.history else 0
                    self._milestone_days = np.full(len(self._milestones), fb_day, dtype=np.int32)
            else:
                self._milestones = np.empty((0, desc_dim), dtype=np.float32)
                self._milestone_days = np.empty((0,), dtype=np.int32)
        if not hasattr(self, "_milestone_days") or self._milestone_days is None:
            fb_day = int(self.history[0]["day"]) if self.history else 0
            self._milestone_days = np.full(len(self._milestones), fb_day, dtype=np.int32)
        if not hasattr(self, "_recent_archive"):
            self._recent_archive = None
            self._recent_days = None
        if not hasattr(self, "_lag_archive"):
            self._lag_archive = None
        if not hasattr(self, "_lag_days"):
            self._lag_days = None
        if not hasattr(self, "_last_milestone_day"):
            self._last_milestone_day = int(self.history[-1]["day"]) if self.history else -(10 ** 9)

        # Rebuild O(1) convergence tail deque from history if missing
        if not hasattr(self, "_recent_non_skipped") or self._recent_non_skipped is None:
            self._recent_non_skipped = deque(maxlen=max(1, int(self.alarm_window_days)))
            for h in self.history:
                if not h.get("skipped"):
                    self._recent_non_skipped.append(
                        (
                            float(h.get("novelty_rel", 0.0)),
                            float(h.get("new_components", 0.0)),
                            float(h.get("null_new_components", 0.0)),
                            float(h.get("active_components", 1.0)),
                        )
                    )

        # Initialize v2 subsystems if migrating from v4
        if not hasattr(self, "phylogeny") or self.phylogeny is None:
            self._init_v2_subsystems()
        if not hasattr(self, "_null_ext"):
            self._null_ext = None

    def ensure_v2_state(self) -> None:
        """Idempotently guarantee all OEE v2 subsystems and 48x16 probe shapes are initialized."""
        self.__setstate__(self.__dict__)

    # ------------------------------------------------------------------ descriptors
    def _descriptor(self, blob: Any) -> np.ndarray:
        g = blob.genes
        genes = [float(getattr(g, f)) for f in _GENE_FIELDS]
        age = max(1.0, float(blob.age_days))
        life = [
            math.log1p(max(0.0, float(blob.food_eaten_lifetime) / age)),
            math.log1p(max(0.0, float(blob.distance_traveled) / (age * 600.0))),
            math.log1p(max(0.0, float(getattr(blob, "trophallaxis_count", 0)) / age)),
            math.log1p(max(0.0, float(getattr(blob, "bites_won", 0)) / age)),
            math.log1p(
                max(
                    0.0,
                    float(
                        getattr(blob, "foods_stashed", 0)
                        + getattr(blob, "nests_built", 0)
                        + getattr(blob, "rocks_mined", 0)
                    )
                    / age,
                )
            ),
            math.log1p(max(0.0, float(blob.children_count) / age)),
        ]
        pol = probe_policy(blob.brain, self.probes)
        return np.concatenate([np.asarray(genes + life, dtype=np.float32), pol])

    def _descriptors_batch(self, blobs: List[Any], pols: Optional[np.ndarray] = None) -> np.ndarray:
        if pols is None:
            pols = probe_policies_batch([b.brain for b in blobs], self.probes)
        feat = np.empty((len(blobs), _N_SCALAR + pols.shape[1]), dtype=np.float32)
        feat[:, _N_SCALAR:] = pols
        for idx, blob in enumerate(blobs):
            g = blob.genes
            age = max(1.0, float(blob.age_days))
            feat[idx, 0] = float(g.speed)
            feat[idx, 1] = float(g.sense)
            feat[idx, 2] = float(g.size)
            feat[idx, 3] = float(g.drive_energy)
            feat[idx, 4] = float(g.drive_pain)
            feat[idx, 5] = float(g.drive_social)
            feat[idx, 6] = float(g.plasticity_lr)
            feat[idx, 7] = float(g.sigma_mut)
            feat[idx, 8] = float(g.enz_flora)
            feat[idx, 9] = float(g.enz_carrion)
            feat[idx, 10] = float(g.enz_fungus)
            feat[idx, 11] = math.log1p(max(0.0, float(blob.food_eaten_lifetime) / age))
            feat[idx, 12] = math.log1p(max(0.0, float(blob.distance_traveled) / (age * 600.0)))
            feat[idx, 13] = math.log1p(max(0.0, float(getattr(blob, "trophallaxis_count", 0)) / age))
            feat[idx, 14] = math.log1p(max(0.0, float(getattr(blob, "bites_won", 0)) / age))
            feat[idx, 15] = math.log1p(
                max(
                    0.0,
                    float(
                        getattr(blob, "foods_stashed", 0)
                        + getattr(blob, "nests_built", 0)
                        + getattr(blob, "rocks_mined", 0)
                    )
                    / age,
                )
            )
            feat[idx, 16] = math.log1p(max(0.0, float(blob.children_count) / age))
        return feat

    def _standardise(self, D: np.ndarray) -> np.ndarray:
        if self._mu is None or self._sd is None or len(self._mu) != D.shape[1]:
            self._init_biophysical_scales(D.shape[1], bounds_scale=self.bounds_scale or 1.0)
        return (D - self._mu) / self._sd

    @staticmethod
    def _to_metric(Z: np.ndarray) -> np.ndarray:
        """Scale policy probe block by 1/sqrt(redundancy*n_probes) so policies balance morphology/life."""
        if Z.shape[1] <= _N_SCALAR:
            return Z
        n_probes = max(1.0, float(Z.shape[1] - _N_SCALAR) / float(OUTPUT_DIM))
        w_pol = np.float32(1.0 / math.sqrt(max(1.0, n_probes * _POLICY_PROBE_REDUNDANCY)))
        out = Z.copy()
        out[:, _N_SCALAR:] *= w_pol
        return out

    @staticmethod
    def _knn_dist(X: np.ndarray, A: np.ndarray, k: int, exclude_self: bool = False) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float32)
        a2 = (A * A).sum(1)
        kk = min(k + (1 if exclude_self else 0), len(A))
        for s in range(0, len(X), 128):
            xb = X[s : s + 128]
            d2 = (xb * xb).sum(1)[:, None] + a2[None, :] - 2.0 * xb @ A.T
            np.maximum(d2, 0.0, out=d2)
            part = np.partition(d2, kk - 1, axis=1)[:, :kk]
            if exclude_self:
                part = np.sort(part, axis=1)[:, 1:]
            out[s : s + 128] = np.sqrt(part.mean(axis=1))
        return out

    def _matched_excess_novelty(self, Z_m: np.ndarray, ref_m: np.ndarray, denom: float) -> float:
        """Sample-size-matched excess kNN novelty over balanced historical and current dispersion."""
        n = len(Z_m)
        m = len(ref_m)
        if n <= 1 or m == 0:
            return 0.0
        target = min(m, n - 1)
        k_eff = max(min(self.k, target), min(16, max(1, target // 4)))
        if k_eff <= 0:
            return 0.0
        if target < n - 1:
            z_w = Z_m[self.rng.choice(n, target, replace=False)]
            w_yy = float((self._knn_dist(z_w, z_w, k_eff, exclude_self=True) ** 2).mean())
        else:
            w_yy = float((self._knn_dist(Z_m, Z_m, k_eff, exclude_self=True) ** 2).mean())

        n_draws = 1 if m <= target else 3
        h_acc = 0.0
        wxx_acc = 0.0
        for _ in range(n_draws):
            r_sub = ref_m if m <= target else ref_m[self.rng.choice(m, target, replace=False)]
            h_acc += float((self._knn_dist(Z_m, r_sub, k_eff) ** 2).mean())
            if len(r_sub) > k_eff:
                wxx_acc += float((self._knn_dist(r_sub, r_sub, k_eff, exclude_self=True) ** 2).mean())
            else:
                wxx_acc += w_yy

        w_base = 0.5 * (w_yy + wxx_acc / float(n_draws))
        se_pad = w_base * (0.20 / math.sqrt(max(2.0, float(target))))
        excess_sq = max(0.0, (h_acc / float(n_draws)) - w_base - se_pad)
        return math.sqrt(excess_sq) / max(denom, 1e-3)

    def _thin_milestones_stratified(self, milestone_cap: int) -> None:
        """Retain stratified anchors across all observed epochs without losing early/mid anchors."""
        if self._milestones is None or self._milestone_days is None:
            return
        total = len(self._milestones)
        if total <= milestone_cap:
            return
        days = self._milestone_days
        d_min = int(days.min())
        d_max = int(days.max())
        if d_max <= d_min:
            keep = np.sort(self.rng.choice(total, milestone_cap, replace=False))
            self._milestones = self._milestones[keep]
            self._milestone_days = self._milestone_days[keep]
            return

        bins = np.floor((days - d_min) / max(1.0, float(d_max - d_min + 1)) * _N_EPOCH_STRATA).astype(np.int32)
        bins = np.clip(bins, 0, _N_EPOCH_STRATA - 1)
        groups = [np.flatnonzero(bins == s) for s in range(_N_EPOCH_STRATA) if np.any(bins == s)]
        groups.sort(key=len)
        remaining_cap = int(milestone_cap)
        n_strata = len(groups)
        kept_chunks: List[np.ndarray] = []
        for idx_s, idxs in enumerate(groups):
            rem_strata = n_strata - idx_s
            quota = remaining_cap // rem_strata
            count = len(idxs)
            if count <= quota:
                kept_chunks.append(idxs)
                remaining_cap -= count
            elif quota > 0:
                kept_chunks.append(np.sort(self.rng.choice(idxs, quota, replace=False)))
                remaining_cap -= quota

        keep = np.sort(np.concatenate(kept_chunks)) if kept_chunks else np.empty((0,), dtype=np.intp)
        self._milestones = self._milestones[keep]
        self._milestone_days = self._milestone_days[keep]

    def _update_archive(self, Z: np.ndarray, day: int) -> None:
        """Update stratified historical milestone bank + rolling recent novelty buffer (zero duplicate array)."""
        n = len(Z)
        d = Z.shape[1]
        milestone_cap = max(16, self.archive_cap // 2)
        if self._milestones is None or self._milestone_days is None or len(self._milestones) == 0:
            n_init = min(n, milestone_cap)
            idx = np.sort(self.rng.choice(n, n_init, replace=False)) if n > n_init else np.arange(n)
            self._milestones = Z[idx].copy()
            self._milestone_days = np.full(len(idx), day, dtype=np.int32)
            self._last_milestone_day = day
            self._recent_archive = np.empty((0, d), dtype=np.float32)
            self._recent_days = np.empty((0,), dtype=np.int32)
        else:
            chosen_mask = np.zeros(n, dtype=bool)
            if day > self._last_milestone_day:
                per_day = min(n, max(16, self.archive_cap // 40))
                idx = np.sort(self.rng.choice(n, per_day, replace=False)) if n > per_day else np.arange(n)
                chosen_mask[idx] = True
                self._milestones = np.concatenate([self._milestones, Z[idx]], axis=0)
                self._milestone_days = np.concatenate(
                    [self._milestone_days, np.full(len(idx), day, dtype=np.int32)]
                )
                self._thin_milestones_stratified(milestone_cap)
                self._last_milestone_day = day

            ref = self.archive if self._archive_len() > 0 else self._milestones
            if ref is None:
                raise RuntimeError("OEE archive reference is unexpectedly None after initialization")
            Z_m = self._to_metric(Z)
            ref_m = self._to_metric(ref)
            k_cur = min(self.k, len(ref_m))
            cur_nov = self._knn_dist(Z_m, ref_m, k_cur)
            if self._rho <= 0.0:
                self._rho = float(np.percentile(cur_nov, 75))
            added = (cur_nov > self._rho) & (~chosen_mask)
            self._rho = 0.95 * self._rho + 0.05 * float(np.percentile(cur_nov, 75))
            if added.any():
                add_z = Z[added]
                add_d = np.full(len(add_z), day, dtype=np.int32)
                if self._recent_archive is None or self._recent_days is None or len(self._recent_archive) == 0:
                    self._recent_archive = add_z.copy()
                    self._recent_days = add_d
                else:
                    self._recent_archive = np.concatenate([self._recent_archive, add_z], axis=0)
                    self._recent_days = np.concatenate([self._recent_days, add_d])
            recent_cap = max(16, self.archive_cap - len(self._milestones))
            if self._recent_archive is not None and len(self._recent_archive) > recent_cap:
                self._recent_archive = self._recent_archive[-recent_cap:]
                if self._recent_days is not None:
                    self._recent_days = self._recent_days[-recent_cap:]

        n_lag = min(n, _LAG_PER_DAY)
        lag_idx = np.sort(self.rng.choice(n, n_lag, replace=False)) if n > n_lag else np.arange(n)
        lag_z = Z[lag_idx].copy()
        lag_d = np.full(len(lag_idx), day, dtype=np.int32)
        if self._lag_archive is None or self._lag_days is None or len(self._lag_archive) == 0:
            self._lag_archive = lag_z
            self._lag_days = lag_d
        else:
            keep_mask = (self._lag_days >= (day - _LAG_WINDOW_DAYS)) & (self._lag_days != day)
            if keep_mask.any():
                self._lag_archive = np.concatenate([self._lag_archive[keep_mask], lag_z], axis=0)
                self._lag_days = np.concatenate([self._lag_days[keep_mask], lag_d])
            else:
                self._lag_archive = lag_z
                self._lag_days = lag_d

    # ------------------------------------------------------------------ 4-Axis MODES & MET detectors
    def _compute_modes_metrics(
        self,
        living: List[Any],
        blob_hashes: List[int],
        pers_indices: List[int],
        Z_m: np.ndarray,
        denom: float,
        day: int,
        world: Any,
    ) -> Dict[str, Any]:
        n_pers = len(pers_indices)
        pers_taxa: Set[int] = {blob_hashes[i] for i in pers_indices}

        # 1. Change Potential: Jaccard turnover of persistent taxon set vs lagged persistent snapshot
        change_pot = 0.0
        if pers_taxa and self._pers_taxon_history:
            # Pick lagged snapshot ~10 days old (or oldest available)
            ref_taxa: Optional[Set[int]] = None
            for d_old, t_old in self._pers_taxon_history:
                if day - d_old >= 10 and t_old:
                    ref_taxa = t_old
            if ref_taxa is None:
                for _, t_old in self._pers_taxon_history:
                    if t_old:
                        ref_taxa = t_old
                        break
            if ref_taxa:
                union = len(pers_taxa | ref_taxa)
                inter = len(pers_taxa & ref_taxa)
                change_pot = 1.0 - (float(inter) / float(max(1, union)))

        # 2. Novelty Potential: unseen persistent signatures + lagged kNN on persistent cohort
        novelty_pot = 0.0
        if pers_taxa:
            unseen = len(pers_taxa - self._seen_pers_taxa)
            frac_unseen = float(unseen) / float(len(pers_taxa))
            knn_p = 0.0
            if n_pers >= 4 and self._lag_archive is not None and self._lag_days is not None:
                lag_mask = self._lag_days <= (day - _MILESTONE_LAG_DAYS)
                if lag_mask.any():
                    z_p = Z_m[np.asarray(pers_indices, dtype=np.intp)]
                    knn_p = self._matched_excess_novelty(z_p, self._to_metric(self._lag_archive[lag_mask]), denom)
            novelty_pot = 0.5 * frac_unseen + 0.5 * min(1.0, knn_p)
            if len(self._seen_pers_taxa) < 200_000:
                self._seen_pers_taxa.update(pers_taxa)

        self._pers_taxon_history.append((day, pers_taxa))

        # 3. Complexity Potential: upper envelope over active neural/colony/role/chemical axes + strided Q
        cohort = [living[i] for i in pers_indices] if n_pers >= 4 else living
        h_acts = []
        s_acts = []
        r_acts = []
        col_sizes = []
        roles_seen: Set[int] = set()
        multicell = getattr(world, "multicell", None)
        for b in cohort:
            br = getattr(b, "brain", None)
            if br is not None:
                h_acts.append(int(getattr(br, "active_hidden_count", 0) or (br.config.width * br.config.depth)))
                s_acts.append(int(getattr(br, "active_synapse_count", 0) or sum(w.size for w in br.weights)))
                r_acts.append(int(getattr(br, "active_recurrent_dim", 0) or getattr(br, "recurrent_dim", 0)))
            csz = int(getattr(b, "colony_size", 1) or 1)
            erole = int(getattr(b, "epigenetic_role", 0) or 0)
            if multicell is not None:
                sl = getattr(b, "_soa_idx", -1)
                if isinstance(sl, int) and 0 <= sl < multicell.capacity:
                    csz = int(multicell.colony_size[sl])
                    erole = int(multicell.epigenetic_role[sl])
            col_sizes.append(csz)
            if erole > 0:
                roles_seen.add(erole)

        p95_h = float(np.percentile(h_acts, 95)) if h_acts else 0.0
        p95_s = float(np.percentile(s_acts, 95)) if s_acts else 0.0
        p95_r = float(np.percentile(r_acts, 95)) if r_acts else 0.0
        p95_col = float(np.percentile(col_sizes, 95)) if col_sizes else 1.0
        max_h = int(max(h_acts)) if h_acts else 0
        mean_h = float(np.mean(h_acts)) if h_acts else 0.0
        mean_s = float(np.mean(s_acts)) if s_acts else 0.0
        mean_r = float(np.mean(r_acts)) if r_acts else 0.0

        # Strided Newman Spectral Modularity Q (Day 1 + every 5..10 days, < 1.6 ms per call)
        if day <= 1 or (day - self._last_spectral_q_day) >= self.modularity_stride_days:
            brains_q = [b.brain for b in cohort if getattr(b, "brain", None) is not None]
            if brains_q:
                try:
                    mean_q, _ = compute_batch_spectral_modularity_q(brains_q, max_sample=64, rng=self.rng)
                    self._last_spectral_q = float(mean_q)
                    self._last_spectral_q_day = day
                except Exception as exc:
                    _logger.warning("Spectral modularity Q computation failed on day %d: %s", day, exc)

        # Composite complexity envelope (unbounded log growth as H_act, synapses, colonies & roles grow)
        complexity_pot = (
            math.log1p(p95_h / 16.0)
            + 0.4 * math.log1p(p95_s / 512.0)
            + 0.5 * math.log1p(p95_r / 4.0)
            + 0.8 * math.log1p(max(0.0, p95_col - 1.0))
            + 0.35 * float(len(roles_seen))
            + max(0.0, self._last_spectral_q)
        )

        # 4. Ecological Potential: food-web flux entropy + spatial biome beta-diversity + weak-link balance
        telemetry = getattr(world, "telemetry", None)
        dc = getattr(telemetry, "daily_counters", None) or {}
        fbk = dc.get("foraged_by_kind") or {}
        web_fluxes = [
            float(fbk.get("sprout", 0)),
            float(fbk.get("fruit", 0)),
            float(fbk.get("carcass", 0)),
            float(fbk.get("fungus", 0)),
            float(fbk.get("stash", 0)),
            float(dc.get("predation_bites", 0)),
            float(dc.get("trophallaxis_count", 0)),
            float(dc.get("rocks_mined", 0)),
        ]
        flux_arr = np.asarray([f for f in web_fluxes if f > 0.0], dtype=np.float64)
        if flux_arr.size > 1:
            fp = flux_arr / float(flux_arr.sum())
            h_web = max(0.0, float(-(fp * np.log(fp)).sum()))
            # Weak-link stability: share of active links with moderate flux (0.02..0.40)
            weak_links = float(np.mean((fp >= 0.02) & (fp <= 0.40)))
        else:
            h_web = 0.0
            weak_links = 0.0

        # Spatial biome beta-diversity across 4 latitude bands (2x2 or 4 latitude strips)
        w_cfg = getattr(world, "world_cfg", None)
        arena_h = float(getattr(w_cfg, "height", 6000.0)) if w_cfg is not None else 6000.0
        band_guilds: List[Dict[str, int]] = [{}, {}, {}, {}]
        for b in living:
            by = float(getattr(b, "y", 0.0))
            b_idx = min(3, max(0, int((by / max(1.0, arena_h)) * 4.0)))
            gn = _infer_guild_name(b.genes)
            band_guilds[b_idx][gn] = band_guilds[b_idx].get(gn, 0) + 1
        guild_names = ("herbivore", "scavenger", "saprophyte", "generalist")
        band_vecs = []
        for bg in band_guilds:
            tot_b = sum(bg.values())
            if tot_b >= 2:
                band_vecs.append(np.asarray([bg.get(g, 0) / float(tot_b) for g in guild_names], dtype=np.float64))
        if len(band_vecs) >= 2:
            # Jensen-Shannon divergence across populated latitude bands
            m_dist = np.mean(band_vecs, axis=0)
            h_m = -float(np.sum(m_dist[m_dist > 0] * np.log(m_dist[m_dist > 0])))
            h_avg = float(
                np.mean([-float(np.sum(v[v > 0] * np.log(v[v > 0]))) for v in band_vecs])
            )
            beta_div = max(0.0, h_m - h_avg)
        else:
            beta_div = 0.0

        eco_pot = 0.45 * (h_web / math.log(8.0)) + 0.35 * min(1.0, beta_div / 0.7) + 0.20 * weak_links

        return {
            "persistent_count": int(n_pers),
            "change_potential": round(change_pot, 4),
            "novelty_potential": round(novelty_pot, 4),
            "complexity_potential": round(complexity_pot, 4),
            "ecological_potential": round(eco_pot, 4),
            "modes_change": round(change_pot, 4),
            "modes_novelty": round(novelty_pot, 4),
            "modes_complexity": round(complexity_pot, 4),
            "modes_ecology": round(eco_pot, 4),
            "spectral_modularity_q": round(self._last_spectral_q, 4),
            "food_web_entropy": round(h_web, 4),
            "spatial_beta_diversity": round(beta_div, 4),
            "mean_active_neurons": round(mean_h, 2),
            "max_active_neurons": int(max_h),
            "mean_active_synapses": round(mean_s, 1),
            "mean_active_recurrent": round(mean_r, 2),
            "unique_epigenetic_roles": int(len(roles_seen)),
        }

    def _compute_met_and_red_queen(
        self,
        living: List[Any],
        pols_eff: np.ndarray,
        day: int,
        world: Any,
        *,
        living_all: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        n = len(living)
        multicell = getattr(world, "multicell", None)
        soa_ref = getattr(world, "blob_soa", None)

        # ---- 1. MTI (Multicellularity Transition Index) & 2. DoL (Goldsby clonal positional-R^2) ----
        mti_biomass = 0.0
        mti_clonal_fid = 0.0
        dol_r2 = 0.0
        n_multi_col = 0
        max_col_sz = 1
        chimeric_blobs = 0
        chimera_denom = max(1, n)

        if multicell is not None and soa_ref is not None:
            soa = soa_ref
            n_alive = min(
                int(getattr(soa, "count", 0)),
                int(multicell.colony_size.shape[0]),
                int(multicell.colony_id.shape[0]),
            )
            if n_alive > 0:
                chimera_denom = n_alive
                csz = multicell.colony_size[:n_alive]
                is_cl = multicell.is_clonal_colony[:n_alive]
                en = np.maximum(0.0, np.asarray(soa.energy[:n_alive], dtype=np.float64))
                tot_e = float(en.sum())
                in_col3 = csz >= 3
                mti_biomass = float(en[in_col3].sum()) / tot_e if tot_e > 0.0 else float(np.mean(in_col3))
                n_in_col3 = int(np.sum(in_col3))
                if n_in_col3 > 0:
                    mti_clonal_fid = float(np.sum(in_col3 & (is_cl == 1))) / float(n_in_col3)
                max_col_sz = int(csz.max()) if n_alive > 0 else 1
                col_ids = set(
                    int(c) for c, s in zip(multicell.colony_id[:n_alive], csz, strict=True) if int(s) >= 2
                )
                n_multi_col = len(col_ids)
                chimeric_blobs = int(np.sum((csz >= 2) & (is_cl == 0)))
                if compute_clonal_dol_metrics is not None:
                    dol_res = compute_clonal_dol_metrics(
                        n_alive,
                        multicell.bond_deg,
                        multicell.colony_id,
                        multicell.colony_size,
                        multicell.is_clonal_colony,
                        multicell.trait_mult,
                        hue=getattr(soa, "hue", None),
                        speed=getattr(soa, "speed", None),
                        sense=getattr(soa, "sense", None),
                        size=getattr(soa, "size", None),
                        enz_flora=getattr(soa, "enz_flora", None),
                        enz_carrion=getattr(soa, "enz_carrion", None),
                        enz_fungus=getattr(soa, "enz_fungus", None),
                    )
                    dol_r2 = float(dol_res.get("dol_r2", 0.0))
        else:
            # Fallback reading directly from blob attributes (for synthetic/unit tests)
            tot_e = 0.0
            col3_e = 0.0
            col3_cnt = 0
            clonal3_cnt = 0
            cids: Set[int] = set()
            for b in living:
                be = max(0.0, float(getattr(b, "energy", 1.0)))
                tot_e += be
                cs = int(getattr(b, "colony_size", 1) or 1)
                if cs > max_col_sz:
                    max_col_sz = cs
                if cs >= 2:
                    cids.add(int(getattr(b, "colony_id", getattr(b, "id", 0))))
                    if not bool(getattr(b, "is_clonal_colony", False)):
                        chimeric_blobs += 1
                if cs >= 3:
                    col3_e += be
                    col3_cnt += 1
                    if bool(getattr(b, "is_clonal_colony", False)):
                        clonal3_cnt += 1
            n_multi_col = len(cids)
            mti_biomass = (col3_e / tot_e) if tot_e > 0.0 else 0.0
            mti_clonal_fid = (clonal3_cnt / float(col3_cnt)) if col3_cnt > 0 else 0.0

        mti = 0.70 * mti_biomass + 0.30 * mti_clonal_fid

        # ---- 3. SEI (Symbiosis & Endosymbiosis Index) ----
        symb_cnt = 0
        infected_cnt = 0
        for b in living:
            inf_sid, inf_ld, symb_sid, symb_str = _get_blob_pathogen_state(b, soa_ref)
            if symb_sid >= 0 and symb_str > 0.0:
                symb_cnt += 1
            if inf_sid >= 0 and inf_ld > 0.0:
                infected_cnt += 1
        symb_frac = float(symb_cnt) / float(max(1, n))
        chimera_frac = float(chimeric_blobs) / float(max(1, chimera_denom))
        # Endozoochorous palatable flora fraction
        endozoo_frac = 0.0
        food_soa = getattr(world, "food_soa", None)
        if food_soa is not None and int(getattr(food_soa, "count", 0)) > 0:
            fcnt = int(food_soa.count)
            pal = getattr(food_soa, "palatability", None)
            kind = getattr(food_soa, "kind", None)
            if pal is not None and kind is not None:
                flora_mask = (kind[:fcnt] == 0) | (kind[:fcnt] == 1) | (kind[:fcnt] == 2)
                n_flora = int(np.sum(flora_mask))
                if n_flora > 0:
                    endozoo_frac = float(np.mean(pal[:fcnt][flora_mask] > 0.5))
        endozoo_excess = max(0.0, (endozoo_frac - 0.50) * 2.0)
        sei = min(1.0, 0.50 * symb_frac + 0.30 * chimera_frac + 0.20 * endozoo_excess)

        # ---- 4. CIR (Cultural Inheritance Ratio via 12-probe dW cosine delta) ----
        # Include age-0 juveniles from `living_all` and scan the FULL demonstrator set (never [:32])
        cir = 0.0
        cir_pool = living_all if living_all is not None else living
        living_pol_idx: Dict[int, int] = {id(b): i for i, b in enumerate(living)}
        juv_blobs: List[Any] = []
        demo_blobs: List[Any] = []
        for b in cir_pool:
            br = getattr(b, "brain", None)
            if br is None:
                continue
            stage = int(
                getattr(b, "life_stage", 1)
                if hasattr(b, "life_stage")
                else (0 if getattr(b, "age_days", 2) <= 2 else 1)
            )
            has_innate = bool(getattr(br, "innate_weights", None))
            if stage == 0 and has_innate:
                juv_blobs.append(b)
            elif stage >= 1:
                demo_blobs.append(b)
        if juv_blobs and demo_blobs:
            if len(juv_blobs) > 32:
                pick_j = self.rng.choice(len(juv_blobs), 32, replace=False)
                juv_sub = [juv_blobs[int(i)] for i in pick_j]
            else:
                juv_sub = juv_blobs
            demo_x = np.asarray([float(getattr(db, "x", 0.0)) for db in demo_blobs], dtype=np.float64)
            demo_y = np.asarray([float(getattr(db, "y", 0.0)) for db in demo_blobs], dtype=np.float64)
            paired_demos: List[Any] = []
            for jb in juv_sub:
                jx = float(getattr(jb, "x", 0.0))
                jy = float(getattr(jb, "y", 0.0))
                d2 = (demo_x - jx) ** 2 + (demo_y - jy) ** 2
                paired_demos.append(demo_blobs[int(np.argmin(d2))])

            # Reuse precomputed `pols_eff` rows when available; batch-probe only unsampled/age-0 blobs
            missing_map: Dict[int, int] = {}
            missing_brains: List[Any] = []
            for b in (*juv_sub, *paired_demos):
                bid_key = id(b)
                if bid_key not in living_pol_idx and bid_key not in missing_map:
                    missing_map[bid_key] = len(missing_brains)
                    missing_brains.append(b.brain)
            missing_pols = (
                probe_policies_batch(missing_brains, self.probes)
                if missing_brains
                else np.empty((0, pols_eff.shape[1]), dtype=np.float32)
            )

            def _resolve_pols(blobs_seq: Sequence[Any]) -> np.ndarray:
                out = np.empty((len(blobs_seq), pols_eff.shape[1]), dtype=np.float32)
                for row_i, b_obj in enumerate(blobs_seq):
                    bk = id(b_obj)
                    if bk in living_pol_idx:
                        out[row_i] = pols_eff[living_pol_idx[bk]]
                    else:
                        out[row_i] = missing_pols[missing_map[bk]]
                return out

            p_juv_eff = _resolve_pols(juv_sub)
            p_demo_eff = _resolve_pols(paired_demos)
            p_juv_base = probe_policies_batch([jb.brain for jb in juv_sub], self.probes, use_innate=True)
            cos_eff = _cosine_sim_rows(p_juv_eff, p_demo_eff)
            cos_base = _cosine_sim_rows(p_juv_base, p_demo_eff)
            cir = float(np.mean(cos_eff - cos_base))

        # ---- 5. V_RQ (Red Queen Velocity — Binned Octant Wasserstein Shift + Lagged Cross-Corr) ----
        detox_list = []
        mhc_list = []
        for b in living:
            dv = getattr(b, "detox_vec", getattr(getattr(b, "genes", None), "detox_vec", None))
            if dv is not None and len(dv) >= 4:
                detox_list.append(dv[:4])
            g_b = getattr(b, "genes", None)
            ma = None
            mb = None
            if soa_ref is not None:
                bd = getattr(b, "__dict__", None)
                if bd is not None and bd.get("_soa_ref") is soa_ref:
                    sl = bd.get("_soa_idx", -1)
                    if isinstance(sl, int) and 0 <= sl < int(soa_ref.count):
                        ma = soa_ref.mhc_1[sl, :6]
                        mb = soa_ref.mhc_2[sl, :6]
            if ma is None:
                ma = getattr(b, "mhc_a", getattr(g_b, "mhc_a", getattr(g_b, "mhc_1", None)))
            if mb is None:
                mb = getattr(b, "mhc_b", getattr(g_b, "mhc_b", getattr(g_b, "mhc_2", None)))
            if ma is not None and len(ma) >= 6:
                mhc_list.append(ma[:6])
            if mb is not None and len(mb) >= 6:
                mhc_list.append(mb[:6])
        h_detox = _octant_hist_4d(np.asarray(detox_list, dtype=np.float32)) if detox_list else np.zeros(16)
        h_mhc = _octant_hist_6d(np.asarray(mhc_list, dtype=np.float32)) if mhc_list else np.zeros(64)

        h_flora = np.zeros(16)
        if food_soa is not None and int(getattr(food_soa, "count", 0)) > 0:
            fcnt = int(food_soa.count)
            tvec = getattr(food_soa, "toxin_vec", None)
            if tvec is not None:
                h_flora = _octant_hist_4d(tvec[:fcnt])

        h_path = np.zeros(64)
        w_cfg_rq = getattr(world, "world_cfg", None)
        pathogens_on = bool(getattr(w_cfg_rq, "pathogens_enabled", True)) if w_cfg_rq is not None else True
        pathogens = getattr(world, "pathogens", None) if pathogens_on else None
        if pathogens is not None:
            epi_arr = getattr(pathogens, "epitope", None)
            active_mask = getattr(pathogens, "active", None)
            if epi_arr is not None and active_mask is not None and np.any(active_mask):
                h_path = _octant_hist_6d(epi_arr[active_mask])

        v_rq_flora = 0.0
        v_rq_path = 0.0
        rq_lag_corr = 0.0
        if self._rq_hist_flora and h_detox.sum() > 0.0 and h_flora.sum() > 0.0:
            ref_d, ref_det, ref_fl = self._rq_hist_flora[0]
            for d_old, det_old, fl_old in self._rq_hist_flora:
                if day - d_old >= 5:
                    ref_d, ref_det, ref_fl = d_old, det_old, fl_old
            if ref_det.sum() > 0.0 and ref_fl.sum() > 0.0:
                dt_rq = max(1.0, float(day - ref_d))
                l1_det = _hist_l1_wasserstein(h_detox, ref_det)
                l1_fl = _hist_l1_wasserstein(h_flora, ref_fl)
                v_rq_flora = math.sqrt(max(0.0, l1_det) * max(0.0, l1_fl)) * (10.0 / dt_rq)
                rq_lag_corr = max(rq_lag_corr, _hist_corr(h_detox, ref_fl))
        if self._rq_hist_pathogen and h_mhc.sum() > 0.0 and h_path.sum() > 0.0:
            ref_d, ref_mhc, ref_pa = self._rq_hist_pathogen[0]
            for d_old, mhc_old, pa_old in self._rq_hist_pathogen:
                if day - d_old >= 5:
                    ref_d, ref_mhc, ref_pa = d_old, mhc_old, pa_old
            if ref_mhc.sum() > 0.0 and ref_pa.sum() > 0.0:
                dt_rq = max(1.0, float(day - ref_d))
                l1_mhc = _hist_l1_wasserstein(h_mhc, ref_mhc)
                l1_pa = _hist_l1_wasserstein(h_path, ref_pa)
                v_rq_path = math.sqrt(max(0.0, l1_mhc) * max(0.0, l1_pa)) * (10.0 / dt_rq)
                rq_lag_corr = max(rq_lag_corr, _hist_corr(h_mhc, ref_pa))

        if h_detox.sum() > 0.0 and h_flora.sum() > 0.0:
            self._rq_hist_flora.append((day, h_detox, h_flora))
        if h_mhc.sum() > 0.0 and h_path.sum() > 0.0:
            self._rq_hist_pathogen.append((day, h_mhc, h_path))
        v_rq = 0.5 * (v_rq_flora + v_rq_path) if (v_rq_flora > 0 and v_rq_path > 0) else max(v_rq_flora, v_rq_path)

        # ---- 6. NCI (Niche Construction Impact Index — strictly organism-engineered niches) ----
        # Excludes natural terrain humus; counts only built shelters, secreted pheromones, and cached stashes.
        nci = 0.0
        soil = getattr(world, "soil", None)
        shelter = getattr(soil, "shelter_buffer", None) if soil is not None else None
        pher = getattr(soil, "pheromones", None) if soil is not None else None
        humus_ref = getattr(soil, "humus", None) if soil is not None else None
        if shelter is not None:
            ny, nx = int(shelter.shape[0]), int(shelter.shape[1])
        elif pher is not None and pher.ndim >= 3:
            ny, nx = int(pher.shape[1]), int(pher.shape[2])
        elif humus_ref is not None:
            ny, nx = int(humus_ref.shape[0]), int(humus_ref.shape[1])
        else:
            ny, nx = 60, 80
        w_cfg = getattr(world, "world_cfg", None)
        aw = float(getattr(w_cfg, "width", 8000.0)) if w_cfg is not None else 8000.0
        ah = float(getattr(w_cfg, "height", 6000.0)) if w_cfg is not None else 6000.0

        stash_tiles: Set[Tuple[int, int]] = set()
        if food_soa is not None and int(getattr(food_soa, "count", 0)) > 0:
            fcnt = int(food_soa.count)
            f_kind = getattr(food_soa, "kind", None)
            f_x = getattr(food_soa, "x", None)
            f_y = getattr(food_soa, "y", None)
            if f_kind is not None and f_x is not None and f_y is not None:
                stash_idxs = np.flatnonzero(f_kind[:fcnt] == 4)
                if stash_idxs.size > 0:
                    inv_aw = nx / max(1.0, aw)
                    inv_ah = ny / max(1.0, ah)
                    for si in stash_idxs:
                        stx = min(nx - 1, max(0, int(float(f_x[si]) * inv_aw)))
                        sty = min(ny - 1, max(0, int(float(f_y[si]) * inv_ah)))
                        stash_tiles.add((sty, stx))
        else:
            foods_seq = getattr(world, "foods", None)
            if foods_seq:
                inv_aw = nx / max(1.0, aw)
                inv_ah = ny / max(1.0, ah)
                for f_obj in foods_seq:
                    if getattr(f_obj, "kind", None) == "stash":
                        stx = min(nx - 1, max(0, int(float(getattr(f_obj, "x", 0.0)) * inv_aw)))
                        sty = min(ny - 1, max(0, int(float(getattr(f_obj, "y", 0.0)) * inv_ah)))
                        stash_tiles.add((sty, stx))

        if soil is not None or stash_tiles:
            eng_perf: List[float] = []
            ctrl_perf: List[float] = []
            for b in living:
                tx = min(nx - 1, max(0, int(float(getattr(b, "x", 0.0)) / max(1.0, aw) * nx)))
                ty = min(ny - 1, max(0, int(float(getattr(b, "y", 0.0)) / max(1.0, ah) * ny)))
                is_eng = False
                if shelter is not None and float(shelter[ty, tx]) > 0.05:
                    is_eng = True
                elif pher is not None and float(np.sum(pher[:, ty, tx])) > 0.15:
                    is_eng = True
                elif (ty, tx) in stash_tiles:
                    is_eng = True
                perf = float(getattr(b, "children_count", 0)) + 0.02 * float(getattr(b, "energy", 0.0))
                if is_eng:
                    eng_perf.append(perf)
                else:
                    ctrl_perf.append(perf)
            if len(eng_perf) >= 3 and len(ctrl_perf) >= 3:
                mean_eng = float(np.mean(eng_perf)) + 0.1
                mean_ctrl = float(np.mean(ctrl_perf)) + 0.1
                nci = max(-1.0, min(2.0, math.log(mean_eng / mean_ctrl)))

        return {
            "mti": round(mti, 4),
            "mti_biomass_fraction": round(mti_biomass, 4),
            "mti_clonal_bottleneck": round(mti_clonal_fid, 4),
            "dol_r2": round(dol_r2, 4),
            "sei": round(sei, 4),
            "symb_fraction": round(symb_frac, 4),
            "chimera_fraction": round(chimera_frac, 4),
            "cir": round(cir, 4),
            "v_rq": round(v_rq, 4),
            "v_rq_flora": round(v_rq_flora, 4),
            "v_rq_pathogen": round(v_rq_path, 4),
            "rq_lag_corr": round(rq_lag_corr, 4),
            "nci": round(nci, 4),
            "infected_fraction": round(float(infected_cnt) / float(max(1, n)), 4),
            "multicell_colonies": int(n_multi_col),
            "max_colony_size": int(max_col_sz),
        }

    def _record_paleo_milestones(self, day: int, rec: Dict[str, Any]) -> None:
        """Append immutable timestamped Paleontological Chronicle events on MET threshold crossings."""
        def _emit(key: str, kind: str, title: str, value: float) -> None:
            if key in self._milestones_triggered:
                return
            self._milestones_triggered.add(key)
            self.paleo_chronicle.append(
                {
                    "day": int(day),
                    "year": round(float(day) / float(max(1, self._days_per_year)), 2),
                    "key": key,
                    "kind": kind,
                    "title": title,
                    "value": round(float(value), 4),
                }
            )
            if len(self.paleo_chronicle) > 256:
                self.paleo_chronicle = self.paleo_chronicle[:64] + self.paleo_chronicle[-192:]

        if rec.get("mti", 0.0) >= 0.10:
            _emit("first_multicellular_transition", "met_milestone", "Multicellularity Transition (MTI >= 0.10)", rec["mti"])
        if rec.get("dol_r2", 0.0) >= 0.35:
            _emit("soma_germ_dol", "met_milestone", "Clonal Soma-Germ Division of Labor (DoL >= 0.35)", rec["dol_r2"])
        if rec.get("sei", 0.0) >= 0.12 and (
            rec.get("symb_fraction", 0.0) >= 0.03 or rec.get("chimera_fraction", 0.0) >= 0.05
        ):
            _emit("symbiosis_emergence", "met_milestone", "Endosymbiosis / Chimeric Mutualism (SEI >= 0.12)", rec["sei"])
        if rec.get("cir", 0.0) >= 0.05:
            _emit("cultural_inheritance", "met_milestone", "Somatic Cultural Inheritance (CIR >= 0.05)", rec["cir"])
        if rec.get("v_rq", 0.0) >= 0.15:
            _emit("red_queen_arms_race", "met_milestone", "Red Queen Co-Evolutionary Arms Race (V_RQ >= 0.15)", rec["v_rq"])
        if rec.get("nci", 0.0) >= 0.15:
            _emit("niche_construction", "met_milestone", "Ecological Niche Construction Impact (NCI >= 0.15)", rec["nci"])

        if rec.get("bedau_class", 1) == 3:
            self._class3_streak += 1
            if self._class3_streak >= 10:
                _emit(
                    "bedau_class_3_sustained",
                    "met_milestone",
                    "Sustained Bedau Class-3 Unbounded Evolution",
                    float(rec.get("total_unique_components", 0)),
                )
        else:
            self._class3_streak = 0

        max_h = int(rec.get("max_active_neurons", 0))
        for tier in (32, 48, 64, 96, 128, 192, 256):
            if max_h >= tier and tier > self._peak_h_act_tier:
                self._peak_h_act_tier = tier
                _emit(f"cognitive_tier_{tier}", "met_milestone", f"Cognitive Expansion Reached H_act >= {tier}", float(max_h))

    # ------------------------------------------------------------------ main entry
    def observe(self, world: Any) -> Dict[str, Any]:
        wcfg = getattr(world, "world_cfg", None)
        if wcfg is not None:
            dpy = int(getattr(wcfg, "days_per_year", 0) or 0)
            if dpy >= 16:
                self._days_per_year = dpy
        if self.bounds_scale is None:
            raw_bs = getattr(wcfg, "gene_bounds_scale", 1.0) if wcfg is not None else 1.0
            w_bs = float(1.0 if raw_bs is None else raw_bs)
            self.bounds_scale = w_bs
            if abs(w_bs - 1.0) > 1e-6 and not self.history:
                self._init_biophysical_scales(
                    self.probes.shape[0] * OUTPUT_DIM + _N_SCALAR,
                    bounds_scale=w_bs,
                )

        living_all = [b for b in world.blobs if b.alive]
        living = [b for b in living_all if b.age_days >= 1]
        day = int(world.day_number)
        self.pop_series.append(float(len(living_all)))
        if len(self.pop_series) > self.pop_series_cap * 2:
            self.pop_series = self.pop_series[-self.pop_series_cap :]

        if len(living) < 12:
            # Still keep coalescent phylogeny synced on skipped/bottleneck days so clades don't shatter
            self.phylogeny.update_from_living(
                living_all, (), day=day, days_per_year=self._days_per_year
            )
            rec = {"day": day, "sampled": len(living), "skipped": True, "population": self.pop_series[-1]}
            self._append_history(rec)
            return rec

        if len(living) > self.sample_size:
            idx = self.rng.choice(len(living), self.sample_size, replace=False)
            living = [living[i] for i in idx]

        pols_eff = probe_policies_batch([b.brain for b in living], self.probes)
        D = self._descriptors_batch(living, pols=pols_eff)
        Z = self._standardise(D)
        if self._null_pop is None or self._null_pop.shape[1] != Z.shape[1]:
            self._null_pop = Z.copy()

        # Guild Shannon entropy over the sampled cohort
        guild_counts: Dict[str, int] = {}
        for b in living:
            gname = _infer_guild_name(b.genes)
            guild_counts[gname] = guild_counts.get(gname, 0) + 1
        gp = np.asarray(list(guild_counts.values()), dtype=np.float64)
        gp /= max(1.0, float(gp.sum()))
        guild_entropy = max(0.0, float(-(gp * np.log(gp)).sum())) if gp.size > 1 else 0.0

        # Within-generation dispersal radius for MODES normalization
        Z_m = self._to_metric(Z)
        within_k = min(self.k, max(1, len(Z_m) - 1))
        within_mean = (
            float(self._knn_dist(Z_m, Z_m, within_k, exclude_self=True).mean()) if len(Z_m) > 1 else 0.0
        )
        denom = max(within_mean, 0.25 * self._leader_radius, 1e-3)

        # Lagged novelty vs rolling recent-lag bank (>= 5 days old), falling back to milestones/archive
        arch_len_before = self._archive_len()
        if arch_len_before == 0:
            novelty_rel = 0.0
            milestone_novelty = 0.0
        else:
            m_vecs = self._milestones if (self._milestones is not None and len(self._milestones) > 0) else self.archive
            m_days = self._milestone_days if (self._milestones is not None and len(self._milestones) > 0) else self._archive_days
            ref_lag: Optional[np.ndarray] = None
            if (
                self._lag_archive is not None
                and self._lag_days is not None
                and len(self._lag_archive) > 0
            ):
                bank_mask = self._lag_days <= (day - _MILESTONE_LAG_DAYS)
                if bank_mask.any():
                    ref_lag = self._lag_archive[bank_mask]
            if ref_lag is None and m_vecs is not None and m_days is not None and len(m_vecs) > 0:
                lag_mask = m_days <= (day - _MILESTONE_LAG_DAYS)
                if lag_mask.any():
                    ref_lag = m_vecs[lag_mask]
            if ref_lag is None:
                ref_lag = self.archive
            if ref_lag is None:
                raise RuntimeError("OEEMonitor archive unexpectedly empty after arch_len_before > 0")
            novelty_rel = self._matched_excess_novelty(Z_m, self._to_metric(ref_lag), denom)

            if m_vecs is not None and m_days is not None and len(m_vecs) > 0:
                min_day = int(m_days.min())
                if day > min_day:
                    early_cut = min_day + max(0, (day - min_day) // 3)
                    early_mask = m_days <= early_cut
                    ref_early = m_vecs[early_mask] if early_mask.any() else m_vecs
                    milestone_novelty = self._matched_excess_novelty(Z_m, self._to_metric(ref_early), denom)
                else:
                    milestone_novelty = novelty_rel
            else:
                milestone_novelty = novelty_rel

        self._update_archive(Z, day)

        # Unbounded 64-bit hashed Bedau Class-3 Activity (strictly tag-symmetric real vs Wright-Fisher null)
        real_ext = _extract_extended_trait_matrix(living, world)
        if self._null_ext is None or self._null_ext.shape != (len(self._null_pop), _EXT_TRAIT_DIM):
            if len(real_ext) == len(self._null_pop):
                self._null_ext = real_ext.copy()
            else:
                pick = self.rng.integers(0, len(real_ext), size=len(self._null_pop))
                self._null_ext = real_ext[pick].copy()

        blob_hashes, real_h, real_c = _extract_blob_motif_arrays(
            living, Z, world, edges=self._edges, sub_edges=self._sub_edges, ext_arr=real_ext
        )
        step_sd = np.float32(0.08)
        par = self.rng.integers(0, len(self._null_pop), size=len(self._null_pop))
        self._null_pop = np.clip(
            self._null_pop[par] + step_sd * self.rng.standard_normal(self._null_pop.shape).astype(np.float32),
            np.float32(-2.5),
            np.float32(2.5),
        )
        self._null_ext = _step_null_extended_traits(self._null_ext, par, self.rng)
        null_h, null_c = _extract_null_motif_arrays(
            self._null_pop, edges=self._edges, sub_edges=self._sub_edges, null_ext=self._null_ext
        )
        bedau_res = self.bedau.observe_motifs_arrays(real_h, real_c, null_h, null_c, day)

        # Coalescent Phylogeny over FULL living_all (including age-0 newborns & pop > 160),
        # projecting `persistent_indices` onto the sampled `living` cohort for MODES.
        phylo_res = self.phylogeny.update_from_living(
            living_all,
            (),
            day=day,
            days_per_year=self._days_per_year,
            sampled_blobs=living,
            sampled_taxon_hashes=blob_hashes,
        )
        pers_indices = phylo_res.pop("persistent_indices")

        # 4-Axis Persistence-Filtered MODES + Strided Spectral Modularity Q
        modes_res = self._compute_modes_metrics(living, blob_hashes, pers_indices, Z_m, denom, day, world)

        # Operational 6 MET & Red Queen Detectors (passing full living_all for CIR)
        met_res = self._compute_met_and_red_queen(living, pols_eff, day, world, living_all=living_all)

        # Niches via leader clustering at balanced biophysical radius
        leaders_arr = np.empty_like(Z_m)
        n_leaders = 0
        sizes: List[int] = []
        radius = self._leader_radius
        for z in Z_m:
            if n_leaders == 0:
                leaders_arr[0] = z
                n_leaders = 1
                sizes.append(1)
            else:
                dists = np.linalg.norm(leaders_arr[:n_leaders] - z, axis=1)
                hits = np.flatnonzero(dists <= radius)
                if hits.size > 0:
                    sizes[int(hits[0])] += 1
                else:
                    leaders_arr[n_leaders] = z
                    n_leaders += 1
                    sizes.append(1)
        p = np.asarray(sizes, dtype=np.float64) / sum(sizes)
        shannon = max(0.0, float(-(p * np.log(p)).sum())) if len(sizes) > 1 else 0.0

        ent_legacy = self.entrainment()
        ent_annual = self.entrainment(
            window=max(128, min(self.pop_series_cap, self._days_per_year * 3)),
            period_days=float(self._days_per_year),
        )

        rec: Dict[str, Any] = {
            # Legacy v4 keys (100% preserved)
            "day": day,
            "population": self.pop_series[-1],
            "sampled": len(Z),
            "novelty_rel": round(novelty_rel, 4),
            "milestone_novelty": round(milestone_novelty, 4),
            "archive_size": self._archive_len(),
            "niches": n_leaders,
            "shannon": round(shannon, 4),
            "guild_entropy": round(guild_entropy, 4),
            "new_components": bedau_res["bedau_a_new"],
            "active_components": float(bedau_res["bedau_active_motifs"]),
            "null_new_components": bedau_res["bedau_a_new_null"],
            "persistence_real": bedau_res["bedau_a_bar"],
            "persistence_null": bedau_res["bedau_a_bar_null"],
            "entrainment": round(ent_legacy, 4),
            "entrainment_annual": round(ent_annual, 4),
            # Pillar 8 v2 keys
            **bedau_res,
            **phylo_res,
            **modes_res,
            **met_res,
        }

        self._recent_non_skipped.append(
            (
                float(rec["novelty_rel"]),
                float(rec["new_components"]),
                float(rec["null_new_components"]),
                float(rec["active_components"]),
            )
        )
        self._record_paleo_milestones(day, rec)
        self._append_history(rec)
        rec["converged_alarm"] = self.converged()
        return rec

    def _append_history(self, rec: Dict[str, Any]) -> None:
        self.history.append(rec)
        if len(self.history) > self.history_cap * 2:
            self.history = self.history[-self.history_cap :]

    # ------------------------------------------------------------------ derived (O(1) converged!)
    def entrainment(self, window: int = 128, period_days: Optional[float] = None) -> float:
        """Fraction of (non-DC) power of the population series within +-15% of the seasonal period."""
        per = float(period_days) if period_days is not None else float(self.season_period_days)
        if per <= 2.0:
            return 0.0
        eff_win = max(int(window), int(math.ceil(per * 2.0))) if period_days is not None else int(window)
        x = np.asarray(self.pop_series[-eff_win:], dtype=np.float64)
        if len(x) < 32:
            return 0.0
        x = x - x.mean()
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        freqs = np.fft.rfftfreq(len(x), d=1.0)
        total = float(spec[1:].sum()) + 1e-12
        f0 = 1.0 / per
        band = (freqs >= f0 * 0.85) & (freqs <= f0 * 1.15)
        return float(spec[band].sum() / total)

    def converged(self) -> bool:
        """O(1) tail-deque convergence alarm (independent of total simulated century length)."""
        buf = self._recent_non_skipped
        w = self.alarm_window_days
        if len(buf) < w:
            return False
        s_nov = 0.0
        s_new = 0.0
        s_nnew = 0.0
        s_act = 0.0
        for nov, newc, null_newc, act in buf:
            s_nov += nov
            s_new += newc
            s_nnew += null_newc
            s_act += act
        inv_w = 1.0 / float(len(buf))
        nov = s_nov * inv_w
        newc = s_new * inv_w
        null_newc = s_nnew * inv_w
        active = max(1.0, s_act * inv_w)
        no_excess_discovery = (newc < 0.05) or (
            newc <= max(1.0, 0.5 * null_newc) and (newc / active) < 0.015
        )
        return nov < self.alarm_novelty_eps and no_excess_discovery

    def export_phylogeny_tree(self, max_nodes: int = 400) -> Dict[str, Any]:
        """Export bounded coalescent phylogeny + paleontological chronicle for `/api/analytics/phylogeny`."""
        tree = self.phylogeny.export_phylogeny_tree(max_nodes=max_nodes)
        tree["paleo_chronicle"] = list(self.paleo_chronicle)
        return tree

    def summary(self, last_days: int = 100) -> Dict[str, Any]:
        h = [x for x in self.history[-last_days:] if not x.get("skipped")]
        if not h:
            return {}

        def m(k: str, default: float = 0.0) -> float:
            return float(np.mean([x.get(k, default) for x in h]))

        last = h[-1]
        return {
            "days": len(h),
            "novelty_rel": m("novelty_rel"),
            "milestone_novelty": m("milestone_novelty"),
            "niches": m("niches"),
            "shannon": m("shannon"),
            "guild_entropy": m("guild_entropy"),
            "new_components_per_day": m("new_components"),
            "null_new_components_per_day": m("null_new_components"),
            "activity_over_null": m("persistence_real") / max(1e-9, m("persistence_null")),
            "entrainment": last["entrainment"],
            "entrainment_annual": last.get("entrainment_annual", 0.0),
            "converged": bool(last.get("converged_alarm", False)),
            # OEE v2 summary additions
            "bedau_class": int(last.get("bedau_class", 1)),
            "total_unique_components": int(last.get("total_unique_components", self.bedau.real_total_unique)),
            "modes_change": m("modes_change"),
            "modes_novelty": m("modes_novelty"),
            "modes_complexity": m("modes_complexity"),
            "modes_ecology": m("modes_ecology"),
            "spectral_modularity_q": float(last.get("spectral_modularity_q", self._last_spectral_q)),
            "mrca_depth_days": float(last.get("mrca_depth_days", 0.0)),
            "mrca_depth_gens": float(last.get("mrca_depth_gens", 0.0)),
            "phylo_richness": int(last.get("phylo_richness", 0)),
            "mean_patristic_dist": float(last.get("mean_patristic_dist", 0.0)),
            "mti": m("mti"),
            "dol_r2": m("dol_r2"),
            "sei": m("sei"),
            "cir": m("cir"),
            "v_rq": m("v_rq"),
            "nci": m("nci"),
        }

    def to_analytics_dict(self, limit: int = 365) -> Dict[str, Any]:
        return {
            "summary": self.summary(last_days=100),
            "history": self.history[-limit:],
            "pop_series": self.pop_series[-limit:],
            "archive_size": self._archive_len(),
            "converged": self.converged(),
            "paleo_chronicle": list(self.paleo_chronicle[-64:]),
            "phylogeny": self.phylogeny.export_phylogeny_tree(max_nodes=128),
        }

    def append_jsonl(self, path: Path) -> None:
        if not self.history:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as fh:
            fh.write(dumps_bytes(self.history[-1]) + b"\n")
