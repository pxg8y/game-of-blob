"""
High-performance O(1) Spatial Hash Grid and Auto-Tuned Multi-Thread Numba JIT Kernels
for century-scale Open-Ended Evolution (P1-P8) on 48x16 cognitive architectures.
"""

import math
import os
import struct
from typing import Optional, Sequence, Tuple
import numpy as np
from numba import config as nb_config, get_num_threads, njit, prange, set_num_threads


SPATIAL_CELL_SIZE = np.float32(256.0)
INV_SPATIAL_CELL = np.float32(1.0 / 256.0)

# Wave 2B / v5 Architecture Constants (zero circular imports)
PARALLEL_N_THRESHOLD: int = 128
INPUT_DIM: int = 48
OUTPUT_DIM: int = 16
ENERGY_PER_FOOD: float = 44.0

# ABCD Plasticity Constants (matching neural.py verbatim)
ABCD_FLUSH_DECAY: float = 0.004
ABCD_DW_CAP: float = 2.5

# Mate Thresholds (Spec §4.2)
MATE_THRESHOLD_V5: float = 0.15
MATE_THRESHOLD_LEGACY: float = -0.58

# WebSocket Binary Protocol v1 & v2 Constants (Spec §7.1)
WS_V1_MAGIC: int = 0x424C4F42  # "BLOB" LE
WS_V2_MAGIC: int = 0x424C4F32  # "BLO2" LE
WS_V2_HEADER_BYTES: int = 32
WS_V2_BLOB_STRIDE: int = 40    # 10 x 4B words
WS_V2_FOOD_STRIDE: int = 16    # 4 x 4B words
WS_V2_BOND_STRIDE: int = 8     # 2 x uint32

WS_V2_FLAG_HAS_FOODS: int = 1 << 0
WS_V2_FLAG_HAS_BONDS: int = 1 << 1
WS_V2_FLAG_HAS_GRID_MAPS: int = 1 << 2
WS_V2_FLAG_VIEWPORT_CULLED: int = 1 << 3

# Section A word 6 (color_status) status byte bit positions inside bits 24..31
WS_V2_STATUS_SWAMP: int = 1 << 0
WS_V2_STATUS_TORPOR: int = 1 << 1
WS_V2_STATUS_INFECTED: int = 1 << 2
WS_V2_STATUS_ENDOSYMBIONT: int = 1 << 3
WS_V2_STATUS_STAGE_SHIFT: int = 4     # 2 bits (0=Juv, 1=Adult, 2=Elder)
WS_V2_STATUS_ARMORED: int = 1 << 6
WS_V2_STATUS_VENOMOUS: int = 1 << 7

# Section A word 7 (meta_packed) bit shifts
WS_V2_META_GUILD_SHIFT: int = 0       # 4 bits (0..3)
WS_V2_META_BOND_SHIFT: int = 4        # 3 bits (4..6)
WS_V2_META_ACTIVE_H_SHIFT: int = 7    # 9 bits (7..15) = active_h // 4
WS_V2_META_INF_LOAD_SHIFT: int = 16   # 8 bits (16..23)
WS_V2_META_MINERAL_SHIFT: int = 24    # 8 bits (24..31)

# Section B word 2 (kind_traits) bit shifts
WS_V2_FOOD_KIND_SHIFT: int = 0        # 4 bits (0..3)
WS_V2_FOOD_PAL_SHIFT: int = 4         # 6 bits (4..9)
WS_V2_FOOD_TOX_SHIFT: int = 10        # 6 bits (10..15)
WS_V2_FOOD_CHEM_HUE_SHIFT: int = 16   # 8 bits (16..23)
WS_V2_FOOD_INFECTIOUS_SHIFT: int = 24 # 1 bit  (24)

_EMPTY_I32 = np.empty(0, dtype=np.int32)
_EMPTY_U32 = np.empty(0, dtype=np.uint32)
_EMPTY_F64 = np.empty(0, dtype=np.float64)
_EMPTY_U8 = np.empty(0, dtype=np.uint8)
_EMPTY_2D_F32 = np.empty((0, 0), dtype=np.float32)
_EMPTY_3D_F32 = np.empty((0, 0, 0), dtype=np.float32)
_EMPTY_2D_I32 = np.empty((0, 0), dtype=np.int32)


def configure_numba_threads(max_threads: Optional[int] = None) -> int:
    """
    Auto-tune Numba thread count to ``min(8, max(1, (os.cpu_count() or 4) // 2))``
    to match physical core counts (up to 8 cores) without hyperthread barrier
    contention, with ``BLOB_NUMBA_THREADS`` env var or explicit ``max_threads``
    override, always capped by ``numba.config.NUMBA_NUM_THREADS``.
    Returns the active Numba thread count.
    """
    if max_threads is not None:
        target = max(1, int(max_threads))
    else:
        env_raw = os.environ.get("BLOB_NUMBA_THREADS", "").strip()
        if env_raw:
            try:
                target = max(1, int(env_raw))
            except ValueError:
                target = min(8, max(1, (os.cpu_count() or 4) // 2))
        else:
            target = min(8, max(1, (os.cpu_count() or 4) // 2))
    try:
        hw_cap = int(getattr(nb_config, "NUMBA_NUM_THREADS", target))
        if hw_cap > 0 and target > hw_cap:
            target = hw_cap
        set_num_threads(target)
        return int(get_num_threads())
    except (RuntimeError, ValueError, OSError):
        try:
            return int(get_num_threads())
        except Exception:
            return 1


# Apply optimal contention-free default thread count once on module load
configure_numba_threads()


@njit(nogil=True, cache=True)
def _build_obstacle_csr_grid_numba(
    obstacles_x1: np.ndarray,
    obstacles_y1: np.ndarray,
    obstacles_dx: np.ndarray,
    obstacles_dy: np.ndarray,
    obstacles_r: np.ndarray,
    pad_extra: float,
    inv_c: float,
    gw: int,
    gh: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_obs = len(obstacles_x1)
    num_cells = gw * gh
    if n_obs == 0:
        return np.zeros(num_cells + 1, dtype=np.int32), np.empty(0, dtype=np.int32)

    counts = np.zeros(num_cells, dtype=np.int32)
    for i in range(n_obs):
        x1 = float(obstacles_x1[i])
        y1 = float(obstacles_y1[i])
        x2 = x1 + float(obstacles_dx[i])
        y2 = y1 + float(obstacles_dy[i])
        pad = float(obstacles_r[i]) + pad_extra
        min_x = (x1 if x1 < x2 else x2) - pad
        max_x = (x2 if x1 < x2 else x1) + pad
        min_y = (y1 if y1 < y2 else y2) - pad
        max_y = (y2 if y1 < y2 else y1) + pad
        gx0 = int(min_x * inv_c)
        gx1 = int(max_x * inv_c)
        gy0 = int(min_y * inv_c)
        gy1 = int(max_y * inv_c)
        if gx0 < 0:
            gx0 = 0
        elif gx0 >= gw:
            gx0 = gw - 1
        if gx1 < 0:
            gx1 = 0
        elif gx1 >= gw:
            gx1 = gw - 1
        if gy0 < 0:
            gy0 = 0
        elif gy0 >= gh:
            gy0 = gh - 1
        if gy1 < 0:
            gy1 = 0
        elif gy1 >= gh:
            gy1 = gh - 1
        for gx in range(gx0, gx1 + 1):
            base = gx * gh
            for gy in range(gy0, gy1 + 1):
                counts[base + gy] += 1

    offsets = np.zeros(num_cells + 1, dtype=np.int32)
    running = 0
    for c in range(num_cells):
        running += counts[c]
        offsets[c + 1] = running

    indices = np.empty(running, dtype=np.int32)
    curr = offsets[:-1].copy()

    for i in range(n_obs):
        x1 = float(obstacles_x1[i])
        y1 = float(obstacles_y1[i])
        x2 = x1 + float(obstacles_dx[i])
        y2 = y1 + float(obstacles_dy[i])
        pad = float(obstacles_r[i]) + pad_extra
        min_x = (x1 if x1 < x2 else x2) - pad
        max_x = (x2 if x1 < x2 else x1) + pad
        min_y = (y1 if y1 < y2 else y2) - pad
        max_y = (y2 if y1 < y2 else y1) + pad
        gx0 = int(min_x * inv_c)
        gx1 = int(max_x * inv_c)
        gy0 = int(min_y * inv_c)
        gy1 = int(max_y * inv_c)
        if gx0 < 0:
            gx0 = 0
        elif gx0 >= gw:
            gx0 = gw - 1
        if gx1 < 0:
            gx1 = 0
        elif gx1 >= gw:
            gx1 = gw - 1
        if gy0 < 0:
            gy0 = 0
        elif gy0 >= gh:
            gy0 = gh - 1
        if gy1 < 0:
            gy1 = 0
        elif gy1 >= gh:
            gy1 = gh - 1
        for gx in range(gx0, gx1 + 1):
            base = gx * gh
            for gy in range(gy0, gy1 + 1):
                c = base + gy
                indices[curr[c]] = i
                curr[c] += 1

    return offsets, indices


def build_obstacle_csr_grid(
    obstacles_x1: np.ndarray,
    obstacles_y1: np.ndarray,
    obstacles_dx: np.ndarray,
    obstacles_dy: np.ndarray,
    obstacles_r: np.ndarray,
    pad_extra: float,
    w: float,
    h: float,
    cell_size: float = 256.0,
) -> Tuple[np.ndarray, np.ndarray, float, int, int]:
    """
    Build a 2D Compressed Sparse Row (CSR) spatial lookup grid for line-segment obstacles.
    Returns (offsets, indices, inv_cell, gw, gh).
    """
    inv_c = np.float32(1.0 / cell_size)
    gw = max(1, int(w * inv_c) + 1)
    gh = max(1, int(h * inv_c) + 1)
    offsets, indices = _build_obstacle_csr_grid_numba(
        obstacles_x1, obstacles_y1, obstacles_dx, obstacles_dy, obstacles_r,
        float(pad_extra), float(inv_c), gw, gh,
    )
    return offsets, indices, inv_c, gw, gh


@njit(nogil=True, fastmath=True, cache=True)
def build_spatial_linked_grid_into(
    xs: np.ndarray,
    ys: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    cell_head: np.ndarray,
    next_idx: np.ndarray,
) -> None:
    """Zero-allocation in-place O(N) cell-linked list spatial index builder."""
    num_cells = gw * gh
    if num_cells <= 0:
        return
    for c in range(num_cells):
        cell_head[c] = -1
    n = len(xs)
    if n <= 0:
        return
    max_gx = gw - 1
    max_gy = gh - 1
    for i in range(n):
        gx = int(xs[i] * inv_cell)
        gy = int(ys[i] * inv_cell)
        if gx < 0:
            gx = 0
        elif gx > max_gx:
            gx = max_gx
        if gy < 0:
            gy = 0
        elif gy > max_gy:
            gy = max_gy
        c = gx * gh + gy
        next_idx[i] = cell_head[c]
        cell_head[c] = i


@njit(nogil=True, fastmath=True, cache=True)
def build_spatial_linked_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build an O(N) cell-linked list spatial index over 2D coordinates `(xs, ys)`.
    Returns `(cell_head, next_idx)` where `cell_head[gx * gh + gy]` is the first entity
    index in cell `(gx, gy)` and `next_idx[i]` points to the next entity in the same cell (-1 at end).
    """
    n = len(xs)
    num_cells = gw * gh if (gw > 0 and gh > 0) else 0
    cell_head = np.empty(num_cells, dtype=np.int32)
    next_idx = np.empty(n, dtype=np.int32)
    if num_cells > 0:
        build_spatial_linked_grid_into(xs, ys, inv_cell, gw, gh, cell_head, next_idx)
    return cell_head, next_idx


@njit(nogil=True, cache=True)
def build_blob_csr_grid_into(
    xs: np.ndarray,
    ys: np.ndarray,
    n_blobs: int,
    inv_cell: float,
    gw: int,
    gh: int,
    cell_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    sorted_x: np.ndarray,
    sorted_y: np.ndarray,
) -> None:
    """Zero-allocation O(N) counting-sort CSR spatial grid packing blobs contiguously by cell."""
    num_cells = gw * gh
    for c in range(num_cells + 1):
        cell_offsets[c] = 0
    if n_blobs <= 0 or num_cells <= 0:
        return
    max_gx = gw - 1
    max_gy = gh - 1
    # Pass 1: count entities per cell into cell_offsets[c + 1]
    for i in range(n_blobs):
        gx = int(xs[i] * inv_cell)
        gy = int(ys[i] * inv_cell)
        if gx < 0:
            gx = 0
        elif gx > max_gx:
            gx = max_gx
        if gy < 0:
            gy = 0
        elif gy > max_gy:
            gy = max_gy
        cell_offsets[gx * gh + gy + 1] += 1
    # Prefix sum -> cell_offsets[c] is start offset for cell c
    for c in range(num_cells):
        cell_offsets[c + 1] += cell_offsets[c]
    # Pass 2: scatter into contiguous cell buckets
    for i in range(n_blobs):
        xi = xs[i]
        yi = ys[i]
        gx = int(xi * inv_cell)
        gy = int(yi * inv_cell)
        if gx < 0:
            gx = 0
        elif gx > max_gx:
            gx = max_gx
        if gy < 0:
            gy = 0
        elif gy > max_gy:
            gy = max_gy
        c = gx * gh + gy
        pos = cell_offsets[c]
        cell_offsets[c] = pos + 1
        sorted_idx[pos] = i
        sorted_x[pos] = xi
        sorted_y[pos] = yi
    # Pass 3: restore cell_offsets in-place (shift right by 1)
    for c in range(num_cells, 0, -1):
        cell_offsets[c] = cell_offsets[c - 1]
    cell_offsets[0] = 0


@njit(nogil=True, cache=True)
def build_blob_csr_forage_into(
    xs: np.ndarray,
    ys: np.ndarray,
    body_radii: np.ndarray,
    n_blobs: int,
    inv_cell: float,
    gw: int,
    gh: int,
    cell_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    sorted_x: np.ndarray,
    sorted_y: np.ndarray,
    sorted_reach: np.ndarray,
    reach_pad: float = 9.5,
) -> None:
    """Zero-allocation O(N) CSR spatial grid packing blobs + foraging reach contiguously by cell."""
    num_cells = gw * gh
    for c in range(num_cells + 1):
        cell_offsets[c] = 0
    if n_blobs <= 0 or num_cells <= 0:
        return
    max_gx = gw - 1
    max_gy = gh - 1
    for i in range(n_blobs):
        gx = int(xs[i] * inv_cell)
        gy = int(ys[i] * inv_cell)
        if gx < 0:
            gx = 0
        elif gx > max_gx:
            gx = max_gx
        if gy < 0:
            gy = 0
        elif gy > max_gy:
            gy = max_gy
        cell_offsets[gx * gh + gy + 1] += 1
    for c in range(num_cells):
        cell_offsets[c + 1] += cell_offsets[c]
    for i in range(n_blobs):
        xi = xs[i]
        yi = ys[i]
        gx = int(xi * inv_cell)
        gy = int(yi * inv_cell)
        if gx < 0:
            gx = 0
        elif gx > max_gx:
            gx = max_gx
        if gy < 0:
            gy = 0
        elif gy > max_gy:
            gy = max_gy
        c = gx * gh + gy
        pos = cell_offsets[c]
        cell_offsets[c] = pos + 1
        sorted_idx[pos] = i
        sorted_x[pos] = xi
        sorted_y[pos] = yi
        sorted_reach[pos] = np.float32(float(body_radii[i]) + reach_pad)
    for c in range(num_cells, 0, -1):
        cell_offsets[c] = cell_offsets[c - 1]
    cell_offsets[0] = 0


@njit(nogil=True, cache=True)
def build_food_csr_grid_into(
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_kinds: np.ndarray,
    food_energies: np.ndarray,
    n_foods: int,
    inv_cell: float,
    gw: int,
    gh: int,
    cell_offsets: np.ndarray,
    sorted_idx: np.ndarray,
    sorted_x: np.ndarray,
    sorted_y: np.ndarray,
    sorted_kind: np.ndarray,
    sorted_energy: np.ndarray,
) -> None:
    """Zero-allocation O(N) counting-sort CSR spatial grid packing foods contiguously by cell."""
    num_cells = gw * gh
    for c in range(num_cells + 1):
        cell_offsets[c] = 0
    if n_foods <= 0 or num_cells <= 0:
        return
    max_gx = gw - 1
    max_gy = gh - 1
    for i in range(n_foods):
        gx = int(food_xs[i] * inv_cell)
        gy = int(food_ys[i] * inv_cell)
        if gx < 0:
            gx = 0
        elif gx > max_gx:
            gx = max_gx
        if gy < 0:
            gy = 0
        elif gy > max_gy:
            gy = max_gy
        cell_offsets[gx * gh + gy + 1] += 1
    for c in range(num_cells):
        cell_offsets[c + 1] += cell_offsets[c]
    for i in range(n_foods):
        xi = food_xs[i]
        yi = food_ys[i]
        gx = int(xi * inv_cell)
        gy = int(yi * inv_cell)
        if gx < 0:
            gx = 0
        elif gx > max_gx:
            gx = max_gx
        if gy < 0:
            gy = 0
        elif gy > max_gy:
            gy = max_gy
        c = gx * gh + gy
        pos = cell_offsets[c]
        cell_offsets[c] = pos + 1
        sorted_idx[pos] = i
        sorted_x[pos] = xi
        sorted_y[pos] = yi
        sorted_kind[pos] = food_kinds[i]
        sorted_energy[pos] = food_energies[i]
    for c in range(num_cells, 0, -1):
        cell_offsets[c] = cell_offsets[c - 1]
    cell_offsets[0] = 0


_EMPTY_I8_FOOD = np.empty(0, dtype=np.int8)
_EMPTY_F32_ENZ = np.empty(0, dtype=np.float32)
_EMPTY_F32 = _EMPTY_F32_ENZ
_EMPTY_U16_GUILD = np.empty(0, dtype=np.uint16)
_EMPTY_B8 = np.empty(0, dtype=np.bool_)


@njit(inline="always")
def _eval_food_digestibility_numba(kind_code: int, ef: float, ec: float, em: float) -> float:
    """Compiled mirror of Genes.digestibility(kind, golden) for O(1) foraging & salience lookup."""
    if kind_code == 0:
        return 0.06 + 0.86 * (ef ** 1.78)
    if kind_code == 1:
        v = (0.06 + 0.86 * (ef ** 1.78)) + 0.04
        return v if v <= 0.92 else 0.92
    if kind_code == 2:
        return 0.06 + 0.80 * (ef ** 2.15)
    if kind_code == 3:
        return 0.06 + 0.88 * (ec ** 1.65)
    if kind_code == 4:
        return 0.05 + 0.91 * (em ** 2.09)
    if kind_code == 5:
        mx = ef if ef >= em else em
        return 0.10 + 0.78 * (mx ** 1.65)
    return 0.65


@njit(inline="always")
def _effective_combat_power(
    size: float,
    energy: float,
    enz_carrion: float,
    armor: float,
    colony_size: int,
) -> float:
    """
    Spec §4.1 Ch 28 effective combat power including carnivore jaw
    ``(1 + 0.45 * max(0, ec - 0.30))``, carapace armor ``g_armor``,
    and logarithmic colony predation refuge ``(1 + 0.35 * log1p(colony_size - 1))``.
    """
    max_e = 20.0 + 80.0 * size
    esat = energy / (max_e if max_e > 1.0 else 1.0)
    if esat < 0.15:
        esat = 0.15
    elif esat > 1.0:
        esat = 1.0
    jaw = 1.0 + 0.45 * (enz_carrion - 0.30 if enz_carrion > 0.30 else 0.0)
    arm = 0.0 if armor < 0.0 else (1.0 if armor > 1.0 else armor)
    arm_mult = 1.0 + 0.65 * arm
    col_n = colony_size if colony_size > 1 else 1
    col_mult = 1.0 + 0.35 * math.log1p(float(col_n - 1))
    return (size ** 1.35) * (0.55 + 0.45 * esat) * jaw * arm_mult * col_mult


@njit(inline="always")
def _detox_match_4d_scalar(
    d0: float, d1: float, d2: float, d3: float, g_detox: float,
    t0: float, t1: float, t2: float, t3: float,
) -> float:
    """Unified 4D S^3 chemical match formula for P3 flora toxins & P6 blob venoms."""
    gd = 0.0 if g_detox < 0.0 else (1.0 if g_detox > 1.0 else g_detox)
    if gd <= 0.0:
        return 0.0
    nd2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
    nt2 = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3
    if nd2 <= 1e-16 or nt2 <= 1e-16:
        dot = 0.0
    else:
        dot = d0 * t0 + d1 * t1 + d2 * t2 + d3 * t3
        if abs(nd2 - 1.0) > 1e-4 or abs(nt2 - 1.0) > 1e-4:
            dot /= math.sqrt(nd2 * nt2)
        if dot < -1.0:
            dot = -1.0
        elif dot > 1.0:
            dot = 1.0
    m = 0.5 * (1.0 + dot)
    if m < 0.0:
        m = 0.0
    elif m > 1.0:
        m = 1.0
    res = m * gd
    return 1.0 if res > 1.0 else res


@njit(inline="always")
def _tpc_eval_scalar(
    tl: float,
    t_opt: float,
    sigma_t: float,
    g_insul: float,
    in_torpor: bool,
    specialist_exp: float = -0.32,
    torpor_thermal_damage_mult: float = 0.30,
    thermal_buf_mult: float = 1.0,
) -> Tuple[float, float]:
    """
    Huey-Stevenson asymmetric TPC matching ``climate.py`` verbatim:
    specialist exponent ``-0.32``, ``t_opt in [0, 46]``, ``sigma_t in [4, 16]``,
    insulation cold/hot trade-off, optional endosymbiont thermal buffer widening,
    and ``0.30x`` (-70%) thermal stress in torpor.
    Returns ``(performance, thermal_stress)``.
    """
    to = 0.0 if t_opt < 0.0 else (46.0 if t_opt > 46.0 else t_opt)
    st_base = 4.0 if sigma_t < 4.0 else (16.0 if sigma_t > 16.0 else sigma_t)
    tbm = thermal_buf_mult if thermal_buf_mult >= 1.0 else 1.0
    st = st_base * tbm
    ins = 0.0 if g_insul < 0.0 else (1.0 if g_insul > 1.0 else g_insul)

    p_max = (st_base * 0.125) ** specialist_exp
    sigma_cold = st * (1.0 + 0.75 * ins)
    margin = 1.45 * st * (1.0 - 0.35 * ins)
    if margin < 1e-6:
        margin = 1e-6

    if tl < to:
        z = (tl - to) / sigma_cold
        perf = p_max * math.exp(-0.5 * z * z)
    else:
        frac = (tl - to) / margin
        if frac >= 1.0:
            perf = 0.0
        else:
            perf = p_max * (1.0 - frac * frac)

    stress = 0.0
    t_ctmax = to + margin
    if tl > t_ctmax:
        over = (tl - t_ctmax) / st
        stress = over * over + 0.5 * over
    else:
        cold_thresh = to - 2.0 * sigma_cold
        if tl < cold_thresh:
            under = (cold_thresh - tl) / sigma_cold
            stress = 0.45 * under * under

    if in_torpor:
        stress *= torpor_thermal_damage_mult
    return perf, stress


@njit(inline="always", fastmath=True)
def _act_deriv_exact_f32(a: np.float32, act_code: int) -> np.float32:
    """Exact activation derivative matching neural.py verbatim for <1e-6 trace parity."""
    if act_code == 1:
        return np.float32(1.0) if a > np.float32(0.0) else np.float32(0.05)
    if act_code == 2 or act_code == 3:
        a2 = a * a
        return np.float32(1.0) - np.float32(0.5) * (a2 / (np.float32(1.0) + a2))
    d = np.float32(1.0) - a * a
    return d if d > np.float32(0.0) else np.float32(0.0)


@njit(nogil=True, fastmath=True)
def _query_nearest_foods_one(
    i: int,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    eff_visions: np.ndarray,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    f_head: np.ndarray,
    f_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    has_rock_grid: bool,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    food_kinds: np.ndarray,
    has_kinds: bool,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    has_salience: bool,
    out_dig: np.ndarray,
    has_dig_out: bool,
    food_nutritions: np.ndarray,
    has_nutr: bool,
    out_food_nutrition: np.ndarray,
    has_nutr_out: bool,
    food_vecs: np.ndarray,
) -> None:
    n_rocks = len(rock_x1)
    max_gx = gw - 1
    max_gy = gh - 1
    t_pts = (np.float32(0.15), np.float32(0.325), np.float32(0.50), np.float32(0.675), np.float32(0.85))

    bx = blob_xs[i]
    by = blob_ys[i]
    vis = eff_visions[i]
    vis_sq = vis * vis
    ef = float(enz_flora[i]) if has_salience else 0.42
    ec = float(enz_carrion[i]) if has_salience else 0.29
    em = float(enz_fungus[i]) if has_salience else 0.29

    scent_base = vis if vis >= np.float32(205.0) else np.float32(205.0)
    vis_flora = vis * np.float32(1.0 + 0.42 * ef) if (has_salience and ef >= 0.35) else vis
    vis_carc = scent_base * np.float32(1.0 + 2.25 * ec) if (has_salience and ec >= 0.35) else vis
    vis_fung = scent_base * np.float32(1.0 + 0.85 * em) if (has_salience and em >= 0.35) else vis
    max_vis = vis
    if vis_flora > max_vis:
        max_vis = vis_flora
    if vis_carc > max_vis:
        max_vis = vis_carc
    if vis_fung > max_vis:
        max_vis = vis_fung
    vis_flora_sq = vis_flora * vis_flora
    vis_carc_sq = vis_carc * vis_carc
    vis_fung_sq = vis_fung * vis_fung

    gx0 = int((bx - max_vis) * inv_cell)
    gx1 = int((bx + max_vis) * inv_cell)
    gy0 = int((by - max_vis) * inv_cell)
    gy1 = int((by + max_vis) * inv_cell)
    if gx0 < 0:
        gx0 = 0
    if gx1 > max_gx:
        gx1 = max_gx
    if gy0 < 0:
        gy0 = 0
    if gy1 > max_gy:
        gy1 = max_gy

    best_eff_d2 = 1e30
    best_d2 = max_vis * max_vis + 1.0
    best_f = -1
    best_dfx = np.float32(0.0)
    best_dfy = np.float32(0.0)
    best_assim = 0.65
    best_nutr = 0.0
    best_vis = vis
    best_fk = 0

    for gx in range(gx0, gx1 + 1):
        col_off = gx * gh
        for gy in range(gy0, gy1 + 1):
            f_idx = f_head[col_off + gy]
            while f_idx != -1:
                dfx = food_xs[f_idx] - bx
                dfy = food_ys[f_idx] - by
                d2 = dfx * dfx + dfy * dfy
                fk_code = int(food_kinds[f_idx]) if has_kinds else 0
                if fk_code == 0 or fk_code == 1:
                    item_vis = vis_flora
                    item_vis_sq = vis_flora_sq
                elif fk_code == 3:
                    item_vis = vis_carc
                    item_vis_sq = vis_carc_sq
                elif fk_code == 4:
                    item_vis = vis_fung
                    item_vis_sq = vis_fung_sq
                else:
                    item_vis = vis
                    item_vis_sq = vis_sq
                if d2 <= item_vis_sq:
                    nutr = float(food_nutritions[f_idx]) if has_nutr else 1.0
                    nutr_c = 2.0 if nutr > 2.0 else (0.0 if nutr < 0.0 else nutr)
                    nutr_w = (0.70 + 0.30 * nutr_c) if has_nutr else 1.0
                    is_near_jaw = d2 <= 484.0
                    if has_salience:
                        eff_assim = _eval_food_digestibility_numba(fk_code, ef, ec, em)
                        rep_assim = eff_assim
                        is_unripe_sprout = has_nutr and fk_code == 2 and nutr < 0.60
                        sprout_frac = 0.0
                        if is_unripe_sprout:
                            sprout_frac = (nutr - 0.25) / 0.35
                            if sprout_frac < 0.0:
                                sprout_frac = 0.0
                            unripe_assim = eff_assim * (0.28 + 0.72 * sprout_frac)
                            unripe_cap = 0.22 + 0.16 * sprout_frac
                            rep_assim = unripe_assim if unripe_assim < unripe_cap else unripe_cap
                        if is_near_jaw:
                            eff_d2 = float(d2) * 0.25
                        else:
                            norm_dig = (eff_assim - 0.08) / 0.80
                            if norm_dig < 0.0:
                                norm_dig = 0.0
                            elif norm_dig > 1.0:
                                norm_dig = 1.0
                            sal = (0.18 + 0.82 * norm_dig) * nutr_w
                            if eff_assim < 0.24:
                                sal *= 0.06
                            else:
                                if fk_code == 0 or fk_code == 1:
                                    sal *= 1.0 + 0.95 * ef
                                elif fk_code == 3:
                                    sal *= 1.0 + 2.15 * ec
                                elif fk_code == 4:
                                    sal *= 1.0 + 1.30 * em
                            if is_unripe_sprout:
                                sal *= 0.35 + 0.65 * sprout_frac
                            if fk_code == 5:
                                sal *= 0.25
                            eff_d2 = d2 / (sal * sal + 1e-12)
                        eff_assim = rep_assim
                    else:
                        eff_assim = 0.65
                        eff_d2 = (float(d2) * 0.25) if is_near_jaw else (d2 / (nutr_w * nutr_w) if has_nutr else float(d2))

                    if eff_d2 < best_eff_d2:
                        best_eff_d2 = eff_d2
                        best_d2 = d2
                        best_f = f_idx
                        best_dfx = dfx
                        best_dfy = dfy
                        best_assim = eff_assim
                        best_nutr = nutr if has_nutr else 0.0
                        best_vis = item_vis
                        best_fk = fk_code
                f_idx = f_next[f_idx]

    if best_f != -1:
        if best_d2 > 1e-8:
            dist = math.sqrt(best_d2)
            inv_d = np.float32(1.0 / dist)
            dx_u = np.float32(best_dfx * inv_d)
            dy_u = np.float32(best_dfy * inv_d)
            prox = np.float32(1.0) - np.float32(dist) / np.float32(best_vis)
            if prox < np.float32(0.0):
                prox = np.float32(0.0)

            bypass_los = has_salience and (
                (best_fk == 3 and ec >= 0.35)
                or (best_fk == 4 and em >= 0.35 and best_d2 <= 44100.0)
            )
            if n_rocks > 0 and not bypass_los:
                occluded = False
                for t_idx in range(5):
                    tf = t_pts[t_idx]
                    mx = bx + best_dfx * tf
                    my = by + best_dfy * tf
                    if has_rock_grid:
                        mgx = int(mx * rock_inv_cell)
                        mgy = int(my * rock_inv_cell)
                        if 0 <= mgx < rock_gw and 0 <= mgy < rock_gh:
                            mcell = mgx * rock_gh + mgy
                            r_start = rock_offsets[mcell]
                            r_end = rock_offsets[mcell + 1]
                            for k in range(r_start, r_end):
                                r_idx = rock_indices[k]
                                rx1 = rock_x1[r_idx]
                                ry1 = rock_y1[r_idx]
                                rdx = rock_dx[r_idx]
                                rdy = rock_dy[r_idx]
                                t = ((mx - rx1) * rdx + (my - ry1) * rdy) * rock_inv_l2[r_idx]
                                if t < np.float32(0.0):
                                    t = np.float32(0.0)
                                elif t > np.float32(1.0):
                                    t = np.float32(1.0)
                                cx = rx1 + t * rdx
                                cy = ry1 + t * rdy
                                thresh = rock_r[r_idx] + np.float32(4.0)
                                if (mx - cx) ** 2 + (my - cy) ** 2 < thresh * thresh:
                                    occluded = True
                                    break
                    else:
                        for r_idx in range(n_rocks):
                            rx1 = rock_x1[r_idx]
                            ry1 = rock_y1[r_idx]
                            rdx = rock_dx[r_idx]
                            rdy = rock_dy[r_idx]
                            t = ((mx - rx1) * rdx + (my - ry1) * rdy) * rock_inv_l2[r_idx]
                            if t < np.float32(0.0):
                                t = np.float32(0.0)
                            elif t > np.float32(1.0):
                                t = np.float32(1.0)
                            cx = rx1 + t * rdx
                            cy = ry1 + t * rdy
                            thresh = rock_r[r_idx] + np.float32(4.0)
                            if (mx - cx) ** 2 + (my - cy) ** 2 < thresh * thresh:
                                occluded = True
                                break
                    if occluded:
                        break
                if occluded:
                    prox *= np.float32(0.25)
        else:
            dx_u = np.float32(0.0)
            dy_u = np.float32(0.0)
            prox = np.float32(1.0)

        food_vecs[i, 0] = dx_u
        food_vecs[i, 1] = dy_u
        food_vecs[i, 2] = prox
        if has_dig_out:
            sd = (best_assim - 0.40) / 0.40
            if sd < -1.0:
                sd = -1.0
            elif sd > 1.0:
                sd = 1.0
            out_dig[i] = np.float32(sd)
        if has_nutr_out and has_nutr:
            out_food_nutrition[i] = np.float32(best_nutr)


@njit(nogil=True, fastmath=True, cache=True)
def _query_nearest_foods_serial(
    blob_xs: np.ndarray, blob_ys: np.ndarray, eff_visions: np.ndarray,
    food_xs: np.ndarray, food_ys: np.ndarray, f_head: np.ndarray, f_next: np.ndarray,
    inv_cell: float, gw: int, gh: int,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, has_rock_grid: bool,
    rock_inv_cell: float, rock_gw: int, rock_gh: int,
    food_kinds: np.ndarray, has_kinds: bool,
    enz_flora: np.ndarray, enz_carrion: np.ndarray, enz_fungus: np.ndarray,
    has_salience: bool, out_dig: np.ndarray, has_dig_out: bool,
    food_nutritions: np.ndarray, has_nutr: bool, out_food_nutrition: np.ndarray, has_nutr_out: bool,
) -> np.ndarray:
    n_blobs = len(blob_xs)
    food_vecs = np.zeros((n_blobs, 3), dtype=np.float32)
    if has_dig_out:
        for i in range(n_blobs):
            out_dig[i] = np.float32(0.0)
    if has_nutr_out:
        for i in range(n_blobs):
            out_food_nutrition[i] = np.float32(0.0)
    if len(food_xs) == 0 or n_blobs == 0:
        return food_vecs
    for i in range(n_blobs):
        _query_nearest_foods_one(
            i, blob_xs, blob_ys, eff_visions, food_xs, food_ys, f_head, f_next,
            inv_cell, gw, gh, rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
            rock_offsets, rock_indices, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
            food_kinds, has_kinds, enz_flora, enz_carrion, enz_fungus, has_salience,
            out_dig, has_dig_out, food_nutritions, has_nutr, out_food_nutrition, has_nutr_out,
            food_vecs,
        )
    return food_vecs


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _query_nearest_foods_parallel(
    blob_xs: np.ndarray, blob_ys: np.ndarray, eff_visions: np.ndarray,
    food_xs: np.ndarray, food_ys: np.ndarray, f_head: np.ndarray, f_next: np.ndarray,
    inv_cell: float, gw: int, gh: int,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, has_rock_grid: bool,
    rock_inv_cell: float, rock_gw: int, rock_gh: int,
    food_kinds: np.ndarray, has_kinds: bool,
    enz_flora: np.ndarray, enz_carrion: np.ndarray, enz_fungus: np.ndarray,
    has_salience: bool, out_dig: np.ndarray, has_dig_out: bool,
    food_nutritions: np.ndarray, has_nutr: bool, out_food_nutrition: np.ndarray, has_nutr_out: bool,
) -> np.ndarray:
    n_blobs = len(blob_xs)
    food_vecs = np.zeros((n_blobs, 3), dtype=np.float32)
    if has_dig_out:
        for i in range(n_blobs):
            out_dig[i] = np.float32(0.0)
    if has_nutr_out:
        for i in range(n_blobs):
            out_food_nutrition[i] = np.float32(0.0)
    if len(food_xs) == 0 or n_blobs == 0:
        return food_vecs
    for i in prange(n_blobs):
        _query_nearest_foods_one(
            i, blob_xs, blob_ys, eff_visions, food_xs, food_ys, f_head, f_next,
            inv_cell, gw, gh, rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
            rock_offsets, rock_indices, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
            food_kinds, has_kinds, enz_flora, enz_carrion, enz_fungus, has_salience,
            out_dig, has_dig_out, food_nutritions, has_nutr, out_food_nutrition, has_nutr_out,
            food_vecs,
        )
    return food_vecs


def _query_nearest_foods_inner_numba(
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    eff_visions: np.ndarray,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    f_head: np.ndarray,
    f_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: Optional[np.ndarray],
    rock_indices: Optional[np.ndarray],
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    food_kinds: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    has_salience: bool,
    out_dig: np.ndarray,
    food_nutritions: np.ndarray,
    has_nutr: bool,
    out_food_nutrition: np.ndarray,
) -> np.ndarray:
    """Dispatch O(1) food query with n < 128 serial guard."""
    n_blobs = len(blob_xs)
    has_rock_grid = rock_offsets is not None and rock_indices is not None and len(rock_offsets) > 0 and len(rock_indices) > 0
    ro = rock_offsets if rock_offsets is not None else _EMPTY_I32
    ri = rock_indices if rock_indices is not None else _EMPTY_I32
    has_kinds = len(food_kinds) >= len(food_xs)
    has_dig_out = len(out_dig) >= n_blobs
    has_nutr_out = len(out_food_nutrition) >= n_blobs
    fn = _query_nearest_foods_serial if n_blobs < PARALLEL_N_THRESHOLD else _query_nearest_foods_parallel
    return fn(
        blob_xs, blob_ys, eff_visions, food_xs, food_ys, f_head, f_next,
        inv_cell, gw, gh, rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
        ro, ri, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
        food_kinds, has_kinds, enz_flora, enz_carrion, enz_fungus, has_salience,
        out_dig, has_dig_out, food_nutritions, has_nutr, out_food_nutrition, has_nutr_out,
    )


def query_nearest_foods_grid(
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    eff_visions: np.ndarray,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    f_head: np.ndarray,
    f_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: Optional[np.ndarray] = None,
    rock_indices: Optional[np.ndarray] = None,
    rock_inv_cell: float = 0.0,
    rock_gw: int = 0,
    rock_gh: int = 0,
    food_kinds: Optional[np.ndarray] = None,
    enz_flora: Optional[np.ndarray] = None,
    enz_carrion: Optional[np.ndarray] = None,
    enz_fungus: Optional[np.ndarray] = None,
    out_digestibility: Optional[np.ndarray] = None,
    food_nutritions: Optional[np.ndarray] = None,
    out_food_nutrition: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Wrapper selecting salience-weighted nearest visible food, nutrition, and signed digestibility."""
    has_salience = (
        food_kinds is not None
        and enz_flora is not None
        and enz_carrion is not None
        and enz_fungus is not None
        and len(food_kinds) >= len(food_xs)
        and len(enz_flora) >= len(blob_xs)
        and len(enz_carrion) >= len(blob_xs)
        and len(enz_fungus) >= len(blob_xs)
    )
    has_nutr = food_nutritions is not None and len(food_nutritions) >= len(food_xs)
    fk = food_kinds if food_kinds is not None else _EMPTY_I8_FOOD
    ef = enz_flora if enz_flora is not None else _EMPTY_F32_ENZ
    ec = enz_carrion if enz_carrion is not None else _EMPTY_F32_ENZ
    em = enz_fungus if enz_fungus is not None else _EMPTY_F32_ENZ
    od = out_digestibility if out_digestibility is not None else _EMPTY_F32_ENZ
    fn = food_nutritions if food_nutritions is not None else _EMPTY_F32_ENZ
    on = out_food_nutrition if out_food_nutrition is not None else _EMPTY_F32_ENZ
    return _query_nearest_foods_inner_numba(
        blob_xs,
        blob_ys,
        eff_visions,
        food_xs,
        food_ys,
        f_head,
        f_next,
        inv_cell,
        gw,
        gh,
        rock_x1,
        rock_y1,
        rock_dx,
        rock_dy,
        rock_inv_l2,
        rock_r,
        rock_offsets,
        rock_indices,
        rock_inv_cell,
        rock_gw,
        rock_gh,
        fk,
        ef,
        ec,
        em,
        has_salience,
        od,
        fn,
        has_nutr,
        on,
    )


@njit(nogil=True, fastmath=True)
def _query_nearest_peers_one(
    i: int,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    eff_visions: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    out_peer_counts: np.ndarray,
    has_peer_counts: bool,
    enz_carrion: np.ndarray,
    has_ec: bool,
    guild_flags: np.ndarray,
    prey_salience_lut: np.ndarray,
    has_prey_lut: bool,
    peer_vecs: np.ndarray,
    nearest_idxs: np.ndarray,
    nearest_dists: np.ndarray,
) -> None:
    max_gx = gw - 1
    max_gy = gh - 1
    bx = blob_xs[i]
    by = blob_ys[i]
    vis = eff_visions[i]
    vis_sq = vis * vis

    gx0 = int((bx - vis) * inv_cell)
    gx1 = int((bx + vis) * inv_cell)
    gy0 = int((by - vis) * inv_cell)
    gy1 = int((by + vis) * inv_cell)
    if gx0 < 0:
        gx0 = 0
    if gx1 > max_gx:
        gx1 = max_gx
    if gy0 < 0:
        gy0 = 0
    if gy1 > max_gy:
        gy1 = max_gy

    is_carn_i = has_ec and float(enz_carrion[i]) >= 0.42
    best_score_d2 = np.float32(1e30)
    best_d2 = vis_sq + 1.0
    best_p = -1
    best_dpx = np.float32(0.0)
    best_dpy = np.float32(0.0)
    local_count = 0

    for gx in range(gx0, gx1 + 1):
        col_off = gx * gh
        for gy in range(gy0, gy1 + 1):
            p_idx = b_head[col_off + gy]
            while p_idx != -1:
                if p_idx != i:
                    dpx = blob_xs[p_idx] - bx
                    dpy = blob_ys[p_idx] - by
                    d2 = dpx * dpx + dpy * dpy
                    if d2 <= vis_sq:
                        if has_peer_counts:
                            local_count += 1
                        if is_carn_i:
                            if float(enz_carrion[p_idx]) >= 0.40:
                                score_d2 = d2 if d2 <= np.float32(1849.0) else d2 * np.float32(1.15)
                            elif has_prey_lut:
                                gf_p = int(guild_flags[p_idx]) >> 6
                                w_lut = prey_salience_lut[gf_p] if (0 <= gf_p < 5) else np.float32(1.0)
                                score_d2 = d2 * w_lut
                            else:
                                score_d2 = d2 * np.float32(0.22)
                        else:
                            score_d2 = d2
                        if score_d2 < best_score_d2:
                            best_score_d2 = score_d2
                            best_d2 = d2
                            best_p = p_idx
                            best_dpx = dpx
                            best_dpy = dpy
                p_idx = b_next[p_idx]

    if has_peer_counts:
        out_peer_counts[i] = local_count

    if best_p != -1 and best_d2 <= vis_sq:
        dist = math.sqrt(best_d2)
        nearest_idxs[i] = best_p
        nearest_dists[i] = dist
        if dist > 1e-4:
            inv_d = np.float32(1.0 / dist)
            peer_vecs[i, 0] = best_dpx * inv_d
            peer_vecs[i, 1] = best_dpy * inv_d
        peer_vecs[i, 2] = max(np.float32(0.0), np.float32(1.0) - np.float32(dist) / vis)
        max_e = np.float32(20.0) + np.float32(80.0) * np.float32(gene_sizes[best_p])
        sat = np.float32(energies[best_p]) / max_e
        if sat < np.float32(0.0):
            sat = np.float32(0.0)
        elif sat > np.float32(1.0):
            sat = np.float32(1.0)
        peer_vecs[i, 3] = sat


@njit(nogil=True, fastmath=True, cache=True)
def _query_nearest_peers_serial(
    blob_xs: np.ndarray, blob_ys: np.ndarray, eff_visions: np.ndarray,
    energies: np.ndarray, gene_sizes: np.ndarray, b_head: np.ndarray, b_next: np.ndarray,
    inv_cell: float, gw: int, gh: int, out_peer_counts: np.ndarray, has_peer_counts: bool,
    enz_carrion: np.ndarray, has_ec: bool, guild_flags: np.ndarray,
    prey_salience_lut: np.ndarray, has_prey_lut: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_blobs = len(blob_xs)
    peer_vecs = np.zeros((n_blobs, 4), dtype=np.float32)
    nearest_idxs = np.full(n_blobs, -1, dtype=np.int32)
    nearest_dists = np.full(n_blobs, 999999.0, dtype=np.float32)
    if has_peer_counts and n_blobs == 1:
        out_peer_counts[0] = 0
    if n_blobs <= 1:
        return peer_vecs, nearest_idxs, nearest_dists
    for i in range(n_blobs):
        _query_nearest_peers_one(
            i, blob_xs, blob_ys, eff_visions, energies, gene_sizes, b_head, b_next,
            inv_cell, gw, gh, out_peer_counts, has_peer_counts, enz_carrion, has_ec,
            guild_flags, prey_salience_lut, has_prey_lut, peer_vecs, nearest_idxs, nearest_dists,
        )
    return peer_vecs, nearest_idxs, nearest_dists


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _query_nearest_peers_parallel(
    blob_xs: np.ndarray, blob_ys: np.ndarray, eff_visions: np.ndarray,
    energies: np.ndarray, gene_sizes: np.ndarray, b_head: np.ndarray, b_next: np.ndarray,
    inv_cell: float, gw: int, gh: int, out_peer_counts: np.ndarray, has_peer_counts: bool,
    enz_carrion: np.ndarray, has_ec: bool, guild_flags: np.ndarray,
    prey_salience_lut: np.ndarray, has_prey_lut: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_blobs = len(blob_xs)
    peer_vecs = np.zeros((n_blobs, 4), dtype=np.float32)
    nearest_idxs = np.full(n_blobs, -1, dtype=np.int32)
    nearest_dists = np.full(n_blobs, 999999.0, dtype=np.float32)
    if has_peer_counts and n_blobs == 1:
        out_peer_counts[0] = 0
    if n_blobs <= 1:
        return peer_vecs, nearest_idxs, nearest_dists
    for i in prange(n_blobs):
        _query_nearest_peers_one(
            i, blob_xs, blob_ys, eff_visions, energies, gene_sizes, b_head, b_next,
            inv_cell, gw, gh, out_peer_counts, has_peer_counts, enz_carrion, has_ec,
            guild_flags, prey_salience_lut, has_prey_lut, peer_vecs, nearest_idxs, nearest_dists,
        )
    return peer_vecs, nearest_idxs, nearest_dists


def _query_nearest_peers_inner_numba(
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    eff_visions: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    out_peer_counts: np.ndarray,
    has_peer_counts: bool,
    enz_carrion: np.ndarray,
    has_ec: bool,
    guild_flags: np.ndarray,
    prey_salience_lut: np.ndarray,
    has_prey_lut: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch O(1) peer spatial query with n < 128 serial guard."""
    fn = _query_nearest_peers_serial if len(blob_xs) < PARALLEL_N_THRESHOLD else _query_nearest_peers_parallel
    return fn(
        blob_xs, blob_ys, eff_visions, energies, gene_sizes, b_head, b_next,
        inv_cell, gw, gh, out_peer_counts, has_peer_counts, enz_carrion, has_ec,
        guild_flags, prey_salience_lut, has_prey_lut,
    )


def query_nearest_peers_grid(
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    eff_visions: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    out_peer_counts: Optional[np.ndarray] = None,
    enz_carrion: Optional[np.ndarray] = None,
    guild_flags: Optional[np.ndarray] = None,
    prey_salience_lut: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parallel O(1) spatial grid query finding the nearest peer blob within vision radius.
    Returns `(peer_vecs (N, 4), nearest_peer_idxs (N,), nearest_peer_dists (N,))`,
    where `peer_vecs` holds `[dx_world, dy_world, proximity, peer_energy_sat]`.
    """
    has_peer_counts = out_peer_counts is not None and len(out_peer_counts) >= len(blob_xs)
    opc = out_peer_counts if out_peer_counts is not None else _EMPTY_I32
    has_ec = enz_carrion is not None and len(enz_carrion) >= len(blob_xs)
    ec_arr = enz_carrion if enz_carrion is not None else _EMPTY_F32_ENZ
    has_prey_lut = (
        has_ec
        and guild_flags is not None
        and len(guild_flags) >= len(blob_xs)
        and prey_salience_lut is not None
        and len(prey_salience_lut) >= 5
    )
    gf_arr = guild_flags if (guild_flags is not None and has_prey_lut) else _EMPTY_U8
    lut_arr = prey_salience_lut if (prey_salience_lut is not None and has_prey_lut) else _EMPTY_F32_ENZ
    return _query_nearest_peers_inner_numba(
        blob_xs,
        blob_ys,
        eff_visions,
        energies,
        gene_sizes,
        b_head,
        b_next,
        inv_cell,
        gw,
        gh,
        opc,
        has_peer_counts,
        ec_arr,
        has_ec,
        gf_arr,
        lut_arr,
        has_prey_lut,
    )


@njit(inline="always")
def _capsule_closest_d2(
    px: float,
    py: float,
    x1: float,
    y1: float,
    dx: float,
    dy: float,
    inv_l2: float,
) -> Tuple[float, float, float]:
    t = ((px - x1) * dx + (py - y1) * dy) * inv_l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = x1 + t * dx
    cy = y1 + t * dy
    ex = px - cx
    ey = py - cy
    return cx, cy, ex * ex + ey * ey


@njit(nogil=True, fastmath=True)
def _compute_feelers_one(
    i: int,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    headings: np.ndarray,
    mechano_ranges: np.ndarray,
    has_mechano: bool,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_feeler_r2: np.ndarray,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    swamp_feeler_r2: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    has_rock_grid: bool,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    swamp_offsets: np.ndarray,
    swamp_indices: np.ndarray,
    has_swamp_grid: bool,
    swamp_inv_cell: float,
    swamp_gw: int,
    swamp_gh: int,
    has_walls: bool,
    ww_m18: np.float32,
    wh_m18: np.float32,
    feeler_vecs: np.ndarray,
) -> None:
    n_rocks = len(rock_x1)
    n_swamps = len(swamp_x1)
    angles = (-0.65, 0.0, 0.65)
    s_fracs = (np.float32(0.33), np.float32(0.67), np.float32(1.0))

    bx = blob_xs[i]
    by = blob_ys[i]
    hd = headings[i]
    base_len = mechano_ranges[i] if has_mechano else np.float32(72.0)
    if base_len < np.float32(24.0):
        base_len = np.float32(24.0)
    inv_rock_span = np.float32(1.0) / (base_len + np.float32(40.0))
    inv_swamp_span = np.float32(1.0) / (base_len + np.float32(32.0))

    for f_col in range(3):
        ang = hd + np.float32(angles[f_col])
        cos_a = np.float32(math.cos(ang))
        sin_a = np.float32(math.sin(ang))

        min_rock_d = np.float32(1e9)
        hit_rock = False
        max_wall_u = np.float32(0.0)

        for p_idx in range(3):
            s_frac = s_fracs[p_idx]
            ray_len = base_len * s_frac
            px = bx + cos_a * ray_len
            py = by + sin_a * ray_len

            if has_walls:
                if px < np.float32(18.0) or px > ww_m18 or py < np.float32(18.0) or py > wh_m18:
                    wu = np.float32(0.50) + np.float32(0.50) * ((np.float32(1.0) - s_frac) * np.float32(1.0 / 0.67))
                    if wu > np.float32(1.0):
                        wu = np.float32(1.0)
                    elif wu < np.float32(0.50):
                        wu = np.float32(0.50)
                    if wu > max_wall_u:
                        max_wall_u = wu

            if n_rocks > 0:
                if has_rock_grid:
                    pgx = int(px * rock_inv_cell)
                    pgy = int(py * rock_inv_cell)
                    if 0 <= pgx < rock_gw and 0 <= pgy < rock_gh:
                        pcell = pgx * rock_gh + pgy
                        for k in range(rock_offsets[pcell], rock_offsets[pcell + 1]):
                            r_idx = rock_indices[k]
                            _, _, d2 = _capsule_closest_d2(
                                px, py, rock_x1[r_idx], rock_y1[r_idx], rock_dx[r_idx], rock_dy[r_idx], rock_inv_l2[r_idx]
                            )
                            if d2 < rock_feeler_r2[r_idx]:
                                hit_rock = True
                                dr = ray_len + np.float32(math.sqrt(d2)) - rock_r[r_idx]
                                if dr < min_rock_d:
                                    min_rock_d = dr
                else:
                    for r_idx in range(n_rocks):
                        rx1, ry1 = rock_x1[r_idx], rock_y1[r_idx]
                        rdx, rdy = rock_dx[r_idx], rock_dy[r_idx]
                        rx2, ry2 = rx1 + rdx, ry1 + rdy
                        r_pad = np.float32(56.0) + rock_r[r_idx]
                        if px < (rx1 if rx1 < rx2 else rx2) - r_pad or px > (rx2 if rx1 < rx2 else rx1) + r_pad:
                            continue
                        if py < (ry1 if ry1 < ry2 else ry2) - r_pad or py > (ry2 if ry1 < ry2 else ry1) + r_pad:
                            continue
                        _, _, d2 = _capsule_closest_d2(px, py, rx1, ry1, rdx, rdy, rock_inv_l2[r_idx])
                        if d2 < rock_feeler_r2[r_idx]:
                            hit_rock = True
                            dr = ray_len + np.float32(math.sqrt(d2)) - rock_r[r_idx]
                            if dr < min_rock_d:
                                min_rock_d = dr

        if hit_rock or max_wall_u > np.float32(0.0):
            rock_val = np.float32(0.0)
            if hit_rock:
                val = np.float32(1.0) - (min_rock_d - np.float32(16.0)) * inv_rock_span
                rock_val = np.float32(0.15) if val < np.float32(0.15) else (np.float32(1.0) if val > np.float32(1.0) else val)
            feeler_vecs[i, f_col] = rock_val if rock_val >= max_wall_u else max_wall_u
        elif n_swamps > 0:
            min_swamp_d = np.float32(1e9)
            hit_swamp = False
            for p_idx in range(3):
                ray_len = base_len * s_fracs[p_idx]
                px = bx + cos_a * ray_len
                py = by + sin_a * ray_len
                if has_swamp_grid:
                    sgx = int(px * swamp_inv_cell)
                    sgy = int(py * swamp_inv_cell)
                    if 0 <= sgx < swamp_gw and 0 <= sgy < swamp_gh:
                        scell = sgx * swamp_gh + sgy
                        for k in range(swamp_offsets[scell], swamp_offsets[scell + 1]):
                            s_idx = swamp_indices[k]
                            _, _, d2 = _capsule_closest_d2(
                                px, py, swamp_x1[s_idx], swamp_y1[s_idx], swamp_dx[s_idx], swamp_dy[s_idx], swamp_inv_l2[s_idx]
                            )
                            if d2 < swamp_feeler_r2[s_idx]:
                                hit_swamp = True
                                ds = ray_len + np.float32(math.sqrt(d2)) - swamp_r[s_idx]
                                if ds < min_swamp_d:
                                    min_swamp_d = ds
                else:
                    for s_idx in range(n_swamps):
                        sx1, sy1 = swamp_x1[s_idx], swamp_y1[s_idx]
                        sdx, sdy = swamp_dx[s_idx], swamp_dy[s_idx]
                        sx2, sy2 = sx1 + sdx, sy1 + sdy
                        s_pad = np.float32(48.0) + swamp_r[s_idx]
                        if px < (sx1 if sx1 < sx2 else sx2) - s_pad or px > (sx2 if sx1 < sx2 else sx1) + s_pad:
                            continue
                        if py < (sy1 if sy1 < sy2 else sy2) - s_pad or py > (sy2 if sy1 < sy2 else sy1) + s_pad:
                            continue
                        _, _, d2 = _capsule_closest_d2(px, py, sx1, sy1, sdx, sdy, swamp_inv_l2[s_idx])
                        if d2 < swamp_feeler_r2[s_idx]:
                            hit_swamp = True
                            ds = ray_len + np.float32(math.sqrt(d2)) - swamp_r[s_idx]
                            if ds < min_swamp_d:
                                min_swamp_d = ds

            if hit_swamp:
                val_s = np.float32(1.0) - (min_swamp_d - np.float32(16.0)) * inv_swamp_span
                val_s = np.float32(0.15) if val_s < np.float32(0.15) else (np.float32(0.85) if val_s > np.float32(0.85) else val_s)
                feeler_vecs[i, f_col] = -val_s


@njit(nogil=True, fastmath=True, cache=True)
def _compute_feelers_serial(
    blob_xs: np.ndarray, blob_ys: np.ndarray, headings: np.ndarray,
    mechano_ranges: np.ndarray, has_mechano: bool,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray, rock_feeler_r2: np.ndarray,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray, swamp_feeler_r2: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, has_rock_grid: bool,
    rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_offsets: np.ndarray, swamp_indices: np.ndarray, has_swamp_grid: bool,
    swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    has_walls: bool, world_w: float, world_h: float,
) -> np.ndarray:
    n_blobs = len(blob_xs)
    feeler_vecs = np.zeros((n_blobs, 3), dtype=np.float32)
    ww_m18 = np.float32(world_w - 18.0)
    wh_m18 = np.float32(world_h - 18.0)
    for i in range(n_blobs):
        _compute_feelers_one(
            i, blob_xs, blob_ys, headings, mechano_ranges, has_mechano,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_feeler_r2,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_feeler_r2,
            rock_offsets, rock_indices, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
            swamp_offsets, swamp_indices, has_swamp_grid, swamp_inv_cell, swamp_gw, swamp_gh,
            has_walls, ww_m18, wh_m18, feeler_vecs,
        )
    return feeler_vecs


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _compute_feelers_parallel(
    blob_xs: np.ndarray, blob_ys: np.ndarray, headings: np.ndarray,
    mechano_ranges: np.ndarray, has_mechano: bool,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray, rock_feeler_r2: np.ndarray,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray, swamp_feeler_r2: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, has_rock_grid: bool,
    rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_offsets: np.ndarray, swamp_indices: np.ndarray, has_swamp_grid: bool,
    swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    has_walls: bool, world_w: float, world_h: float,
) -> np.ndarray:
    n_blobs = len(blob_xs)
    feeler_vecs = np.zeros((n_blobs, 3), dtype=np.float32)
    ww_m18 = np.float32(world_w - 18.0)
    wh_m18 = np.float32(world_h - 18.0)
    for i in prange(n_blobs):
        _compute_feelers_one(
            i, blob_xs, blob_ys, headings, mechano_ranges, has_mechano,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_feeler_r2,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_feeler_r2,
            rock_offsets, rock_indices, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
            swamp_offsets, swamp_indices, has_swamp_grid, swamp_inv_cell, swamp_gw, swamp_gh,
            has_walls, ww_m18, wh_m18, feeler_vecs,
        )
    return feeler_vecs


def compute_feelers_numba(
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    headings: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_feeler_r2: np.ndarray,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    swamp_feeler_r2: np.ndarray,
    rock_offsets: Optional[np.ndarray] = None,
    rock_indices: Optional[np.ndarray] = None,
    rock_inv_cell: float = 0.0,
    rock_gw: int = 0,
    rock_gh: int = 0,
    swamp_offsets: Optional[np.ndarray] = None,
    swamp_indices: Optional[np.ndarray] = None,
    swamp_inv_cell: float = 0.0,
    swamp_gw: int = 0,
    swamp_gh: int = 0,
    world_w: float = 0.0,
    world_h: float = 0.0,
    mechano_ranges: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute 3-angle, 3-point raycast obstacle feeler sensors with n < 128 serial guard
    and optional per-blob mechanoreception length ``72 * (0.50 + 1.50 * w_mechano)``.
    """
    n_blobs = len(blob_xs)
    has_walls = world_w > 0.0 and world_h > 0.0
    if n_blobs == 0 or (len(rock_x1) == 0 and len(swamp_x1) == 0 and not has_walls):
        return np.zeros((n_blobs, 3), dtype=np.float32)
    has_rock_grid = rock_offsets is not None and rock_indices is not None and len(rock_offsets) > 0 and len(rock_indices) > 0
    has_swamp_grid = swamp_offsets is not None and swamp_indices is not None and len(swamp_offsets) > 0 and len(swamp_indices) > 0
    has_mechano = mechano_ranges is not None and len(mechano_ranges) >= n_blobs
    fn = _compute_feelers_serial if n_blobs < PARALLEL_N_THRESHOLD else _compute_feelers_parallel
    return fn(
        blob_xs, blob_ys, headings,
        mechano_ranges if mechano_ranges is not None else _EMPTY_F32, has_mechano,
        rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_feeler_r2,
        swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_feeler_r2,
        rock_offsets if rock_offsets is not None else _EMPTY_I32,
        rock_indices if rock_indices is not None else _EMPTY_I32,
        has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
        swamp_offsets if swamp_offsets is not None else _EMPTY_I32,
        swamp_indices if swamp_indices is not None else _EMPTY_I32,
        has_swamp_grid, swamp_inv_cell, swamp_gw, swamp_gh,
        has_walls, world_w, world_h,
    )


@njit(nogil=True, fastmath=True)
def _find_foraging_cand_one(
    f_idx: int,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    extra_reaches: np.ndarray,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    blob_reaches: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    cand1: np.ndarray,
    cand2: np.ndarray,
) -> None:
    max_gx = gw - 1
    max_gy = gh - 1
    max_possible_reach = np.float32(68.0)

    fx = food_xs[f_idx]
    fy = food_ys[f_idx]
    ex_r = extra_reaches[f_idx]

    gx0 = int((fx - max_possible_reach) * inv_cell)
    gx1 = int((fx + max_possible_reach) * inv_cell)
    gy0 = int((fy - max_possible_reach) * inv_cell)
    gy1 = int((fy + max_possible_reach) * inv_cell)
    if gx0 < 0:
        gx0 = 0
    if gx1 > max_gx:
        gx1 = max_gx
    if gy0 < 0:
        gy0 = 0
    if gy1 > max_gy:
        gy1 = max_gy

    best1_d2 = np.float32(1e12)
    best2_d2 = np.float32(1e12)
    best1_b = -1
    best2_b = -1

    for gx in range(gx0, gx1 + 1):
        col_off = gx * gh
        for gy in range(gy0, gy1 + 1):
            b_idx = b_head[col_off + gy]
            while b_idx != -1:
                dx = fx - blob_xs[b_idx]
                dy = fy - blob_ys[b_idx]
                d2 = dx * dx + dy * dy
                reach = ex_r + blob_reaches[b_idx]
                if d2 <= reach * reach:
                    if d2 < best1_d2:
                        best2_d2 = best1_d2
                        best2_b = best1_b
                        best1_d2 = d2
                        best1_b = b_idx
                    elif d2 < best2_d2:
                        best2_d2 = d2
                        best2_b = b_idx
                b_idx = b_next[b_idx]

    cand1[f_idx] = best1_b
    cand2[f_idx] = best2_b


@njit(nogil=True, fastmath=True, cache=True)
def _find_foraging_candidates_into_serial(
    n_foods: int,
    food_xs: np.ndarray, food_ys: np.ndarray, extra_reaches: np.ndarray,
    blob_xs: np.ndarray, blob_ys: np.ndarray, blob_reaches: np.ndarray,
    b_head: np.ndarray, b_next: np.ndarray, inv_cell: float, gw: int, gh: int,
    cand1: np.ndarray, cand2: np.ndarray,
) -> None:
    for f_idx in range(n_foods):
        _find_foraging_cand_one(
            f_idx, food_xs, food_ys, extra_reaches, blob_xs, blob_ys, blob_reaches,
            b_head, b_next, inv_cell, gw, gh, cand1, cand2,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _find_foraging_candidates_into_parallel(
    n_foods: int,
    food_xs: np.ndarray, food_ys: np.ndarray, extra_reaches: np.ndarray,
    blob_xs: np.ndarray, blob_ys: np.ndarray, blob_reaches: np.ndarray,
    b_head: np.ndarray, b_next: np.ndarray, inv_cell: float, gw: int, gh: int,
    cand1: np.ndarray, cand2: np.ndarray,
) -> None:
    for f_idx in prange(n_foods):
        _find_foraging_cand_one(
            f_idx, food_xs, food_ys, extra_reaches, blob_xs, blob_ys, blob_reaches,
            b_head, b_next, inv_cell, gw, gh, cand1, cand2,
        )


def find_foraging_candidates_grid(
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    extra_reaches: np.ndarray,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    blob_reaches: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each food item, find the top-2 closest blobs within foraging reach using the O(1) blob grid,
    with n_foods < 128 serial guard.
    """
    n_foods = len(food_xs)
    cand1 = np.full(n_foods, -1, dtype=np.int32)
    cand2 = np.full(n_foods, -1, dtype=np.int32)
    if n_foods == 0 or len(blob_xs) == 0:
        return cand1, cand2
    if n_foods < PARALLEL_N_THRESHOLD:
        _find_foraging_candidates_into_serial(
            n_foods, food_xs, food_ys, extra_reaches, blob_xs, blob_ys, blob_reaches,
            b_head, b_next, inv_cell, gw, gh, cand1, cand2,
        )
    else:
        _find_foraging_candidates_into_parallel(
            n_foods, food_xs, food_ys, extra_reaches, blob_xs, blob_ys, blob_reaches,
            b_head, b_next, inv_cell, gw, gh, cand1, cand2,
        )
    return cand1, cand2


@njit(nogil=True, fastmath=True)
def _mlp_layer_forward_one(
    i: int,
    a_in: np.ndarray,
    w_batch: np.ndarray,
    b_batch: np.ndarray,
    out: np.ndarray,
    act_code: int,
    is_output_layer: bool,
    noise_arr: np.ndarray,
    has_noise: bool,
    fan_in: int,
    fan_out: int,
) -> None:
    sqrt_2_pi = np.float32(0.7978845608028654)
    gelu_coef = np.float32(0.044715)
    for j in range(fan_out):
        out[i, j] = b_batch[i, j]
    for k in range(fan_in):
        aik = a_in[i, k]
        for j in range(fan_out):
            out[i, j] += aik * w_batch[i, k, j]
    if is_output_layer:
        if has_noise:
            for j in range(fan_out):
                out[i, j] = math.tanh(out[i, j] + noise_arr[i, j])
        else:
            for j in range(fan_out):
                out[i, j] = math.tanh(out[i, j])
    else:
        if act_code == 1:
            for j in range(fan_out):
                val = out[i, j]
                out[i, j] = val if val > np.float32(0.0) else np.float32(0.0)
        elif act_code == 2:
            for j in range(fan_out):
                acc = out[i, j]
                x3 = acc * acc * acc
                out[i, j] = np.float32(0.5) * acc * (
                    np.float32(1.0) + np.float32(math.tanh(sqrt_2_pi * (acc + gelu_coef * x3)))
                )
        elif act_code == 3:
            for j in range(fan_out):
                acc = out[i, j]
                cl = acc
                if cl < np.float32(-15.0):
                    cl = np.float32(-15.0)
                elif cl > np.float32(15.0):
                    cl = np.float32(15.0)
                out[i, j] = acc / (np.float32(1.0) + np.float32(math.exp(-cl)))
        else:
            for j in range(fan_out):
                out[i, j] = math.tanh(out[i, j])


@njit(nogil=True, fastmath=True, cache=True)
def _parallel_mlp_layer_forward_serial(
    a_in: np.ndarray, w_batch: np.ndarray, b_batch: np.ndarray, out: np.ndarray,
    act_code: int, is_output_layer: bool, noise_arr: np.ndarray, has_noise: bool,
) -> None:
    n, fan_in, fan_out = w_batch.shape
    for i in range(n):
        _mlp_layer_forward_one(
            i, a_in, w_batch, b_batch, out, act_code, is_output_layer, noise_arr, has_noise, fan_in, fan_out,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _parallel_mlp_layer_forward_parallel(
    a_in: np.ndarray, w_batch: np.ndarray, b_batch: np.ndarray, out: np.ndarray,
    act_code: int, is_output_layer: bool, noise_arr: np.ndarray, has_noise: bool,
) -> None:
    n, fan_in, fan_out = w_batch.shape
    for i in prange(n):
        _mlp_layer_forward_one(
            i, a_in, w_batch, b_batch, out, act_code, is_output_layer, noise_arr, has_noise, fan_in, fan_out,
        )


def parallel_mlp_layer_forward(
    a_in: np.ndarray,
    w_batch: np.ndarray,
    b_batch: np.ndarray,
    out: np.ndarray,
    act_code: int,
    is_output_layer: bool,
    noise_arr: np.ndarray,
    has_noise: bool,
) -> None:
    """
    Batched GEMV + bias + activation for per-blob weight matrices with n < 128 serial guard.
    act_code: 0=tanh, 1=relu, 2=gelu, 3=silu
    """
    n = w_batch.shape[0]
    if n == 0:
        return
    if n < PARALLEL_N_THRESHOLD:
        _parallel_mlp_layer_forward_serial(a_in, w_batch, b_batch, out, act_code, is_output_layer, noise_arr, has_noise)
    else:
        _parallel_mlp_layer_forward_parallel(a_in, w_batch, b_batch, out, act_code, is_output_layer, noise_arr, has_noise)


@njit(inline="always", fastmath=True)
def _act_deriv_f32(a: np.float32, act_code: int) -> np.float32:
    if act_code == 1:
        return np.float32(1.0) if a > np.float32(0.0) else np.float32(0.05)
    if act_code == 2 or act_code == 3:
        a2 = a * a
        return np.float32(1.0) - np.float32(0.5) * (a2 / (np.float32(1.0) + a2))
    d_val = np.float32(1.0) - a * a
    return d_val if d_val > np.float32(0.08) else np.float32(0.08)


@njit(nogil=True, fastmath=True)
def _mlp_backprop_delta_one(
    i: int,
    w_batch: np.ndarray,
    delta_in: np.ndarray,
    act_prev: np.ndarray,
    delta_out: np.ndarray,
    act_code: int,
    fan_in: int,
    fan_out: int,
) -> None:
    if fan_out == 16:
        d0 = delta_in[i, 0]
        d1 = delta_in[i, 1]
        d2 = delta_in[i, 2]
        d3 = delta_in[i, 3]
        d4 = delta_in[i, 4]
        d5 = delta_in[i, 5]
        d6 = delta_in[i, 6]
        d7 = delta_in[i, 7]
        d8 = delta_in[i, 8]
        d9 = delta_in[i, 9]
        d10 = delta_in[i, 10]
        d11 = delta_in[i, 11]
        d12 = delta_in[i, 12]
        d13 = delta_in[i, 13]
        d14 = delta_in[i, 14]
        d15 = delta_in[i, 15]
        for k in range(fan_in):
            acc = (
                w_batch[i, k, 0] * d0
                + w_batch[i, k, 1] * d1
                + w_batch[i, k, 2] * d2
                + w_batch[i, k, 3] * d3
                + w_batch[i, k, 4] * d4
                + w_batch[i, k, 5] * d5
                + w_batch[i, k, 6] * d6
                + w_batch[i, k, 7] * d7
                + w_batch[i, k, 8] * d8
                + w_batch[i, k, 9] * d9
                + w_batch[i, k, 10] * d10
                + w_batch[i, k, 11] * d11
                + w_batch[i, k, 12] * d12
                + w_batch[i, k, 13] * d13
                + w_batch[i, k, 14] * d14
                + w_batch[i, k, 15] * d15
            )
            delta_out[i, k] = acc * _act_deriv_f32(act_prev[i, k], act_code)
    else:
        for k in range(fan_in):
            acc = np.float32(0.0)
            for j in range(fan_out):
                acc += w_batch[i, k, j] * delta_in[i, j]
            delta_out[i, k] = acc * _act_deriv_f32(act_prev[i, k], act_code)


@njit(nogil=True, fastmath=True, cache=True)
def _parallel_mlp_backprop_delta_serial(
    w_batch: np.ndarray, delta_in: np.ndarray, act_prev: np.ndarray, delta_out: np.ndarray, act_code: int,
) -> None:
    n, fan_in, fan_out = w_batch.shape
    for i in range(n):
        _mlp_backprop_delta_one(i, w_batch, delta_in, act_prev, delta_out, act_code, fan_in, fan_out)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _parallel_mlp_backprop_delta_parallel(
    w_batch: np.ndarray, delta_in: np.ndarray, act_prev: np.ndarray, delta_out: np.ndarray, act_code: int,
) -> None:
    n, fan_in, fan_out = w_batch.shape
    for i in prange(n):
        _mlp_backprop_delta_one(i, w_batch, delta_in, act_prev, delta_out, act_code, fan_in, fan_out)


def parallel_mlp_backprop_delta(
    w_batch: np.ndarray,
    delta_in: np.ndarray,
    act_prev: np.ndarray,
    delta_out: np.ndarray,
    act_code: int,
) -> None:
    """Backprop sensitivity step ``delta_out = (W @ delta_in) * deriv(act_prev)`` specialized for OUTPUT_DIM=16 with n < 128 guard."""
    n = w_batch.shape[0]
    if n == 0:
        return
    if n < PARALLEL_N_THRESHOLD:
        _parallel_mlp_backprop_delta_serial(w_batch, delta_in, act_prev, delta_out, act_code)
    else:
        _parallel_mlp_backprop_delta_parallel(w_batch, delta_in, act_prev, delta_out, act_code)


@njit(nogil=True, fastmath=True)
def _prep_step_observations_one(
    i: int,
    n: int,
    obs_cols: int,
    obs_batch: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    foods_today: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    gene_speeds: np.ndarray,
    gene_senses: np.ndarray,
    gene_hues: np.ndarray,
    signals: np.ndarray,
    nearest_peer_idxs: np.ndarray,
    inv_repro: float,
    tod_f32: np.float32,
    mem_xs: np.ndarray,
    mem_ys: np.ndarray,
    mem_strengths: np.ndarray,
    food_dig: np.ndarray,
    det_dx: np.ndarray,
    det_dy: np.ndarray,
    foul_bal: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    has_trophic: bool,
    has_enz: bool,
    surplus_foods: np.ndarray,
    target_food_nutr: np.ndarray,
    peer_counts: np.ndarray,
    in_swamps: np.ndarray,
    cooldown_active: np.ndarray,
    has_surplus: bool,
    has_food_nutr: bool,
    has_peer_counts: bool,
    has_in_swamps: bool,
    has_cooldown: bool,
    g_armor: np.ndarray,
    has_armor: bool,
    colony_sizes: np.ndarray,
    has_colony: bool,
) -> None:
    th = headings[i]
    cos_th = np.float32(math.cos(th))
    sin_th = np.float32(math.sin(th))

    # 0, 1: Food world -> egocentric (forward, right)
    fx_w = obs_batch[i, 0]
    fy_w = obs_batch[i, 1]
    obs_batch[i, 0] = cos_th * fx_w + sin_th * fy_w
    obs_batch[i, 1] = -sin_th * fx_w + cos_th * fy_w

    # 3, 4: Nearest peer world -> egocentric (forward, right)
    px_w = obs_batch[i, 3]
    py_w = obs_batch[i, 4]
    obs_batch[i, 3] = cos_th * px_w + sin_th * py_w
    obs_batch[i, 4] = -sin_th * px_w + cos_th * py_w

    # 7: Genetic kinship to nearest peer [-1, +1]; 19: peer signal * prox
    p = nearest_peer_idxs[i]
    if 0 <= p < n:
        dhue = abs(float(gene_hues[i]) - float(gene_hues[p])) % 360.0
        if dhue > 180.0:
            dhue = 360.0 - dhue
        dist_genes = (
            dhue / 180.0
            + abs(gene_speeds[i] - gene_speeds[p]) / 1.3
            + abs(gene_senses[i] - gene_senses[p]) / 1.3
            + abs(gene_sizes[i] - gene_sizes[p]) / 0.95
        )
        if has_enz:
            df = float(enz_flora[i]) - float(enz_flora[p])
            dc = float(enz_carrion[i]) - float(enz_carrion[p])
            dm = float(enz_fungus[i]) - float(enz_fungus[p])
            dist_genes += 1.2 * math.sqrt(df * df + dc * dc + dm * dm)
        obs_batch[i, 7] = np.float32(2.0 * math.exp(-dist_genes) - 1.0)
        obs_batch[i, 19] = signals[p] * obs_batch[i, 5]
    else:
        obs_batch[i, 7] = np.float32(0.0)
        obs_batch[i, 19] = np.float32(0.0)

    # 8: Stomach fill ratio [0..1.5], 9: Somatic energy [-1..+1], 10: Time of day [-1..+1]
    sz_scale = float(gene_sizes[i])
    if sz_scale < 0.65:
        sz_scale = 0.65
    sat = (foods_today[i] * inv_repro) / sz_scale
    obs_batch[i, 8] = np.float32(1.5 if sat > 1.5 else sat)
    v9 = (float(energies[i]) / (20.0 + 80.0 * float(gene_sizes[i]))) * 2.0 - 1.0
    obs_batch[i, 9] = np.float32(-1.0 if v9 < -1.0 else (1.0 if v9 > 1.0 else v9))
    obs_batch[i, 10] = tod_f32

    # 14, 15: Spatial Memory in egocentric coordinates
    ms = mem_strengths[i]
    if ms > 0.02:
        dmx = mem_xs[i] - xs[i]
        dmy = mem_ys[i] - ys[i]
        dist_mem = math.hypot(dmx, dmy)
        if dist_mem > 1e-4:
            inv_dm = ms / dist_mem
            raw_mx = np.float32(dmx * inv_dm)
            raw_my = np.float32(dmy * inv_dm)
            obs_batch[i, 14] = cos_th * raw_mx + sin_th * raw_my
            obs_batch[i, 15] = -sin_th * raw_mx + cos_th * raw_my
        else:
            obs_batch[i, 14] = np.float32(0.0)
            obs_batch[i, 15] = np.float32(0.0)
    else:
        obs_batch[i, 14] = np.float32(0.0)
        obs_batch[i, 15] = np.float32(0.0)

    # 20: Self bioluminescent signal
    obs_batch[i, 20] = signals[i]

    # 21..24: Digestibility, detritus chemotaxis, and humus/fouling balance
    if obs_cols >= 25:
        if has_trophic:
            obs_batch[i, 21] = food_dig[i]
            obs_batch[i, 22] = det_dx[i]
            obs_batch[i, 23] = det_dy[i]
            obs_batch[i, 24] = foul_bal[i]
        else:
            obs_batch[i, 21] = np.float32(0.0)
            obs_batch[i, 22] = np.float32(0.0)
            obs_batch[i, 23] = np.float32(0.0)
            obs_batch[i, 24] = np.float32(0.0)

    # 25..31: Stage 2 observation channels (with FIXED Ch 28!)
    if obs_cols >= 32:
        if has_surplus:
            v25 = float(surplus_foods[i]) / 1.5
            if v25 < 0.0:
                v25 = 0.0
            elif v25 > 1.0:
                v25 = 1.0
            obs_batch[i, 25] = np.float32(v25)
        else:
            obs_batch[i, 25] = np.float32(0.0)

        if has_food_nutr:
            v26 = float(target_food_nutr[i]) / 2.0
            if v26 < 0.0:
                v26 = 0.0
            elif v26 > 1.0:
                v26 = 1.0
            obs_batch[i, 26] = np.float32(v26)
        else:
            obs_batch[i, 26] = np.float32(0.0)

        if has_peer_counts:
            v27 = float(peer_counts[i]) / 5.0
            if v27 < 0.0:
                v27 = 0.0
            elif v27 > 1.0:
                v27 = 1.0
            obs_batch[i, 27] = np.float32(v27)
        else:
            obs_batch[i, 27] = np.float32(0.0)

        if 0 <= p < n:
            ec_i = float(enz_carrion[i]) if has_enz else 0.0
            ec_p = float(enz_carrion[p]) if has_enz else 0.0
            arm_i = float(g_armor[i]) if has_armor else 0.0
            arm_p = float(g_armor[p]) if has_armor else 0.0
            col_i = int(colony_sizes[i]) if has_colony else 1
            col_p = int(colony_sizes[p]) if has_colony else 1
            self_cp = _effective_combat_power(float(gene_sizes[i]), float(energies[i]), ec_i, arm_i, col_i)
            peer_cp = _effective_combat_power(float(gene_sizes[p]), float(energies[p]), ec_p, arm_p, col_p)
            cp_denom = self_cp if self_cp > 0.25 else 0.25
            obs_batch[i, 28] = np.float32(math.tanh((peer_cp - self_cp) / cp_denom))
        else:
            obs_batch[i, 28] = np.float32(0.0)

        if has_enz:
            obs_batch[i, 29] = np.float32(2.0 * float(enz_flora[i]) - 1.0)
            bal30 = float(enz_carrion[i]) - float(enz_fungus[i])
            if bal30 < -1.0:
                bal30 = -1.0
            elif bal30 > 1.0:
                bal30 = 1.0
            obs_batch[i, 30] = np.float32(bal30)
        else:
            obs_batch[i, 29] = np.float32(0.0)
            obs_batch[i, 30] = np.float32(0.0)

        sw_t = 1.0 if (has_in_swamps and in_swamps[i]) else 0.0
        cd_t = 0.6 if (has_cooldown and cooldown_active[i]) else 0.0
        v31 = sw_t - cd_t
        if v31 < -1.0:
            v31 = -1.0
        elif v31 > 1.0:
            v31 = 1.0
        obs_batch[i, 31] = np.float32(v31)

    # Zero-fill extended v5 channels 32..obs_cols-1 when called on 48-col buffers
    if obs_cols > 32:
        for ch in range(32, obs_cols):
            obs_batch[i, ch] = np.float32(0.0)


@njit(nogil=True, fastmath=True, cache=True)
def _prep_step_observations_serial(
    obs_batch: np.ndarray, xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    foods_today: np.ndarray, energies: np.ndarray, gene_sizes: np.ndarray,
    gene_speeds: np.ndarray, gene_senses: np.ndarray, gene_hues: np.ndarray,
    signals: np.ndarray, nearest_peer_idxs: np.ndarray, inv_repro: float, tod_signal: float,
    mem_xs: np.ndarray, mem_ys: np.ndarray, mem_strengths: np.ndarray,
    food_dig: np.ndarray, det_dx: np.ndarray, det_dy: np.ndarray, foul_bal: np.ndarray,
    enz_flora: np.ndarray, enz_carrion: np.ndarray, enz_fungus: np.ndarray,
    has_trophic: bool, has_enz: bool, surplus_foods: np.ndarray, target_food_nutr: np.ndarray,
    peer_counts: np.ndarray, in_swamps: np.ndarray, cooldown_active: np.ndarray,
    has_surplus: bool, has_food_nutr: bool, has_peer_counts: bool, has_in_swamps: bool,
    has_cooldown: bool, g_armor: np.ndarray, has_armor: bool,
    colony_sizes: np.ndarray, has_colony: bool,
) -> None:
    n = len(xs)
    tod_f32 = np.float32(tod_signal)
    obs_cols = obs_batch.shape[1]
    for i in range(n):
        _prep_step_observations_one(
            i, n, obs_cols, obs_batch, xs, ys, headings, foods_today, energies,
            gene_sizes, gene_speeds, gene_senses, gene_hues, signals, nearest_peer_idxs,
            inv_repro, tod_f32, mem_xs, mem_ys, mem_strengths, food_dig, det_dx, det_dy,
            foul_bal, enz_flora, enz_carrion, enz_fungus, has_trophic, has_enz,
            surplus_foods, target_food_nutr, peer_counts, in_swamps, cooldown_active,
            has_surplus, has_food_nutr, has_peer_counts, has_in_swamps, has_cooldown,
            g_armor, has_armor, colony_sizes, has_colony,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _prep_step_observations_parallel(
    obs_batch: np.ndarray, xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    foods_today: np.ndarray, energies: np.ndarray, gene_sizes: np.ndarray,
    gene_speeds: np.ndarray, gene_senses: np.ndarray, gene_hues: np.ndarray,
    signals: np.ndarray, nearest_peer_idxs: np.ndarray, inv_repro: float, tod_signal: float,
    mem_xs: np.ndarray, mem_ys: np.ndarray, mem_strengths: np.ndarray,
    food_dig: np.ndarray, det_dx: np.ndarray, det_dy: np.ndarray, foul_bal: np.ndarray,
    enz_flora: np.ndarray, enz_carrion: np.ndarray, enz_fungus: np.ndarray,
    has_trophic: bool, has_enz: bool, surplus_foods: np.ndarray, target_food_nutr: np.ndarray,
    peer_counts: np.ndarray, in_swamps: np.ndarray, cooldown_active: np.ndarray,
    has_surplus: bool, has_food_nutr: bool, has_peer_counts: bool, has_in_swamps: bool,
    has_cooldown: bool, g_armor: np.ndarray, has_armor: bool,
    colony_sizes: np.ndarray, has_colony: bool,
) -> None:
    n = len(xs)
    tod_f32 = np.float32(tod_signal)
    obs_cols = obs_batch.shape[1]
    for i in prange(n):
        _prep_step_observations_one(
            i, n, obs_cols, obs_batch, xs, ys, headings, foods_today, energies,
            gene_sizes, gene_speeds, gene_senses, gene_hues, signals, nearest_peer_idxs,
            inv_repro, tod_f32, mem_xs, mem_ys, mem_strengths, food_dig, det_dx, det_dy,
            foul_bal, enz_flora, enz_carrion, enz_fungus, has_trophic, has_enz,
            surplus_foods, target_food_nutr, peer_counts, in_swamps, cooldown_active,
            has_surplus, has_food_nutr, has_peer_counts, has_in_swamps, has_cooldown,
            g_armor, has_armor, colony_sizes, has_colony,
        )


def _prep_step_observations_inner_numba(
    obs_batch: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    foods_today: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    gene_speeds: np.ndarray,
    gene_senses: np.ndarray,
    gene_hues: np.ndarray,
    signals: np.ndarray,
    nearest_peer_idxs: np.ndarray,
    inv_repro: float,
    tod_signal: float,
    mem_xs: np.ndarray,
    mem_ys: np.ndarray,
    mem_strengths: np.ndarray,
    food_dig: np.ndarray,
    det_dx: np.ndarray,
    det_dy: np.ndarray,
    foul_bal: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    has_trophic: bool,
    has_enz: bool,
    surplus_foods: np.ndarray,
    target_food_nutr: np.ndarray,
    peer_counts: np.ndarray,
    in_swamps: np.ndarray,
    cooldown_active: np.ndarray,
    has_surplus: bool,
    has_food_nutr: bool,
    has_peer_counts: bool,
    has_in_swamps: bool,
    has_cooldown: bool,
    g_armor: np.ndarray = _EMPTY_F32_ENZ,
    has_armor: bool = False,
    colony_sizes: np.ndarray = _EMPTY_I32,
    has_colony: bool = False,
) -> None:
    """Dispatch 32-channel observation prep with Ch 28 fix, 32..47 zero-fill, and n < 128 guard."""
    n = len(xs)
    if n == 0:
        return
    fn = _prep_step_observations_serial if n < PARALLEL_N_THRESHOLD else _prep_step_observations_parallel
    fn(
        obs_batch, xs, ys, headings, foods_today, energies, gene_sizes, gene_speeds,
        gene_senses, gene_hues, signals, nearest_peer_idxs, inv_repro, tod_signal,
        mem_xs, mem_ys, mem_strengths, food_dig, det_dx, det_dy, foul_bal,
        enz_flora, enz_carrion, enz_fungus, has_trophic, has_enz,
        surplus_foods, target_food_nutr, peer_counts, in_swamps, cooldown_active,
        has_surplus, has_food_nutr, has_peer_counts, has_in_swamps, has_cooldown,
        g_armor, has_armor, colony_sizes, has_colony,
    )


def prep_step_observations_numba(
    obs_batch: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    foods_today: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    gene_speeds: np.ndarray,
    gene_senses: np.ndarray,
    gene_hues: np.ndarray,
    signals: np.ndarray,
    nearest_peer_idxs: np.ndarray,
    inv_repro: float,
    tod_signal: float,
    mem_xs: np.ndarray,
    mem_ys: np.ndarray,
    mem_strengths: np.ndarray,
    food_dig: Optional[np.ndarray] = None,
    det_dx: Optional[np.ndarray] = None,
    det_dy: Optional[np.ndarray] = None,
    foul_bal: Optional[np.ndarray] = None,
    enz_flora: Optional[np.ndarray] = None,
    enz_carrion: Optional[np.ndarray] = None,
    enz_fungus: Optional[np.ndarray] = None,
    surplus_foods: Optional[np.ndarray] = None,
    target_food_nutr: Optional[np.ndarray] = None,
    peer_counts: Optional[np.ndarray] = None,
    in_swamps: Optional[np.ndarray] = None,
    cooldown_active: Optional[np.ndarray] = None,
    g_armor: Optional[np.ndarray] = None,
    colony_sizes: Optional[np.ndarray] = None,
) -> None:
    """Wrapper dispatching 32-channel (and legacy <=25-channel) egocentric observation preparation into compiled Numba."""
    n = len(xs)
    has_trophic = (
        food_dig is not None
        and det_dx is not None
        and det_dy is not None
        and foul_bal is not None
        and len(food_dig) >= n
        and len(det_dx) >= n
        and len(det_dy) >= n
        and len(foul_bal) >= n
    )
    has_enz = (
        enz_flora is not None
        and enz_carrion is not None
        and enz_fungus is not None
        and len(enz_flora) >= n
        and len(enz_carrion) >= n
        and len(enz_fungus) >= n
    )
    has_surplus = surplus_foods is not None and len(surplus_foods) >= n
    has_food_nutr = target_food_nutr is not None and len(target_food_nutr) >= n
    has_peer_counts = peer_counts is not None and len(peer_counts) >= n
    has_in_swamps = in_swamps is not None and len(in_swamps) >= n
    has_cooldown = cooldown_active is not None and len(cooldown_active) >= n
    has_armor = g_armor is not None and len(g_armor) >= n
    has_colony = colony_sizes is not None and len(colony_sizes) >= n
    _prep_step_observations_inner_numba(
        obs_batch,
        xs,
        ys,
        headings,
        foods_today,
        energies,
        gene_sizes,
        gene_speeds,
        gene_senses,
        gene_hues,
        signals,
        nearest_peer_idxs,
        inv_repro,
        tod_signal,
        mem_xs,
        mem_ys,
        mem_strengths,
        food_dig if food_dig is not None else _EMPTY_F32_ENZ,
        det_dx if det_dx is not None else _EMPTY_F32_ENZ,
        det_dy if det_dy is not None else _EMPTY_F32_ENZ,
        foul_bal if foul_bal is not None else _EMPTY_F32_ENZ,
        enz_flora if enz_flora is not None else _EMPTY_F32_ENZ,
        enz_carrion if enz_carrion is not None else _EMPTY_F32_ENZ,
        enz_fungus if enz_fungus is not None else _EMPTY_F32_ENZ,
        has_trophic,
        has_enz,
        surplus_foods if surplus_foods is not None else _EMPTY_F64,
        target_food_nutr if target_food_nutr is not None else _EMPTY_F32_ENZ,
        peer_counts if peer_counts is not None else _EMPTY_I32,
        in_swamps if in_swamps is not None else _EMPTY_B8,
        cooldown_active if cooldown_active is not None else _EMPTY_B8,
        has_surplus,
        has_food_nutr,
        has_peer_counts,
        has_in_swamps,
        has_cooldown,
        g_armor if g_armor is not None else _EMPTY_F32_ENZ,
        has_armor,
        colony_sizes if colony_sizes is not None else _EMPTY_I32,
        has_colony,
    )


@njit(nogil=True, fastmath=True, cache=True)
def _transform_obs_egocentric_serial(obs_batch: np.ndarray, headings: np.ndarray) -> None:
    n = len(headings)
    for i in range(n):
        theta = headings[i]
        c = np.float32(math.cos(theta))
        s = np.float32(math.sin(theta))
        fx = obs_batch[i, 0]
        fy = obs_batch[i, 1]
        obs_batch[i, 0] = np.float32(fx * c + fy * s)
        obs_batch[i, 1] = np.float32(-fx * s + fy * c)
        px = obs_batch[i, 3]
        py = obs_batch[i, 4]
        obs_batch[i, 3] = np.float32(px * c + py * s)
        obs_batch[i, 4] = np.float32(-px * s + py * c)
        mx = obs_batch[i, 14]
        my = obs_batch[i, 15]
        obs_batch[i, 14] = np.float32(mx * c + my * s)
        obs_batch[i, 15] = np.float32(-mx * s + my * c)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _transform_obs_egocentric_parallel(obs_batch: np.ndarray, headings: np.ndarray) -> None:
    n = len(headings)
    for i in prange(n):
        theta = headings[i]
        c = np.float32(math.cos(theta))
        s = np.float32(math.sin(theta))
        fx = obs_batch[i, 0]
        fy = obs_batch[i, 1]
        obs_batch[i, 0] = np.float32(fx * c + fy * s)
        obs_batch[i, 1] = np.float32(-fx * s + fy * c)
        px = obs_batch[i, 3]
        py = obs_batch[i, 4]
        obs_batch[i, 3] = np.float32(px * c + py * s)
        obs_batch[i, 4] = np.float32(-px * s + py * c)
        mx = obs_batch[i, 14]
        my = obs_batch[i, 15]
        obs_batch[i, 14] = np.float32(mx * c + my * s)
        obs_batch[i, 15] = np.float32(-mx * s + my * c)


def transform_observations_to_egocentric_numba(
    obs_batch: np.ndarray,
    headings: np.ndarray,
) -> None:
    """
    In-place rotation of the 3 unrotated world-coordinate spatial pairs into the blob's
    egocentric body frame (forward, right), with n < 128 serial guard.
    """
    n = len(headings)
    if n == 0:
        return
    if n < PARALLEL_N_THRESHOLD:
        _transform_obs_egocentric_serial(obs_batch, headings)
    else:
        _transform_obs_egocentric_parallel(obs_batch, headings)


@njit(nogil=True)
def _apply_kinematics_one(
    i: int,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    in_swamps: np.ndarray,
    max_speeds: np.ndarray,
    body_radii: np.ndarray,
    basal_costs: np.ndarray,
    actions_batch: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    width: float,
    height: float,
    ticks_per_day: float,
    season_mult: float,
    dt_scale: float,
    day_len_scale: float,
    kin_dt: float,
    blend: float,
    night_mode: bool,
    hit_rocks_out: np.ndarray,
    speed_norms_out: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    use_rock_csr: bool,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    swamp_offsets: np.ndarray,
    swamp_indices: np.ndarray,
    use_swamp_csr: bool,
    swamp_inv_cell: float,
    swamp_gw: int,
    swamp_gh: int,
    dist_traveled_out: np.ndarray,
    track_dist: bool,
    enz_fungus: np.ndarray,
    use_enz_fungus: bool,
    enz_carrion: np.ndarray,
    use_enz_carrion: bool,
) -> None:
    n_rocks = len(rock_x1)
    n_swamps = len(swamp_x1)
    if energies[i] <= 0.0:
        vxs[i] = 0.0
        vys[i] = 0.0
        speed_norms_out[i] = 0.0
        energies[i] = 0.0
        hit_rocks_out[i] = 0
        return

    old_x = xs[i]
    old_y = ys[i]

    swamp_vuln = 1.0
    ef_m = 0.0
    if use_enz_fungus:
        ef_m = float(enz_fungus[i])
        if ef_m < 0.0:
            ef_m = 0.0
        elif ef_m > 1.0:
            ef_m = 1.0
        swamp_vuln = 1.0 - 0.80 * ef_m

    sprint_cost_mult = 1.0
    ec_val = 0.0
    if use_enz_carrion:
        ec_val = float(enz_carrion[i])
        if ec_val < 0.0:
            ec_val = 0.0
        elif ec_val > 1.0:
            ec_val = 1.0
        sprint_cost_mult = (1.0 - 0.55 * ec_val) if ticks_per_day >= 300.0 else (1.0 - 0.45 * ec_val)
        if ec_val > 0.35:
            swamp_vuln -= (0.65 if ticks_per_day >= 300.0 else 0.42) * (ec_val - 0.35)
            sw_floor = 0.15 if ticks_per_day >= 300.0 else 0.18
            if swamp_vuln < sw_floor:
                swamp_vuln = sw_floor

    sp = (actions_batch[i, 2] + 1.0) * 0.5
    curs_boost = (
        0.32 * (ec_val - 0.40)
        if (use_enz_carrion and ec_val > 0.40 and ticks_per_day >= 300.0)
        else 0.0
    )
    sp_mult = 1.0 + (0.55 + curs_boost) * sp
    if in_swamps[i]:
        sp_mult *= 1.0 - 0.56 * swamp_vuln

    raw_thrust = max(-1.0, min(1.0, float(actions_batch[i, 0])))
    eff_thrust = raw_thrust if raw_thrust >= 0.0 else 0.35 * raw_thrust
    turn = max(-1.0, min(1.0, float(actions_batch[i, 1])))
    hd = headings[i] + turn * 0.28 * kin_dt
    hd = math.atan2(math.sin(hd), math.cos(hd))
    headings[i] = hd
    br = body_radii[i]
    e_cur = energies[i]
    soma_floor = 1.2 * br
    in_torpor = 0.0 < e_cur <= soma_floor
    target_vx = math.cos(hd) * eff_thrust * max_speeds[i] * sp_mult
    target_vy = math.sin(hd) * eff_thrust * max_speeds[i] * sp_mult
    if in_torpor:
        target_vx *= 0.25
        target_vy *= 0.25
    vx = (1.0 - blend) * vxs[i] + blend * target_vx
    vy = (1.0 - blend) * vys[i] + blend * target_vy

    bx = old_x + vx * kin_dt
    by = old_y + vy * kin_dt

    # 1. Swamp immersion check at new coordinates
    cur_in_swamp = False
    if n_swamps > 0:
        if use_swamp_csr and br <= 48.0:
            sgx = int(bx * swamp_inv_cell)
            sgy = int(by * swamp_inv_cell)
            if sgx < 0:
                sgx = 0
            elif sgx >= swamp_gw:
                sgx = swamp_gw - 1
            if sgy < 0:
                sgy = 0
            elif sgy >= swamp_gh:
                sgy = swamp_gh - 1
            scell = sgx * swamp_gh + sgy
            for k in range(swamp_offsets[scell], swamp_offsets[scell + 1]):
                s = swamp_indices[k]
                sx1, sy1 = swamp_x1[s], swamp_y1[s]
                sdx, sdy = swamp_dx[s], swamp_dy[s]
                thresh = swamp_r[s] + br
                _, _, d2 = _capsule_closest_d2(bx, by, sx1, sy1, sdx, sdy, swamp_inv_l2[s])
                if d2 <= thresh * thresh:
                    cur_in_swamp = True
                    break
        else:
            for s in range(n_swamps):
                sx1, sy1 = swamp_x1[s], swamp_y1[s]
                sdx, sdy = swamp_dx[s], swamp_dy[s]
                thresh = swamp_r[s] + br
                if sdx >= 0.0:
                    if bx < sx1 - thresh or bx > sx1 + sdx + thresh:
                        continue
                else:
                    if bx < sx1 + sdx - thresh or bx > sx1 + thresh:
                        continue
                if sdy >= 0.0:
                    if by < sy1 - thresh or by > sy1 + sdy + thresh:
                        continue
                else:
                    if by < sy1 + sdy - thresh or by > sy1 + thresh:
                        continue
                _, _, d2 = _capsule_closest_d2(bx, by, sx1, sy1, sdx, sdy, swamp_inv_l2[s])
                if d2 <= thresh * thresh:
                    cur_in_swamp = True
                    break
    in_swamps[i] = cur_in_swamp

    # 2. Rock wall collisions & tangential sliding
    hit_rock = False
    pad_r = br + 2.0
    if n_rocks > 0:
        if use_rock_csr and pad_r <= 64.0:
            rgx = int(bx * rock_inv_cell)
            rgy = int(by * rock_inv_cell)
            if rgx < 0:
                rgx = 0
            elif rgx >= rock_gw:
                rgx = rock_gw - 1
            if rgy < 0:
                rgy = 0
            elif rgy >= rock_gh:
                rgy = rock_gh - 1
            rcell = rgx * rock_gh + rgy
            for k in range(rock_offsets[rcell], rock_offsets[rcell + 1]):
                r = rock_indices[k]
                rx1, ry1 = rock_x1[r], rock_y1[r]
                rdx, rdy = rock_dx[r], rock_dy[r]
                target_r = rock_r[r] + pad_r
                cx, cy, d2 = _capsule_closest_d2(bx, by, rx1, ry1, rdx, rdy, rock_inv_l2[r])
                if d2 < target_r * target_r:
                    hit_rock = True
                    dx = bx - cx
                    dy = by - cy
                    dist = math.sqrt(d2)
                    if dist > 1e-4:
                        inv_d = 1.0 / dist
                        nx = dx * inv_d
                        ny = dy * inv_d
                    else:
                        nx, ny = 1.0, 0.0
                    bx = cx + nx * target_r
                    by = cy + ny * target_r
                    vn = vx * nx + vy * ny
                    if vn < 0.0:
                        vx -= 1.15 * vn * nx
                        vy -= 1.15 * vn * ny
        else:
            for r in range(n_rocks):
                rx1, ry1 = rock_x1[r], rock_y1[r]
                rdx, rdy = rock_dx[r], rock_dy[r]
                target_r = rock_r[r] + pad_r
                if rdx >= 0.0:
                    if bx < rx1 - target_r or bx > rx1 + rdx + target_r:
                        continue
                else:
                    if bx < rx1 + rdx - target_r or bx > rx1 + target_r:
                        continue
                if rdy >= 0.0:
                    if by < ry1 - target_r or by > ry1 + rdy + target_r:
                        continue
                else:
                    if by < ry1 + rdy - target_r or by > ry1 + target_r:
                        continue
                cx, cy, d2 = _capsule_closest_d2(bx, by, rx1, ry1, rdx, rdy, rock_inv_l2[r])
                if d2 < target_r * target_r:
                    hit_rock = True
                    dx = bx - cx
                    dy = by - cy
                    dist = math.sqrt(d2)
                    if dist > 1e-4:
                        inv_d = 1.0 / dist
                        nx = dx * inv_d
                        ny = dy * inv_d
                    else:
                        nx, ny = 1.0, 0.0
                    bx = cx + nx * target_r
                    by = cy + ny * target_r
                    vn = vx * nx + vy * ny
                    if vn < 0.0:
                        vx -= 1.15 * vn * nx
                        vy -= 1.15 * vn * ny
    hit_rocks_out[i] = 1 if hit_rock else 0

    # 3. Arena boundary reflection & bounce heading update
    hit_wall = False
    pad = br + 4.0
    max_x = width - pad
    if bx < pad:
        bx = pad
        vx *= -0.6
        hit_wall = True
    elif bx > max_x:
        bx = max_x
        vx *= -0.6
        hit_wall = True

    max_y = height - pad
    if by < pad:
        by = pad
        vy *= -0.6
        hit_wall = True
    elif by > max_y:
        by = max_y
        vy *= -0.6
        hit_wall = True

    sp_mag = math.hypot(vx, vy)
    if (hit_rock or hit_wall) and sp_mag > 0.08:
        headings[i] = math.atan2(vy, vx)

    xs[i] = bx
    ys[i] = by
    vxs[i] = vx
    vys[i] = vy
    if track_dist:
        dist_traveled_out[i] += math.hypot(bx - old_x, by - old_y)

    # 4. Metabolism energy deduction
    move_speed_norm = sp_mag / max(0.1, max_speeds[i])
    speed_norms_out[i] = move_speed_norm
    movement_cost = basal_costs[i] * (
        0.35 + 0.60 * (move_speed_norm * move_speed_norm) + (0.42 * sprint_cost_mult) * (sp * sp)
    )
    sz_est = br * (1.0 / 7.5)
    if ticks_per_day >= 300.0:
        grav_thresh = 1.24 if (use_enz_carrion and ec_val >= 0.42) else 1.12
        if sz_est > grav_thresh:
            sz_excess = sz_est - grav_thresh
            movement_cost *= 1.0 + 3.40 * (sz_excess * sz_excess) * (0.75 + 0.55 * move_speed_norm)
        if cur_in_swamp:
            if sz_est > 0.88:
                bog_sink = sz_est - 0.88
                movement_cost *= 1.0 + 2.85 * (bog_sink * bog_sink)
            elif sz_est < 0.92 and use_enz_fungus and ef_m >= 0.42:
                movement_cost *= 0.74
        elif use_enz_fungus and ef_m >= 0.48:
            if sz_est > 1.04:
                hyphal_ex = sz_est - 1.04
                movement_cost *= 1.0 + 2.50 * (hyphal_ex * hyphal_ex)
            elif sz_est < 0.90:
                movement_cost *= 0.84
    if cur_in_swamp:
        movement_cost *= 1.0 + 0.75 * swamp_vuln
    elif use_enz_fungus and (not night_mode) and ef_m > 0.55:
        movement_cost *= 1.0 + 0.10 * (ef_m - 0.55)
    movement_cost *= season_mult
    if night_mode:
        movement_cost *= 1.18
    if in_torpor:
        movement_cost *= 0.12
    elif (
        ticks_per_day >= 300.0
        and use_enz_carrion
        and ec_val >= 0.42
        and e_cur <= 2.25 * br
    ):
        movement_cost *= 0.52

    e_new = e_cur - movement_cost * dt_scale * day_len_scale
    if in_torpor:
        carc_floor = 0.52 * br
        if carc_floor < 3.6:
            carc_floor = 3.6
        if e_cur >= carc_floor and e_new < carc_floor:
            e_new = carc_floor
        elif e_cur >= 0.8 and e_new < 0.8:
            e_new = 0.8
    energies[i] = e_new if e_new > 0.0 else 0.0


@njit(nogil=True, cache=True)
def _apply_kinematics_serial(
    xs: np.ndarray, ys: np.ndarray, vxs: np.ndarray, vys: np.ndarray, headings: np.ndarray,
    energies: np.ndarray, in_swamps: np.ndarray, max_speeds: np.ndarray, body_radii: np.ndarray,
    basal_costs: np.ndarray, actions_batch: np.ndarray,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray,
    width: float, height: float, ticks_per_day: float, season_mult: float, dt_scale: float,
    night_mode: bool, hit_rocks_out: np.ndarray, speed_norms_out: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_offsets: np.ndarray, swamp_indices: np.ndarray, swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    dist_traveled_out: np.ndarray, track_dist: bool,
    enz_fungus: np.ndarray, has_enz_fungus: bool, enz_carrion: np.ndarray, has_enz_carrion: bool,
) -> None:
    n = len(xs)
    day_len_scale = 360.0 / max(180.0, ticks_per_day)
    kin_dt = dt_scale * (day_len_scale if day_len_scale > 1.0 else 1.0)
    blend = 0.28 if kin_dt <= 1.0 else (1.0 - (0.72 ** min(kin_dt, 10.0)))
    use_rock_csr = rock_gw > 0 and rock_gh > 0 and len(rock_offsets) > 0
    use_swamp_csr = swamp_gw > 0 and swamp_gh > 0 and len(swamp_offsets) > 0
    use_enz_fungus = has_enz_fungus and len(enz_fungus) >= n
    use_enz_carrion = has_enz_carrion and len(enz_carrion) >= n
    for i in range(n):
        _apply_kinematics_one(
            i, xs, ys, vxs, vys, headings, energies, in_swamps, max_speeds, body_radii, basal_costs,
            actions_batch, rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r,
            width, height, ticks_per_day, season_mult, dt_scale, day_len_scale, kin_dt, blend,
            night_mode, hit_rocks_out, speed_norms_out,
            rock_offsets, rock_indices, use_rock_csr, rock_inv_cell, rock_gw, rock_gh,
            swamp_offsets, swamp_indices, use_swamp_csr, swamp_inv_cell, swamp_gw, swamp_gh,
            dist_traveled_out, track_dist, enz_fungus, use_enz_fungus, enz_carrion, use_enz_carrion,
        )


@njit(parallel=True, nogil=True, cache=True)
def _apply_kinematics_parallel(
    xs: np.ndarray, ys: np.ndarray, vxs: np.ndarray, vys: np.ndarray, headings: np.ndarray,
    energies: np.ndarray, in_swamps: np.ndarray, max_speeds: np.ndarray, body_radii: np.ndarray,
    basal_costs: np.ndarray, actions_batch: np.ndarray,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray,
    width: float, height: float, ticks_per_day: float, season_mult: float, dt_scale: float,
    night_mode: bool, hit_rocks_out: np.ndarray, speed_norms_out: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_offsets: np.ndarray, swamp_indices: np.ndarray, swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    dist_traveled_out: np.ndarray, track_dist: bool,
    enz_fungus: np.ndarray, has_enz_fungus: bool, enz_carrion: np.ndarray, has_enz_carrion: bool,
) -> None:
    n = len(xs)
    day_len_scale = 360.0 / max(180.0, ticks_per_day)
    kin_dt = dt_scale * (day_len_scale if day_len_scale > 1.0 else 1.0)
    blend = 0.28 if kin_dt <= 1.0 else (1.0 - (0.72 ** min(kin_dt, 10.0)))
    use_rock_csr = rock_gw > 0 and rock_gh > 0 and len(rock_offsets) > 0
    use_swamp_csr = swamp_gw > 0 and swamp_gh > 0 and len(swamp_offsets) > 0
    use_enz_fungus = has_enz_fungus and len(enz_fungus) >= n
    use_enz_carrion = has_enz_carrion and len(enz_carrion) >= n
    for i in prange(n):
        _apply_kinematics_one(
            i, xs, ys, vxs, vys, headings, energies, in_swamps, max_speeds, body_radii, basal_costs,
            actions_batch, rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r,
            width, height, ticks_per_day, season_mult, dt_scale, day_len_scale, kin_dt, blend,
            night_mode, hit_rocks_out, speed_norms_out,
            rock_offsets, rock_indices, use_rock_csr, rock_inv_cell, rock_gw, rock_gh,
            swamp_offsets, swamp_indices, use_swamp_csr, swamp_inv_cell, swamp_gw, swamp_gh,
            dist_traveled_out, track_dist, enz_fungus, use_enz_fungus, enz_carrion, use_enz_carrion,
        )


def _apply_kinematics_kernel_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    in_swamps: np.ndarray,
    max_speeds: np.ndarray,
    body_radii: np.ndarray,
    basal_costs: np.ndarray,
    actions_batch: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    width: float,
    height: float,
    ticks_per_day: float,
    season_mult: float,
    dt_scale: float,
    night_mode: bool,
    hit_rocks_out: np.ndarray,
    speed_norms_out: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    swamp_offsets: np.ndarray,
    swamp_indices: np.ndarray,
    swamp_inv_cell: float,
    swamp_gw: int,
    swamp_gh: int,
    dist_traveled_out: np.ndarray,
    track_dist: bool,
    enz_fungus: np.ndarray,
    has_enz_fungus: bool,
    enz_carrion: np.ndarray = _EMPTY_F32_ENZ,
    has_enz_carrion: bool = False,
) -> None:
    """Dispatch legacy kinematics + metabolism kernel with n < 128 serial guard."""
    n = len(xs)
    if n == 0:
        return
    fn = _apply_kinematics_serial if n < PARALLEL_N_THRESHOLD else _apply_kinematics_parallel
    fn(
        xs, ys, vxs, vys, headings, energies, in_swamps, max_speeds, body_radii, basal_costs,
        actions_batch, rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
        swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r,
        width, height, ticks_per_day, season_mult, dt_scale, night_mode,
        hit_rocks_out, speed_norms_out,
        rock_offsets, rock_indices, rock_inv_cell, rock_gw, rock_gh,
        swamp_offsets, swamp_indices, swamp_inv_cell, swamp_gw, swamp_gh,
        dist_traveled_out, track_dist, enz_fungus, has_enz_fungus, enz_carrion, has_enz_carrion,
    )


def apply_kinematics_and_metabolism_batch_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    in_swamps: np.ndarray,
    max_speeds: np.ndarray,
    body_radii: np.ndarray,
    basal_costs: np.ndarray,
    actions_batch: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    width: float,
    height: float,
    ticks_per_day: float,
    season_mult: float,
    dt_scale: float,
    night_mode: bool,
    hit_rocks_out: np.ndarray,
    speed_norms_out: np.ndarray,
    rock_offsets: Optional[np.ndarray] = None,
    rock_indices: Optional[np.ndarray] = None,
    rock_inv_cell: float = 0.0,
    rock_gw: int = 0,
    rock_gh: int = 0,
    swamp_offsets: Optional[np.ndarray] = None,
    swamp_indices: Optional[np.ndarray] = None,
    swamp_inv_cell: float = 0.0,
    swamp_gw: int = 0,
    swamp_gh: int = 0,
    dist_traveled_out: Optional[np.ndarray] = None,
    enz_fungus: Optional[np.ndarray] = None,
    enz_carrion: Optional[np.ndarray] = None,
    has_enz_carrion: Optional[bool] = None,
) -> None:
    """
    Parallel egocentric differential-drive kinematics, terrain physics, boundary reflection,
    and somatic metabolic energy deduction (backward-compatible 31-arg wrapper + optional CSR,
    distance, saprophyte swamp adaptation, and cursorial predator sprint adaptation).
    """
    has_enz_fungus = enz_fungus is not None and len(enz_fungus) >= len(xs)
    if has_enz_carrion is None:
        has_ec = enz_carrion is not None and len(enz_carrion) >= len(xs)
    else:
        has_ec = bool(has_enz_carrion) and enz_carrion is not None and len(enz_carrion) >= len(xs)
    _apply_kinematics_kernel_numba(
        xs, ys, vxs, vys, headings, energies, in_swamps, max_speeds, body_radii, basal_costs,
        actions_batch, rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
        swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r,
        width, height, ticks_per_day, season_mult, dt_scale, night_mode,
        hit_rocks_out, speed_norms_out,
        rock_offsets if rock_offsets is not None else _EMPTY_I32,
        rock_indices if rock_indices is not None else _EMPTY_I32,
        float(rock_inv_cell), int(rock_gw), int(rock_gh),
        swamp_offsets if swamp_offsets is not None else _EMPTY_I32,
        swamp_indices if swamp_indices is not None else _EMPTY_I32,
        float(swamp_inv_cell), int(swamp_gw), int(swamp_gh),
        dist_traveled_out if dist_traveled_out is not None else _EMPTY_F64,
        dist_traveled_out is not None,
        enz_fungus if enz_fungus is not None else _EMPTY_F32_ENZ,
        has_enz_fungus,
        enz_carrion if enz_carrion is not None else _EMPTY_F32_ENZ,
        has_ec,
    )


update_blobs_kinematics_and_metabolism_kernel = apply_kinematics_and_metabolism_batch_numba


@njit(nogil=True, fastmath=True, cache=True)
def batch_point_hits_rock_csr(
    px: np.ndarray,
    py: np.ndarray,
    pad: float,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_len_sq: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
) -> np.ndarray:
    n = len(px)
    mask = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        x = px[i]
        y = py[i]
        gx = int(x * inv_cell)
        gy = int(y * inv_cell)
        if gx < 0 or gx >= gw or gy < 0 or gy >= gh:
            continue
        cell_idx = gx * gh + gy
        start = rock_offsets[cell_idx]
        end = rock_offsets[cell_idx + 1]
        for k in range(start, end):
            r_idx = rock_indices[k]
            rx1 = rock_x1[r_idx]
            ry1 = rock_y1[r_idx]
            rdx = rock_dx[r_idx]
            rdy = rock_dy[r_idx]
            inv_l2 = rock_inv_len_sq[r_idx]
            rr = rock_r[r_idx] + pad
            t = ((x - rx1) * rdx + (y - ry1) * rdy) * inv_l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            dx = x - (rx1 + t * rdx)
            dy = y - (ry1 + t * rdy)
            if dx * dx + dy * dy < rr * rr:
                mask[i] = True
                break
    return mask


@njit(nogil=True, cache=True)
def apply_peer_shove_numba(
    n_blobs: int,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    energies: np.ndarray,
    min_p_idxs: np.ndarray,
    min_p_dists: np.ndarray,
    shove_acts: np.ndarray,
    headings: np.ndarray,
    dt_scale: float,
    max_reach: float = 36.0,
    cost_per_shove: float = 0.05,
    shove_strength: float = 3.6,
    gene_sizes: np.ndarray = _EMPTY_F32_ENZ,
) -> Tuple[int, float]:
    """
    Numba-accelerated anti-crowding peer repulsion impulse.
    When a blob's shove action > 0.25 and its nearest peer is within max_reach (36px),
    it exerts a repulsive impulse force pushing the peer away, with mass-weighted recoil,
    consuming a small amount of metabolic energy.
    """
    shoves = 0
    total_cost = 0.0
    has_sizes = len(gene_sizes) >= n_blobs
    for i in range(n_blobs):
        act = shove_acts[i]
        if act <= 0.25 or energies[i] <= 5.0:
            continue
        p = min_p_idxs[i]
        if p < 0 or p >= n_blobs or p == i:
            continue
        d = min_p_dists[i]
        if d >= max_reach:
            continue
        dx = xs[p] - xs[i]
        dy = ys[p] - ys[i]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist >= max_reach:
            continue
        if dist < 1e-4:
            hd = headings[i]
            nx = math.cos(hd)
            ny = math.sin(hd)
            dist = 1.0
        else:
            nx = dx / dist
            ny = dy / dist

        overlap = 1.0 - dist / max_reach
        f = shove_strength * overlap * act * dt_scale
        if has_sizes:
            mass_ratio = min(2.2, max(0.35, float(gene_sizes[i]) / max(0.35, float(gene_sizes[p]))))
        else:
            mass_ratio = 1.0
        push_f = f * mass_ratio
        recoil_f = f * (0.35 / mass_ratio)
        vxs[p] += nx * push_f
        vys[p] += ny * push_f
        vxs[i] -= nx * recoil_f
        vys[i] -= ny * recoil_f
        old_e = float(energies[i])
        cost = min(old_e, float(cost_per_shove * act * dt_scale))
        new_e = old_e - cost
        energies[i] = new_e if new_e > 0.0 else 0.0
        actual_cost = old_e - float(energies[i])
        if actual_cost > 0.0:
            total_cost += actual_cost
        shoves += 1
    return shoves, total_cost


@njit(inline="always", fastmath=True)
def _sm64_step(state: np.uint64) -> np.uint64:
    z = state + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(nogil=True, fastmath=True, cache=True)
def mutate_neural_layer_numba(
    w: np.ndarray,
    b: np.ndarray,
    partner_w: np.ndarray,
    partner_b: np.ndarray,
    has_partner: bool,
    mutation_rate: float,
    mutation_strength: float,
    seed: int = -1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast JIT-compiled crossover and Gaussian mutation for neural layer arrays."""
    raw_seed = seed if seed >= 0 else np.random.randint(1, 2147483647)
    state = np.uint64(raw_seed) ^ np.uint64(0x9E3779B97F4A7C15)
    inv_2p53 = 1.0 / 9007199254740992.0
    two_pi = 6.283185307179586

    out_w = w.copy()
    out_b = b.copy()
    rows, cols = out_w.shape
    if has_partner:
        for j in range(cols):
            state = _sm64_step(state)
            u = float(state >> np.uint64(11)) * inv_2p53
            if u < 0.20:
                alpha = np.float32(0.25 + 2.50 * u)
                for i in range(rows):
                    out_w[i, j] = np.float32(w[i, j] + alpha * (partner_w[i, j] - w[i, j]))
                out_b[j] = np.float32(b[j] + alpha * (partner_b[j] - b[j]))
            elif u >= 0.60:
                for i in range(rows):
                    out_w[i, j] = np.float32(partner_w[i, j])
                out_b[j] = np.float32(partner_b[j])

    if mutation_rate > 0.0 and mutation_strength > 0.0:
        w_min = np.float32(-3.5)
        w_max = np.float32(3.5)
        b_min = np.float32(-2.5)
        b_max = np.float32(2.5)
        m_str = float(mutation_strength)
        has_spare = False
        spare_z = 0.0

        for i in range(rows):
            for j in range(cols):
                state = _sm64_step(state)
                u = float(state >> np.uint64(11)) * inv_2p53
                if u < mutation_rate:
                    if has_spare:
                        z = spare_z
                        has_spare = False
                    else:
                        state = _sm64_step(state)
                        u1 = float(state >> np.uint64(11)) * inv_2p53
                        if u1 < 1e-12:
                            u1 = 1e-12
                        state = _sm64_step(state)
                        u2 = float(state >> np.uint64(11)) * inv_2p53
                        r = math.sqrt(-2.0 * math.log(u1))
                        ang = two_pi * u2
                        z = r * math.cos(ang)
                        spare_z = r * math.sin(ang)
                        has_spare = True
                    val = np.float32(float(out_w[i, j]) + z * m_str)
                    if val < w_min:
                        val = w_min
                    elif val > w_max:
                        val = w_max
                    out_w[i, j] = val

        for j in range(cols):
            state = _sm64_step(state)
            u = float(state >> np.uint64(11)) * inv_2p53
            if u < mutation_rate:
                if has_spare:
                    z = spare_z
                    has_spare = False
                else:
                    state = _sm64_step(state)
                    u1 = float(state >> np.uint64(11)) * inv_2p53
                    if u1 < 1e-12:
                        u1 = 1e-12
                    state = _sm64_step(state)
                    u2 = float(state >> np.uint64(11)) * inv_2p53
                    r = math.sqrt(-2.0 * math.log(u1))
                    ang = two_pi * u2
                    z = r * math.cos(ang)
                    spare_z = r * math.sin(ang)
                    has_spare = True
                val = np.float32(float(out_b[j]) + z * m_str)
                if val < b_min:
                    val = b_min
                elif val > b_max:
                    val = b_max
                out_b[j] = val

    return out_w, out_b


_EMPTY_2D_F64 = np.empty((0, 0), dtype=np.float64)


@njit(nogil=True, cache=True)
def _digest_stomachs_inner_numba(
    n_living: int,
    xs: np.ndarray,
    ys: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    digest_amt: float,
    repro_t: float,
    energy_per_food: float,
    has_soil: bool,
    soil_detritus: np.ndarray,
    tile_size: float,
    grid_w: int,
    grid_h: int,
    has_humus: bool,
    soil_humus: np.ndarray,
    enz_fungus: np.ndarray,
    has_carrion: bool = False,
    enz_carrion: np.ndarray = _EMPTY_F32_ENZ,
) -> float:
    """Vectorized 1:1 mass/energy conserving stomach digestion and humus/detritus excretion."""
    inv_ts = 1.0 / tile_size if tile_size > 0.0 else 0.01
    epf = energy_per_food if energy_per_food > 1e-9 else ENERGY_PER_FOOD
    use_carrion = has_carrion and len(enz_carrion) >= n_living
    dissipated = 0.0
    for i in range(n_living):
        old_ftod = float(foods_today[i])
        old_surp = float(surplus_foods[i])
        tot = old_ftod + old_surp
        if tot <= 0.0:
            continue

        ftod = old_ftod
        surp = old_surp
        sz_i = float(gene_sizes[i])
        max_e = 20.0 + 80.0 * sz_i
        cur_e = float(energies[i])
        ec_i = float(enz_carrion[i]) if use_carrion else 0.0
        eff_dig = digest_amt
        if has_soil:
            if ec_i >= 0.35:
                if surp > 0.0:
                    eff_dig = 0.45 * digest_amt
                elif cur_e >= 0.45 * max_e:
                    eff_dig = 0.14 * digest_amt
                else:
                    eff_dig = 0.38 * digest_amt
            elif cur_e >= 0.82 * max_e:
                eff_dig = 0.15 * digest_amt if surp <= 0.0 else 0.40 * digest_amt
        actual = tot if tot < eff_dig else eff_dig
        from_surp = surp if surp < actual else actual
        surp -= from_surp
        rem = actual - from_surp
        if rem > 0.0:
            from_stom = ftod if ftod < rem else rem
            ftod -= from_stom

        repro_t_i = repro_t * (sz_i if sz_i >= 0.65 else 0.65)
        if surp > 0.0 and ftod < repro_t_i:
            gap = repro_t_i - ftod
            shift = surp if surp < gap else gap
            ftod += shift
            surp -= shift

        foods_today[i] = ftod
        surplus_foods[i] = surp
        actual_deducted = (old_ftod + old_surp) - (float(foods_today[i]) + float(surplus_foods[i]))
        if actual_deducted < 0.0:
            actual_deducted = 0.0

        energy_val = actual_deducted * epf
        if has_soil:
            max_assimilable = 0.80 * energy_val
            room = max_e - cur_e
            if room < 0.0:
                room = 0.0
            absorbed = max_assimilable if max_assimilable < room else room
            energies[i] = cur_e + absorbed
            actual_absorbed = float(energies[i]) - cur_e
            dung_energy = energy_val - actual_absorbed
            if dung_energy > 0.0:
                col = int(xs[i] * inv_ts)
                row = int(ys[i] * inv_ts)
                if col < 0:
                    col = 0
                elif col >= grid_w:
                    col = grid_w - 1
                if row < 0:
                    row = 0
                elif row >= grid_h:
                    row = grid_h - 1
                dung_food = dung_energy / epf
                if has_humus:
                    ef_f = float(enz_fungus[i])
                    if ef_f < 0.0:
                        ef_f = 0.0
                    elif ef_f > 1.0:
                        ef_f = 1.0
                    hum_frac = ef_f ** 1.6
                    hum_amt = dung_food * hum_frac
                    det_amt = dung_food - hum_amt
                    soil_humus[row, col] += hum_amt
                    soil_detritus[row, col] += det_amt
                else:
                    soil_detritus[row, col] += dung_food
        else:
            e_next = cur_e + energy_val
            energies[i] = max_e if e_next > max_e else e_next
            actual_absorbed = float(energies[i]) - cur_e
            if energy_val > actual_absorbed:
                dissipated += energy_val - actual_absorbed
    return dissipated


def digest_stomachs_batch_numba(
    n_living: int,
    xs: np.ndarray,
    ys: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    digest_amt: float,
    repro_t: float,
    energy_per_food: float,
    has_soil: bool,
    soil_detritus: np.ndarray,
    tile_size: float,
    grid_w: int,
    grid_h: int,
    soil_humus: Optional[np.ndarray] = None,
    enz_fungus: Optional[np.ndarray] = None,
    enz_carrion: Optional[np.ndarray] = None,
) -> float:
    """Wrapper routing stomach digestion into compiled Numba with humus/detritus partitioning."""
    has_humus = (
        has_soil
        and soil_humus is not None
        and enz_fungus is not None
        and soil_humus.shape == soil_detritus.shape
        and len(enz_fungus) >= n_living
    )
    has_carrion = enz_carrion is not None and len(enz_carrion) >= n_living
    return _digest_stomachs_inner_numba(
        n_living,
        xs,
        ys,
        energies,
        gene_sizes,
        foods_today,
        surplus_foods,
        digest_amt,
        repro_t,
        energy_per_food,
        has_soil,
        soil_detritus,
        tile_size,
        grid_w,
        grid_h,
        has_humus,
        soil_humus if soil_humus is not None else _EMPTY_2D_F64,
        enz_fungus if enz_fungus is not None else _EMPTY_F32_ENZ,
        has_carrion,
        enz_carrion if enz_carrion is not None else _EMPTY_F32_ENZ,
    )


@njit(nogil=True, fastmath=True)
def _flush_layer_weights_baldwin_one(
    k: int,
    w_lay: np.ndarray,
    dw_sub: np.ndarray,
    w_in_lay: np.ndarray,
    has_innate: bool,
    start_slot: int,
    chunk_indices: np.ndarray,
    use_indices: bool,
    rows: int,
    cols: int,
) -> None:
    w_min = np.float32(-3.5)
    w_max = np.float32(3.5)
    keep = np.float32(0.9997)
    anchor = np.float32(0.0003)
    band = np.float32(1.5)
    slot = chunk_indices[k] if use_indices else (start_slot + k)
    if has_innate:
        for r in range(rows):
            for c in range(cols):
                w_in = w_in_lay[slot, r, c]
                nv = (w_lay[slot, r, c] + dw_sub[k, r, c]) * keep + anchor * w_in
                lo = w_in - band
                if lo < w_min:
                    lo = w_min
                hi = w_in + band
                if hi > w_max:
                    hi = w_max
                if nv < lo:
                    nv = lo
                elif nv > hi:
                    nv = hi
                w_lay[slot, r, c] = nv
    else:
        for r in range(rows):
            for c in range(cols):
                nv = w_lay[slot, r, c] + dw_sub[k, r, c]
                if nv < w_min:
                    nv = w_min
                elif nv > w_max:
                    nv = w_max
                w_lay[slot, r, c] = nv


@njit(nogil=True, fastmath=True, cache=True)
def _flush_layer_weights_baldwin_serial(
    w_lay: np.ndarray, dw_sub: np.ndarray, w_in_lay: np.ndarray, has_innate: bool,
    start_slot: int, chunk_indices: np.ndarray, use_indices: bool,
) -> None:
    c_len, rows, cols = dw_sub.shape
    for k in range(c_len):
        _flush_layer_weights_baldwin_one(k, w_lay, dw_sub, w_in_lay, has_innate, start_slot, chunk_indices, use_indices, rows, cols)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _flush_layer_weights_baldwin_parallel(
    w_lay: np.ndarray, dw_sub: np.ndarray, w_in_lay: np.ndarray, has_innate: bool,
    start_slot: int, chunk_indices: np.ndarray, use_indices: bool,
) -> None:
    c_len, rows, cols = dw_sub.shape
    for k in prange(c_len):
        _flush_layer_weights_baldwin_one(k, w_lay, dw_sub, w_in_lay, has_innate, start_slot, chunk_indices, use_indices, rows, cols)


def flush_layer_weights_baldwin_numba(
    w_lay: np.ndarray,
    dw_sub: np.ndarray,
    w_in_lay: np.ndarray,
    has_innate: bool,
    start_slot: int,
    chunk_indices: np.ndarray,
    use_indices: bool,
) -> None:
    """In-place fused weight delta update, Baldwin homeostatic anchor decay, and clamping with n < 128 guard."""
    c_len = dw_sub.shape[0]
    if c_len == 0:
        return
    if c_len < PARALLEL_N_THRESHOLD:
        _flush_layer_weights_baldwin_serial(w_lay, dw_sub, w_in_lay, has_innate, start_slot, chunk_indices, use_indices)
    else:
        _flush_layer_weights_baldwin_parallel(w_lay, dw_sub, w_in_lay, has_innate, start_slot, chunk_indices, use_indices)


# ---------------------------------------------------------------------------
# Wave 2B Compiled Ring-Buffer Trace Recording & Third-Factor ABCD Flush
# ---------------------------------------------------------------------------

@njit(nogil=True, fastmath=True, cache=True)
def _record_ring_traces_layer_serial(
    acts_lay: np.ndarray,
    delta_lay: np.ndarray,
    a_hist: np.ndarray,
    d_hist: np.ndarray,
    tb_batch: np.ndarray,
    ring_k: int,
    n: int,
    decay: np.float32,
    one_minus_decay: np.float32,
) -> None:
    fan_in = acts_lay.shape[1]
    fan_out = delta_lay.shape[1]
    for i in range(n):
        for p in range(fan_in):
            a_hist[i, ring_k, p] = acts_lay[i, p]
        for q in range(fan_out):
            dq = delta_lay[i, q]
            d_hist[i, ring_k, q] = dq
            tb_batch[i, q] = tb_batch[i, q] * decay + one_minus_decay * dq


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _record_ring_traces_layer_parallel(
    acts_lay: np.ndarray,
    delta_lay: np.ndarray,
    a_hist: np.ndarray,
    d_hist: np.ndarray,
    tb_batch: np.ndarray,
    ring_k: int,
    n: int,
    decay: np.float32,
    one_minus_decay: np.float32,
) -> None:
    fan_in = acts_lay.shape[1]
    fan_out = delta_lay.shape[1]
    for i in prange(n):
        for p in range(fan_in):
            a_hist[i, ring_k, p] = acts_lay[i, p]
        for q in range(fan_out):
            dq = delta_lay[i, q]
            d_hist[i, ring_k, q] = dq
            tb_batch[i, q] = tb_batch[i, q] * decay + one_minus_decay * dq


def record_ring_traces_layer_numba(
    acts_lay: np.ndarray,
    delta_lay: np.ndarray,
    a_hist: np.ndarray,
    d_hist: np.ndarray,
    tb_batch: np.ndarray,
    ring_k: int,
    n: int,
    decay: float = 0.98,
    one_minus_decay: float = 0.02,
) -> None:
    """Compiled single-layer ring-buffer trace recorder with n < 128 serial guard."""
    if n <= 0:
        return
    dec = np.float32(decay)
    omd = np.float32(one_minus_decay)
    if n < PARALLEL_N_THRESHOLD:
        _record_ring_traces_layer_serial(acts_lay, delta_lay, a_hist, d_hist, tb_batch, ring_k, n, dec, omd)
    else:
        _record_ring_traces_layer_parallel(acts_lay, delta_lay, a_hist, d_hist, tb_batch, ring_k, n, dec, omd)


@njit(nogil=True, fastmath=True)
def _record_ring_traces_d2_one(
    i: int,
    ring_k: int,
    a0_in: np.ndarray,
    a1_in: np.ndarray,
    a2_in: np.ndarray,
    y_out: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_masks: bool,
    eps_batch: np.ndarray,
    has_noise: bool,
    act_code: int,
    live_h0: int,
    live_h1: int,
    eff_in: int,
    eff_out: int,
    A0_hist: np.ndarray,
    D0_hist: np.ndarray,
    TB0: np.ndarray,
    A1_hist: np.ndarray,
    D1_hist: np.ndarray,
    TB1: np.ndarray,
    A2_hist: np.ndarray,
    D2_hist: np.ndarray,
    TB2: np.ndarray,
    Y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool,
    decay: np.float32,
    omd: np.float32,
) -> None:
    in_max = A0_hist.shape[2]
    h0_max = A1_hist.shape[2]
    h1_max = A2_hist.shape[2]
    out_max = D2_hist.shape[2]

    for s in range(ring_k):
        trace_weights[i, s] *= decay
    trace_weights[i, ring_k] = omd
    if use_carryover:
        res_scale[i] *= decay

    for p in range(eff_in):
        A0_hist[i, ring_k, p] = a0_in[i, p]
    for p in range(eff_in, in_max):
        A0_hist[i, ring_k, p] = np.float32(0.0)

    for p in range(live_h0):
        A1_hist[i, ring_k, p] = a1_in[i, p]
    for p in range(live_h0, h0_max):
        A1_hist[i, ring_k, p] = np.float32(0.0)

    for p in range(live_h1):
        A2_hist[i, ring_k, p] = a2_in[i, p]
    for p in range(live_h1, h1_max):
        A2_hist[i, ring_k, p] = np.float32(0.0)

    for j in range(eff_out):
        aj = y_out[i, j]
        Y_out_hist[i, ring_k, j] = aj
        sech2 = np.float32(1.0) - aj * aj
        if sech2 < np.float32(0.15):
            sech2 = np.float32(0.15)
        if has_noise:
            ej = eps_batch[i, j]
            if ej < np.float32(-3.0):
                ej = np.float32(-3.0)
            elif ej > np.float32(3.0):
                ej = np.float32(3.0)
            dj = ej * sech2
        else:
            dj = aj * sech2
        if has_masks and j >= OUTPUT_DIM:
            if rec_mask[i, j - OUTPUT_DIM] <= np.float32(0.5):
                dj = np.float32(0.0)
        D2_hist[i, ring_k, j] = dj
        TB2[i, j] = TB2[i, j] * decay + omd * dj
    for j in range(eff_out, out_max):
        Y_out_hist[i, ring_k, j] = np.float32(0.0)
        D2_hist[i, ring_k, j] = np.float32(0.0)
        TB2[i, j] = np.float32(0.0)

    for p in range(live_h1):
        if has_masks and nm1[i, p] <= np.float32(0.5):
            dp = np.float32(0.0)
        else:
            acc = np.float32(0.0)
            for j in range(eff_out):
                acc += W2[i, p, j] * D2_hist[i, ring_k, j]
            dp = acc * _act_deriv_exact_f32(A2_hist[i, ring_k, p], act_code)
        D1_hist[i, ring_k, p] = dp
        TB1[i, p] = TB1[i, p] * decay + omd * dp
    for p in range(live_h1, h1_max):
        D1_hist[i, ring_k, p] = np.float32(0.0)
        TB1[i, p] = np.float32(0.0)

    for p in range(live_h0):
        if has_masks and nm0[i, p] <= np.float32(0.5):
            dp = np.float32(0.0)
        else:
            acc = np.float32(0.0)
            for j in range(live_h1):
                acc += W1[i, p, j] * D1_hist[i, ring_k, j]
            dp = acc * _act_deriv_exact_f32(A1_hist[i, ring_k, p], act_code)
        D0_hist[i, ring_k, p] = dp
        TB0[i, p] = TB0[i, p] * decay + omd * dp
    for p in range(live_h0, h0_max):
        D0_hist[i, ring_k, p] = np.float32(0.0)
        TB0[i, p] = np.float32(0.0)


@njit(nogil=True, fastmath=True, cache=True)
def _record_ring_traces_d2_serial(
    n: int, ring_k: int, a0_in: np.ndarray, a1_in: np.ndarray, a2_in: np.ndarray, y_out: np.ndarray,
    W1: np.ndarray, W2: np.ndarray, nm0: np.ndarray, nm1: np.ndarray, rec_mask: np.ndarray,
    has_masks: bool, eps_batch: np.ndarray, has_noise: bool, act_code: int,
    live_h0: int, live_h1: int, eff_in: int, eff_out: int,
    A0_hist: np.ndarray, D0_hist: np.ndarray, TB0: np.ndarray,
    A1_hist: np.ndarray, D1_hist: np.ndarray, TB1: np.ndarray,
    A2_hist: np.ndarray, D2_hist: np.ndarray, TB2: np.ndarray,
    Y_out_hist: np.ndarray, trace_weights: np.ndarray, res_scale: np.ndarray,
    use_carryover: bool, decay: np.float32, omd: np.float32,
) -> None:
    for i in range(n):
        _record_ring_traces_d2_one(
            i, ring_k, a0_in, a1_in, a2_in, y_out, W1, W2, nm0, nm1, rec_mask, has_masks,
            eps_batch, has_noise, act_code, live_h0, live_h1, eff_in, eff_out,
            A0_hist, D0_hist, TB0, A1_hist, D1_hist, TB1, A2_hist, D2_hist, TB2,
            Y_out_hist, trace_weights, res_scale, use_carryover, decay, omd,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _record_ring_traces_d2_parallel(
    n: int, ring_k: int, a0_in: np.ndarray, a1_in: np.ndarray, a2_in: np.ndarray, y_out: np.ndarray,
    W1: np.ndarray, W2: np.ndarray, nm0: np.ndarray, nm1: np.ndarray, rec_mask: np.ndarray,
    has_masks: bool, eps_batch: np.ndarray, has_noise: bool, act_code: int,
    live_h0: int, live_h1: int, eff_in: int, eff_out: int,
    A0_hist: np.ndarray, D0_hist: np.ndarray, TB0: np.ndarray,
    A1_hist: np.ndarray, D1_hist: np.ndarray, TB1: np.ndarray,
    A2_hist: np.ndarray, D2_hist: np.ndarray, TB2: np.ndarray,
    Y_out_hist: np.ndarray, trace_weights: np.ndarray, res_scale: np.ndarray,
    use_carryover: bool, decay: np.float32, omd: np.float32,
) -> None:
    for i in prange(n):
        _record_ring_traces_d2_one(
            i, ring_k, a0_in, a1_in, a2_in, y_out, W1, W2, nm0, nm1, rec_mask, has_masks,
            eps_batch, has_noise, act_code, live_h0, live_h1, eff_in, eff_out,
            A0_hist, D0_hist, TB0, A1_hist, D1_hist, TB1, A2_hist, D2_hist, TB2,
            Y_out_hist, trace_weights, res_scale, use_carryover, decay, omd,
        )


@njit(nogil=True, fastmath=True)
def _record_ring_trace_output_one(
    i: int, ring_k: int, a_in: np.ndarray, y_out: np.ndarray, rec_mask: np.ndarray,
    has_rec_mask: bool, eps_batch: np.ndarray, has_noise: bool,
    a_hist: np.ndarray, d_hist: np.ndarray, tb: np.ndarray, y_out_hist: np.ndarray,
    trace_weights: np.ndarray, res_scale: np.ndarray, use_carryover: bool,
    eff_out: int, decay: np.float32, omd: np.float32,
) -> None:
    fan_in = a_in.shape[1]
    out_max = d_hist.shape[2]
    for s in range(ring_k):
        trace_weights[i, s] *= decay
    trace_weights[i, ring_k] = omd
    if use_carryover:
        res_scale[i] *= decay
    for p in range(fan_in):
        a_hist[i, ring_k, p] = a_in[i, p]
    for j in range(eff_out):
        aj = y_out[i, j]
        y_out_hist[i, ring_k, j] = aj
        sech2 = np.float32(1.0) - aj * aj
        if sech2 < np.float32(0.15):
            sech2 = np.float32(0.15)
        if has_noise:
            ej = eps_batch[i, j]
            if ej < np.float32(-3.0):
                ej = np.float32(-3.0)
            elif ej > np.float32(3.0):
                ej = np.float32(3.0)
            dj = ej * sech2
        else:
            dj = aj * sech2
        if has_rec_mask and j >= OUTPUT_DIM:
            if rec_mask[i, j - OUTPUT_DIM] <= np.float32(0.5):
                dj = np.float32(0.0)
        d_hist[i, ring_k, j] = dj
        tb[i, j] = tb[i, j] * decay + omd * dj
    for j in range(eff_out, out_max):
        y_out_hist[i, ring_k, j] = np.float32(0.0)
        d_hist[i, ring_k, j] = np.float32(0.0)
        tb[i, j] = np.float32(0.0)


@njit(nogil=True, fastmath=True, cache=True)
def _record_ring_trace_output_serial(
    n: int, ring_k: int, a_in: np.ndarray, y_out: np.ndarray, rec_mask: np.ndarray,
    has_rec_mask: bool, eps_batch: np.ndarray, has_noise: bool,
    a_hist: np.ndarray, d_hist: np.ndarray, tb: np.ndarray, y_out_hist: np.ndarray,
    trace_weights: np.ndarray, res_scale: np.ndarray, use_carryover: bool,
    eff_out: int, decay: np.float32, omd: np.float32,
) -> None:
    for i in range(n):
        _record_ring_trace_output_one(
            i, ring_k, a_in, y_out, rec_mask, has_rec_mask, eps_batch, has_noise,
            a_hist, d_hist, tb, y_out_hist, trace_weights, res_scale, use_carryover, eff_out, decay, omd,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _record_ring_trace_output_parallel(
    n: int, ring_k: int, a_in: np.ndarray, y_out: np.ndarray, rec_mask: np.ndarray,
    has_rec_mask: bool, eps_batch: np.ndarray, has_noise: bool,
    a_hist: np.ndarray, d_hist: np.ndarray, tb: np.ndarray, y_out_hist: np.ndarray,
    trace_weights: np.ndarray, res_scale: np.ndarray, use_carryover: bool,
    eff_out: int, decay: np.float32, omd: np.float32,
) -> None:
    for i in prange(n):
        _record_ring_trace_output_one(
            i, ring_k, a_in, y_out, rec_mask, has_rec_mask, eps_batch, has_noise,
            a_hist, d_hist, tb, y_out_hist, trace_weights, res_scale, use_carryover, eff_out, decay, omd,
        )


@njit(nogil=True, fastmath=True)
def _record_ring_trace_hidden_one(
    i: int, ring_k: int, a_in: np.ndarray, a_out: np.ndarray, w_next: np.ndarray,
    d_next_hist: np.ndarray, node_mask: np.ndarray, has_mask: bool, act_code: int,
    a_hist: np.ndarray, d_hist: np.ndarray, tb: np.ndarray,
    live_h: int, live_next: int, decay: np.float32, omd: np.float32,
) -> None:
    fan_in = a_in.shape[1]
    h_max = d_hist.shape[2]
    for p in range(fan_in):
        a_hist[i, ring_k, p] = a_in[i, p]
    for p in range(live_h):
        if has_mask and node_mask[i, p] <= np.float32(0.5):
            dp = np.float32(0.0)
        else:
            acc = np.float32(0.0)
            for q in range(live_next):
                acc += w_next[i, p, q] * d_next_hist[i, ring_k, q]
            dp = acc * _act_deriv_exact_f32(a_out[i, p], act_code)
        d_hist[i, ring_k, p] = dp
        tb[i, p] = tb[i, p] * decay + omd * dp
    for p in range(live_h, h_max):
        d_hist[i, ring_k, p] = np.float32(0.0)
        tb[i, p] = np.float32(0.0)


@njit(nogil=True, fastmath=True, cache=True)
def _record_ring_trace_hidden_serial(
    n: int, ring_k: int, a_in: np.ndarray, a_out: np.ndarray, w_next: np.ndarray,
    d_next_hist: np.ndarray, node_mask: np.ndarray, has_mask: bool, act_code: int,
    a_hist: np.ndarray, d_hist: np.ndarray, tb: np.ndarray,
    live_h: int, live_next: int, decay: np.float32, omd: np.float32,
) -> None:
    for i in range(n):
        _record_ring_trace_hidden_one(
            i, ring_k, a_in, a_out, w_next, d_next_hist, node_mask, has_mask, act_code,
            a_hist, d_hist, tb, live_h, live_next, decay, omd,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _record_ring_trace_hidden_parallel(
    n: int, ring_k: int, a_in: np.ndarray, a_out: np.ndarray, w_next: np.ndarray,
    d_next_hist: np.ndarray, node_mask: np.ndarray, has_mask: bool, act_code: int,
    a_hist: np.ndarray, d_hist: np.ndarray, tb: np.ndarray,
    live_h: int, live_next: int, decay: np.float32, omd: np.float32,
) -> None:
    for i in prange(n):
        _record_ring_trace_hidden_one(
            i, ring_k, a_in, a_out, w_next, d_next_hist, node_mask, has_mask, act_code,
            a_hist, d_hist, tb, live_h, live_next, decay, omd,
        )


def record_ring_traces_numba(
    n: int,
    ring_k: int,
    acts_list: Sequence[np.ndarray],
    y_out: np.ndarray,
    w_eff_list: Sequence[np.ndarray],
    node_masks_list: Optional[Sequence[np.ndarray]],
    rec_mask: Optional[np.ndarray],
    eps_batch: np.ndarray,
    has_noise: bool,
    act_code: int,
    a_hist_list: Sequence[np.ndarray],
    d_hist_list: Sequence[np.ndarray],
    tb_list: Sequence[np.ndarray],
    y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool = True,
    decay: float = 0.98,
    live_h_list: Optional[Sequence[int]] = None,
    live_r: Optional[int] = None,
) -> None:
    """
    Zero-allocation compiled ring-buffer trace & backprop delta recorder for arbitrary-depth
    masked supernets (L1-fused fast path for 2-hidden-layer default) with n < 128 serial guard
    and exact <1e-6 float32 parity with ``blob_sim.neural``.
    """
    if n <= 0:
        return
    num_layers = len(w_eff_list)
    dec = np.float32(decay)
    omd = np.float32(1.0 - decay)
    out_dim = int(y_out.shape[1])
    rec_dim = max(0, out_dim - OUTPUT_DIM)
    eff_r = rec_dim if live_r is None else min(rec_dim, int(live_r))
    eff_out = OUTPUT_DIM + eff_r
    has_masks = node_masks_list is not None and len(node_masks_list) >= max(0, num_layers - 1)
    has_rec_mask = has_masks and rec_mask is not None and rec_dim > 0 and rec_mask.shape[1] >= rec_dim
    rm_arr = rec_mask if (rec_mask is not None and rec_mask.ndim == 2) else _EMPTY_2D_F32
    eps_arr = eps_batch if has_noise else _EMPTY_2D_F32

    if num_layers == 3:
        h0_max = int(w_eff_list[0].shape[2])
        h1_max = int(w_eff_list[1].shape[2])
        lh0 = h0_max if (live_h_list is None or len(live_h_list) < 1) else min(h0_max, int(live_h_list[0]))
        lh1 = h1_max if (live_h_list is None or len(live_h_list) < 2) else min(h1_max, int(live_h_list[1]))
        eff_in = min(int(acts_list[0].shape[1]), INPUT_DIM + eff_r)
        nm0 = node_masks_list[0] if has_masks else _EMPTY_2D_F32
        nm1 = node_masks_list[1] if has_masks else _EMPTY_2D_F32
        fn = _record_ring_traces_d2_serial if n < PARALLEL_N_THRESHOLD else _record_ring_traces_d2_parallel
        fn(
            n, ring_k, acts_list[0], acts_list[1], acts_list[2], y_out,
            w_eff_list[1], w_eff_list[2], nm0, nm1, rm_arr, has_masks and (rec_dim == 0 or has_rec_mask),
            eps_arr, has_noise, act_code, lh0, lh1, eff_in, eff_out,
            a_hist_list[0], d_hist_list[0], tb_list[0],
            a_hist_list[1], d_hist_list[1], tb_list[1],
            a_hist_list[2], d_hist_list[2], tb_list[2],
            y_out_hist, trace_weights, res_scale, use_carryover, dec, omd,
        )
        return

    # Arbitrary depth top-down pass (output layer then hidden layers)
    out_fn = _record_ring_trace_output_serial if n < PARALLEL_N_THRESHOLD else _record_ring_trace_output_parallel
    last = num_layers - 1
    out_fn(
        n, ring_k, acts_list[last], y_out, rm_arr, has_rec_mask, eps_arr, has_noise,
        a_hist_list[last], d_hist_list[last], tb_list[last], y_out_hist,
        trace_weights, res_scale, use_carryover, eff_out, dec, omd,
    )
    hid_fn = _record_ring_trace_hidden_serial if n < PARALLEL_N_THRESHOLD else _record_ring_trace_hidden_parallel
    live_next = eff_out
    for lay in range(last - 1, -1, -1):
        h_max = int(w_eff_list[lay].shape[2])
        lh = h_max if (live_h_list is None or lay >= len(live_h_list)) else min(h_max, int(live_h_list[lay]))
        nm = node_masks_list[lay] if has_masks else _EMPTY_2D_F32
        hid_fn(
            n, ring_k, acts_list[lay], acts_list[lay + 1], w_eff_list[lay + 1],
            d_hist_list[lay + 1], nm, has_masks, act_code,
            a_hist_list[lay], d_hist_list[lay], tb_list[lay],
            lh, live_next, dec, omd,
        )
        live_next = lh


@njit(nogil=True, fastmath=True)
def _flush_abcd_baldwin_one(
    i: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    t_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    lambda_w: np.float32,
    dw_cap: np.float32,
    r_lim: int,
    c_lim: int,
    x_bar_buf: np.ndarray,
    y_bar_buf: np.ndarray,
    h_row_buf: np.ndarray,
) -> None:
    """
    Zero-malloc unit-stride AVX2 Soltoggio/Miconi third-factor neuromodulated ABCD update
    with flush decay (lambda_w=0.004), Oja-like soft saturation guard (1 - (dW/2.5)^2),
    strict Baldwin separation, and immediate pre-baked W_eff = (W_base + dW) * conn_mask.
    """
    inv_t = np.float32(1.0 / float(t_steps))
    keep_w = np.float32(1.0) - lambda_w
    keep_b = np.float32(1.0) - np.float32(0.5) * lambda_w
    inv_cap_sq = np.float32(1.0) / (dw_cap * dw_cap)
    b_cap = np.float32(1.5)
    inv_b_cap_sq = np.float32(1.0) / (b_cap * b_cap)
    w_min = np.float32(-3.5)
    w_max = np.float32(3.5)
    b_min = np.float32(-2.5)
    b_max = np.float32(2.5)

    A = abcd_A[i, lay_idx]
    B = abcd_B[i, lay_idx]
    C = abcd_C[i, lay_idx]
    D = abcd_D[i, lay_idx]
    eff_eta = abcd_eta[i, lay_idx] * stage_mults[i]

    s_m = np.float32(0.0)
    for p in range(r_lim):
        x_bar_buf[i, p] = np.float32(0.0)
    for q in range(c_lim):
        y_bar_buf[i, q] = np.float32(0.0)

    for t in range(t_steps):
        mt = m_eff_hist[i, t] * inv_t
        s_m += mt
        if mt != np.float32(0.0):
            for p in range(r_lim):
                x_bar_buf[i, p] += mt * x_hist[i, t, p]
            for q in range(c_lim):
                y_bar_buf[i, q] += mt * y_hist[i, t, q]

    d_term = D * s_m
    has_A = A != np.float32(0.0)
    for p in range(r_lim):
        b_term = B * x_bar_buf[i, p] + d_term
        if has_A:
            for q in range(c_lim):
                h_row_buf[i, q] = np.float32(0.0)
            for t in range(t_steps):
                m_xp = (m_eff_hist[i, t] * inv_t) * x_hist[i, t, p]
                if m_xp != np.float32(0.0):
                    for q in range(c_lim):
                        h_row_buf[i, q] += m_xp * y_hist[i, t, q]
        for q in range(c_lim):
            if has_conn_mask and conn_mask[i, p, q] == 0:
                w_eff[i, p, q] = np.float32(0.0)
                continue
            abcd_val = (A * h_row_buf[i, q] if has_A else np.float32(0.0)) + b_term + C * y_bar_buf[i, q]
            wb = w_base[i, p, q] if has_innate else np.float32(0.0)
            dw = w_eff[i, p, q] - wb
            guard = np.float32(1.0) - (dw * dw) * inv_cap_sq
            if guard < np.float32(0.0):
                guard = np.float32(0.0)
            dw_new = keep_w * dw + eff_eta * guard * abcd_val
            if dw_new < -dw_cap:
                dw_new = -dw_cap
            elif dw_new > dw_cap:
                dw_new = dw_cap
            we = wb + dw_new
            if we < w_min:
                we = w_min
            elif we > w_max:
                we = w_max
            w_eff[i, p, q] = we

    half_eta = np.float32(0.5) * eff_eta
    for q in range(c_lim):
        bb = b_base[i, q] if has_innate else np.float32(0.0)
        db = b_eff[i, q] - bb
        b_guard = np.float32(1.0) - (db * db) * inv_b_cap_sq
        if b_guard < np.float32(0.0):
            b_guard = np.float32(0.0)
        db_new = keep_b * db + half_eta * b_guard * (C * y_bar_buf[i, q] + d_term)
        if db_new < -b_cap:
            db_new = -b_cap
        elif db_new > b_cap:
            db_new = b_cap
        be = bb + db_new
        if be < b_min:
            be = b_min
        elif be > b_max:
            be = b_max
        b_eff[i, q] = be


@njit(nogil=True, fastmath=True, cache=True)
def _flush_abcd_baldwin_serial(
    n: int, w_eff: np.ndarray, w_base: np.ndarray, b_eff: np.ndarray, b_base: np.ndarray,
    conn_mask: np.ndarray, x_hist: np.ndarray, y_hist: np.ndarray, m_eff_hist: np.ndarray,
    abcd_A: np.ndarray, abcd_B: np.ndarray, abcd_C: np.ndarray, abcd_D: np.ndarray,
    abcd_eta: np.ndarray, stage_mults: np.ndarray, lay_idx: int, t_steps: int,
    has_innate: bool, has_conn_mask: bool, lambda_w: np.float32, dw_cap: np.float32,
    r_lim: int, c_lim: int, x_bar_buf: np.ndarray, y_bar_buf: np.ndarray, h_row_buf: np.ndarray,
) -> None:
    for i in range(n):
        _flush_abcd_baldwin_one(
            i, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, t_steps, has_innate, has_conn_mask, lambda_w, dw_cap,
            r_lim, c_lim, x_bar_buf, y_bar_buf, h_row_buf,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _flush_abcd_baldwin_parallel(
    n: int, w_eff: np.ndarray, w_base: np.ndarray, b_eff: np.ndarray, b_base: np.ndarray,
    conn_mask: np.ndarray, x_hist: np.ndarray, y_hist: np.ndarray, m_eff_hist: np.ndarray,
    abcd_A: np.ndarray, abcd_B: np.ndarray, abcd_C: np.ndarray, abcd_D: np.ndarray,
    abcd_eta: np.ndarray, stage_mults: np.ndarray, lay_idx: int, t_steps: int,
    has_innate: bool, has_conn_mask: bool, lambda_w: np.float32, dw_cap: np.float32,
    r_lim: int, c_lim: int, x_bar_buf: np.ndarray, y_bar_buf: np.ndarray, h_row_buf: np.ndarray,
) -> None:
    for i in prange(n):
        _flush_abcd_baldwin_one(
            i, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, t_steps, has_innate, has_conn_mask, lambda_w, dw_cap,
            r_lim, c_lim, x_bar_buf, y_bar_buf, h_row_buf,
        )


def flush_abcd_baldwin_numba(
    n: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    t_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    lambda_w: float = ABCD_FLUSH_DECAY,
    dw_cap: float = ABCD_DW_CAP,
    live_rows: Optional[int] = None,
    live_cols: Optional[int] = None,
    x_bar_buf: Optional[np.ndarray] = None,
    y_bar_buf: Optional[np.ndarray] = None,
    h_row_buf: Optional[np.ndarray] = None,
) -> None:
    """
    Dispatch third-factor neuromodulated ABCD Baldwin flush with pre-baked ``W_eff`` re-bake,
    ``lambda_w=0.004``, Oja soft guard ``(1-(dW/2.5)^2)``, exact parity with ``neural.py``,
    and ``n < 128`` serial guard.
    """
    if n <= 0 or t_steps <= 0:
        return
    rows = int(w_eff.shape[1])
    cols = int(w_eff.shape[2])
    r_lim = rows if live_rows is None else min(rows, int(live_rows))
    c_lim = cols if live_cols is None else min(cols, int(live_cols))
    xb = x_bar_buf if (x_bar_buf is not None and x_bar_buf.shape[0] >= n and x_bar_buf.shape[1] >= r_lim) else np.empty((n, r_lim), dtype=np.float32)
    yb = y_bar_buf if (y_bar_buf is not None and y_bar_buf.shape[0] >= n and y_bar_buf.shape[1] >= c_lim) else np.empty((n, c_lim), dtype=np.float32)
    hb = h_row_buf if (h_row_buf is not None and h_row_buf.shape[0] >= n and h_row_buf.shape[1] >= c_lim) else np.empty((n, c_lim), dtype=np.float32)
    lw = np.float32(lambda_w)
    dc = np.float32(dw_cap)
    fn = _flush_abcd_baldwin_serial if n < PARALLEL_N_THRESHOLD else _flush_abcd_baldwin_parallel
    fn(
        n, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, m_eff_hist,
        abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
        lay_idx, t_steps, has_innate, has_conn_mask, lw, dc, r_lim, c_lim, xb, yb, hb,
    )


@njit(fastmath=True, nogil=True, cache=True)
def _pack_binary_blobs_inner_kernel(
    out_buf: np.ndarray,          # (N, 8) float32
    xs: np.ndarray,               # (N,) float64
    ys: np.ndarray,               # (N,) float64
    headings: np.ndarray,         # (N,) float32
    radii: np.ndarray,            # (N,) float32
    foods_today: np.ndarray,      # (N,) float32
    ids: np.ndarray,              # (N,) float64
    gene_rgbs: np.ndarray,        # (N,) uint32
    in_swamps: np.ndarray,        # (N,) bool
    surplus_foods: np.ndarray,    # (N,) float32
    sprints: np.ndarray,          # (N,) float32
    signals: np.ndarray,          # (N,) float32
    n_blobs: int,
    guild_flags: np.ndarray,      # (N,) uint16 or empty
    has_guild: bool,
) -> None:
    """
    High-throughput Numba kernel packing living blobs into the 8-column float32 WebSocket buffer.
    Columns: [x, y, heading, radius, food_today, id, rgb, flags].
    Flags: 2=in_swamp, 4=surplus_food>0.05, 8=sprint>0.35, 16=signal>0.2, 32=signal<-0.2,
           64=herbivore, 128=scavenger, 256=saprophyte.
    """
    for i in range(n_blobs):
        fl = 0
        if in_swamps[i]:
            fl |= 2
        if surplus_foods[i] > 0.05:
            fl |= 4
        if sprints[i] > 0.35:
            fl |= 8
        sig = signals[i]
        if sig > 0.2:
            fl |= 16
        elif sig < -0.2:
            fl |= 32
        if has_guild:
            fl |= int(guild_flags[i])

        out_buf[i, 0] = np.float32(xs[i])
        out_buf[i, 1] = np.float32(ys[i])
        out_buf[i, 2] = headings[i]
        out_buf[i, 3] = radii[i]
        out_buf[i, 4] = np.float32(foods_today[i])
        out_buf[i, 5] = np.float32(ids[i])
        out_buf[i, 6] = np.float32(gene_rgbs[i])
        out_buf[i, 7] = np.float32(fl)


def pack_binary_blobs_kernel(
    out_buf: np.ndarray,          # (N, 8) float32
    xs: np.ndarray,               # (N,) float64
    ys: np.ndarray,               # (N,) float64
    headings: np.ndarray,         # (N,) float32
    radii: np.ndarray,            # (N,) float32
    foods_today: np.ndarray,      # (N,) float32
    ids: np.ndarray,              # (N,) float64
    gene_rgbs: np.ndarray,        # (N,) uint32
    in_swamps: np.ndarray,        # (N,) bool
    surplus_foods: np.ndarray,    # (N,) float32
    sprints: np.ndarray,          # (N,) float32
    signals: np.ndarray,          # (N,) float32
    n_blobs: int,
    guild_flags: Optional[np.ndarray] = None,
) -> None:
    """Wrapper preserving 13-arg legacy call compatibility while supporting 14th `guild_flags`."""
    has_guild = guild_flags is not None and len(guild_flags) >= n_blobs
    _pack_binary_blobs_inner_kernel(
        out_buf,
        xs,
        ys,
        headings,
        radii,
        foods_today,
        ids,
        gene_rgbs,
        in_swamps,
        surplus_foods,
        sprints,
        signals,
        n_blobs,
        guild_flags if guild_flags is not None else _EMPTY_U16_GUILD,
        has_guild,
    )


@njit(nogil=True, cache=True)
def step_food_lifecycle_numba(
    n_foods: int,
    dt: int,
    is_day: bool,
    ripen_rate: float,
    rot_ticks: int,
    carcass_rate: float,
    fungus_rot_ticks: int,
    inv_ts: float,
    xs: np.ndarray,
    ys: np.ndarray,
    golden: np.ndarray,
    kind_ids: np.ndarray,
    kind_codes: np.ndarray,
    reaches: np.ndarray,
    nutr_f32: np.ndarray,
    nutr_f64: np.ndarray,
    target_nutr: np.ndarray,
    ages: np.ndarray,
    trows: np.ndarray,
    tcols: np.ndarray,
    on_tile: np.ndarray,
    soil_nutrients: np.ndarray,
    soil_detritus: np.ndarray,
    soil_humus: np.ndarray,
    soil_swamp: np.ndarray,
    tile_fruit_counts: np.ndarray,
    out_nutr_idx: np.ndarray,
    out_trans_idx: np.ndarray,
    out_rem_idx: np.ndarray,
) -> Tuple[int, int, int]:
    """Advance multi-stage food maturation, rotting, carcass decay, and stash fermentation with exact 1:1 mass conservation."""
    n_rows, n_cols = soil_nutrients.shape
    max_r = n_rows - 1
    max_c = n_cols - 1
    n_nutr = 0
    n_trans = 0
    n_rem = 0

    for idx in range(n_foods):
        age_t = int(ages[idx]) + dt
        ages[idx] = age_t
        tr = int(trows[idx])
        tc = int(tcols[idx])
        if 0 <= tr < n_rows and 0 <= tc < n_cols:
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

        k_id = int(kind_ids[idx])
        if k_id == 2:
            nutr_f = nutr_f64[idx]
            target_n = target_nutr[idx]
            nutr_changed = False
            if is_day and ripen_rate > 0.0:
                need = target_n - nutr_f
                if need > 0.0:
                    avail = soil_nutrients[r, c] - 0.05
                    if avail > 0.0:
                        draw = need if need < ripen_rate else ripen_rate
                        if avail < draw:
                            draw = avail
                        before_tile = soil_nutrients[r, c]
                        soil_nutrients[r, c] = before_tile - draw
                        actual_draw = before_tile - soil_nutrients[r, c]
                        nutr_f += actual_draw
                        nutr_f64[idx] = nutr_f
                        nutr_f32[idx] = np.float32(nutr_f)
                        nutr_changed = True
            if nutr_f >= target_n - 1e-4:
                new_kid = 1 if golden[idx] else 0
                kind_ids[idx] = np.int8(new_kid)
                kind_codes[idx] = np.float32(new_kid)
                reaches[idx] = np.float32(10.0 if golden[idx] else 8.0)
                ages[idx] = 0
                out_trans_idx[n_trans] = idx
                n_trans += 1
            elif age_t >= 1400:
                hum_add = (0.15 * nutr_f) if soil_swamp[r, c] > 0 else (0.52 * nutr_f)
                det_add = nutr_f - hum_add
                soil_humus[r, c] += hum_add
                soil_detritus[r, c] += det_add
                nutr_f64[idx] = 0.0
                nutr_f32[idx] = np.float32(0.0)
                if on_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = idx
                n_rem += 1
            elif nutr_changed:
                out_nutr_idx[n_nutr] = idx
                n_nutr += 1
        elif k_id == 0 or k_id == 1:
            if rot_ticks > 0 and age_t >= rot_ticks:
                rot_n = nutr_f64[idx]
                hum_add = (0.15 * rot_n) if soil_swamp[r, c] > 0 else (0.52 * rot_n)
                det_add = rot_n - hum_add
                soil_humus[r, c] += hum_add
                soil_detritus[r, c] += det_add
                nutr_f64[idx] = 0.0
                nutr_f32[idx] = np.float32(0.0)
                if on_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = idx
                n_rem += 1
        elif k_id == 3:
            nutr_f = nutr_f64[idx]
            mult = 2.0 if soil_swamp[r, c] > 0 else 1.0
            dec = carcass_rate * mult
            if nutr_f < dec:
                dec = nutr_f
            nutr_changed = False
            if dec > 0.0:
                new_nutr = nutr_f - dec
                actual_dec = nutr_f - new_nutr
                nutr_f = new_nutr
                nutr_f64[idx] = nutr_f
                nutr_f32[idx] = np.float32(nutr_f)
                soil_detritus[r, c] += actual_dec
                nutr_changed = True
            if nutr_f <= 0.02:
                if nutr_f > 0.0:
                    soil_detritus[r, c] += nutr_f
                    nutr_f64[idx] = 0.0
                    nutr_f32[idx] = np.float32(0.0)
                if on_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = idx
                n_rem += 1
            elif nutr_changed:
                out_nutr_idx[n_nutr] = idx
                n_nutr += 1
        elif k_id == 4:
            if age_t >= fungus_rot_ticks:
                soil_humus[r, c] += nutr_f64[idx]
                nutr_f64[idx] = 0.0
                nutr_f32[idx] = np.float32(0.0)
                if on_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = idx
                n_rem += 1
        elif k_id == 5:
            det_rc = soil_detritus[r, c]
            is_foul = (det_rc >= 0.22) or (soil_swamp[r, c] > 0)
            if is_foul and age_t >= 120:
                draw = 0.40 if det_rc >= 0.40 else det_rc
                if draw < 0.0:
                    draw = 0.0
                before_det = soil_detritus[r, c]
                soil_detritus[r, c] = before_det - draw
                actual_draw = before_det - soil_detritus[r, c]
                new_nutr = nutr_f64[idx] + actual_draw
                nutr_f64[idx] = new_nutr
                nutr_f32[idx] = np.float32(new_nutr)
                kind_ids[idx] = np.int8(4)
                kind_codes[idx] = np.float32(4.0)
                reaches[idx] = np.float32(8.0)
                ages[idx] = 0
                on_tile[idx] = False
                out_trans_idx[n_trans] = idx
                n_trans += 1
            elif age_t >= 600:
                soil_humus[r, c] += nutr_f64[idx]
                nutr_f64[idx] = 0.0
                nutr_f32[idx] = np.float32(0.0)
                if on_tile[idx] and tile_fruit_counts[r, c] > 0:
                    tile_fruit_counts[r, c] -= 1
                out_rem_idx[n_rem] = idx
                n_rem += 1

    return n_nutr, n_trans, n_rem


@njit(nogil=True, cache=True)
def find_sexual_partners_batch_numba(
    cand_indices: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    energies: np.ndarray,
    hues: np.ndarray,
    speeds: np.ndarray,
    senses: np.ndarray,
    sizes: np.ndarray,
    ef: np.ndarray,
    ec: np.ndarray,
    em: np.ndarray,
    min_p_idxs: np.ndarray,
    min_p_dists: np.ndarray,
    kin_min: float,
    has_mate_gate: bool,
    act_bite: np.ndarray,
    act_mate: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
) -> np.ndarray:
    """O(1) spatial-grid batch search for nearest mutually consenting conspecific mate per candidate."""
    n_cands = len(cand_indices)
    n_living = len(xs)
    out = np.full(n_cands, -1, dtype=np.int32)
    if n_cands == 0 or n_living <= 1:
        return out

    n_mp = len(min_p_idxs)
    n_md = len(min_p_dists)
    n_act = len(act_mate)
    max_gx = gw - 1
    max_gy = gh - 1
    base_mate_rad = 260.0 if n_living >= 45 else (225.0 if n_living >= 5 else 165.0)

    for k in range(n_cands):
        c_i = int(cand_indices[k])
        if c_i < 0 or c_i >= n_living:
            continue
        ec_i = float(ec[c_i])
        if has_mate_gate and c_i < n_act:
            bite_cap_i = 0.92 if ec_i >= 0.40 else 0.68
            if float(act_mate[c_i]) < -0.58 or float(act_bite[c_i]) > bite_cap_i:
                continue

        ef_i = float(ef[c_i])
        em_i = float(em[c_i])
        mate_rad = 360.0 if ec_i >= 0.45 else (320.0 if em_i >= 0.45 else base_mate_rad)
        if c_i < n_md and ec_i < 0.42:
            mpd = float(min_p_dists[c_i])
            if mpd < 999000.0 and mpd > mate_rad:
                continue

        mate_r2 = mate_rad * mate_rad
        xi = float(xs[c_i])
        yi = float(ys[c_i])
        hue_i = float(hues[c_i])
        spd_i = float(speeds[c_i])
        sns_i = float(senses[c_i])
        sz_i = float(sizes[c_i])

        first_idx = int(min_p_idxs[c_i]) if c_i < n_mp else -1
        if 0 <= first_idx < n_living and first_idx != c_i and float(energies[first_idx]) > 20.0:
            dx0 = float(xs[first_idx]) - xi
            dy0 = float(ys[first_idx]) - yi
            if dx0 * dx0 + dy0 * dy0 <= mate_r2:
                ok0 = True
                if has_mate_gate and first_idx < n_act:
                    bite_cap_j0 = 0.92 if float(ec[first_idx]) >= 0.40 else 0.68
                    if float(act_mate[first_idx]) < -0.58 or float(act_bite[first_idx]) > bite_cap_j0:
                        ok0 = False
                if ok0:
                    raw_dh = abs(hue_i - float(hues[first_idx])) % 360.0
                    dh = raw_dh if raw_dh <= 360.0 - raw_dh else 360.0 - raw_dh
                    df0 = ef_i - float(ef[first_idx])
                    dc0 = ec_i - float(ec[first_idx])
                    dm0 = em_i - float(em[first_idx])
                    dg0 = (
                        dh / 180.0
                        + abs(spd_i - float(speeds[first_idx])) / 1.3
                        + abs(sns_i - float(senses[first_idx])) / 1.3
                        + abs(sz_i - float(sizes[first_idx])) / 0.95
                        + 1.2 * math.sqrt(df0 * df0 + dc0 * dc0 + dm0 * dm0)
                    )
                    if 2.0 * math.exp(-dg0) - 1.0 >= kin_min:
                        out[k] = first_idx
                        continue

        gx0 = int((xi - mate_rad) * inv_cell)
        gx1 = int((xi + mate_rad) * inv_cell)
        gy0 = int((yi - mate_rad) * inv_cell)
        gy1 = int((yi + mate_rad) * inv_cell)
        if gx0 < 0:
            gx0 = 0
        if gx1 > max_gx:
            gx1 = max_gx
        if gy0 < 0:
            gy0 = 0
        if gy1 > max_gy:
            gy1 = max_gy

        best_j = -1
        best_d2 = mate_r2 + 1.0
        for gx in range(gx0, gx1 + 1):
            col_off = gx * gh
            for gy in range(gy0, gy1 + 1):
                j = int(b_head[col_off + gy])
                while j != -1:
                    if j != c_i and j != first_idx and float(energies[j]) > 20.0:
                        dx = float(xs[j]) - xi
                        dy = float(ys[j]) - yi
                        d2 = dx * dx + dy * dy
                        if d2 <= mate_r2 and d2 < best_d2:
                            ok = True
                            if has_mate_gate and j < n_act:
                                bite_cap_j = 0.92 if float(ec[j]) >= 0.40 else 0.68
                                if float(act_mate[j]) < -0.58 or float(act_bite[j]) > bite_cap_j:
                                    ok = False
                            if ok:
                                raw_dh = abs(hue_i - float(hues[j])) % 360.0
                                dh = raw_dh if raw_dh <= 360.0 - raw_dh else 360.0 - raw_dh
                                df = ef_i - float(ef[j])
                                dc = ec_i - float(ec[j])
                                dm = em_i - float(em[j])
                                dg = (
                                    dh / 180.0
                                    + abs(spd_i - float(speeds[j])) / 1.3
                                    + abs(sns_i - float(senses[j])) / 1.3
                                    + abs(sz_i - float(sizes[j])) / 0.95
                                    + 1.2 * math.sqrt(df * df + dc * dc + dm * dm)
                                )
                                if 2.0 * math.exp(-dg) - 1.0 >= kin_min:
                                    best_d2 = d2
                                    best_j = j
                    j = int(b_next[j])
        out[k] = best_j

    return out


# ===========================================================================
# Wave 2B Fused Zero-Allocation 48x16 Simulation Kernels (P1-P7)
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Fused 48-Channel Perception Kernel (`fused_perceive_48_numba`)
# ---------------------------------------------------------------------------

_COS_065: float = math.cos(0.65)
_SIN_065: float = math.sin(0.65)
_DEFAULT_CLIM_CACHE: dict = {}


@njit(inline="always", fastmath=True)
def _sal_base_for_kind(dig: float, guild_mult: float, kind_scale: float) -> float:
    """Hoisted per-blob food-kind salience factor (independent of food distance & energy)."""
    nd = (dig - 0.08) * 1.25
    if nd < 0.0:
        nd = 0.0
    elif nd > 1.0:
        nd = 1.0
    s = 0.18 + 0.82 * nd
    if dig < 0.24:
        s *= 0.06
    else:
        s *= guild_mult
    return s * kind_scale


@njit(nogil=True, fastmath=True)
def _fused_perceive_48_one(
    i: int,
    n_blobs: int,
    n_foods: int,
    obs_out: np.ndarray,
    out_nearest_food: np.ndarray,
    out_nearest_peer: np.ndarray,
    out_nearest_peer_dist: np.ndarray,
    out_peer_counts: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    gene_sizes: np.ndarray,
    gene_speeds: np.ndarray,
    gene_senses: np.ndarray,
    gene_hues: np.ndarray,
    signals: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    w_vision: np.ndarray,
    w_chemo: np.ndarray,
    w_mechano: np.ndarray,
    detox_vec: np.ndarray,
    g_detox: np.ndarray,
    t_opt: np.ndarray,
    sigma_t: np.ndarray,
    g_armor: np.ndarray,
    colony_sizes: np.ndarray,
    bond_degrees: np.ndarray,
    morphogen_u0: np.ndarray,
    inf_load: np.ndarray,
    is_torpor: np.ndarray,
    life_stage: np.ndarray,
    in_swamps: np.ndarray,
    cooldown_active: np.ndarray,
    mem_xs: np.ndarray,
    mem_ys: np.ndarray,
    mem_strengths: np.ndarray,
    base_visions: np.ndarray,
    daylight_vis_factor: float,
    inv_repro: float,
    tod_f32: np.float32,
    b_head: np.ndarray,
    b_next: np.ndarray,
    f_head: np.ndarray,
    f_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_kinds: np.ndarray,
    food_energies: np.ndarray,
    food_toxin_vec: np.ndarray,
    food_toxin_conc: np.ndarray,
    food_palatability: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_feeler_r2: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    has_rock_grid: bool,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    swamp_feeler_r2: np.ndarray,
    swamp_offsets: np.ndarray,
    swamp_indices: np.ndarray,
    has_swamp_grid: bool,
    swamp_inv_cell: float,
    swamp_gw: int,
    swamp_gh: int,
    world_w: float,
    world_h: float,
    tile_size: float,
    soil_perc_field: np.ndarray,
    soil_K: np.ndarray,
    soil_grad_x: np.ndarray,
    soil_grad_y: np.ndarray,
    soil_det_grad_x: np.ndarray,
    soil_det_grad_y: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_min_grad_x: np.ndarray,
    soil_min_grad_y: np.ndarray,
    soil_pheromones: np.ndarray,
    soil_pher_grad_x: np.ndarray,
    soil_pher_grad_y: np.ndarray,
    use_precomputed_pher_grad: bool,
    climate_temp: np.ndarray,
    climate_elev: np.ndarray,
    grad_gain: float,
    # Opt #3: optional inline Step-4 timers & contiguous CSR spatial buckets
    update_inline_timers: bool,
    age_ticks: np.ndarray,
    ticks_since_meal: np.ndarray,
    icd: np.ndarray,
    ecd: np.ndarray,
    rcd: np.ndarray,
    dcd: np.ndarray,
    use_blob_csr: bool,
    b_csr_offsets: np.ndarray,
    b_csr_idx: np.ndarray,
    b_csr_x: np.ndarray,
    b_csr_y: np.ndarray,
    use_food_csr: bool,
    f_csr_offsets: np.ndarray,
    f_csr_idx: np.ndarray,
    f_csr_x: np.ndarray,
    f_csr_y: np.ndarray,
    f_csr_kind: np.ndarray,
    f_csr_energy: np.ndarray,
    apply_vision_gain: bool,
    epi_sensory_mult: np.ndarray,
    has_epi_sensory: bool,
    out_nearest_unbonded: np.ndarray,
    out_nearest_unbonded_dist: np.ndarray,
    bond_peer: np.ndarray,
    track_unbonded: bool,
) -> None:
    if update_inline_timers:
        age_ticks[i] += 1
        ticks_since_meal[i] += 1
        iv = int(icd[i]) - 1
        if iv < 0:
            iv = 0
        icd[i] = iv
        ev = int(ecd[i]) - 1
        if ev < 0:
            ev = 0
        ecd[i] = ev
        rv = int(rcd[i]) - 1
        if rv < 0:
            rv = 0
        rcd[i] = rv
        dv = int(dcd[i]) - 1
        if dv < 0:
            dv = 0
        dcd[i] = dv
        mem_strengths[i] = float(mem_strengths[i]) * 0.9985
        cooldown_active[i] = (iv > 0) or (ev > 0)

    bx = float(xs[i])
    by = float(ys[i])
    th = float(headings[i])
    cos_th = math.cos(th)
    sin_th = math.sin(th)
    cos_f = np.float32(cos_th)
    sin_f = np.float32(sin_th)

    # Neutral-calibrated sensory 3-simplex: exact 1.000 at (1/3, 1/3, 1/3)
    vis_gain = (0.50 + 1.50 * float(w_vision[i])) if apply_vision_gain else 1.0
    chemo_gain = 0.50 + 1.50 * float(w_chemo[i])
    mech_gain = 0.50 + 1.50 * float(w_mechano[i])
    if vis_gain < 0.25:
        vis_gain = 0.25
    if chemo_gain < 0.25:
        chemo_gain = 0.25
    if mech_gain < 0.25:
        mech_gain = 0.25

    if has_epi_sensory:
        epi_s = float(epi_sensory_mult[i])
        if epi_s < 0.35:
            epi_s = 0.35
        elif epi_s > 1.80:
            epi_s = 1.80
    else:
        epi_s = 1.0

    chemo_gain *= epi_s
    mech_gain *= epi_s

    ef = float(enz_flora[i])
    ec = float(enz_carrion[i])
    em = float(enz_fungus[i])
    vis = float(base_visions[i]) * vis_gain * epi_s * daylight_vis_factor
    if vis < 16.0:
        vis = 16.0
    vis_sq = vis * vis
    has_grid = gw > 0 and gh > 0
    max_gx = gw - 1
    max_gy = gh - 1
    inv_c = inv_cell if inv_cell > 1e-9 else (1.0 / 256.0)
    cell_size = 1.0 / inv_c
    n_rocks = len(rock_x1)
    n_swamps = len(swamp_x1)

    # ---- A. Nearest salience-weighted visible/scented food (Ch 0, 1, 2, 21, 26, 37) ----
    best_f = -1
    best_d2 = 1e30
    best_dfx = 0.0
    best_dfy = 0.0
    best_assim = 0.65
    best_nutr = 0.0
    best_vis = vis
    best_fk = 0

    if n_foods > 0 and has_grid:
        scent_base = (vis if vis >= 205.0 else 205.0) * chemo_gain
        vis_flora = vis * (1.0 + 0.42 * ef) if ef >= 0.35 else vis
        vis_carc = scent_base * (1.0 + 2.25 * ec) if ec >= 0.35 else vis
        vis_fung = scent_base * (1.0 + 0.85 * em) if em >= 0.35 else vis
        max_vis = vis
        if vis_flora > max_vis:
            max_vis = vis_flora
        if vis_carc > max_vis:
            max_vis = vis_carc
        if vis_fung > max_vis:
            max_vis = vis_fung
        max_vis_sq = max_vis * max_vis
        vis_flora_sq = vis_flora * vis_flora
        vis_carc_sq = vis_carc * vis_carc
        vis_fung_sq = vis_fung * vis_fung

        # Hoist all 6 food-kind digestibilities & salience bases out of the inner food scan!
        dig0 = 0.06 + 0.86 * (ef ** 1.78)
        dig1 = dig0 + 0.04
        if dig1 > 0.92:
            dig1 = 0.92
        dig2 = 0.06 + 0.80 * (ef ** 2.15)
        dig3 = 0.06 + 0.88 * (ec ** 1.65)
        dig4 = 0.05 + 0.91 * (em ** 2.09)
        mx_fm = ef if ef >= em else em
        dig5 = 0.10 + 0.78 * (mx_fm ** 1.65)
        dig_def = 0.65

        gm_fl = 1.0 + 0.95 * ef
        sal0 = _sal_base_for_kind(dig0, gm_fl, 1.0)
        sal1 = _sal_base_for_kind(dig1, gm_fl, 1.0)
        sal2 = _sal_base_for_kind(dig2, 1.0, 1.0)
        sal3 = _sal_base_for_kind(dig3, 1.0 + 2.15 * ec, 1.0)
        sal4 = _sal_base_for_kind(dig4, 1.0 + 1.30 * em, 1.0)
        sal5 = _sal_base_for_kind(dig5, 1.0, 0.25)
        sal_def = _sal_base_for_kind(dig_def, 1.0, 1.0)

        gx0 = int((bx - max_vis) * inv_c)
        gx1 = int((bx + max_vis) * inv_c)
        gy0 = int((by - max_vis) * inv_c)
        gy1 = int((by + max_vis) * inv_c)
        if gx0 < 0:
            gx0 = 0
        if gx1 > max_gx:
            gx1 = max_gx
        if gy0 < 0:
            gy0 = 0
        if gy1 > max_gy:
            gy1 = max_gy

        best_eff_d2 = 1e30
        if use_food_csr:
            for gx in range(gx0, gx1 + 1):
                dx_c = 0.0
                if gx > 0:
                    x_lo = float(gx) * cell_size
                    if bx < x_lo:
                        dx_c = x_lo - bx
                if gx < max_gx:
                    x_hi = float(gx + 1) * cell_size
                    if bx > x_hi:
                        dx_c = bx - x_hi
                dx_c2 = dx_c * dx_c
                if dx_c2 > max_vis_sq:
                    continue
                col_off = gx * gh
                for gy in range(gy0, gy1 + 1):
                    dy_c = 0.0
                    if gy > 0:
                        y_lo = float(gy) * cell_size
                        if by < y_lo:
                            dy_c = y_lo - by
                    if gy < max_gy:
                        y_hi = float(gy + 1) * cell_size
                        if by > y_hi:
                            dy_c = by - y_hi
                    if dx_c2 + dy_c * dy_c > max_vis_sq:
                        continue
                    cell_id = col_off + gy
                    c_start = int(f_csr_offsets[cell_id])
                    c_end = int(f_csr_offsets[cell_id + 1])
                    for k in range(c_start, c_end):
                        dfx = float(f_csr_x[k]) - bx
                        dfy = float(f_csr_y[k]) - by
                        d2 = dfx * dfx + dfy * dfy
                        if d2 > max_vis_sq:
                            continue
                        fk_code = int(f_csr_kind[k])
                        if fk_code == 0:
                            item_vis = vis_flora
                            item_vis_sq = vis_flora_sq
                            eff_assim = dig0
                            sal_b = sal0
                        elif fk_code == 1:
                            item_vis = vis_flora
                            item_vis_sq = vis_flora_sq
                            eff_assim = dig1
                            sal_b = sal1
                        elif fk_code == 2:
                            item_vis = vis
                            item_vis_sq = vis_sq
                            eff_assim = dig2
                            sal_b = sal2
                        elif fk_code == 3:
                            item_vis = vis_carc
                            item_vis_sq = vis_carc_sq
                            eff_assim = dig3
                            sal_b = sal3
                        elif fk_code == 4:
                            item_vis = vis_fung
                            item_vis_sq = vis_fung_sq
                            eff_assim = dig4
                            sal_b = sal4
                        elif fk_code == 5:
                            item_vis = vis
                            item_vis_sq = vis_sq
                            eff_assim = dig5
                            sal_b = sal5
                        else:
                            item_vis = vis
                            item_vis_sq = vis_sq
                            eff_assim = dig_def
                            sal_b = sal_def
                        if d2 <= item_vis_sq:
                            nutr = float(f_csr_energy[k])
                            is_unripe = fk_code == 2 and nutr < 0.60
                            if d2 <= 484.0:
                                eff_d2 = d2 * 0.25
                                if eff_d2 < best_eff_d2:
                                    if is_unripe:
                                        sf = (nutr - 0.25) / 0.35
                                        if sf < 0.0:
                                            sf = 0.0
                                        ua = eff_assim * (0.28 + 0.72 * sf)
                                        uc = 0.22 + 0.16 * sf
                                        eff_assim = ua if ua < uc else uc
                                    best_eff_d2 = eff_d2
                                    best_d2 = d2
                                    best_f = int(f_csr_idx[k])
                                    best_dfx = dfx
                                    best_dfy = dfy
                                    best_assim = eff_assim
                                    best_nutr = nutr
                                    best_vis = item_vis
                                    best_fk = fk_code
                            else:
                                nutr_c = 2.0 if nutr > 2.0 else (0.0 if nutr < 0.0 else nutr)
                                sal = sal_b * (0.70 + 0.30 * nutr_c)
                                sf = 0.0
                                if is_unripe:
                                    sf = (nutr - 0.25) / 0.35
                                    if sf < 0.0:
                                        sf = 0.0
                                    sal *= 0.35 + 0.65 * sf
                                sal_sq = sal * sal + 1e-12
                                if d2 < best_eff_d2 * sal_sq:
                                    if is_unripe:
                                        ua = eff_assim * (0.28 + 0.72 * sf)
                                        uc = 0.22 + 0.16 * sf
                                        eff_assim = ua if ua < uc else uc
                                    best_eff_d2 = d2 / sal_sq
                                    best_d2 = d2
                                    best_f = int(f_csr_idx[k])
                                    best_dfx = dfx
                                    best_dfy = dfy
                                    best_assim = eff_assim
                                    best_nutr = nutr
                                    best_vis = item_vis
                                    best_fk = fk_code
        else:
            for gx in range(gx0, gx1 + 1):
                dx_c = 0.0
                if gx > 0:
                    x_lo = float(gx) * cell_size
                    if bx < x_lo:
                        dx_c = x_lo - bx
                if gx < max_gx:
                    x_hi = float(gx + 1) * cell_size
                    if bx > x_hi:
                        dx_c = bx - x_hi
                dx_c2 = dx_c * dx_c
                if dx_c2 > max_vis_sq:
                    continue
                col_off = gx * gh
                for gy in range(gy0, gy1 + 1):
                    dy_c = 0.0
                    if gy > 0:
                        y_lo = float(gy) * cell_size
                        if by < y_lo:
                            dy_c = y_lo - by
                    if gy < max_gy:
                        y_hi = float(gy + 1) * cell_size
                        if by > y_hi:
                            dy_c = by - y_hi
                    if dx_c2 + dy_c * dy_c > max_vis_sq:
                        continue
                    f_idx = f_head[col_off + gy]
                    while f_idx != -1:
                        dfx = float(food_xs[f_idx]) - bx
                        dfy = float(food_ys[f_idx]) - by
                        d2 = dfx * dfx + dfy * dfy
                        if d2 <= max_vis_sq:
                            fk_code = int(food_kinds[f_idx])
                            if fk_code == 0:
                                item_vis = vis_flora
                                item_vis_sq = vis_flora_sq
                                eff_assim = dig0
                                sal_b = sal0
                            elif fk_code == 1:
                                item_vis = vis_flora
                                item_vis_sq = vis_flora_sq
                                eff_assim = dig1
                                sal_b = sal1
                            elif fk_code == 2:
                                item_vis = vis
                                item_vis_sq = vis_sq
                                eff_assim = dig2
                                sal_b = sal2
                            elif fk_code == 3:
                                item_vis = vis_carc
                                item_vis_sq = vis_carc_sq
                                eff_assim = dig3
                                sal_b = sal3
                            elif fk_code == 4:
                                item_vis = vis_fung
                                item_vis_sq = vis_fung_sq
                                eff_assim = dig4
                                sal_b = sal4
                            elif fk_code == 5:
                                item_vis = vis
                                item_vis_sq = vis_sq
                                eff_assim = dig5
                                sal_b = sal5
                            else:
                                item_vis = vis
                                item_vis_sq = vis_sq
                                eff_assim = dig_def
                                sal_b = sal_def
                            if d2 <= item_vis_sq:
                                nutr = float(food_energies[f_idx])
                                is_unripe = fk_code == 2 and nutr < 0.60
                                if d2 <= 484.0:
                                    eff_d2 = d2 * 0.25
                                    if eff_d2 < best_eff_d2:
                                        if is_unripe:
                                            sf = (nutr - 0.25) / 0.35
                                            if sf < 0.0:
                                                sf = 0.0
                                            ua = eff_assim * (0.28 + 0.72 * sf)
                                            uc = 0.22 + 0.16 * sf
                                            eff_assim = ua if ua < uc else uc
                                        best_eff_d2 = eff_d2
                                        best_d2 = d2
                                        best_f = f_idx
                                        best_dfx = dfx
                                        best_dfy = dfy
                                        best_assim = eff_assim
                                        best_nutr = nutr
                                        best_vis = item_vis
                                        best_fk = fk_code
                                else:
                                    nutr_c = 2.0 if nutr > 2.0 else (0.0 if nutr < 0.0 else nutr)
                                    sal = sal_b * (0.70 + 0.30 * nutr_c)
                                    sf = 0.0
                                    if is_unripe:
                                        sf = (nutr - 0.25) / 0.35
                                        if sf < 0.0:
                                            sf = 0.0
                                        sal *= 0.35 + 0.65 * sf
                                    sal_sq = sal * sal + 1e-12
                                    if d2 < best_eff_d2 * sal_sq:
                                        if is_unripe:
                                            ua = eff_assim * (0.28 + 0.72 * sf)
                                            uc = 0.22 + 0.16 * sf
                                            eff_assim = ua if ua < uc else uc
                                        best_eff_d2 = d2 / sal_sq
                                        best_d2 = d2
                                        best_f = f_idx
                                        best_dfx = dfx
                                        best_dfy = dfy
                                        best_assim = eff_assim
                                        best_nutr = nutr
                                        best_vis = item_vis
                                        best_fk = fk_code
                        f_idx = f_next[f_idx]

    out_nearest_food[i] = best_f
    if best_f != -1:
        if best_d2 > 1e-8:
            dist = math.sqrt(best_d2)
            inv_d = 1.0 / dist
            fx_w = best_dfx * inv_d
            fy_w = best_dfy * inv_d
            prox = 1.0 - dist / best_vis
            if prox < 0.0:
                prox = 0.0
            bypass_los = (best_fk == 3 and ec >= 0.35) or (best_fk == 4 and em >= 0.35 and best_d2 <= 44100.0)
            if n_rocks > 0 and not bypass_los:
                occluded = False
                for t_idx in range(5):
                    tf = 0.15 if t_idx == 0 else (0.325 if t_idx == 1 else (0.50 if t_idx == 2 else (0.675 if t_idx == 3 else 0.85)))
                    mx = bx + best_dfx * tf
                    my = by + best_dfy * tf
                    if has_rock_grid:
                        mgx = int(mx * rock_inv_cell)
                        mgy = int(my * rock_inv_cell)
                        if 0 <= mgx < rock_gw and 0 <= mgy < rock_gh:
                            mcell = mgx * rock_gh + mgy
                            for k in range(rock_offsets[mcell], rock_offsets[mcell + 1]):
                                r_idx = rock_indices[k]
                                _, _, rd2 = _capsule_closest_d2(
                                    mx, my, rock_x1[r_idx], rock_y1[r_idx], rock_dx[r_idx], rock_dy[r_idx], rock_inv_l2[r_idx]
                                )
                                thr = float(rock_r[r_idx]) + 4.0
                                if rd2 < thr * thr:
                                    occluded = True
                                    break
                    else:
                        for r_idx in range(n_rocks):
                            rx1 = float(rock_x1[r_idx])
                            ry1 = float(rock_y1[r_idx])
                            rdx = float(rock_dx[r_idx])
                            rdy = float(rock_dy[r_idx])
                            thr = float(rock_r[r_idx]) + 4.0
                            if rdx >= 0.0:
                                if mx < rx1 - thr or mx > rx1 + rdx + thr:
                                    continue
                            else:
                                if mx < rx1 + rdx - thr or mx > rx1 + thr:
                                    continue
                            if rdy >= 0.0:
                                if my < ry1 - thr or my > ry1 + rdy + thr:
                                    continue
                            else:
                                if my < ry1 + rdy - thr or my > ry1 + thr:
                                    continue
                            _, _, rd2 = _capsule_closest_d2(
                                mx, my, rx1, ry1, rdx, rdy, rock_inv_l2[r_idx]
                            )
                            if rd2 < thr * thr:
                                occluded = True
                                break
                    if occluded:
                        break
                if occluded:
                    prox *= 0.25
        else:
            fx_w = 0.0
            fy_w = 0.0
            prox = 1.0

        obs_out[i, 0] = np.float32(cos_th * fx_w + sin_th * fy_w)
        obs_out[i, 1] = np.float32(-sin_th * fx_w + cos_th * fy_w)
        obs_out[i, 2] = np.float32(prox)
        sd = (best_assim - 0.40) / 0.40
        obs_out[i, 21] = np.float32(-1.0 if sd < -1.0 else (1.0 if sd > 1.0 else sd))
        v26 = best_nutr * 0.5
        obs_out[i, 26] = np.float32(0.0 if v26 < 0.0 else (1.0 if v26 > 1.0 else v26))

        # Ch 37: Nearest food residual toxicity scaled by chemo_gain in [0, 1] (non-aliased: clean/absent=0, toxic>0)
        tc_f = float(food_toxin_conc[best_f])
        pal_f = float(food_palatability[best_f])
        if tc_f > 0.0:
            c_eff = tc_f * (1.0 - 0.85 * (0.0 if pal_f < 0.0 else (1.0 if pal_f > 1.0 else pal_f)))
            mt = _detox_match_4d_scalar(
                float(detox_vec[i, 0]), float(detox_vec[i, 1]), float(detox_vec[i, 2]), float(detox_vec[i, 3]),
                float(g_detox[i]),
                float(food_toxin_vec[best_f, 0]), float(food_toxin_vec[best_f, 1]),
                float(food_toxin_vec[best_f, 2]), float(food_toxin_vec[best_f, 3]),
            )
            res_tox = c_eff * (1.0 - mt)
        else:
            res_tox = 0.0
        v37 = math.tanh(res_tox * 2.0 * chemo_gain) if res_tox > 0.0 else 0.0
        obs_out[i, 37] = np.float32(0.0 if v37 < 0.0 else (1.0 if v37 > 1.0 else v37))
    else:
        obs_out[i, 0] = np.float32(0.0)
        obs_out[i, 1] = np.float32(0.0)
        obs_out[i, 2] = np.float32(0.0)
        obs_out[i, 21] = np.float32(0.0)
        obs_out[i, 26] = np.float32(0.0)
        obs_out[i, 37] = np.float32(0.0)

    # ---- B. Nearest peer (Ch 3, 4, 5, 6, 7, 19, 27, 28 FIXED, 39) & optional nearest unbonded peer ----
    best_p = -1
    best_pd2 = vis_sq + 1.0
    best_dpx = 0.0
    best_dpy = 0.0
    local_count = 0
    best_u = -1
    best_ud2 = vis_sq + 1.0
    deg_i_b = 0
    if track_unbonded:
        max_b_cols = bond_peer.shape[1]
        deg_i_b = int(bond_degrees[i])
        if deg_i_b < 0:
            deg_i_b = 0
        elif deg_i_b > max_b_cols:
            deg_i_b = max_b_cols

    if n_blobs > 1 and has_grid:
        gx0 = int((bx - vis) * inv_c)
        gx1 = int((bx + vis) * inv_c)
        gy0 = int((by - vis) * inv_c)
        gy1 = int((by + vis) * inv_c)
        if gx0 < 0:
            gx0 = 0
        if gx1 > max_gx:
            gx1 = max_gx
        if gy0 < 0:
            gy0 = 0
        if gy1 > max_gy:
            gy1 = max_gy

        if use_blob_csr:
            for gx in range(gx0, gx1 + 1):
                dx_c = 0.0
                if gx > 0:
                    x_lo = float(gx) * cell_size
                    if bx < x_lo:
                        dx_c = x_lo - bx
                if gx < max_gx:
                    x_hi = float(gx + 1) * cell_size
                    if bx > x_hi:
                        dx_c = bx - x_hi
                dx_c2 = dx_c * dx_c
                if dx_c2 > vis_sq:
                    continue
                col_off = gx * gh
                for gy in range(gy0, gy1 + 1):
                    dy_c = 0.0
                    if gy > 0:
                        y_lo = float(gy) * cell_size
                        if by < y_lo:
                            dy_c = y_lo - by
                    if gy < max_gy:
                        y_hi = float(gy + 1) * cell_size
                        if by > y_hi:
                            dy_c = by - y_hi
                    if dx_c2 + dy_c * dy_c > vis_sq:
                        continue
                    cell_id = col_off + gy
                    c_start = int(b_csr_offsets[cell_id])
                    c_end = int(b_csr_offsets[cell_id + 1])
                    for k in range(c_start, c_end):
                        p_idx = int(b_csr_idx[k])
                        if p_idx != i:
                            dpx = float(b_csr_x[k]) - bx
                            dpy = float(b_csr_y[k]) - by
                            d2 = dpx * dpx + dpy * dpy
                            if d2 <= vis_sq:
                                local_count += 1
                                if d2 < best_pd2:
                                    best_pd2 = d2
                                    best_p = p_idx
                                    best_dpx = dpx
                                    best_dpy = dpy
                                if track_unbonded and d2 < best_ud2:
                                    is_bnd_p = False
                                    for s_b in range(deg_i_b):
                                        if int(bond_peer[i, s_b]) == p_idx:
                                            is_bnd_p = True
                                            break
                                    if not is_bnd_p:
                                        best_ud2 = d2
                                        best_u = p_idx
        else:
            for gx in range(gx0, gx1 + 1):
                dx_c = 0.0
                if gx > 0:
                    x_lo = float(gx) * cell_size
                    if bx < x_lo:
                        dx_c = x_lo - bx
                if gx < max_gx:
                    x_hi = float(gx + 1) * cell_size
                    if bx > x_hi:
                        dx_c = bx - x_hi
                dx_c2 = dx_c * dx_c
                if dx_c2 > vis_sq:
                    continue
                col_off = gx * gh
                for gy in range(gy0, gy1 + 1):
                    dy_c = 0.0
                    if gy > 0:
                        y_lo = float(gy) * cell_size
                        if by < y_lo:
                            dy_c = y_lo - by
                    if gy < max_gy:
                        y_hi = float(gy + 1) * cell_size
                        if by > y_hi:
                            dy_c = by - y_hi
                    if dx_c2 + dy_c * dy_c > vis_sq:
                        continue
                    p_idx = b_head[col_off + gy]
                    while p_idx != -1:
                        if p_idx != i:
                            dpx = float(xs[p_idx]) - bx
                            dpy = float(ys[p_idx]) - by
                            d2 = dpx * dpx + dpy * dpy
                            if d2 <= vis_sq:
                                local_count += 1
                                if d2 < best_pd2:
                                    best_pd2 = d2
                                    best_p = p_idx
                                    best_dpx = dpx
                                    best_dpy = dpy
                                if track_unbonded and d2 < best_ud2:
                                    is_bnd_p = False
                                    for s_b in range(deg_i_b):
                                        if int(bond_peer[i, s_b]) == p_idx:
                                            is_bnd_p = True
                                            break
                                    if not is_bnd_p:
                                        best_ud2 = d2
                                        best_u = p_idx
                        p_idx = b_next[p_idx]

    if track_unbonded:
        if best_u != -1 and best_ud2 <= vis_sq:
            out_nearest_unbonded[i] = best_u
            out_nearest_unbonded_dist[i] = np.float32(math.sqrt(best_ud2))
        else:
            out_nearest_unbonded[i] = -1
            out_nearest_unbonded_dist[i] = np.float32(999999.0)

    out_peer_counts[i] = local_count
    v27 = float(local_count) * 0.2
    obs_out[i, 27] = np.float32(1.0 if v27 > 1.0 else v27)

    if best_p != -1 and best_pd2 <= vis_sq:
        pdist = math.sqrt(best_pd2)
        out_nearest_peer[i] = best_p
        out_nearest_peer_dist[i] = np.float32(pdist)
        if pdist > 1e-4:
            inv_pd = 1.0 / pdist
            px_w = best_dpx * inv_pd
            py_w = best_dpy * inv_pd
            obs_out[i, 3] = np.float32(cos_th * px_w + sin_th * py_w)
            obs_out[i, 4] = np.float32(-sin_th * px_w + cos_th * py_w)
        else:
            obs_out[i, 3] = np.float32(0.0)
            obs_out[i, 4] = np.float32(0.0)
        pprox = 1.0 - pdist / vis
        if pprox < 0.0:
            pprox = 0.0
        obs_out[i, 5] = np.float32(pprox)
        p_max_e = 20.0 + 80.0 * float(gene_sizes[best_p])
        psat = float(energies[best_p]) / (p_max_e if p_max_e > 1.0 else 1.0)
        obs_out[i, 6] = np.float32(0.0 if psat < 0.0 else (1.0 if psat > 1.0 else psat))

        # Ch 7: Kinship
        dhue = abs(float(gene_hues[i]) - float(gene_hues[best_p])) % 360.0
        if dhue > 180.0:
            dhue = 360.0 - dhue
        df_e = ef - float(enz_flora[best_p])
        dc_e = ec - float(enz_carrion[best_p])
        dm_e = em - float(enz_fungus[best_p])
        dist_genes = (
            dhue / 180.0
            + abs(float(gene_speeds[i]) - float(gene_speeds[best_p])) / 1.3
            + abs(float(gene_senses[i]) - float(gene_senses[best_p])) / 1.3
            + abs(float(gene_sizes[i]) - float(gene_sizes[best_p])) / 0.95
            + 1.2 * math.sqrt(df_e * df_e + dc_e * dc_e + dm_e * dm_e)
        )
        obs_out[i, 7] = np.float32(2.0 * math.exp(-dist_genes) - 1.0)
        obs_out[i, 19] = np.float32(float(signals[best_p]) * pprox)

        # Ch 28 (FIXED): jaw + armor + logarithmic colony refuge
        self_cp = _effective_combat_power(
            float(gene_sizes[i]), float(energies[i]), ec, float(g_armor[i]), int(colony_sizes[i])
        )
        peer_cp = _effective_combat_power(
            float(gene_sizes[best_p]), float(energies[best_p]), float(enz_carrion[best_p]),
            float(g_armor[best_p]), int(colony_sizes[best_p]),
        )
        obs_out[i, 28] = np.float32(math.tanh((peer_cp - self_cp) / (self_cp if self_cp > 0.25 else 0.25)))

        # Ch 39: Hamilton-Zuk peer health cue (1 - 1.2 * peer_inf_load) * 2 - 1
        hz = (1.0 - 1.2 * float(inf_load[best_p])) * 2.0 - 1.0
        obs_out[i, 39] = np.float32(-1.0 if hz < -1.0 else (1.0 if hz > 1.0 else hz))
    else:
        out_nearest_peer[i] = -1
        out_nearest_peer_dist[i] = np.float32(999999.0)
        obs_out[i, 3] = np.float32(0.0)
        obs_out[i, 4] = np.float32(0.0)
        obs_out[i, 5] = np.float32(0.0)
        obs_out[i, 6] = np.float32(0.0)
        obs_out[i, 7] = np.float32(0.0)
        obs_out[i, 19] = np.float32(0.0)
        obs_out[i, 28] = np.float32(0.0)
        obs_out[i, 39] = np.float32(0.0)

    # ---- C. Internal physiological & spatial memory channels (Ch 8,9,10,14,15,20,25,29,30,31,32,38,45,46,47) ----
    sz_i = float(gene_sizes[i])
    sz_scale = sz_i if sz_i >= 0.65 else 0.65
    sat8 = (float(foods_today[i]) * inv_repro) / sz_scale
    obs_out[i, 8] = np.float32(1.5 if sat8 > 1.5 else (0.0 if sat8 < 0.0 else sat8))
    v9 = (float(energies[i]) / (20.0 + 80.0 * sz_i)) * 2.0 - 1.0
    obs_out[i, 9] = np.float32(-1.0 if v9 < -1.0 else (1.0 if v9 > 1.0 else v9))
    obs_out[i, 10] = tod_f32

    ms = float(mem_strengths[i])
    if ms > 0.02:
        dmx = float(mem_xs[i]) - bx
        dmy = float(mem_ys[i]) - by
        dm_dist = math.hypot(dmx, dmy)
        if dm_dist > 1e-4:
            inv_dm = ms / dm_dist
            rmx = dmx * inv_dm
            rmy = dmy * inv_dm
            obs_out[i, 14] = np.float32(cos_th * rmx + sin_th * rmy)
            obs_out[i, 15] = np.float32(-sin_th * rmx + cos_th * rmy)
        else:
            obs_out[i, 14] = np.float32(0.0)
            obs_out[i, 15] = np.float32(0.0)
    else:
        obs_out[i, 14] = np.float32(0.0)
        obs_out[i, 15] = np.float32(0.0)

    obs_out[i, 20] = signals[i]
    v25 = float(surplus_foods[i]) / 1.5
    obs_out[i, 25] = np.float32(0.0 if v25 < 0.0 else (1.0 if v25 > 1.0 else v25))
    obs_out[i, 29] = np.float32(2.0 * ef - 1.0)
    bal30 = ec - em
    obs_out[i, 30] = np.float32(-1.0 if bal30 < -1.0 else (1.0 if bal30 > 1.0 else bal30))
    v31 = (1.0 if in_swamps[i] else 0.0) - (0.6 if cooldown_active[i] else 0.0)
    obs_out[i, 31] = np.float32(-1.0 if v31 < -1.0 else (1.0 if v31 > 1.0 else v31))

    # Ch 32: Body mineral ratio
    mm_cap = float(max_minerals[i])
    m_ratio = float(minerals[i]) / (mm_cap if mm_cap > 1e-6 else 1e-6)
    v32 = m_ratio * 2.0 - 1.0
    obs_out[i, 32] = np.float32(-1.0 if v32 < -1.0 else (1.0 if v32 > 1.0 else v32))

    # Ch 38: Own infection load
    v38 = float(inf_load[i]) * 2.0 - 1.0
    obs_out[i, 38] = np.float32(-1.0 if v38 < -1.0 else (1.0 if v38 > 1.0 else v38))

    # Ch 45 (Non-aliased): -1.0=Torpor, -0.4=Juvenile, +0.15=Adult, +0.8=Elder
    if is_torpor[i]:
        obs_out[i, 45] = np.float32(-1.0)
    else:
        stg = int(life_stage[i])
        if stg == 0:
            obs_out[i, 45] = np.float32(-0.4)
        elif stg == 2:
            obs_out[i, 45] = np.float32(0.8)
        else:
            obs_out[i, 45] = np.float32(0.15)

    # Ch 46: Colony bond degree, Ch 47: Intercellular morphogen u_0
    v46 = (float(bond_degrees[i]) * 0.25) * 2.0 - 1.0
    obs_out[i, 46] = np.float32(-1.0 if v46 < -1.0 else (1.0 if v46 > 1.0 else v46))
    u0 = float(morphogen_u0[i])
    obs_out[i, 47] = np.float32(-1.0 if u0 < -1.0 else (1.0 if u0 > 1.0 else u0))

    # ---- D. Mechanoreceptive feelers (Ch 16, 17, 18) using exact angle-addition identity ----
    base_flen = np.float32(72.0 * mech_gain)
    inv_rspan = np.float32(1.0) / (base_flen + np.float32(40.0))
    inv_sspan = np.float32(1.0) / (base_flen + np.float32(32.0))
    has_walls = world_w > 0.0 and world_h > 0.0
    ww_m18 = np.float32(world_w - 18.0)
    wh_m18 = np.float32(world_h - 18.0)
    bx_f = np.float32(bx)
    by_f = np.float32(by)

    for f_col in range(3):
        if f_col == 0:
            ca = np.float32(cos_th * _COS_065 + sin_th * _SIN_065)
            sa = np.float32(sin_th * _COS_065 - cos_th * _SIN_065)
        elif f_col == 1:
            ca = cos_f
            sa = sin_f
        else:
            ca = np.float32(cos_th * _COS_065 - sin_th * _SIN_065)
            sa = np.float32(sin_th * _COS_065 + cos_th * _SIN_065)
        min_rd = np.float32(1e9)
        hit_r = False
        max_wu = np.float32(0.0)
        for p_idx in range(3):
            sf = np.float32(0.33) if p_idx == 0 else (np.float32(0.67) if p_idx == 1 else np.float32(1.0))
            rlen = base_flen * sf
            px = bx_f + ca * rlen
            py = by_f + sa * rlen
            if has_walls:
                if px < np.float32(18.0) or px > ww_m18 or py < np.float32(18.0) or py > wh_m18:
                    wu = np.float32(0.50) + np.float32(0.50) * ((np.float32(1.0) - sf) * np.float32(1.0 / 0.67))
                    if wu > np.float32(1.0):
                        wu = np.float32(1.0)
                    elif wu < np.float32(0.50):
                        wu = np.float32(0.50)
                    if wu > max_wu:
                        max_wu = wu
            if n_rocks > 0:
                if has_rock_grid:
                    pgx = int(px * rock_inv_cell)
                    pgy = int(py * rock_inv_cell)
                    if 0 <= pgx < rock_gw and 0 <= pgy < rock_gh:
                        pcell = pgx * rock_gh + pgy
                        for k in range(rock_offsets[pcell], rock_offsets[pcell + 1]):
                            r_idx = rock_indices[k]
                            _, _, d2 = _capsule_closest_d2(
                                px, py, rock_x1[r_idx], rock_y1[r_idx], rock_dx[r_idx], rock_dy[r_idx], rock_inv_l2[r_idx]
                            )
                            if d2 < rock_feeler_r2[r_idx]:
                                hit_r = True
                                dr = rlen + np.float32(math.sqrt(d2)) - rock_r[r_idx]
                                if dr < min_rd:
                                    min_rd = dr
                else:
                    for r_idx in range(n_rocks):
                        rx1 = rock_x1[r_idx]
                        ry1 = rock_y1[r_idx]
                        rdx = rock_dx[r_idx]
                        rdy = rock_dy[r_idx]
                        r_pad = rock_r[r_idx] + np.float32(56.0)
                        if rock_feeler_r2[r_idx] > r_pad * r_pad:
                            r_pad = np.float32(math.sqrt(rock_feeler_r2[r_idx]))
                        if rdx >= np.float32(0.0):
                            if px < rx1 - r_pad or px > rx1 + rdx + r_pad:
                                continue
                        else:
                            if px < rx1 + rdx - r_pad or px > rx1 + r_pad:
                                continue
                        if rdy >= np.float32(0.0):
                            if py < ry1 - r_pad or py > ry1 + rdy + r_pad:
                                continue
                        else:
                            if py < ry1 + rdy - r_pad or py > ry1 + r_pad:
                                continue
                        _, _, d2 = _capsule_closest_d2(
                            px, py, rx1, ry1, rdx, rdy, rock_inv_l2[r_idx]
                        )
                        if d2 < rock_feeler_r2[r_idx]:
                            hit_r = True
                            dr = rlen + np.float32(math.sqrt(d2)) - rock_r[r_idx]
                            if dr < min_rd:
                                min_rd = dr
        if hit_r or max_wu > np.float32(0.0):
            rval = np.float32(0.0)
            if hit_r:
                v = np.float32(1.0) - (min_rd - np.float32(16.0)) * inv_rspan
                rval = np.float32(0.15) if v < np.float32(0.15) else (np.float32(1.0) if v > np.float32(1.0) else v)
            obs_out[i, 16 + f_col] = rval if rval >= max_wu else max_wu
        elif n_swamps > 0:
            min_sd = np.float32(1e9)
            hit_s = False
            for p_idx in range(3):
                sf = np.float32(0.33) if p_idx == 0 else (np.float32(0.67) if p_idx == 1 else np.float32(1.0))
                rlen = base_flen * sf
                px = bx_f + ca * rlen
                py = by_f + sa * rlen
                if has_swamp_grid:
                    sgx = int(px * swamp_inv_cell)
                    sgy = int(py * swamp_inv_cell)
                    if 0 <= sgx < swamp_gw and 0 <= sgy < swamp_gh:
                        scell = sgx * swamp_gh + sgy
                        for k in range(swamp_offsets[scell], swamp_offsets[scell + 1]):
                            s_idx = swamp_indices[k]
                            _, _, d2 = _capsule_closest_d2(
                                px, py, swamp_x1[s_idx], swamp_y1[s_idx], swamp_dx[s_idx], swamp_dy[s_idx], swamp_inv_l2[s_idx]
                            )
                            if d2 < swamp_feeler_r2[s_idx]:
                                hit_s = True
                                ds = rlen + np.float32(math.sqrt(d2)) - swamp_r[s_idx]
                                if ds < min_sd:
                                    min_sd = ds
                else:
                    for s_idx in range(n_swamps):
                        sx1 = swamp_x1[s_idx]
                        sy1 = swamp_y1[s_idx]
                        sdx = swamp_dx[s_idx]
                        sdy = swamp_dy[s_idx]
                        s_pad = swamp_r[s_idx] + np.float32(48.0)
                        if swamp_feeler_r2[s_idx] > s_pad * s_pad:
                            s_pad = np.float32(math.sqrt(swamp_feeler_r2[s_idx]))
                        if sdx >= np.float32(0.0):
                            if px < sx1 - s_pad or px > sx1 + sdx + s_pad:
                                continue
                        else:
                            if px < sx1 + sdx - s_pad or px > sx1 + s_pad:
                                continue
                        if sdy >= np.float32(0.0):
                            if py < sy1 - s_pad or py > sy1 + sdy + s_pad:
                                continue
                        else:
                            if py < sy1 + sdy - s_pad or py > sy1 + s_pad:
                                continue
                        _, _, d2 = _capsule_closest_d2(
                            px, py, sx1, sy1, sdx, sdy, swamp_inv_l2[s_idx]
                        )
                        if d2 < swamp_feeler_r2[s_idx]:
                            hit_s = True
                            ds = rlen + np.float32(math.sqrt(d2)) - swamp_r[s_idx]
                            if ds < min_sd:
                                min_sd = ds
            if hit_s:
                vs = np.float32(1.0) - (min_sd - np.float32(16.0)) * inv_sspan
                vs = np.float32(0.15) if vs < np.float32(0.15) else (np.float32(0.85) if vs > np.float32(0.85) else vs)
                obs_out[i, 16 + f_col] = -vs
            else:
                obs_out[i, 16 + f_col] = np.float32(0.0)
        else:
            obs_out[i, 16 + f_col] = np.float32(0.0)

    # ---- E. Single-Pass Bilinear Soil, Mineral, Climate & Pheromone Sampling ----
    # (Ch 11, 12, 13, 22, 23, 24, 33, 34, 35, 36, 40, 41, 42, 43, 44)
    H = soil_perc_field.shape[0]
    W = soil_perc_field.shape[1]
    if H > 0 and W > 0 and tile_size > 0.0:
        inv_ts = 1.0 / tile_size
        gx_f = bx * inv_ts - 0.5
        gy_f = by * inv_ts - 0.5
        if gx_f < 0.0:
            gx_f = 0.0
        elif gx_f > float(W) - 1.001:
            gx_f = float(W) - 1.001
        if gy_f < 0.0:
            gy_f = 0.0
        elif gy_f > float(H) - 1.001:
            gy_f = float(H) - 1.001
        x0 = int(gx_f)
        y0 = int(gy_f)
        x1 = x0 + 1 if x0 < W - 1 else x0
        y1 = y0 + 1 if y0 < H - 1 else y0
        tx = gx_f - x0
        ty = gy_f - y0
        w00 = (1.0 - tx) * (1.0 - ty)
        w10 = tx * (1.0 - ty)
        w01 = (1.0 - tx) * ty
        w11 = tx * ty

        # Ch 11, 12, 13: Soil fertility gradient & saturation
        sgx = w00 * soil_grad_x[y0, x0] + w10 * soil_grad_x[y0, x1] + w01 * soil_grad_x[y1, x0] + w11 * soil_grad_x[y1, x1]
        sgy = w00 * soil_grad_y[y0, x0] + w10 * soil_grad_y[y0, x1] + w01 * soil_grad_y[y1, x0] + w11 * soil_grad_y[y1, x1]
        e_dx = math.tanh(grad_gain * chemo_gain * (cos_th * sgx + sin_th * sgy))
        e_dy = math.tanh(grad_gain * chemo_gain * (-sin_th * sgx + cos_th * sgy))
        obs_out[i, 11] = np.float32(-1.0 if e_dx < -1.0 else (1.0 if e_dx > 1.0 else e_dx))
        obs_out[i, 12] = np.float32(-1.0 if e_dy < -1.0 else (1.0 if e_dy > 1.0 else e_dy))
        p_val = w00 * soil_perc_field[y0, x0] + w10 * soil_perc_field[y0, x1] + w01 * soil_perc_field[y1, x0] + w11 * soil_perc_field[y1, x1]
        k_val = w00 * soil_K[y0, x0] + w10 * soil_K[y0, x1] + w01 * soil_K[y1, x0] + w11 * soil_K[y1, x1]
        fert = p_val / (k_val if k_val > 0.1 else 0.1)
        obs_out[i, 13] = np.float32(0.0 if fert < 0.0 else (1.0 if fert > 1.0 else fert))

        # Ch 22, 23, 24: Detritus chemotaxis & humus/fouling balance
        dgx = w00 * soil_det_grad_x[y0, x0] + w10 * soil_det_grad_x[y0, x1] + w01 * soil_det_grad_x[y1, x0] + w11 * soil_det_grad_x[y1, x1]
        dgy = w00 * soil_det_grad_y[y0, x0] + w10 * soil_det_grad_y[y0, x1] + w01 * soil_det_grad_y[y1, x0] + w11 * soil_det_grad_y[y1, x1]
        de_dx = math.tanh(grad_gain * chemo_gain * (cos_th * dgx + sin_th * dgy))
        de_dy = math.tanh(grad_gain * chemo_gain * (-sin_th * dgx + cos_th * dgy))
        obs_out[i, 22] = np.float32(-1.0 if de_dx < -1.0 else (1.0 if de_dx > 1.0 else de_dx))
        obs_out[i, 23] = np.float32(-1.0 if de_dy < -1.0 else (1.0 if de_dy > 1.0 else de_dy))
        hum_v = w00 * soil_humus[y0, x0] + w10 * soil_humus[y0, x1] + w01 * soil_humus[y1, x0] + w11 * soil_humus[y1, x1]
        det_v = w00 * soil_detritus[y0, x0] + w10 * soil_detritus[y0, x1] + w01 * soil_detritus[y1, x0] + w11 * soil_detritus[y1, x1]
        obs_out[i, 24] = np.float32(math.tanh((hum_v - det_v) * 1.5 * chemo_gain))

        # Ch 33, 34: Inorganic mineral gradient
        mgx = w00 * soil_min_grad_x[y0, x0] + w10 * soil_min_grad_x[y0, x1] + w01 * soil_min_grad_x[y1, x0] + w11 * soil_min_grad_x[y1, x1]
        mgy = w00 * soil_min_grad_y[y0, x0] + w10 * soil_min_grad_y[y0, x1] + w01 * soil_min_grad_y[y1, x0] + w11 * soil_min_grad_y[y1, x1]
        me_dx = math.tanh(grad_gain * chemo_gain * (cos_th * mgx + sin_th * mgy))
        me_dy = math.tanh(grad_gain * chemo_gain * (-sin_th * mgx + cos_th * mgy))
        obs_out[i, 33] = np.float32(-1.0 if me_dx < -1.0 else (1.0 if me_dx > 1.0 else me_dx))
        obs_out[i, 34] = np.float32(-1.0 if me_dy < -1.0 else (1.0 if me_dy > 1.0 else me_dy))

        # Ch 35, 36: Local temperature vs optimum & elevation/UV
        t_loc = w00 * climate_temp[y0, x0] + w10 * climate_temp[y0, x1] + w01 * climate_temp[y1, x0] + w11 * climate_temp[y1, x1]
        sig_i = float(sigma_t[i])
        obs_out[i, 35] = np.float32(math.tanh((t_loc - float(t_opt[i])) / (sig_i if sig_i > 3.0 else 3.0)))
        elev_loc = w00 * climate_elev[y0, x0] + w10 * climate_elev[y0, x1] + w01 * climate_elev[y1, x0] + w11 * climate_elev[y1, x1]
        v36 = elev_loc * 2.0 - 1.0
        obs_out[i, 36] = np.float32(-1.0 if v36 < -1.0 else (1.0 if v36 > 1.0 else v36))

        # Ch 40, 41, 42: Local pheromone concentrations (Ch0, Ch1, Ch2)
        p0 = w00 * soil_pheromones[0, y0, x0] + w10 * soil_pheromones[0, y0, x1] + w01 * soil_pheromones[0, y1, x0] + w11 * soil_pheromones[0, y1, x1]
        p1 = w00 * soil_pheromones[1, y0, x0] + w10 * soil_pheromones[1, y0, x1] + w01 * soil_pheromones[1, y1, x0] + w11 * soil_pheromones[1, y1, x1]
        p2 = w00 * soil_pheromones[2, y0, x0] + w10 * soil_pheromones[2, y0, x1] + w01 * soil_pheromones[2, y1, x0] + w11 * soil_pheromones[2, y1, x1]
        v40 = math.tanh(p0 * 2.0) * chemo_gain
        v41 = math.tanh(p1 * 2.0) * chemo_gain
        v42 = math.tanh(p2 * 2.0) * chemo_gain
        obs_out[i, 40] = np.float32(0.0 if v40 < 0.0 else (1.0 if v40 > 1.0 else v40))
        obs_out[i, 41] = np.float32(0.0 if v41 < 0.0 else (1.0 if v41 > 1.0 else v41))
        obs_out[i, 42] = np.float32(0.0 if v42 < 0.0 else (1.0 if v42 > 1.0 else v42))

        # Ch 43, 44: Smooth priority-softmax egocentric pheromone gradient (P_0 > P_1 > P_2, zero argmax jitter)
        if use_precomputed_pher_grad:
            pgx_w = w00 * soil_pher_grad_x[y0, x0] + w10 * soil_pher_grad_x[y0, x1] + w01 * soil_pher_grad_x[y1, x0] + w11 * soil_pher_grad_x[y1, x1]
            pgy_w = w00 * soil_pher_grad_y[y0, x0] + w10 * soil_pher_grad_y[y0, x1] + w01 * soil_pher_grad_y[y1, x0] + w11 * soil_pher_grad_y[y1, x1]
        else:
            cx_i = int(bx * inv_ts)
            cy_i = int(by * inv_ts)
            if cx_i < 0:
                cx_i = 0
            elif cx_i >= W:
                cx_i = W - 1
            if cy_i < 0:
                cy_i = 0
            elif cy_i >= H:
                cy_i = H - 1
            xm = cx_i - 1 if cx_i > 0 else 0
            xp = cx_i + 1 if cx_i < W - 1 else W - 1
            ym = cy_i - 1 if cy_i > 0 else 0
            yp = cy_i + 1 if cy_i < H - 1 else H - 1
            sx = 1.0 / (float(xp - xm) * tile_size) if xp > xm else 0.0
            sy = 1.0 / (float(yp - ym) * tile_size) if yp > ym else 0.0
            p0_c = float(soil_pheromones[0, cy_i, cx_i])
            p0_l = float(soil_pheromones[0, cy_i, xm])
            p0_r = float(soil_pheromones[0, cy_i, xp])
            p0_u = float(soil_pheromones[0, ym, cx_i])
            p0_d = float(soil_pheromones[0, yp, cx_i])
            p1_c = float(soil_pheromones[1, cy_i, cx_i])
            p1_l = float(soil_pheromones[1, cy_i, xm])
            p1_r = float(soil_pheromones[1, cy_i, xp])
            p1_u = float(soil_pheromones[1, ym, cx_i])
            p1_d = float(soil_pheromones[1, yp, cx_i])
            p2_c = float(soil_pheromones[2, cy_i, cx_i])
            p2_l = float(soil_pheromones[2, cy_i, xm])
            p2_r = float(soil_pheromones[2, cy_i, xp])
            p2_u = float(soil_pheromones[2, ym, cx_i])
            p2_d = float(soil_pheromones[2, yp, cx_i])
            s0 = 0.5 * p0_c + 0.125 * (p0_l + p0_r + p0_u + p0_d)
            s1 = 0.5 * p1_c + 0.125 * (p1_l + p1_r + p1_u + p1_d)
            s2 = 0.5 * p2_c + 0.125 * (p2_l + p2_r + p2_u + p2_d)
            if s0 <= 1e-7 and s1 <= 1e-7 and s2 <= 1e-7:
                pgx_w = 0.0
                pgy_w = 0.0
            else:
                l0 = 3.0 * s0 + 1.0
                l1 = 3.0 * s1 + 0.5
                l2 = 3.0 * s2
                lm = l0 if l0 >= l1 else l1
                if l2 > lm:
                    lm = l2
                a0 = s0 * math.exp(l0 - lm) if s0 > 1e-7 else 0.0
                a1 = s1 * math.exp(l1 - lm) if s1 > 1e-7 else 0.0
                a2 = s2 * math.exp(l2 - lm) if s2 > 1e-7 else 0.0
                denom_p = a0 + a1 + a2
                if denom_p > 1e-12:
                    inv_es = 1.0 / denom_p
                    sw0 = a0 * inv_es
                    sw1 = a1 * inv_es
                    sw2 = a2 * inv_es
                    pgx_w = (sw0 * (p0_r - p0_l) + sw1 * (p1_r - p1_l) + sw2 * (p2_r - p2_l)) * sx
                    pgy_w = (sw0 * (p0_d - p0_u) + sw1 * (p1_d - p1_u) + sw2 * (p2_d - p2_u)) * sy
                else:
                    pgx_w = 0.0
                    pgy_w = 0.0
        pe_dx = math.tanh(grad_gain * chemo_gain * (cos_th * pgx_w + sin_th * pgy_w))
        pe_dy = math.tanh(grad_gain * chemo_gain * (-sin_th * pgx_w + cos_th * pgy_w))
        obs_out[i, 43] = np.float32(-1.0 if pe_dx < -1.0 else (1.0 if pe_dx > 1.0 else pe_dx))
        obs_out[i, 44] = np.float32(-1.0 if pe_dy < -1.0 else (1.0 if pe_dy > 1.0 else pe_dy))
    else:
        obs_out[i, 11] = np.float32(0.0)
        obs_out[i, 12] = np.float32(0.0)
        obs_out[i, 13] = np.float32(0.0)
        obs_out[i, 22] = np.float32(0.0)
        obs_out[i, 23] = np.float32(0.0)
        obs_out[i, 24] = np.float32(0.0)
        obs_out[i, 33] = np.float32(0.0)
        obs_out[i, 34] = np.float32(0.0)
        obs_out[i, 35] = np.float32(0.0)
        obs_out[i, 36] = np.float32(0.0)
        obs_out[i, 40] = np.float32(0.0)
        obs_out[i, 41] = np.float32(0.0)
        obs_out[i, 42] = np.float32(0.0)
        obs_out[i, 43] = np.float32(0.0)
        obs_out[i, 44] = np.float32(0.0)


@njit(nogil=True, fastmath=True, cache=True)
def _fused_perceive_48_serial(
    n_blobs: int, n_foods: int, obs_out: np.ndarray,
    out_nearest_food: np.ndarray, out_nearest_peer: np.ndarray,
    out_nearest_peer_dist: np.ndarray, out_peer_counts: np.ndarray,
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    energies: np.ndarray, foods_today: np.ndarray, surplus_foods: np.ndarray,
    minerals: np.ndarray, max_minerals: np.ndarray,
    gene_sizes: np.ndarray, gene_speeds: np.ndarray, gene_senses: np.ndarray, gene_hues: np.ndarray,
    signals: np.ndarray, enz_flora: np.ndarray, enz_carrion: np.ndarray, enz_fungus: np.ndarray,
    w_vision: np.ndarray, w_chemo: np.ndarray, w_mechano: np.ndarray,
    detox_vec: np.ndarray, g_detox: np.ndarray, t_opt: np.ndarray, sigma_t: np.ndarray,
    g_armor: np.ndarray, colony_sizes: np.ndarray, bond_degrees: np.ndarray, morphogen_u0: np.ndarray,
    inf_load: np.ndarray, is_torpor: np.ndarray, life_stage: np.ndarray,
    in_swamps: np.ndarray, cooldown_active: np.ndarray,
    mem_xs: np.ndarray, mem_ys: np.ndarray, mem_strengths: np.ndarray, base_visions: np.ndarray,
    daylight_vis_factor: float, inv_repro: float, tod_signal: float,
    b_head: np.ndarray, b_next: np.ndarray, f_head: np.ndarray, f_next: np.ndarray,
    inv_cell: float, gw: int, gh: int,
    food_xs: np.ndarray, food_ys: np.ndarray, food_kinds: np.ndarray, food_energies: np.ndarray,
    food_toxin_vec: np.ndarray, food_toxin_conc: np.ndarray, food_palatability: np.ndarray,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray, rock_feeler_r2: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, has_rock_grid: bool,
    rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray, swamp_feeler_r2: np.ndarray,
    swamp_offsets: np.ndarray, swamp_indices: np.ndarray, has_swamp_grid: bool,
    swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    world_w: float, world_h: float, tile_size: float,
    soil_perc_field: np.ndarray, soil_K: np.ndarray, soil_grad_x: np.ndarray, soil_grad_y: np.ndarray,
    soil_det_grad_x: np.ndarray, soil_det_grad_y: np.ndarray,
    soil_humus: np.ndarray, soil_detritus: np.ndarray,
    soil_min_grad_x: np.ndarray, soil_min_grad_y: np.ndarray,
    soil_pheromones: np.ndarray, soil_pher_grad_x: np.ndarray, soil_pher_grad_y: np.ndarray,
    use_precomputed_pher_grad: bool, climate_temp: np.ndarray, climate_elev: np.ndarray,
    grad_gain: float,
    update_inline_timers: bool, age_ticks: np.ndarray, ticks_since_meal: np.ndarray,
    icd: np.ndarray, ecd: np.ndarray, rcd: np.ndarray, dcd: np.ndarray,
    use_blob_csr: bool, b_csr_offsets: np.ndarray, b_csr_idx: np.ndarray, b_csr_x: np.ndarray, b_csr_y: np.ndarray,
    use_food_csr: bool, f_csr_offsets: np.ndarray, f_csr_idx: np.ndarray,
    f_csr_x: np.ndarray, f_csr_y: np.ndarray, f_csr_kind: np.ndarray, f_csr_energy: np.ndarray,
    apply_vision_gain: bool, epi_sensory_mult: np.ndarray, has_epi_sensory: bool,
    out_nearest_unbonded: np.ndarray, out_nearest_unbonded_dist: np.ndarray,
    bond_peer: np.ndarray, track_unbonded: bool,
) -> None:
    tod_f32 = np.float32(tod_signal)
    for i in range(n_blobs):
        _fused_perceive_48_one(
            i, n_blobs, n_foods, obs_out, out_nearest_food, out_nearest_peer, out_nearest_peer_dist,
            out_peer_counts, xs, ys, headings, energies, foods_today, surplus_foods, minerals, max_minerals,
            gene_sizes, gene_speeds, gene_senses, gene_hues, signals, enz_flora, enz_carrion, enz_fungus,
            w_vision, w_chemo, w_mechano, detox_vec, g_detox, t_opt, sigma_t, g_armor, colony_sizes,
            bond_degrees, morphogen_u0, inf_load, is_torpor, life_stage, in_swamps, cooldown_active,
            mem_xs, mem_ys, mem_strengths, base_visions, daylight_vis_factor, inv_repro, tod_f32,
            b_head, b_next, f_head, f_next, inv_cell, gw, gh,
            food_xs, food_ys, food_kinds, food_energies, food_toxin_vec, food_toxin_conc, food_palatability,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_feeler_r2,
            rock_offsets, rock_indices, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_feeler_r2,
            swamp_offsets, swamp_indices, has_swamp_grid, swamp_inv_cell, swamp_gw, swamp_gh,
            world_w, world_h, tile_size, soil_perc_field, soil_K, soil_grad_x, soil_grad_y,
            soil_det_grad_x, soil_det_grad_y, soil_humus, soil_detritus, soil_min_grad_x, soil_min_grad_y,
            soil_pheromones, soil_pher_grad_x, soil_pher_grad_y, use_precomputed_pher_grad,
            climate_temp, climate_elev, grad_gain,
            update_inline_timers, age_ticks, ticks_since_meal, icd, ecd, rcd, dcd,
            use_blob_csr, b_csr_offsets, b_csr_idx, b_csr_x, b_csr_y,
            use_food_csr, f_csr_offsets, f_csr_idx, f_csr_x, f_csr_y, f_csr_kind, f_csr_energy,
            apply_vision_gain, epi_sensory_mult, has_epi_sensory,
            out_nearest_unbonded, out_nearest_unbonded_dist, bond_peer, track_unbonded,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _fused_perceive_48_parallel(
    n_blobs: int, n_foods: int, obs_out: np.ndarray,
    out_nearest_food: np.ndarray, out_nearest_peer: np.ndarray,
    out_nearest_peer_dist: np.ndarray, out_peer_counts: np.ndarray,
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    energies: np.ndarray, foods_today: np.ndarray, surplus_foods: np.ndarray,
    minerals: np.ndarray, max_minerals: np.ndarray,
    gene_sizes: np.ndarray, gene_speeds: np.ndarray, gene_senses: np.ndarray, gene_hues: np.ndarray,
    signals: np.ndarray, enz_flora: np.ndarray, enz_carrion: np.ndarray, enz_fungus: np.ndarray,
    w_vision: np.ndarray, w_chemo: np.ndarray, w_mechano: np.ndarray,
    detox_vec: np.ndarray, g_detox: np.ndarray, t_opt: np.ndarray, sigma_t: np.ndarray,
    g_armor: np.ndarray, colony_sizes: np.ndarray, bond_degrees: np.ndarray, morphogen_u0: np.ndarray,
    inf_load: np.ndarray, is_torpor: np.ndarray, life_stage: np.ndarray,
    in_swamps: np.ndarray, cooldown_active: np.ndarray,
    mem_xs: np.ndarray, mem_ys: np.ndarray, mem_strengths: np.ndarray, base_visions: np.ndarray,
    daylight_vis_factor: float, inv_repro: float, tod_signal: float,
    b_head: np.ndarray, b_next: np.ndarray, f_head: np.ndarray, f_next: np.ndarray,
    inv_cell: float, gw: int, gh: int,
    food_xs: np.ndarray, food_ys: np.ndarray, food_kinds: np.ndarray, food_energies: np.ndarray,
    food_toxin_vec: np.ndarray, food_toxin_conc: np.ndarray, food_palatability: np.ndarray,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray, rock_feeler_r2: np.ndarray,
    rock_offsets: np.ndarray, rock_indices: np.ndarray, has_rock_grid: bool,
    rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray, swamp_feeler_r2: np.ndarray,
    swamp_offsets: np.ndarray, swamp_indices: np.ndarray, has_swamp_grid: bool,
    swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    world_w: float, world_h: float, tile_size: float,
    soil_perc_field: np.ndarray, soil_K: np.ndarray, soil_grad_x: np.ndarray, soil_grad_y: np.ndarray,
    soil_det_grad_x: np.ndarray, soil_det_grad_y: np.ndarray,
    soil_humus: np.ndarray, soil_detritus: np.ndarray,
    soil_min_grad_x: np.ndarray, soil_min_grad_y: np.ndarray,
    soil_pheromones: np.ndarray, soil_pher_grad_x: np.ndarray, soil_pher_grad_y: np.ndarray,
    use_precomputed_pher_grad: bool, climate_temp: np.ndarray, climate_elev: np.ndarray,
    grad_gain: float,
    update_inline_timers: bool, age_ticks: np.ndarray, ticks_since_meal: np.ndarray,
    icd: np.ndarray, ecd: np.ndarray, rcd: np.ndarray, dcd: np.ndarray,
    use_blob_csr: bool, b_csr_offsets: np.ndarray, b_csr_idx: np.ndarray, b_csr_x: np.ndarray, b_csr_y: np.ndarray,
    use_food_csr: bool, f_csr_offsets: np.ndarray, f_csr_idx: np.ndarray,
    f_csr_x: np.ndarray, f_csr_y: np.ndarray, f_csr_kind: np.ndarray, f_csr_energy: np.ndarray,
    apply_vision_gain: bool, epi_sensory_mult: np.ndarray, has_epi_sensory: bool,
    out_nearest_unbonded: np.ndarray, out_nearest_unbonded_dist: np.ndarray,
    bond_peer: np.ndarray, track_unbonded: bool,
) -> None:
    tod_f32 = np.float32(tod_signal)
    for i in prange(n_blobs):
        _fused_perceive_48_one(
            i, n_blobs, n_foods, obs_out, out_nearest_food, out_nearest_peer, out_nearest_peer_dist,
            out_peer_counts, xs, ys, headings, energies, foods_today, surplus_foods, minerals, max_minerals,
            gene_sizes, gene_speeds, gene_senses, gene_hues, signals, enz_flora, enz_carrion, enz_fungus,
            w_vision, w_chemo, w_mechano, detox_vec, g_detox, t_opt, sigma_t, g_armor, colony_sizes,
            bond_degrees, morphogen_u0, inf_load, is_torpor, life_stage, in_swamps, cooldown_active,
            mem_xs, mem_ys, mem_strengths, base_visions, daylight_vis_factor, inv_repro, tod_f32,
            b_head, b_next, f_head, f_next, inv_cell, gw, gh,
            food_xs, food_ys, food_kinds, food_energies, food_toxin_vec, food_toxin_conc, food_palatability,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_feeler_r2,
            rock_offsets, rock_indices, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_feeler_r2,
            swamp_offsets, swamp_indices, has_swamp_grid, swamp_inv_cell, swamp_gw, swamp_gh,
            world_w, world_h, tile_size, soil_perc_field, soil_K, soil_grad_x, soil_grad_y,
            soil_det_grad_x, soil_det_grad_y, soil_humus, soil_detritus, soil_min_grad_x, soil_min_grad_y,
            soil_pheromones, soil_pher_grad_x, soil_pher_grad_y, use_precomputed_pher_grad,
            climate_temp, climate_elev, grad_gain,
            update_inline_timers, age_ticks, ticks_since_meal, icd, ecd, rcd, dcd,
            use_blob_csr, b_csr_offsets, b_csr_idx, b_csr_x, b_csr_y,
            use_food_csr, f_csr_offsets, f_csr_idx, f_csr_x, f_csr_y, f_csr_kind, f_csr_energy,
            apply_vision_gain, epi_sensory_mult, has_epi_sensory,
            out_nearest_unbonded, out_nearest_unbonded_dist, bond_peer, track_unbonded,
        )


def fused_perceive_48_numba(
    n_blobs: int,
    n_foods: int,
    obs_out: np.ndarray,
    out_nearest_food: np.ndarray,
    out_nearest_peer: np.ndarray,
    out_nearest_peer_dist: np.ndarray,
    out_peer_counts: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    gene_sizes: np.ndarray,
    gene_speeds: np.ndarray,
    gene_senses: np.ndarray,
    gene_hues: np.ndarray,
    signals: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    w_vision: np.ndarray,
    w_chemo: np.ndarray,
    w_mechano: np.ndarray,
    detox_vec: np.ndarray,
    g_detox: np.ndarray,
    t_opt: np.ndarray,
    sigma_t: np.ndarray,
    g_armor: np.ndarray,
    colony_sizes: np.ndarray,
    bond_degrees: np.ndarray,
    morphogen_u0: np.ndarray,
    inf_load: np.ndarray,
    is_torpor: np.ndarray,
    life_stage: np.ndarray,
    in_swamps: np.ndarray,
    cooldown_active: np.ndarray,
    mem_xs: np.ndarray,
    mem_ys: np.ndarray,
    mem_strengths: np.ndarray,
    base_visions: np.ndarray,
    daylight_vis_factor: float,
    inv_repro: float,
    tod_signal: float,
    b_head: np.ndarray,
    b_next: np.ndarray,
    f_head: np.ndarray,
    f_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_kinds: np.ndarray,
    food_energies: np.ndarray,
    food_toxin_vec: np.ndarray,
    food_toxin_conc: np.ndarray,
    food_palatability: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_feeler_r2: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    swamp_feeler_r2: np.ndarray,
    swamp_offsets: np.ndarray,
    swamp_indices: np.ndarray,
    swamp_inv_cell: float,
    swamp_gw: int,
    swamp_gh: int,
    world_w: float,
    world_h: float,
    tile_size: float,
    soil_perc_field: np.ndarray,
    soil_K: np.ndarray,
    soil_grad_x: np.ndarray,
    soil_grad_y: np.ndarray,
    soil_det_grad_x: np.ndarray,
    soil_det_grad_y: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_min_grad_x: np.ndarray,
    soil_min_grad_y: np.ndarray,
    soil_pheromones: np.ndarray,
    soil_pher_grad_x: Optional[np.ndarray] = None,
    soil_pher_grad_y: Optional[np.ndarray] = None,
    climate_temp: Optional[np.ndarray] = None,
    climate_elev: Optional[np.ndarray] = None,
    grad_gain: float = 250.0,
    # Opt #3 backward-compatible trailing extensions
    age_ticks: Optional[np.ndarray] = None,
    ticks_since_meal: Optional[np.ndarray] = None,
    icd: Optional[np.ndarray] = None,
    ecd: Optional[np.ndarray] = None,
    rcd: Optional[np.ndarray] = None,
    dcd: Optional[np.ndarray] = None,
    update_inline_timers: bool = False,
    b_csr_offsets: Optional[np.ndarray] = None,
    b_csr_idx: Optional[np.ndarray] = None,
    b_csr_x: Optional[np.ndarray] = None,
    b_csr_y: Optional[np.ndarray] = None,
    f_csr_offsets: Optional[np.ndarray] = None,
    f_csr_idx: Optional[np.ndarray] = None,
    f_csr_x: Optional[np.ndarray] = None,
    f_csr_y: Optional[np.ndarray] = None,
    f_csr_kind: Optional[np.ndarray] = None,
    f_csr_energy: Optional[np.ndarray] = None,
    # Phase 2 backward-compatible trailing extensions
    apply_vision_gain: bool = False,
    epi_sensory_mult: Optional[np.ndarray] = None,
    out_nearest_unbonded: Optional[np.ndarray] = None,
    out_nearest_unbonded_dist: Optional[np.ndarray] = None,
    bond_peer: Optional[np.ndarray] = None,
) -> None:
    """
    Single-pass zero-allocation 48-channel sensory perception kernel (Spec §4.1, Opt #3):
    - Hoisted per-blob food digestibilities & salience tables (eliminating inner-loop ``pow()``)
    - Exact spatial-grid cell circle pruning (~21.5% fewer cells visited)
    - Exact angle-addition identity for feelers (zero inner ``cos/sin``)
    - Optional contiguous CSR spatial buckets (``b_csr_*`` / ``f_csr_*``) & inline Step-4 timers
    - ``if n_blobs < 128: serial`` guard to avoid barrier stalls in winter troughs.
    """
    if n_blobs <= 0:
        return
    has_rock_grid = len(rock_offsets) > 0 and len(rock_indices) > 0 and rock_gw > 0 and rock_gh > 0
    has_swamp_grid = len(swamp_offsets) > 0 and len(swamp_indices) > 0 and swamp_gw > 0 and swamp_gh > 0
    use_precomp_pher = (
        soil_pher_grad_x is not None
        and soil_pher_grad_y is not None
        and soil_pher_grad_x.shape == soil_perc_field.shape
    )
    pgx = soil_pher_grad_x if use_precomp_pher else _EMPTY_2D_F32
    pgy = soil_pher_grad_y if use_precomp_pher else _EMPTY_2D_F32
    sh = soil_perc_field.shape
    has_ct = climate_temp is not None and climate_temp.shape == sh
    has_ce = climate_elev is not None and climate_elev.shape == sh
    if has_ct and has_ce:
        ctemp = climate_temp
        celev = climate_elev
    else:
        pair = _DEFAULT_CLIM_CACHE.get(sh)
        if pair is None:
            pair = (np.full(sh, 20.0, dtype=np.float32), np.zeros(sh, dtype=np.float32))
            _DEFAULT_CLIM_CACHE[sh] = pair
        ctemp = climate_temp if has_ct else pair[0]
        celev = climate_elev if has_ce else pair[1]

    do_timers = (
        bool(update_inline_timers)
        and age_ticks is not None
        and ticks_since_meal is not None
        and icd is not None
        and ecd is not None
        and rcd is not None
        and dcd is not None
    )
    a_t = age_ticks if do_timers else _EMPTY_I32
    tsm = ticks_since_meal if do_timers else _EMPTY_I32
    ic_a = icd if do_timers else _EMPTY_I32
    ec_a = ecd if do_timers else _EMPTY_I32
    rc_a = rcd if do_timers else _EMPTY_I32
    dc_a = dcd if do_timers else _EMPTY_I32

    use_b_csr = (
        b_csr_offsets is not None
        and b_csr_idx is not None
        and b_csr_x is not None
        and b_csr_y is not None
        and len(b_csr_offsets) > gw * gh
    )
    bco = b_csr_offsets if use_b_csr else _EMPTY_I32
    bci = b_csr_idx if use_b_csr else _EMPTY_I32
    bcx = b_csr_x if use_b_csr else _EMPTY_F64
    bcy = b_csr_y if use_b_csr else _EMPTY_F64

    use_f_csr = (
        f_csr_offsets is not None
        and f_csr_idx is not None
        and f_csr_x is not None
        and f_csr_y is not None
        and f_csr_kind is not None
        and f_csr_energy is not None
        and len(f_csr_offsets) > gw * gh
    )
    fco = f_csr_offsets if use_f_csr else _EMPTY_I32
    fci = f_csr_idx if use_f_csr else _EMPTY_I32
    fcx = f_csr_x if use_f_csr else _EMPTY_F32
    fcy = f_csr_y if use_f_csr else _EMPTY_F32
    fck = f_csr_kind if use_f_csr else _EMPTY_I8_FOOD
    fce = f_csr_energy if use_f_csr else _EMPTY_F64

    has_epi_s = epi_sensory_mult is not None and len(epi_sensory_mult) >= n_blobs
    esm = epi_sensory_mult if has_epi_s else _EMPTY_F32
    track_unb = (
        out_nearest_unbonded is not None
        and out_nearest_unbonded_dist is not None
        and bond_peer is not None
        and len(out_nearest_unbonded) >= n_blobs
        and len(out_nearest_unbonded_dist) >= n_blobs
        and bond_peer.ndim == 2
        and bond_peer.shape[0] >= n_blobs
        and bond_peer.shape[1] > 0
    )
    ou_idx = out_nearest_unbonded if track_unb else _EMPTY_I32
    ou_dist = out_nearest_unbonded_dist if track_unb else _EMPTY_F32
    bp_arr = bond_peer if track_unb else _EMPTY_2D_I32

    fn = _fused_perceive_48_serial if n_blobs < PARALLEL_N_THRESHOLD else _fused_perceive_48_parallel
    fn(
        n_blobs, n_foods, obs_out, out_nearest_food, out_nearest_peer, out_nearest_peer_dist,
        out_peer_counts, xs, ys, headings, energies, foods_today, surplus_foods, minerals, max_minerals,
        gene_sizes, gene_speeds, gene_senses, gene_hues, signals, enz_flora, enz_carrion, enz_fungus,
        w_vision, w_chemo, w_mechano, detox_vec, g_detox, t_opt, sigma_t, g_armor, colony_sizes,
        bond_degrees, morphogen_u0, inf_load, is_torpor, life_stage, in_swamps, cooldown_active,
        mem_xs, mem_ys, mem_strengths, base_visions, daylight_vis_factor, inv_repro, tod_signal,
        b_head, b_next, f_head, f_next, inv_cell, gw, gh,
        food_xs, food_ys, food_kinds, food_energies, food_toxin_vec, food_toxin_conc, food_palatability,
        rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_feeler_r2,
        rock_offsets, rock_indices, has_rock_grid, rock_inv_cell, rock_gw, rock_gh,
        swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_feeler_r2,
        swamp_offsets, swamp_indices, has_swamp_grid, swamp_inv_cell, swamp_gw, swamp_gh,
        world_w, world_h, tile_size, soil_perc_field, soil_K, soil_grad_x, soil_grad_y,
        soil_det_grad_x, soil_det_grad_y, soil_humus, soil_detritus, soil_min_grad_x, soil_min_grad_y,
        soil_pheromones, pgx, pgy, use_precomp_pher, ctemp, celev, grad_gain,
        do_timers, a_t, tsm, ic_a, ec_a, rc_a, dc_a,
        use_b_csr, bco, bci, bcx, bcy,
        use_f_csr, fco, fci, fcx, fcy, fck, fce,
        bool(apply_vision_gain), esm, has_epi_s, ou_idx, ou_dist, bp_arr, track_unb,
    )


# ---------------------------------------------------------------------------
# 2. Fused Kinematics, Metabolism, TPC, Torpor, Clune & Interoceptive RPE
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def snapshot_tick_start_numba(
    n: int,
    energy: np.ndarray,
    mineral: np.ndarray,
    food_today: np.ndarray,
    surplus_food: np.ndarray,
    out_start_e: np.ndarray,
    out_start_m: np.ndarray,
    out_start_food: np.ndarray,
    out_vol_e: np.ndarray,
    out_kin_bonus: np.ndarray,
    out_disgust_pain: np.ndarray,
) -> None:
    """Single-pass zero-alloc Step-6 entry snapshot for exact same-tick interoceptive RPE."""
    for i in range(n):
        out_start_e[i] = energy[i]
        out_start_m[i] = mineral[i]
        out_start_food[i] = food_today[i] + surplus_food[i]
        out_vol_e[i] = np.float32(0.0)
        out_kin_bonus[i] = np.float32(0.0)
        out_disgust_pain[i] = np.float32(0.0)


@njit(nogil=True)
def _fused_kin_met_tpc_rpe_one(
    i: int,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    minerals: np.ndarray,
    in_swamps: np.ndarray,
    is_torpor: np.ndarray,
    tpc_mult_out: np.ndarray,
    hit_rocks_out: np.ndarray,
    speed_norms_out: np.ndarray,
    dist_traveled_out: np.ndarray,
    step_rewards_out: np.ndarray,
    m_eff_out: np.ndarray,
    signals_out: np.ndarray,
    sprints_out: np.ndarray,
    max_speeds: np.ndarray,
    body_radii: np.ndarray,
    basal_costs: np.ndarray,
    gene_sizes: np.ndarray,
    enz_fungus: np.ndarray,
    enz_carrion: np.ndarray,
    t_opt: np.ndarray,
    sigma_t: np.ndarray,
    g_insul: np.ndarray,
    g_armor: np.ndarray,
    g_detox: np.ndarray,
    g_venom: np.ndarray,
    inf_load: np.ndarray,
    life_stage: np.ndarray,
    colony_sizes: np.ndarray,
    brain_energy_costs: np.ndarray,
    epi_thrust_mult: np.ndarray,
    actions_batch: np.ndarray,
    prev_energies: np.ndarray,
    prev_minerals: np.ndarray,
    max_energies: np.ndarray,
    max_minerals: np.ndarray,
    voluntary_e: np.ndarray,
    disgust_pain: np.ndarray,
    kin_bonus: np.ndarray,
    drive_energy: np.ndarray,
    drive_pain: np.ndarray,
    drive_social: np.ndarray,
    temp_field: np.ndarray,
    elev_field: np.ndarray,
    tile_size: float,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    use_rock_csr: bool,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    swamp_offsets: np.ndarray,
    swamp_indices: np.ndarray,
    use_swamp_csr: bool,
    swamp_inv_cell: float,
    swamp_gw: int,
    swamp_gh: int,
    width: float,
    height: float,
    season_mult: float,
    dt_scale: float,
    day_len_scale: float,
    kin_dt: float,
    base_blend: float,
    night_mode: bool,
    has_soil_m: bool,
    diss_buf: np.ndarray,
    excr_m_buf: np.ndarray,
    tile_r_buf: np.ndarray,
    tile_c_buf: np.ndarray,
    bond_degrees: np.ndarray,
    compute_rpe: bool,
    symb_trait: np.ndarray,
    symb_strength: np.ndarray,
    has_symb: bool,
    tpc_specialist_exp: float,
    torpor_thresh: float,
    torpor_speed_mult: float,
    torpor_basal_mult: float,
    torpor_thermal_damage_mult: float,
    detox_basal_cost_coeff: float,
    venom_basal_cost_coeff: float,
    elder_sprint_mult: float,
    drag_size_cap: int,
    drag_exponent: float,
) -> None:
    old_e = float(energies[i])
    if old_e <= 0.0:
        vxs[i] = 0.0
        vys[i] = 0.0
        speed_norms_out[i] = np.float32(0.0)
        energies[i] = 0.0
        hit_rocks_out[i] = 0
        is_torpor[i] = False
        tpc_mult_out[i] = np.float32(0.0)
        if compute_rpe:
            step_rewards_out[i] = np.float32(0.0)
            m_eff_out[i] = np.float32(0.0)
        diss_buf[i] = 0.0
        excr_m_buf[i] = 0.0
        tile_r_buf[i] = 0
        tile_c_buf[i] = 0
        return

    old_x = float(xs[i])
    old_y = float(ys[i])
    br = float(body_radii[i])
    n_cols = actions_batch.shape[1]

    # Sample local climate tile (temperature, elevation, ice cover)
    gh_c = temp_field.shape[0]
    gw_c = temp_field.shape[1]
    gh_e = elev_field.shape[0]
    gw_e = elev_field.shape[1]
    if gh_c > 0 and gw_c > 0 and tile_size > 0.0:
        inv_ts = 1.0 / tile_size
        tc = int(old_x * inv_ts)
        tr = int(old_y * inv_ts)
        if tc < 0:
            tc = 0
        elif tc >= gw_c:
            tc = gw_c - 1
        if tr < 0:
            tr = 0
        elif tr >= gh_c:
            tr = gh_c - 1
        t_local = float(temp_field[tr, tc])
        if gh_e == gh_c and gw_e == gw_c:
            elev_local = float(elev_field[tr, tc])
        elif gh_e > 0 and gw_e > 0:
            ec_i = tc if tc < gw_e else gw_e - 1
            er_i = tr if tr < gh_e else gh_e - 1
            elev_local = float(elev_field[er_i, ec_i])
        else:
            elev_local = 0.0
    else:
        tr = 0
        tc = 0
        t_local = 20.0
        elev_local = 0.0

    # Endosymbiont helper trait (Pillar 4: 2=mineral recycle, 4=thermal buffer)
    s_trait = int(symb_trait[i]) if has_symb else 0
    s_str = float(symb_strength[i]) if has_symb else 0.0
    if s_str < 0.0:
        s_str = 0.0
    elif s_str > 1.0:
        s_str = 1.0
    t_buf_mult = (1.0 + 0.80 * s_str) if (s_trait == 4 and s_str > 0.0) else 1.0

    # Voluntary torpor actuator o_12 > torpor_thresh (Spec §3.3 & §4.2)
    o12 = float(actions_batch[i, 12]) if n_cols > 12 else 0.0
    vol_torpor = o12 > torpor_thresh
    is_torpor[i] = vol_torpor

    # Huey-Stevenson TPC & thermal stress (-70% in torpor, -20% cold stress via P7 colonial thermal huddling)
    perf, thermal_stress = _tpc_eval_scalar(
        t_local, float(t_opt[i]), float(sigma_t[i]), float(g_insul[i]), vol_torpor,
        tpc_specialist_exp, torpor_thermal_damage_mult, t_buf_mult,
    )
    if t_local < float(t_opt[i]) and thermal_stress > 0.0:
        is_huddled = (
            (len(bond_degrees) > i and int(bond_degrees[i]) >= 2)
            or (len(bond_degrees) <= i and int(colony_sizes[i]) >= 3)
        )
        if is_huddled:
            thermal_stress *= 0.80
    tpc_mult_out[i] = np.float32(perf)

    # Ice cover & slope/armor/colony physics
    ice_cov = (1.0 - t_local) * 0.2
    if ice_cov < 0.0:
        ice_cov = 0.0
    elif ice_cov > 1.0:
        ice_cov = 1.0

    ef_m = float(enz_fungus[i])
    if ef_m < 0.0:
        ef_m = 0.0
    elif ef_m > 1.0:
        ef_m = 1.0
    swamp_vuln = 1.0 - 0.80 * ef_m
    arm = float(g_armor[i])
    if arm < 0.0:
        arm = 0.0
    elif arm > 1.0:
        arm = 1.0
    armor_drag = 1.0 + 1.4 * arm * arm
    d_cap = drag_size_cap if drag_size_cap >= 1 else 1
    col_n = int(colony_sizes[i])
    if col_n < 1:
        col_n = 1
    elif col_n > d_cap:
        col_n = d_cap
    col_drag = float(col_n) ** drag_exponent
    slope_ex = elev_local - 0.55
    slope_drag = 1.0 + (0.8 * slope_ex if slope_ex > 0.0 else 0.0)
    ice_drag = 1.0 + 0.25 * ice_cov

    stg = int(life_stage[i])
    sp = (float(actions_batch[i, 2]) + 1.0) * 0.5
    if sp < 0.0:
        sp = 0.0
    elif sp > 1.0:
        sp = 1.0
    if stg == 2:  # Elder sprint cap (default 0.78x)
        sp *= elder_sprint_mult
    sprints_out[i] = np.float32(sp)

    tpc_spd = perf if perf >= 0.20 else 0.20
    if tpc_spd > 1.35:
        tpc_spd = 1.35
    epi_m = float(epi_thrust_mult[i])
    if epi_m < 0.35:
        epi_m = 0.35
    elif epi_m > 1.80:
        epi_m = 1.80

    sp_mult = (1.0 + 0.55 * sp) * tpc_spd * epi_m / math.sqrt(armor_drag * slope_drag * ice_drag)
    if in_swamps[i]:
        sp_mult *= 1.0 - 0.56 * swamp_vuln

    raw_thrust = float(actions_batch[i, 0])
    if raw_thrust < -1.0:
        raw_thrust = -1.0
    elif raw_thrust > 1.0:
        raw_thrust = 1.0
    eff_thrust = raw_thrust if raw_thrust >= 0.0 else 0.35 * raw_thrust
    turn = float(actions_batch[i, 1])
    if turn < -1.0:
        turn = -1.0
    elif turn > 1.0:
        turn = 1.0
    if vol_torpor:
        turn *= 0.10
    hd = float(headings[i]) + turn * 0.28 * kin_dt
    hd = math.atan2(math.sin(hd), math.cos(hd))
    headings[i] = np.float32(hd)

    target_vx = math.cos(hd) * eff_thrust * float(max_speeds[i]) * sp_mult
    target_vy = math.sin(hd) * eff_thrust * float(max_speeds[i]) * sp_mult
    if vol_torpor:
        target_vx *= torpor_speed_mult
        target_vy *= torpor_speed_mult

    blend = base_blend * (1.0 - 0.45 * ice_cov)
    vx = (1.0 - blend) * float(vxs[i]) + blend * target_vx
    vy = (1.0 - blend) * float(vys[i]) + blend * target_vy
    bx = old_x + vx * kin_dt
    by = old_y + vy * kin_dt

    # Swamp check
    cur_in_swamp = False
    n_swamps = len(swamp_x1)
    if n_swamps > 0:
        if use_swamp_csr and br <= 48.0:
            sgx = int(bx * swamp_inv_cell)
            sgy = int(by * swamp_inv_cell)
            if sgx < 0:
                sgx = 0
            elif sgx >= swamp_gw:
                sgx = swamp_gw - 1
            if sgy < 0:
                sgy = 0
            elif sgy >= swamp_gh:
                sgy = swamp_gh - 1
            scell = sgx * swamp_gh + sgy
            for k in range(swamp_offsets[scell], swamp_offsets[scell + 1]):
                s = swamp_indices[k]
                thresh = float(swamp_r[s]) + br
                _, _, d2 = _capsule_closest_d2(bx, by, swamp_x1[s], swamp_y1[s], swamp_dx[s], swamp_dy[s], swamp_inv_l2[s])
                if d2 <= thresh * thresh:
                    cur_in_swamp = True
                    break
        else:
            for s in range(n_swamps):
                sx1 = float(swamp_x1[s])
                sy1 = float(swamp_y1[s])
                sdx = float(swamp_dx[s])
                sdy = float(swamp_dy[s])
                thresh = float(swamp_r[s]) + br
                if sdx >= 0.0:
                    if bx < sx1 - thresh or bx > sx1 + sdx + thresh:
                        continue
                else:
                    if bx < sx1 + sdx - thresh or bx > sx1 + thresh:
                        continue
                if sdy >= 0.0:
                    if by < sy1 - thresh or by > sy1 + sdy + thresh:
                        continue
                else:
                    if by < sy1 + sdy - thresh or by > sy1 + thresh:
                        continue
                _, _, d2 = _capsule_closest_d2(bx, by, sx1, sy1, sdx, sdy, swamp_inv_l2[s])
                if d2 <= thresh * thresh:
                    cur_in_swamp = True
                    break
    in_swamps[i] = cur_in_swamp

    # Rock wall collision & tangential slide
    hit_rock = False
    pad_r = br + 2.0
    n_rocks = len(rock_x1)
    if n_rocks > 0:
        if use_rock_csr and pad_r <= 64.0:
            rgx = int(bx * rock_inv_cell)
            rgy = int(by * rock_inv_cell)
            if rgx < 0:
                rgx = 0
            elif rgx >= rock_gw:
                rgx = rock_gw - 1
            if rgy < 0:
                rgy = 0
            elif rgy >= rock_gh:
                rgy = rock_gh - 1
            rcell = rgx * rock_gh + rgy
            for k in range(rock_offsets[rcell], rock_offsets[rcell + 1]):
                r = rock_indices[k]
                target_r = float(rock_r[r]) + pad_r
                cx, cy, d2 = _capsule_closest_d2(bx, by, rock_x1[r], rock_y1[r], rock_dx[r], rock_dy[r], rock_inv_l2[r])
                if d2 < target_r * target_r:
                    hit_rock = True
                    dx = bx - cx
                    dy = by - cy
                    dist = math.sqrt(d2)
                    if dist > 1e-4:
                        inv_d = 1.0 / dist
                        nx, ny = dx * inv_d, dy * inv_d
                    else:
                        nx, ny = 1.0, 0.0
                    bx = cx + nx * target_r
                    by = cy + ny * target_r
                    vn = vx * nx + vy * ny
                    if vn < 0.0:
                        vx -= 1.15 * vn * nx
                        vy -= 1.15 * vn * ny
        else:
            for r in range(n_rocks):
                rx1 = float(rock_x1[r])
                ry1 = float(rock_y1[r])
                rdx = float(rock_dx[r])
                rdy = float(rock_dy[r])
                target_r = float(rock_r[r]) + pad_r
                if rdx >= 0.0:
                    if bx < rx1 - target_r or bx > rx1 + rdx + target_r:
                        continue
                else:
                    if bx < rx1 + rdx - target_r or bx > rx1 + target_r:
                        continue
                if rdy >= 0.0:
                    if by < ry1 - target_r or by > ry1 + rdy + target_r:
                        continue
                else:
                    if by < ry1 + rdy - target_r or by > ry1 + target_r:
                        continue
                cx, cy, d2 = _capsule_closest_d2(bx, by, rx1, ry1, rdx, rdy, rock_inv_l2[r])
                if d2 < target_r * target_r:
                    hit_rock = True
                    dx = bx - cx
                    dy = by - cy
                    dist = math.sqrt(d2)
                    if dist > 1e-4:
                        inv_d = 1.0 / dist
                        nx, ny = dx * inv_d, dy * inv_d
                    else:
                        nx, ny = 1.0, 0.0
                    bx = cx + nx * target_r
                    by = cy + ny * target_r
                    vn = vx * nx + vy * ny
                    if vn < 0.0:
                        vx -= 1.15 * vn * nx
                        vy -= 1.15 * vn * ny
    hit_rocks_out[i] = 1 if hit_rock else 0

    # Arena boundaries
    hit_wall = False
    pad = br + 4.0
    max_x = width - pad
    if bx < pad:
        bx = pad
        vx *= -0.6
        hit_wall = True
    elif bx > max_x:
        bx = max_x
        vx *= -0.6
        hit_wall = True
    max_y = height - pad
    if by < pad:
        by = pad
        vy *= -0.6
        hit_wall = True
    elif by > max_y:
        by = max_y
        vy *= -0.6
        hit_wall = True

    sp_mag = math.hypot(vx, vy)
    if (hit_rock or hit_wall) and sp_mag > 0.08:
        headings[i] = np.float32(math.atan2(vy, vx))

    xs[i] = bx
    ys[i] = by
    vxs[i] = vx
    vys[i] = vy
    dist_traveled_out[i] += math.hypot(bx - old_x, by - old_y)

    # Update output tile coords for deterministic mineral & digestion scatter
    if gh_c > 0 and gw_c > 0 and tile_size > 0.0:
        inv_ts = 1.0 / tile_size
        tc2 = int(bx * inv_ts)
        tr2 = int(by * inv_ts)
        if tc2 < 0:
            tc2 = 0
        elif tc2 >= gw_c:
            tc2 = gw_c - 1
        if tr2 < 0:
            tr2 = 0
        elif tr2 >= gh_c:
            tr2 = gh_c - 1
        tile_r_buf[i] = tr2
        tile_c_buf[i] = tc2
    else:
        tile_r_buf[i] = 0
        tile_c_buf[i] = 0

    # Strict IEEE-754 float64 (fastmath=False) metabolic, brain, organ, Zahavi & thermal accounting
    move_speed_norm = sp_mag / (float(max_speeds[i]) if float(max_speeds[i]) > 0.1 else 0.1)
    speed_norms_out[i] = np.float32(move_speed_norm)

    base_c = float(basal_costs[i])
    loco_cost = base_c * (
        0.35
        + 0.60 * (move_speed_norm * move_speed_norm) * armor_drag * col_drag * slope_drag * ice_drag
        + 0.42 * (sp * sp)
    )
    if cur_in_swamp:
        loco_cost *= 1.0 + 0.75 * swamp_vuln
    loco_cost *= season_mult
    if night_mode:
        loco_cost *= 1.15
    if stg == 2:  # Mild elder senescence basal surcharge
        loco_cost += 0.004 * base_c
    if vol_torpor:
        loco_cost *= torpor_basal_mult

    # Clune neural wiring cost + organ maintenance + Zahavi signal + thermal stress damage
    brain_c = float(brain_energy_costs[i]) * (0.25 if vol_torpor else 1.0)
    gd = float(g_detox[i])
    gv = float(g_venom[i])
    organ_c = detox_basal_cost_coeff * gd * gd + venom_basal_cost_coeff * gv
    sig_val = float(actions_batch[i, 6]) if n_cols > 6 else 0.0
    if sig_val < -1.0:
        sig_val = -1.0
    elif sig_val > 1.0:
        sig_val = 1.0
    signals_out[i] = np.float32(sig_val)
    zahavi_c = 0.002 * abs(sig_val) * (torpor_basal_mult if vol_torpor else 1.0)
    therm_c = 0.18 * thermal_stress

    total_e_cost = (loco_cost + brain_c + organ_c + zahavi_c + therm_c) * dt_scale * day_len_scale
    if total_e_cost < 0.0:
        total_e_cost = 0.0
    ded = total_e_cost if total_e_cost < old_e else old_e
    e_new = old_e - ded
    if e_new < 0.0:
        e_new = 0.0
    energies[i] = e_new
    diss_buf[i] = old_e - e_new  # Exact float64 1st-Law heat dissipation

    # Zero-loss protein-turnover mineral excretion to soil.mineral_org (Pillar 4 trait==2 reduces rate)
    if has_soil_m:
        old_m = float(minerals[i])
        m_rec_mult = (1.0 - 0.65 * s_str) if (s_trait == 2 and s_str > 0.0) else 1.0
        if m_rec_mult < 0.0:
            m_rec_mult = 0.0
        turn_m = 0.00005 * dt_scale * (torpor_basal_mult if vol_torpor else 1.0) * m_rec_mult
        if turn_m > old_m:
            turn_m = old_m
        m_new = old_m - turn_m
        if m_new < 0.0:
            m_new = 0.0
        minerals[i] = m_new
        excr_m_buf[i] = old_m - m_new
    else:
        excr_m_buf[i] = 0.0

    # Optional Step 9 interoceptive RPE (skipped when compute_rpe=False because world Step 9 recomputes post-Step-8)
    if compute_rpe:
        de_norm = (e_new - float(prev_energies[i]) + float(voluntary_e[i])) * 0.04
        mm_cap = float(max_minerals[i])
        dm_norm = (float(minerals[i]) - float(prev_minerals[i])) / (mm_cap if mm_cap > 0.25 else 0.25)
        acute_pain = (-de_norm - 0.15) * 1.5
        if acute_pain < 0.0:
            acute_pain = 0.0
        swamp_p = (0.04 * (1.0 - 0.85 * ef_m)) if cur_in_swamp else 0.0
        pain = (
            (0.08 if hit_rock else 0.0)
            + swamp_p
            + float(disgust_pain[i])
            + 0.15 * thermal_stress
            + 0.10 * float(inf_load[i])
            + acute_pain
        )
        r_homeo = (
            float(drive_energy[i]) * (de_norm + 0.50 * dm_norm)
            - float(drive_pain[i]) * pain
            + float(drive_social[i]) * float(kin_bonus[i])
        )
        step_rewards_out[i] = np.float32(r_homeo)
        o15 = float(actions_batch[i, 15]) if n_cols > 15 else 0.0
        m_eff = 0.60 * o15 + 0.40 * math.tanh(r_homeo)
        if m_eff < -1.5:
            m_eff = -1.5
        elif m_eff > 1.5:
            m_eff = 1.5
        m_eff_out[i] = np.float32(m_eff)


@njit(nogil=True, cache=True)
def _fused_kin_met_tpc_rpe_serial(
    n: int, xs: np.ndarray, ys: np.ndarray, vxs: np.ndarray, vys: np.ndarray, headings: np.ndarray,
    energies: np.ndarray, minerals: np.ndarray, in_swamps: np.ndarray, is_torpor: np.ndarray,
    tpc_mult_out: np.ndarray, hit_rocks_out: np.ndarray, speed_norms_out: np.ndarray,
    dist_traveled_out: np.ndarray, step_rewards_out: np.ndarray, m_eff_out: np.ndarray,
    signals_out: np.ndarray, sprints_out: np.ndarray,
    max_speeds: np.ndarray, body_radii: np.ndarray, basal_costs: np.ndarray, gene_sizes: np.ndarray,
    enz_fungus: np.ndarray, enz_carrion: np.ndarray, t_opt: np.ndarray, sigma_t: np.ndarray,
    g_insul: np.ndarray, g_armor: np.ndarray, g_detox: np.ndarray, g_venom: np.ndarray,
    inf_load: np.ndarray, life_stage: np.ndarray, colony_sizes: np.ndarray,
    brain_energy_costs: np.ndarray, epi_thrust_mult: np.ndarray, actions_batch: np.ndarray,
    prev_energies: np.ndarray, prev_minerals: np.ndarray, max_energies: np.ndarray, max_minerals: np.ndarray,
    voluntary_e: np.ndarray, disgust_pain: np.ndarray, kin_bonus: np.ndarray,
    drive_energy: np.ndarray, drive_pain: np.ndarray, drive_social: np.ndarray,
    temp_field: np.ndarray, elev_field: np.ndarray, tile_size: float,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray, rock_offsets: np.ndarray, rock_indices: np.ndarray,
    use_rock_csr: bool, rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray, swamp_offsets: np.ndarray, swamp_indices: np.ndarray,
    use_swamp_csr: bool, swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    width: float, height: float, season_mult: float, dt_scale: float, day_len_scale: float,
    kin_dt: float, base_blend: float, night_mode: bool, has_soil_m: bool,
    diss_buf: np.ndarray, excr_m_buf: np.ndarray, tile_r_buf: np.ndarray, tile_c_buf: np.ndarray,
    bond_degrees: np.ndarray, compute_rpe: bool,
    symb_trait: np.ndarray, symb_strength: np.ndarray, has_symb: bool,
    tpc_specialist_exp: float, torpor_thresh: float, torpor_speed_mult: float,
    torpor_basal_mult: float, torpor_thermal_damage_mult: float,
    detox_basal_cost_coeff: float, venom_basal_cost_coeff: float,
    elder_sprint_mult: float, drag_size_cap: int, drag_exponent: float,
) -> None:
    for i in range(n):
        _fused_kin_met_tpc_rpe_one(
            i, xs, ys, vxs, vys, headings, energies, minerals, in_swamps, is_torpor,
            tpc_mult_out, hit_rocks_out, speed_norms_out, dist_traveled_out, step_rewards_out,
            m_eff_out, signals_out, sprints_out, max_speeds, body_radii, basal_costs, gene_sizes,
            enz_fungus, enz_carrion, t_opt, sigma_t, g_insul, g_armor, g_detox, g_venom,
            inf_load, life_stage, colony_sizes, brain_energy_costs, epi_thrust_mult, actions_batch,
            prev_energies, prev_minerals, max_energies, max_minerals, voluntary_e, disgust_pain,
            kin_bonus, drive_energy, drive_pain, drive_social, temp_field, elev_field, tile_size,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_offsets, rock_indices,
            use_rock_csr, rock_inv_cell, rock_gw, rock_gh,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_offsets, swamp_indices,
            use_swamp_csr, swamp_inv_cell, swamp_gw, swamp_gh,
            width, height, season_mult, dt_scale, day_len_scale, kin_dt, base_blend, night_mode,
            has_soil_m, diss_buf, excr_m_buf, tile_r_buf, tile_c_buf, bond_degrees, compute_rpe,
            symb_trait, symb_strength, has_symb,
            tpc_specialist_exp, torpor_thresh, torpor_speed_mult,
            torpor_basal_mult, torpor_thermal_damage_mult,
            detox_basal_cost_coeff, venom_basal_cost_coeff,
            elder_sprint_mult, drag_size_cap, drag_exponent,
        )


@njit(parallel=True, nogil=True, cache=True)
def _fused_kin_met_tpc_rpe_parallel(
    n: int, xs: np.ndarray, ys: np.ndarray, vxs: np.ndarray, vys: np.ndarray, headings: np.ndarray,
    energies: np.ndarray, minerals: np.ndarray, in_swamps: np.ndarray, is_torpor: np.ndarray,
    tpc_mult_out: np.ndarray, hit_rocks_out: np.ndarray, speed_norms_out: np.ndarray,
    dist_traveled_out: np.ndarray, step_rewards_out: np.ndarray, m_eff_out: np.ndarray,
    signals_out: np.ndarray, sprints_out: np.ndarray,
    max_speeds: np.ndarray, body_radii: np.ndarray, basal_costs: np.ndarray, gene_sizes: np.ndarray,
    enz_fungus: np.ndarray, enz_carrion: np.ndarray, t_opt: np.ndarray, sigma_t: np.ndarray,
    g_insul: np.ndarray, g_armor: np.ndarray, g_detox: np.ndarray, g_venom: np.ndarray,
    inf_load: np.ndarray, life_stage: np.ndarray, colony_sizes: np.ndarray,
    brain_energy_costs: np.ndarray, epi_thrust_mult: np.ndarray, actions_batch: np.ndarray,
    prev_energies: np.ndarray, prev_minerals: np.ndarray, max_energies: np.ndarray, max_minerals: np.ndarray,
    voluntary_e: np.ndarray, disgust_pain: np.ndarray, kin_bonus: np.ndarray,
    drive_energy: np.ndarray, drive_pain: np.ndarray, drive_social: np.ndarray,
    temp_field: np.ndarray, elev_field: np.ndarray, tile_size: float,
    rock_x1: np.ndarray, rock_y1: np.ndarray, rock_dx: np.ndarray, rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray, rock_r: np.ndarray, rock_offsets: np.ndarray, rock_indices: np.ndarray,
    use_rock_csr: bool, rock_inv_cell: float, rock_gw: int, rock_gh: int,
    swamp_x1: np.ndarray, swamp_y1: np.ndarray, swamp_dx: np.ndarray, swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray, swamp_r: np.ndarray, swamp_offsets: np.ndarray, swamp_indices: np.ndarray,
    use_swamp_csr: bool, swamp_inv_cell: float, swamp_gw: int, swamp_gh: int,
    width: float, height: float, season_mult: float, dt_scale: float, day_len_scale: float,
    kin_dt: float, base_blend: float, night_mode: bool, has_soil_m: bool,
    diss_buf: np.ndarray, excr_m_buf: np.ndarray, tile_r_buf: np.ndarray, tile_c_buf: np.ndarray,
    bond_degrees: np.ndarray, compute_rpe: bool,
    symb_trait: np.ndarray, symb_strength: np.ndarray, has_symb: bool,
    tpc_specialist_exp: float, torpor_thresh: float, torpor_speed_mult: float,
    torpor_basal_mult: float, torpor_thermal_damage_mult: float,
    detox_basal_cost_coeff: float, venom_basal_cost_coeff: float,
    elder_sprint_mult: float, drag_size_cap: int, drag_exponent: float,
) -> None:
    for i in prange(n):
        _fused_kin_met_tpc_rpe_one(
            i, xs, ys, vxs, vys, headings, energies, minerals, in_swamps, is_torpor,
            tpc_mult_out, hit_rocks_out, speed_norms_out, dist_traveled_out, step_rewards_out,
            m_eff_out, signals_out, sprints_out, max_speeds, body_radii, basal_costs, gene_sizes,
            enz_fungus, enz_carrion, t_opt, sigma_t, g_insul, g_armor, g_detox, g_venom,
            inf_load, life_stage, colony_sizes, brain_energy_costs, epi_thrust_mult, actions_batch,
            prev_energies, prev_minerals, max_energies, max_minerals, voluntary_e, disgust_pain,
            kin_bonus, drive_energy, drive_pain, drive_social, temp_field, elev_field, tile_size,
            rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_offsets, rock_indices,
            use_rock_csr, rock_inv_cell, rock_gw, rock_gh,
            swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_offsets, swamp_indices,
            use_swamp_csr, swamp_inv_cell, swamp_gw, swamp_gh,
            width, height, season_mult, dt_scale, day_len_scale, kin_dt, base_blend, night_mode,
            has_soil_m, diss_buf, excr_m_buf, tile_r_buf, tile_c_buf, bond_degrees, compute_rpe,
            symb_trait, symb_strength, has_symb,
            tpc_specialist_exp, torpor_thresh, torpor_speed_mult,
            torpor_basal_mult, torpor_thermal_damage_mult,
            detox_basal_cost_coeff, venom_basal_cost_coeff,
            elder_sprint_mult, drag_size_cap, drag_exponent,
        )


@njit(nogil=True, cache=True)
def _reduce_kin_conservation_serial(
    n: int,
    diss_buf: np.ndarray,
    excr_m_buf: np.ndarray,
    tile_r_buf: np.ndarray,
    tile_c_buf: np.ndarray,
    hit_rocks_out: np.ndarray,
    in_swamps: np.ndarray,
    is_torpor: np.ndarray,
    soil_mineral_org: np.ndarray,
    has_soil_m: bool,
    digest_stomachs: bool,
    xs: np.ndarray,
    ys: np.ndarray,
    energies: np.ndarray,
    gene_sizes: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    enz_fungus: np.ndarray,
    enz_carrion: np.ndarray,
    soil_detritus: np.ndarray,
    soil_humus: np.ndarray,
    has_soil_digest: bool,
    has_humus_digest: bool,
    reuse_kin_tiles: bool,
    tile_size: float,
    digest_amt: float,
    repro_t: float,
    minerals: np.ndarray,
    reuse_m_tiles: bool,
) -> Tuple[float, float, int, int, int]:
    """Deterministic Neumaier-compensated reduction + mineral scatter + optional fused stomach digestion (fastmath=False)."""
    tot_diss = 0.0
    comp_diss = 0.0
    tot_m = 0.0
    comp_m = 0.0
    rock_hits = 0
    swamp_cnt = 0
    torpor_cnt = 0

    gh_m = soil_mineral_org.shape[0]
    gw_m = soil_mineral_org.shape[1]
    eff_soil_m = has_soil_m and gh_m > 0 and gw_m > 0
    gh_d = soil_detritus.shape[0]
    gw_d = soil_detritus.shape[1]
    eff_soil_d = has_soil_digest and gh_d > 0 and gw_d > 0
    eff_hum_d = eff_soil_d and has_humus_digest and soil_humus.shape[0] == gh_d and soil_humus.shape[1] == gw_d
    inv_ts = (1.0 / tile_size) if tile_size > 0.0 else 0.01
    use_carrion = len(enz_carrion) >= n

    for i in range(n):
        dv = diss_buf[i]
        t = tot_diss + dv
        if abs(tot_diss) >= abs(dv):
            comp_diss += (tot_diss - t) + dv
        else:
            comp_diss += (dv - t) + tot_diss
        tot_diss = t

        mv = excr_m_buf[i]
        if mv > 0.0:
            if eff_soil_m:
                if reuse_m_tiles:
                    r_m = int(tile_r_buf[i])
                    c_m = int(tile_c_buf[i])
                else:
                    c_m = int(float(xs[i]) * inv_ts)
                    r_m = int(float(ys[i]) * inv_ts)
                if r_m < 0:
                    r_m = 0
                elif r_m >= gh_m:
                    r_m = gh_m - 1
                if c_m < 0:
                    c_m = 0
                elif c_m >= gw_m:
                    c_m = gw_m - 1
                soil_mineral_org[r_m, c_m] += mv
                tm = tot_m + mv
                if abs(tot_m) >= abs(mv):
                    comp_m += (tot_m - tm) + mv
                else:
                    comp_m += (mv - tm) + tot_m
                tot_m = tm
            else:
                minerals[i] = float(minerals[i]) + mv

        if hit_rocks_out[i] != 0:
            rock_hits += 1
        if in_swamps[i]:
            swamp_cnt += 1
        if is_torpor[i]:
            torpor_cnt += 1

        # Optional fused 1:1 mass/energy conserving stomach digestion (bit-exact vs _digest_stomachs_inner_numba)
        if digest_stomachs:
            old_ftod = float(foods_today[i])
            old_surp = float(surplus_foods[i])
            tot = old_ftod + old_surp
            if tot > 0.0:
                ftod = old_ftod
                surp = old_surp
                sz_i = float(gene_sizes[i])
                max_e = 20.0 + 80.0 * sz_i
                cur_e = float(energies[i])
                ec_i = float(enz_carrion[i]) if use_carrion else 0.0
                eff_dig = digest_amt
                if eff_soil_d:
                    if ec_i >= 0.35:
                        if surp > 0.0:
                            eff_dig = 0.45 * digest_amt
                        elif cur_e >= 0.45 * max_e:
                            eff_dig = 0.14 * digest_amt
                        else:
                            eff_dig = 0.38 * digest_amt
                    elif cur_e >= 0.82 * max_e:
                        eff_dig = 0.15 * digest_amt if surp <= 0.0 else 0.40 * digest_amt
                actual = tot if tot < eff_dig else eff_dig
                from_surp = surp if surp < actual else actual
                surp -= from_surp
                rem = actual - from_surp
                if rem > 0.0:
                    from_stom = ftod if ftod < rem else rem
                    ftod -= from_stom

                repro_t_i = repro_t * (sz_i if sz_i >= 0.65 else 0.65)
                if surp > 0.0 and ftod < repro_t_i:
                    gap = repro_t_i - ftod
                    shift = surp if surp < gap else gap
                    ftod += shift
                    surp -= shift

                foods_today[i] = ftod
                surplus_foods[i] = surp
                actual_deducted = (old_ftod + old_surp) - (float(foods_today[i]) + float(surplus_foods[i]))
                if actual_deducted < 0.0:
                    actual_deducted = 0.0

                energy_val = actual_deducted * ENERGY_PER_FOOD
                if eff_soil_d:
                    max_assimilable = 0.80 * energy_val
                    room = max_e - cur_e
                    if room < 0.0:
                        room = 0.0
                    absorbed = max_assimilable if max_assimilable < room else room
                    energies[i] = cur_e + absorbed
                    actual_absorbed = float(energies[i]) - cur_e
                    dung_energy = energy_val - actual_absorbed
                    if dung_energy > 0.0:
                        if reuse_kin_tiles:
                            row = int(tile_r_buf[i])
                            col = int(tile_c_buf[i])
                        else:
                            col = int(xs[i] * inv_ts)
                            row = int(ys[i] * inv_ts)
                        if col < 0:
                            col = 0
                        elif col >= gw_d:
                            col = gw_d - 1
                        if row < 0:
                            row = 0
                        elif row >= gh_d:
                            row = gh_d - 1
                        dung_food = dung_energy / ENERGY_PER_FOOD
                        if eff_hum_d:
                            ef_f = float(enz_fungus[i])
                            if ef_f < 0.0:
                                ef_f = 0.0
                            elif ef_f > 1.0:
                                ef_f = 1.0
                            hum_frac = ef_f ** 1.6
                            hum_amt = dung_food * hum_frac
                            det_amt = dung_food - hum_amt
                            soil_humus[row, col] += hum_amt
                            soil_detritus[row, col] += det_amt
                        else:
                            soil_detritus[row, col] += dung_food
                else:
                    e_next = cur_e + energy_val
                    energies[i] = max_e if e_next > max_e else e_next
                    actual_absorbed = float(energies[i]) - cur_e
                    if energy_val > actual_absorbed:
                        dd = energy_val - actual_absorbed
                        td = tot_diss + dd
                        if abs(tot_diss) >= abs(dd):
                            comp_diss += (tot_diss - td) + dd
                        else:
                            comp_diss += (dd - td) + tot_diss
                        tot_diss = td

    return tot_diss + comp_diss, tot_m + comp_m, rock_hits, swamp_cnt, torpor_cnt


def fused_kinematics_metabolism_tpc_rpe_numba(
    n: int,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    minerals: np.ndarray,
    in_swamps: np.ndarray,
    is_torpor: np.ndarray,
    tpc_mult_out: np.ndarray,
    hit_rocks_out: np.ndarray,
    speed_norms_out: np.ndarray,
    dist_traveled_out: np.ndarray,
    step_rewards_out: np.ndarray,
    m_eff_out: np.ndarray,
    signals_out: np.ndarray,
    sprints_out: np.ndarray,
    max_speeds: np.ndarray,
    body_radii: np.ndarray,
    basal_costs: np.ndarray,
    gene_sizes: np.ndarray,
    enz_fungus: np.ndarray,
    enz_carrion: np.ndarray,
    t_opt: np.ndarray,
    sigma_t: np.ndarray,
    g_insul: np.ndarray,
    g_armor: np.ndarray,
    g_detox: np.ndarray,
    g_venom: np.ndarray,
    inf_load: np.ndarray,
    life_stage: np.ndarray,
    colony_sizes: np.ndarray,
    brain_energy_costs: np.ndarray,
    epi_thrust_mult: np.ndarray,
    actions_batch: np.ndarray,
    prev_energies: np.ndarray,
    prev_minerals: np.ndarray,
    max_energies: np.ndarray,
    max_minerals: np.ndarray,
    voluntary_e: np.ndarray,
    disgust_pain: np.ndarray,
    kin_bonus: np.ndarray,
    drive_energy: np.ndarray,
    drive_pain: np.ndarray,
    drive_social: np.ndarray,
    temp_field: np.ndarray,
    elev_field: np.ndarray,
    soil_mineral_org: np.ndarray,
    tile_size: float,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    swamp_x1: np.ndarray,
    swamp_y1: np.ndarray,
    swamp_dx: np.ndarray,
    swamp_dy: np.ndarray,
    swamp_inv_l2: np.ndarray,
    swamp_r: np.ndarray,
    swamp_offsets: np.ndarray,
    swamp_indices: np.ndarray,
    swamp_inv_cell: float,
    swamp_gw: int,
    swamp_gh: int,
    width: float,
    height: float,
    ticks_per_day: float = 600.0,
    season_mult: float = 1.0,
    dt_scale: float = 1.0,
    night_mode: bool = False,
    diss_buf: Optional[np.ndarray] = None,
    excr_m_buf: Optional[np.ndarray] = None,
    tile_r_buf: Optional[np.ndarray] = None,
    tile_c_buf: Optional[np.ndarray] = None,
    bond_degrees: Optional[np.ndarray] = None,
    # Opt #6 backward-compatible trailing extensions
    compute_rpe: bool = True,
    digest_stomachs: bool = False,
    food_today: Optional[np.ndarray] = None,
    surplus_food: Optional[np.ndarray] = None,
    soil_detritus: Optional[np.ndarray] = None,
    soil_humus: Optional[np.ndarray] = None,
    digest_amt: float = 0.012,
    repro_target: float = 1.0,
    has_soil_digest: bool = True,
    # Phase 2 backward-compatible trailing extensions
    has_soil_m: Optional[bool] = None,
    symb_trait: Optional[np.ndarray] = None,
    symb_strength: Optional[np.ndarray] = None,
    tpc_specialist_exp: float = -0.32,
    torpor_thresh: float = 0.45,
    torpor_speed_mult: float = 0.05,
    torpor_basal_mult: float = 0.15,
    torpor_thermal_damage_mult: float = 0.30,
    detox_basal_cost_coeff: float = 0.005,
    venom_basal_cost_coeff: float = 0.003,
    elder_sprint_mult: float = 0.78,
    drag_size_cap: int = 12,
    drag_exponent: float = -0.30,
) -> Tuple[float, float, int, int, int]:
    """
    Fused Step 6 kernel (strict IEEE-754 float64 ``fastmath=False`` on all conserved E/M pools):
    - Differential kinematics, CSR rocks/swamps, voluntary torpor, Huey-Stevenson TPC + P7 huddling
    - Clune brain cost, armor/colony/slope/ice drag, Zahavi signal, organ maintenance
    - Optional Pillar 4 endosymbiont helper traits (``trait==4`` thermal buffer, ``trait==2`` mineral recycle)
    - Optional ``compute_rpe=False`` skips dead pre-Step-8 RPE when Step 9 computes full RPE
    - Optional ``digest_stomachs=True`` fuses exact 1:1 float64 stomach digestion + soil scatter
      directly into the serial conservation reduction pass (zero extra pass / call!).
    Returns ``(total_dissipation_blob_e, total_mineral_excreted_org, rock_hits, swamp_count, torpor_count)``.
    """
    if n <= 0:
        return 0.0, 0.0, 0, 0, 0
    day_len_scale = 360.0 / max(180.0, float(ticks_per_day))
    kin_dt = float(dt_scale) * (day_len_scale if day_len_scale > 1.0 else 1.0)
    base_blend = 0.28 if kin_dt <= 1.0 else (1.0 - (0.72 ** min(kin_dt, 10.0)))
    use_rock_csr = rock_gw > 0 and rock_gh > 0 and len(rock_offsets) > 0
    use_swamp_csr = swamp_gw > 0 and swamp_gh > 0 and len(swamp_offsets) > 0
    s_morg_ok = (
        soil_mineral_org is not None
        and soil_mineral_org.ndim == 2
        and soil_mineral_org.shape[0] > 0
        and soil_mineral_org.shape[1] > 0
    )
    eff_has_soil_m = s_morg_ok if has_soil_m is None else (bool(has_soil_m) and s_morg_ok)
    s_morg_arr = soil_mineral_org if s_morg_ok else _EMPTY_2D_F64

    has_symb = (
        symb_trait is not None
        and symb_strength is not None
        and len(symb_trait) >= n
        and len(symb_strength) >= n
    )
    st_arr = symb_trait if has_symb else _EMPTY_I8_FOOD
    ss_arr = symb_strength if has_symb else _EMPTY_F32

    db = diss_buf if (diss_buf is not None and len(diss_buf) >= n) else np.empty(n, dtype=np.float64)
    emb = excr_m_buf if (excr_m_buf is not None and len(excr_m_buf) >= n) else np.empty(n, dtype=np.float64)
    trb = tile_r_buf if (tile_r_buf is not None and len(tile_r_buf) >= n) else np.empty(n, dtype=np.int32)
    tcb = tile_c_buf if (tile_c_buf is not None and len(tile_c_buf) >= n) else np.empty(n, dtype=np.int32)
    bdeg = bond_degrees if bond_degrees is not None else _EMPTY_I32

    fn = _fused_kin_met_tpc_rpe_serial if n < PARALLEL_N_THRESHOLD else _fused_kin_met_tpc_rpe_parallel
    fn(
        n, xs, ys, vxs, vys, headings, energies, minerals, in_swamps, is_torpor,
        tpc_mult_out, hit_rocks_out, speed_norms_out, dist_traveled_out, step_rewards_out,
        m_eff_out, signals_out, sprints_out, max_speeds, body_radii, basal_costs, gene_sizes,
        enz_fungus, enz_carrion, t_opt, sigma_t, g_insul, g_armor, g_detox, g_venom,
        inf_load, life_stage, colony_sizes, brain_energy_costs, epi_thrust_mult, actions_batch,
        prev_energies, prev_minerals, max_energies, max_minerals, voluntary_e, disgust_pain,
        kin_bonus, drive_energy, drive_pain, drive_social, temp_field, elev_field, tile_size,
        rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r, rock_offsets, rock_indices,
        use_rock_csr, rock_inv_cell, rock_gw, rock_gh,
        swamp_x1, swamp_y1, swamp_dx, swamp_dy, swamp_inv_l2, swamp_r, swamp_offsets, swamp_indices,
        use_swamp_csr, swamp_inv_cell, swamp_gw, swamp_gh,
        width, height, season_mult, dt_scale, day_len_scale, kin_dt, base_blend, night_mode,
        eff_has_soil_m, db, emb, trb, tcb, bdeg, bool(compute_rpe),
        st_arr, ss_arr, has_symb,
        float(tpc_specialist_exp), float(torpor_thresh), float(torpor_speed_mult),
        float(torpor_basal_mult), float(torpor_thermal_damage_mult),
        float(detox_basal_cost_coeff), float(venom_basal_cost_coeff),
        float(elder_sprint_mult), int(drag_size_cap), float(drag_exponent),
    )

    do_dig = bool(digest_stomachs) and food_today is not None and surplus_food is not None
    ft_arr = food_today if do_dig else _EMPTY_F64
    sp_arr = surplus_food if do_dig else _EMPTY_F64
    sd_arr = soil_detritus if (do_dig and soil_detritus is not None and soil_detritus.ndim == 2) else _EMPTY_2D_F64
    sh_arr = soil_humus if (do_dig and soil_humus is not None and soil_humus.ndim == 2) else _EMPTY_2D_F64
    eff_has_soil_d = bool(has_soil_digest) and sd_arr.shape[0] > 0 and sd_arr.shape[1] > 0
    eff_has_hum_d = eff_has_soil_d and sh_arr.shape == sd_arr.shape
    reuse_tiles = eff_has_soil_d and temp_field.ndim == 2 and temp_field.shape == sd_arr.shape and tile_size > 0.0
    reuse_m_tiles = eff_has_soil_m and temp_field.ndim == 2 and temp_field.shape == s_morg_arr.shape and tile_size > 0.0

    return _reduce_kin_conservation_serial(
        n, db, emb, trb, tcb, hit_rocks_out, in_swamps, is_torpor, s_morg_arr, eff_has_soil_m,
        do_dig, xs, ys, energies, gene_sizes, ft_arr, sp_arr, enz_fungus, enz_carrion,
        sd_arr, sh_arr, eff_has_soil_d, eff_has_hum_d, reuse_tiles,
        float(tile_size), float(digest_amt), float(repro_target),
        minerals, reuse_m_tiles,
    )


# ---------------------------------------------------------------------------
# 3. Fused Foraging, 4D Detox, Chemical Defense & Endozoochory Kernel
# ---------------------------------------------------------------------------

@njit(inline="always", fastmath=True)
def _find_foraging_cand_v2_one(
    f_idx: int,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_kinds: np.ndarray,
    extra_reaches: np.ndarray,
    inline_reaches: bool,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    blob_reaches: np.ndarray,
    blob_reach_pad: float,
    use_blob_csr: bool,
    b_head: np.ndarray,
    b_next: np.ndarray,
    b_csr_offsets: np.ndarray,
    b_csr_idx: np.ndarray,
    b_csr_x: np.ndarray,
    b_csr_y: np.ndarray,
    b_csr_reach: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    cand1: np.ndarray,
    cand2: np.ndarray,
) -> None:
    max_gx = gw - 1
    max_gy = gh - 1
    max_possible_reach = 68.0

    fx = float(food_xs[f_idx])
    fy = float(food_ys[f_idx])
    if inline_reaches:
        fk = int(food_kinds[f_idx])
        ex_r = 10.0 if (fk == 1 or fk == 3) else 8.0
    else:
        ex_r = float(extra_reaches[f_idx])

    gx0 = int((fx - max_possible_reach) * inv_cell)
    gx1 = int((fx + max_possible_reach) * inv_cell)
    gy0 = int((fy - max_possible_reach) * inv_cell)
    gy1 = int((fy + max_possible_reach) * inv_cell)
    if gx0 < 0:
        gx0 = 0
    if gx1 > max_gx:
        gx1 = max_gx
    if gy0 < 0:
        gy0 = 0
    if gy1 > max_gy:
        gy1 = max_gy

    best1_d2 = 1e18
    best2_d2 = 1e18
    best1_b = -1
    best2_b = -1

    if use_blob_csr:
        for gx in range(gx0, gx1 + 1):
            col_off = gx * gh
            for gy in range(gy0, gy1 + 1):
                cell_id = col_off + gy
                c_start = int(b_csr_offsets[cell_id])
                c_end = int(b_csr_offsets[cell_id + 1])
                for k in range(c_start, c_end):
                    dx = fx - float(b_csr_x[k])
                    dy = fy - float(b_csr_y[k])
                    d2 = dx * dx + dy * dy
                    reach = ex_r + float(b_csr_reach[k])
                    if d2 <= reach * reach:
                        b_idx = int(b_csr_idx[k])
                        if d2 < best1_d2:
                            best2_d2 = best1_d2
                            best2_b = best1_b
                            best1_d2 = d2
                            best1_b = b_idx
                        elif d2 < best2_d2:
                            best2_d2 = d2
                            best2_b = b_idx
    else:
        for gx in range(gx0, gx1 + 1):
            col_off = gx * gh
            for gy in range(gy0, gy1 + 1):
                b_idx = b_head[col_off + gy]
                while b_idx != -1:
                    dx = fx - float(blob_xs[b_idx])
                    dy = fy - float(blob_ys[b_idx])
                    d2 = dx * dx + dy * dy
                    reach = ex_r + float(blob_reaches[b_idx]) + blob_reach_pad
                    if d2 <= reach * reach:
                        if d2 < best1_d2:
                            best2_d2 = best1_d2
                            best2_b = best1_b
                            best1_d2 = d2
                            best1_b = b_idx
                        elif d2 < best2_d2:
                            best2_d2 = d2
                            best2_b = b_idx
                    b_idx = b_next[b_idx]

    cand1[f_idx] = best1_b
    cand2[f_idx] = best2_b


@njit(nogil=True, fastmath=True, cache=True)
def _find_foraging_candidates_v2_serial(
    n_foods: int,
    food_xs: np.ndarray, food_ys: np.ndarray, food_kinds: np.ndarray,
    extra_reaches: np.ndarray, inline_reaches: bool,
    blob_xs: np.ndarray, blob_ys: np.ndarray, blob_reaches: np.ndarray, blob_reach_pad: float,
    use_blob_csr: bool, b_head: np.ndarray, b_next: np.ndarray,
    b_csr_offsets: np.ndarray, b_csr_idx: np.ndarray,
    b_csr_x: np.ndarray, b_csr_y: np.ndarray, b_csr_reach: np.ndarray,
    inv_cell: float, gw: int, gh: int, cand1: np.ndarray, cand2: np.ndarray,
) -> None:
    for f_idx in range(n_foods):
        _find_foraging_cand_v2_one(
            f_idx, food_xs, food_ys, food_kinds, extra_reaches, inline_reaches,
            blob_xs, blob_ys, blob_reaches, blob_reach_pad,
            use_blob_csr, b_head, b_next,
            b_csr_offsets, b_csr_idx, b_csr_x, b_csr_y, b_csr_reach,
            inv_cell, gw, gh, cand1, cand2,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _find_foraging_candidates_v2_parallel(
    n_foods: int,
    food_xs: np.ndarray, food_ys: np.ndarray, food_kinds: np.ndarray,
    extra_reaches: np.ndarray, inline_reaches: bool,
    blob_xs: np.ndarray, blob_ys: np.ndarray, blob_reaches: np.ndarray, blob_reach_pad: float,
    use_blob_csr: bool, b_head: np.ndarray, b_next: np.ndarray,
    b_csr_offsets: np.ndarray, b_csr_idx: np.ndarray,
    b_csr_x: np.ndarray, b_csr_y: np.ndarray, b_csr_reach: np.ndarray,
    inv_cell: float, gw: int, gh: int, cand1: np.ndarray, cand2: np.ndarray,
) -> None:
    for f_idx in prange(n_foods):
        _find_foraging_cand_v2_one(
            f_idx, food_xs, food_ys, food_kinds, extra_reaches, inline_reaches,
            blob_xs, blob_ys, blob_reaches, blob_reach_pad,
            use_blob_csr, b_head, b_next,
            b_csr_offsets, b_csr_idx, b_csr_x, b_csr_y, b_csr_reach,
            inv_cell, gw, gh, cand1, cand2,
        )


@njit(nogil=True, cache=True)
def _fused_foraging_detox_phase2_serial(
    n_blobs: int,
    n_foods: int,
    cand1: np.ndarray,
    cand2: np.ndarray,
    consumed_mask: np.ndarray,
    blob_ids: np.ndarray,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    energies: np.ndarray,
    max_energies: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    gene_sizes: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    detox_vec: np.ndarray,
    g_detox: np.ndarray,
    is_torpor: np.ndarray,
    disgust_cooldowns: np.ndarray,
    disgust_pain: np.ndarray,
    mutagen_stress: np.ndarray,
    food_eaten_lifetime: np.ndarray,
    ticks_since_meal: np.ndarray,
    mem_xs: np.ndarray,
    mem_ys: np.ndarray,
    mem_strengths: np.ndarray,
    actions_batch: np.ndarray,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_kinds: np.ndarray,
    food_energies: np.ndarray,
    food_minerals: np.ndarray,
    food_ages: np.ndarray,
    food_creator_ids: np.ndarray,
    food_toxin_vec: np.ndarray,
    food_toxin_conc: np.ndarray,
    food_palatability: np.ndarray,
    food_inf_strain: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    tile_size: float,
    repro_need: float,
    has_soil: bool,
    legacy_stash_lock: bool,
    rng_seed: np.uint64,
    out_seed_blob: np.ndarray,
    out_seed_food: np.ndarray,
    out_seed_e: np.ndarray,
    out_seed_m: np.ndarray,
    out_inf_exposure: np.ndarray,
    out_eaten_indices: np.ndarray,
    out_eaten_count: np.ndarray,
    out_inf_exp_blobs: np.ndarray,
    out_inf_exp_count: np.ndarray,
    epi_enzyme_mult: np.ndarray,
    has_epi_enz: bool,
    symb_trait: np.ndarray,
    symb_strength: np.ndarray,
    has_symb: bool,
    enable_gut_seeds: bool,
    stash_grace_ticks: int,
    toxin_energy_lock_frac: float,
    palatability_detox_mask: float,
    seed_endozoochory_energy: float,
    blob_hues: np.ndarray,
    has_blob_hues: bool,
    blob_speeds: np.ndarray,
    has_blob_speeds: bool,
    blob_senses: np.ndarray,
    has_blob_senses: bool,
    out_carc_eaters: np.ndarray,
    out_carc_eater_count: np.ndarray,
) -> Tuple[float, float, float, int, int, int]:
    """
    Deterministic race-free Phase-2 foraging with exact float64 dual E+M conservation (fastmath=False):
    - 4D toxin/detox match ``max(0, (1+dot)/2)*g_detox`` & palatability ``c_eff = c*(1-pal_mask*p)``
    - Exact 1st-Law ``lock_frac * toxin_conc * E`` chemical defense deduction (50% detritus, 50% heat)
    - Palatability-gated gut-seed capture (``<=seed_e E_food`` + proportional ``M_std``)
    - Zero-loss mineral assimilation + overflow excretion to ``soil_mineral_org``
    - Stash creator+kin grace window (or legacy lock when ``legacy_stash_lock=True``)
    - Pillar 7 ``epi_enzyme_mult`` and Pillar 4 endosymbiont helpers (``trait==1`` flora, ``trait==3`` detox)
    - Optional compact descending ``out_eaten_indices``, ``out_inf_exp_blobs``, and ``out_carc_eaters``.
    Returns ``(diss_blob_e, seed_tot_e, seed_tot_m, foraged_cnt, disgust_cnt, seed_cnt)``.
    """
    gh_s = soil_detritus.shape[0]
    gw_s = soil_detritus.shape[1]
    eff_has_soil = has_soil and gh_s > 0 and gw_s > 0
    has_humus = eff_has_soil and soil_humus.shape[0] == gh_s and soil_humus.shape[1] == gw_s
    has_soil_m = eff_has_soil and soil_mineral_org.shape[0] == gh_s and soil_mineral_org.shape[1] == gw_s
    inv_ts = (1.0 / tile_size) if tile_size > 0.0 else 0.01
    has_jaw_gate = actions_batch.shape[1] > 10
    seed_cap = len(out_seed_blob)
    if len(out_seed_food) < seed_cap:
        seed_cap = len(out_seed_food)
    if len(out_seed_e) < seed_cap:
        seed_cap = len(out_seed_e)
    if len(out_seed_m) < seed_cap:
        seed_cap = len(out_seed_m)
    eaten_cap = len(out_eaten_indices)
    inf_exp_cap = len(out_inf_exp_blobs)
    carc_eater_cap = len(out_carc_eaters)
    inv_2p53 = 1.0 / 9007199254740992.0
    rng_state = rng_seed ^ np.uint64(0x9E3779B97F4A7C15)

    tot_diss = 0.0
    comp_diss = 0.0
    tot_seed_e = 0.0
    tot_seed_m = 0.0
    foraged_cnt = 0
    disgust_cnt = 0
    seed_cnt = 0
    eaten_cnt = 0
    inf_exp_cnt = 0
    carc_eater_cnt = 0

    for f_idx in range(n_foods):
        consumed_mask[f_idx] = 0
        c0 = int(cand1[f_idx])
        if c0 < 0:
            continue
        old_fe = float(food_energies[f_idx])
        if old_fe <= 1e-9:
            old_fm_r = float(food_minerals[f_idx])
            if old_fe > 0.0:
                if eff_has_soil:
                    fc_r = int(float(food_xs[f_idx]) * inv_ts)
                    fr_r = int(float(food_ys[f_idx]) * inv_ts)
                    if fc_r < 0:
                        fc_r = 0
                    elif fc_r >= gw_s:
                        fc_r = gw_s - 1
                    if fr_r < 0:
                        fr_r = 0
                    elif fr_r >= gh_s:
                        fr_r = gh_s - 1
                    soil_detritus[fr_r, fc_r] += old_fe
                else:
                    rem_e_b = old_fe * ENERGY_PER_FOOD
                    t_d = tot_diss + rem_e_b
                    if abs(tot_diss) >= abs(rem_e_b):
                        comp_diss += (tot_diss - t_d) + rem_e_b
                    else:
                        comp_diss += (rem_e_b - t_d) + tot_diss
                    tot_diss = t_d
                food_energies[f_idx] = 0.0
            m_cleared = True
            if old_fm_r > 0.0:
                if has_soil_m:
                    fc_r = int(float(food_xs[f_idx]) * inv_ts)
                    fr_r = int(float(food_ys[f_idx]) * inv_ts)
                    if fc_r < 0:
                        fc_r = 0
                    elif fc_r >= gw_s:
                        fc_r = gw_s - 1
                    if fr_r < 0:
                        fr_r = 0
                    elif fr_r >= gh_s:
                        fr_r = gh_s - 1
                    soil_mineral_org[fr_r, fc_r] += old_fm_r
                    food_minerals[f_idx] = 0.0
                elif 0 <= c0 < n_blobs and float(energies[c0]) > 0.0:
                    minerals[c0] = float(minerals[c0]) + old_fm_r
                    food_minerals[f_idx] = 0.0
                else:
                    m_cleared = False
            if m_cleared:
                consumed_mask[f_idx] = 1
                if eaten_cnt < eaten_cap:
                    out_eaten_indices[eaten_cnt] = f_idx
                    eaten_cnt += 1
            continue
        old_fm = float(food_minerals[f_idx])
        if old_fm < 0.0:
            old_fm = 0.0
        fk = int(food_kinds[f_idx])
        f_age = int(food_ages[f_idx])
        f_cid = int(food_creator_ids[f_idx])

        for attempt in range(2):
            c_idx = c0 if attempt == 0 else int(cand2[f_idx])
            if c_idx < 0 or c_idx >= n_blobs:
                break
            old_be = float(energies[c_idx])
            if old_be <= 0.0 or is_torpor[c_idx]:
                continue

            # Stash creator+kin grace (Spec §3.4: grace window, fixing permanent self-lock)
            if fk == 5 and f_cid > 0:
                if f_cid == int(blob_ids[c_idx]):
                    if legacy_stash_lock or f_age < stash_grace_ticks:
                        continue
                elif has_blob_hues:
                    grace_lim = 120 if legacy_stash_lock else stash_grace_ticks
                    if f_age < grace_lim:
                        cr_idx = -1
                        for k_cr in range(n_blobs):
                            if int(blob_ids[k_cr]) == f_cid:
                                cr_idx = k_cr
                                break
                        if cr_idx >= 0:
                            dh_s = abs(float(blob_hues[c_idx]) - float(blob_hues[cr_idx])) % 360.0
                            if dh_s > 180.0:
                                dh_s = 360.0 - dh_s
                            dg_s = (
                                dh_s / 180.0
                                + abs(float(gene_sizes[c_idx]) - float(gene_sizes[cr_idx])) / 0.95
                            )
                            if has_blob_speeds:
                                dg_s += abs(float(blob_speeds[c_idx]) - float(blob_speeds[cr_idx])) / 1.3
                            if has_blob_senses:
                                dg_s += abs(float(blob_senses[c_idx]) - float(blob_senses[cr_idx])) / 1.3
                            df_s = float(enz_flora[c_idx]) - float(enz_flora[cr_idx])
                            dc_s = float(enz_carrion[c_idx]) - float(enz_carrion[cr_idx])
                            dm_s = float(enz_fungus[c_idx]) - float(enz_fungus[cr_idx])
                            dg_s += 1.2 * math.sqrt(df_s * df_s + dc_s * dc_s + dm_s * dm_s)
                            if 2.0 * math.exp(-dg_s) - 1.0 >= 0.30:
                                continue

            # Selective jaw gate (o_10)
            ec_c = float(enz_carrion[c_idx])
            jaw_thresh = -0.82 if (legacy_stash_lock and fk == 3 and ec_c >= 0.42) else -0.35
            if has_jaw_gate and float(actions_batch[c_idx, 10]) < jaw_thresh:
                continue

            sz_c = float(gene_sizes[c_idx])
            max_e_c = float(max_energies[c_idx])
            max_m_c = float(max_minerals[c_idx])
            max_food_cap = 3.4 * sz_c
            old_ftod = float(foods_today[c_idx])
            old_surp = float(surplus_foods[c_idx])
            old_tot_food = old_ftod + old_surp
            if old_tot_food >= max_food_cap - 1e-4 and old_be >= max_e_c - 1.0 and float(minerals[c_idx]) >= max_m_c - 1e-4:
                continue

            ef_c = float(enz_flora[c_idx])
            em_c = float(enz_fungus[c_idx])
            st_c = int(symb_trait[c_idx]) if has_symb else 0
            ss_c = float(symb_strength[c_idx]) if has_symb else 0.0
            if ss_c < 0.0:
                ss_c = 0.0
            elif ss_c > 1.0:
                ss_c = 1.0
            flora_symb_bonus = (0.45 * ss_c) if (st_c == 1 and ss_c > 0.0 and (fk == 0 or fk == 1 or fk == 2)) else 0.0

            base_dig = _eval_food_digestibility_numba(fk, ef_c, ec_c, em_c) if has_soil else 1.0
            if has_soil and (base_dig + flora_symb_bonus) < 0.24:
                is_starv_bridge = old_be < 0.36 * max_e_c and old_tot_food < 0.12 and (fk == 0 or fk == 1 or fk == 3 or fk == 4)
                if not is_starv_bridge:
                    was_ready = int(disgust_cooldowns[c_idx]) <= 0
                    disgust_cooldowns[c_idx] = 18
                    if was_ready:
                        disgust_pain[c_idx] += np.float32(0.12)
                        disgust_cnt += 1
                    continue
                if base_dig < 0.18:
                    base_dig = 0.18

            eff_assim = base_dig
            sprout_mat = 1.0
            if has_soil and fk == 2:
                sm = (old_fe - 0.25) / 0.50
                if sm < 0.0:
                    sm = 0.0
                elif sm > 1.0:
                    sm = 1.0
                sprout_mat = 0.28 + 0.72 * sm
                eff_assim *= sprout_mat
            if has_epi_enz:
                ee_m = float(epi_enzyme_mult[c_idx])
                if ee_m < 0.35:
                    ee_m = 0.35
                elif ee_m > 1.80:
                    ee_m = 1.80
                eff_assim *= ee_m
                if eff_assim > 0.96:
                    eff_assim = 0.96
            if flora_symb_bonus > 0.0:
                eff_assim += flora_symb_bonus
                if eff_assim > 0.96:
                    eff_assim = 0.96

            # 4D secondary-metabolite toxicity & palatability (P3, active on flora/fungi kinds 0,1,2,4)
            is_flora_item = fk == 0 or fk == 1 or fk == 2 or fk == 4
            tox_c = float(food_toxin_conc[f_idx]) if is_flora_item else 0.0
            if tox_c < 0.0:
                tox_c = 0.0
            elif tox_c > 1.0:
                tox_c = 1.0
            pal = float(food_palatability[f_idx]) if is_flora_item else 0.0
            if pal < 0.0:
                pal = 0.0
            elif pal > 1.0:
                pal = 1.0

            res_tox = 0.0
            if tox_c > 0.0:
                pal_fac = 1.0 - palatability_detox_mask * pal
                if pal_fac < 0.0:
                    pal_fac = 0.0
                c_eff = tox_c * pal_fac
                match = _detox_match_4d_scalar(
                    float(detox_vec[c_idx, 0]), float(detox_vec[c_idx, 1]),
                    float(detox_vec[c_idx, 2]), float(detox_vec[c_idx, 3]),
                    float(g_detox[c_idx]),
                    float(food_toxin_vec[f_idx, 0]), float(food_toxin_vec[f_idx, 1]),
                    float(food_toxin_vec[f_idx, 2]), float(food_toxin_vec[f_idx, 3]),
                )
                if st_c == 3 and ss_c > 0.0:
                    match += 0.60 * ss_c
                    if match > 1.0:
                        match = 1.0
                res_tox = c_eff * (1.0 - match)

            # Determine gut-seed capture on ripe fruit (kinds 0, 1) gated by palatability & enable_gut_seeds
            seed_e = 0.0
            seed_m = 0.0
            if (
                enable_gut_seeds
                and eff_has_soil
                and seed_cap > 0
                and seed_endozoochory_energy > 0.0
                and (fk == 0 or fk == 1)
                and pal > 0.05
                and old_fe >= 0.08
                and seed_cnt < seed_cap
            ):
                rng_state = _sm64_step(rng_state)
                u_seed = float(rng_state >> np.uint64(11)) * inv_2p53
                if u_seed < pal:
                    max_se = 0.20 * old_fe
                    seed_e = seed_endozoochory_energy if seed_endozoochory_energy <= max_se else max_se
                    seed_m = old_fm * (seed_e / old_fe)

            edible_e = old_fe - seed_e
            edible_m = old_fm - seed_m
            if edible_e <= 1e-9:
                continue

            # Compute how much of edible_e to consume
            chem_frac = (toxin_energy_lock_frac * tox_c) if is_flora_item else 0.0
            if chem_frac < 0.0:
                chem_frac = 0.0
            elif chem_frac > 0.95:
                chem_frac = 0.95
            cal_ratio = 1.0 - chem_frac
            cal_avail = edible_e * cal_ratio
            room_food = max(0.0, max_e_c - old_be) / (ENERGY_PER_FOOD * (eff_assim if eff_assim > 1e-4 else 1e-4))
            free_cap = max(0.0, max_food_cap - old_tot_food)
            if old_be > 48.0 and free_cap > 0.01:
                r_frac = 0.0 if (has_soil and fk == 2 and old_fe < 0.55) else (0.55 if old_be > 62.0 else 0.38)
                res_share = free_cap if free_cap < cal_avail * r_frac else cal_avail * r_frac
                direct_cal = (cal_avail - res_share) if (cal_avail - res_share) < room_food else room_food
            else:
                direct_cal = cal_avail if cal_avail < room_food else room_food
            store_cal = (cal_avail - direct_cal) if (cal_avail - direct_cal) < free_cap else free_cap
            cal_wanted = direct_cal + store_cal
            # Allow mineral-hungry blobs to eat even if energy is near full
            if cal_wanted < 0.01 and float(minerals[c_idx]) < max_m_c - 0.01 and edible_m > 1e-5:
                cal_wanted = cal_avail if cal_avail < 0.25 else 0.25
            if cal_wanted < 0.01:
                continue

            consumed_e = cal_wanted / (cal_ratio if cal_ratio > 1e-4 else 1e-4)
            if consumed_e > edible_e:
                consumed_e = edible_e
            leftover_e = edible_e - consumed_e
            if leftover_e <= 0.005:
                consumed_e = edible_e
                consumed_m = edible_m
                food_energies[f_idx] = 0.0
                food_minerals[f_idx] = 0.0
                consumed_mask[f_idx] = 1
                if eaten_cnt < eaten_cap:
                    out_eaten_indices[eaten_cnt] = f_idx
                    eaten_cnt += 1
            else:
                frac_e = consumed_e / edible_e
                consumed_m = edible_m * frac_e
                food_energies[f_idx] = leftover_e
                food_minerals[f_idx] = edible_m - consumed_m

            # Commit gut-seed event if triggered
            if seed_e > 0.0:
                out_seed_blob[seed_cnt] = c_idx
                out_seed_food[seed_cnt] = f_idx
                out_seed_e[seed_cnt] = seed_e
                out_seed_m[seed_cnt] = seed_m
                seed_cnt += 1
                tot_seed_e += seed_e
                tot_seed_m += seed_m

            # Soil tile lookup for detritus / humus / mineral_org excretion
            if eff_has_soil:
                sc = int(float(blob_xs[c_idx]) * inv_ts)
                sr = int(float(blob_ys[c_idx]) * inv_ts)
                if sc < 0:
                    sc = 0
                elif sc >= gw_s:
                    sc = gw_s - 1
                if sr < 0:
                    sr = 0
                elif sr >= gh_s:
                    sr = gh_s - 1
            else:
                sr = 0
                sc = 0

            # Exact 1st-Law chemical defense split (lock_frac * tox_c * consumed_e -> 50% detritus, 50% heat)
            chem_def_e = consumed_e * chem_frac
            caloric_e = consumed_e - chem_def_e
            if chem_def_e > 0.0:
                if eff_has_soil:
                    chem_det = 0.50 * chem_def_e
                    soil_detritus[sr, sc] += chem_det
                    chem_heat = (chem_def_e - chem_det) * ENERGY_PER_FOOD
                else:
                    chem_heat = chem_def_e * ENERGY_PER_FOOD
                t_d = tot_diss + chem_heat
                if abs(tot_diss) >= abs(chem_heat):
                    comp_diss += (tot_diss - t_d) + chem_heat
                else:
                    comp_diss += (chem_heat - t_d) + tot_diss
                tot_diss = t_d

            # Assimilate caloric_e into ATP + stomach/surplus
            direct_used = direct_cal if direct_cal <= caloric_e else caloric_e
            store_used = caloric_e - direct_used
            if store_used > free_cap:
                store_used = free_cap
            if store_used > 0.0:
                gut_add = (store_used * sprout_mat) if (has_soil and fk == 2) else store_used
                if gut_add > free_cap:
                    gut_add = free_cap
                rn_i = repro_need * (sz_c if sz_c >= 0.84 else 0.84)
                gap_ftod = rn_i - old_ftod
                if gap_ftod < 0.0:
                    gap_ftod = 0.0
                to_ftod = gut_add if gut_add < gap_ftod else gap_ftod
                to_surp = gut_add - to_ftod
                foods_today[c_idx] = old_ftod + to_ftod
                surplus_foods[c_idx] = old_surp + to_surp
            actual_stored_food = (float(foods_today[c_idx]) + float(surplus_foods[c_idx])) - old_tot_food

            e_gain_req = direct_used * ENERGY_PER_FOOD * eff_assim
            e_next = old_be + e_gain_req
            if e_next > max_e_c:
                e_next = max_e_c
            energies[c_idx] = e_next
            actual_e_gain = float(energies[c_idx]) - old_be

            rem_blob_e = (caloric_e - actual_stored_food) * ENERGY_PER_FOOD - actual_e_gain
            if rem_blob_e > 0.0:
                if eff_has_soil:
                    w_food = rem_blob_e / ENERGY_PER_FOOD
                    if has_humus:
                        h_share = em_c ** 1.6
                        h_u = w_food * h_share
                        d_u = w_food - h_u
                        soil_humus[sr, sc] += h_u
                        soil_detritus[sr, sc] += d_u
                    else:
                        soil_detritus[sr, sc] += w_food
                else:
                    t_d = tot_diss + rem_blob_e
                    if abs(tot_diss) >= abs(rem_blob_e):
                        comp_diss += (tot_diss - t_d) + rem_blob_e
                    else:
                        comp_diss += (rem_blob_e - t_d) + tot_diss
                    tot_diss = t_d
            elif rem_blob_e < 0.0:
                energies[c_idx] = float(energies[c_idx]) + rem_blob_e
                if energies[c_idx] < 0.0:
                    energies[c_idx] = 0.0

            # Exact zero-loss mineral assimilation + overflow excretion to soil.mineral_org
            if consumed_m > 0.0:
                old_bm = float(minerals[c_idx])
                m_room = max_m_c - old_bm
                if m_room < 0.0:
                    m_room = 0.0
                m_abs = consumed_m if consumed_m < m_room else m_room
                minerals[c_idx] = old_bm + m_abs
                actual_m_abs = float(minerals[c_idx]) - old_bm
                m_ovf = consumed_m - actual_m_abs
                if m_ovf > 0.0:
                    if has_soil_m:
                        soil_mineral_org[sr, sc] += m_ovf
                    else:
                        minerals[c_idx] = float(minerals[c_idx]) + m_ovf

            # Unneutralized residual toxin damage + conditioned taste aversion RPE + mutagenesis
            if res_tox > 1e-4:
                old_be2 = float(energies[c_idx])
                denom_fe = old_fe if old_fe > 0.25 else 0.25
                tox_dmg = 14.0 * res_tox * (consumed_e / denom_fe)
                if tox_dmg > old_be2:
                    tox_dmg = old_be2
                energies[c_idx] = old_be2 - tox_dmg
                actual_tdmg = old_be2 - float(energies[c_idx])
                if actual_tdmg > 0.0:
                    t_d = tot_diss + actual_tdmg
                    if abs(tot_diss) >= abs(actual_tdmg):
                        comp_diss += (tot_diss - t_d) + actual_tdmg
                    else:
                        comp_diss += (actual_tdmg - t_d) + tot_diss
                    tot_diss = t_d
                disgust_pain[c_idx] += np.float32(0.65 * res_tox)
                mutagen_stress[c_idx] += np.float32(1.25 * res_tox)
                disgust_cooldowns[c_idx] = 18

            # Infectious food/carcass exposure hook (deduplicated into compact out_inf_exp_blobs)
            inf_s = int(food_inf_strain[f_idx])
            if inf_s >= 0:
                if inf_exp_cap > 0:
                    if int(out_inf_exposure[c_idx]) < 0 and inf_exp_cnt < inf_exp_cap:
                        out_inf_exp_blobs[inf_exp_cnt] = c_idx
                        inf_exp_cnt += 1
                        out_inf_exposure[c_idx] = inf_s
                elif int(out_inf_exposure[c_idx]) < 0:
                    out_inf_exposure[c_idx] = inf_s

            # Optional carcass-eaten tracking for Pillar 7 HGT
            if fk == 3 and carc_eater_cnt < carc_eater_cap:
                out_carc_eaters[carc_eater_cnt] = c_idx
                carc_eater_cnt += 1

            # Spatial memory anchoring & stats
            food_eaten_lifetime[c_idx] += consumed_e
            ticks_since_meal[c_idx] = 0
            mem_xs[c_idx] = food_xs[f_idx]
            mem_ys[c_idx] = food_ys[f_idx]
            if float(mem_strengths[c_idx]) < 0.72:
                mem_strengths[c_idx] = np.float32(0.72)
            foraged_cnt += 1
            break

    # Reverse compact eaten indices in-place to strictly descending order for O(k) swap-remove
    if eaten_cnt > 1:
        lo = 0
        hi = eaten_cnt - 1
        while lo < hi:
            tmp = out_eaten_indices[lo]
            out_eaten_indices[lo] = out_eaten_indices[hi]
            out_eaten_indices[hi] = tmp
            lo += 1
            hi -= 1
    if len(out_eaten_count) > 0:
        out_eaten_count[0] = eaten_cnt
    if len(out_inf_exp_count) > 0:
        out_inf_exp_count[0] = inf_exp_cnt
    if len(out_carc_eater_count) > 0:
        out_carc_eater_count[0] = carc_eater_cnt

    return tot_diss + comp_diss, tot_seed_e, tot_seed_m, foraged_cnt, disgust_cnt, seed_cnt


def fused_foraging_detox_numba(
    n_blobs: int,
    n_foods: int,
    blob_ids: np.ndarray,
    blob_xs: np.ndarray,
    blob_ys: np.ndarray,
    blob_reaches: np.ndarray,
    energies: np.ndarray,
    max_energies: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    gene_sizes: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    detox_vec: np.ndarray,
    g_detox: np.ndarray,
    is_torpor: np.ndarray,
    disgust_cooldowns: np.ndarray,
    disgust_pain: np.ndarray,
    mutagen_stress: np.ndarray,
    food_eaten_lifetime: np.ndarray,
    ticks_since_meal: np.ndarray,
    mem_xs: np.ndarray,
    mem_ys: np.ndarray,
    mem_strengths: np.ndarray,
    actions_batch: np.ndarray,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_extra_reaches: np.ndarray,
    food_kinds: np.ndarray,
    food_energies: np.ndarray,
    food_minerals: np.ndarray,
    food_ages: np.ndarray,
    food_creator_ids: np.ndarray,
    food_toxin_vec: np.ndarray,
    food_toxin_conc: np.ndarray,
    food_palatability: np.ndarray,
    food_inf_strain: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_org: np.ndarray,
    tile_size: float,
    repro_need: float = 1.0,
    has_soil: bool = True,
    legacy_stash_lock: bool = False,
    rng_seed: int = 1,
    cand1_buf: Optional[np.ndarray] = None,
    cand2_buf: Optional[np.ndarray] = None,
    consumed_mask_out: Optional[np.ndarray] = None,
    out_seed_blob: Optional[np.ndarray] = None,
    out_seed_food: Optional[np.ndarray] = None,
    out_seed_e: Optional[np.ndarray] = None,
    out_seed_m: Optional[np.ndarray] = None,
    out_inf_exposure: Optional[np.ndarray] = None,
    # Opt #6 backward-compatible trailing extensions
    out_eaten_indices: Optional[np.ndarray] = None,
    out_eaten_count: Optional[np.ndarray] = None,
    out_inf_exp_blobs: Optional[np.ndarray] = None,
    out_inf_exp_count: Optional[np.ndarray] = None,
    inline_reaches: bool = False,
    blob_reach_pad: float = 0.0,
    b_csr_offsets: Optional[np.ndarray] = None,
    b_csr_idx: Optional[np.ndarray] = None,
    b_csr_x: Optional[np.ndarray] = None,
    b_csr_y: Optional[np.ndarray] = None,
    b_csr_reach: Optional[np.ndarray] = None,
    # Phase 2 backward-compatible trailing extensions
    epi_enzyme_mult: Optional[np.ndarray] = None,
    symb_trait: Optional[np.ndarray] = None,
    symb_strength: Optional[np.ndarray] = None,
    enable_gut_seeds: bool = True,
    stash_grace_ticks: int = 90,
    toxin_energy_lock_frac: float = 0.35,
    palatability_detox_mask: float = 0.85,
    seed_endozoochory_energy: float = 0.06,
    blob_hues: Optional[np.ndarray] = None,
    blob_speeds: Optional[np.ndarray] = None,
    blob_senses: Optional[np.ndarray] = None,
    out_carc_eaters: Optional[np.ndarray] = None,
    out_carc_eater_count: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float, float, int, int, int]:
    """
    Zero-descriptor SoA foraging kernel over ``FoodSoA`` + ``BlobSoA`` (Opt #6):
    - Phase 1 reads ``blob_xs``/``blob_ys`` directly (no float32 copy!), optionally computes
      ``extra_r`` & ``blob_reach_pad`` inline, and supports contiguous CSR blob buckets.
    - Phase 2 (strict ``fastmath=False``) resolves 4D toxin/detox, exact 1st-Law ``lock_frac*c*E``
      chemical defense, palatability-gated gut-seed capture, zero-loss mineral assimilation,
      Pillar 7 epigenetic enzyme mult, Pillar 4 endosymbiont helpers, optional carcass-eater HGT list,
      and optionally emits compact descending ``out_eaten_indices`` & ``out_inf_exp_blobs``.
    Returns ``(consumed_mask, diss_blob_e, seed_tot_e, seed_tot_m, foraged_cnt, disgust_cnt, seed_cnt)``.
    """
    cmask = consumed_mask_out if (consumed_mask_out is not None and len(consumed_mask_out) >= n_foods) else np.zeros(n_foods, dtype=np.uint8)
    if out_eaten_count is not None and len(out_eaten_count) > 0:
        out_eaten_count[0] = 0
    if out_inf_exp_count is not None and len(out_inf_exp_count) > 0:
        out_inf_exp_count[0] = 0
    if out_carc_eater_count is not None and len(out_carc_eater_count) > 0:
        out_carc_eater_count[0] = 0
    if n_blobs <= 0 or n_foods <= 0:
        return cmask, 0.0, 0.0, 0.0, 0, 0, 0

    c1 = cand1_buf if (cand1_buf is not None and len(cand1_buf) >= n_foods) else np.full(n_foods, -1, dtype=np.int32)
    c2 = cand2_buf if (cand2_buf is not None and len(cand2_buf) >= n_foods) else np.full(n_foods, -1, dtype=np.int32)

    use_b_csr = (
        b_csr_offsets is not None
        and b_csr_idx is not None
        and b_csr_x is not None
        and b_csr_y is not None
        and b_csr_reach is not None
        and len(b_csr_offsets) > gw * gh
    )
    bco = b_csr_offsets if use_b_csr else _EMPTY_I32
    bci = b_csr_idx if use_b_csr else _EMPTY_I32
    bcx = b_csr_x if use_b_csr else _EMPTY_F64
    bcy = b_csr_y if use_b_csr else _EMPTY_F64
    bcr = b_csr_reach if use_b_csr else _EMPTY_F32
    ex_arr = food_extra_reaches if (not inline_reaches and food_extra_reaches is not None) else _EMPTY_F32

    if n_foods < PARALLEL_N_THRESHOLD:
        _find_foraging_candidates_v2_serial(
            n_foods, food_xs, food_ys, food_kinds, ex_arr, bool(inline_reaches),
            blob_xs, blob_ys, blob_reaches, float(blob_reach_pad),
            use_b_csr, b_head, b_next, bco, bci, bcx, bcy, bcr,
            inv_cell, gw, gh, c1, c2,
        )
    else:
        _find_foraging_candidates_v2_parallel(
            n_foods, food_xs, food_ys, food_kinds, ex_arr, bool(inline_reaches),
            blob_xs, blob_ys, blob_reaches, float(blob_reach_pad),
            use_b_csr, b_head, b_next, bco, bci, bcx, bcy, bcr,
            inv_cell, gw, gh, c1, c2,
        )

    sb = out_seed_blob if out_seed_blob is not None else _EMPTY_I32
    sf = out_seed_food if out_seed_food is not None else _EMPTY_I32
    se = out_seed_e if out_seed_e is not None else _EMPTY_F64
    sm = out_seed_m if out_seed_m is not None else _EMPTY_F64
    inf_exp = out_inf_exposure if (out_inf_exposure is not None and len(out_inf_exposure) >= n_blobs) else np.full(n_blobs, -1, dtype=np.int32)
    oei = out_eaten_indices if out_eaten_indices is not None else _EMPTY_I32
    oec = out_eaten_count if out_eaten_count is not None else _EMPTY_I32
    oib = out_inf_exp_blobs if out_inf_exp_blobs is not None else _EMPTY_I32
    oic = out_inf_exp_count if out_inf_exp_count is not None else _EMPTY_I32

    has_epi_enz = epi_enzyme_mult is not None and len(epi_enzyme_mult) >= n_blobs
    eem = epi_enzyme_mult if has_epi_enz else _EMPTY_F32
    has_symb = (
        symb_trait is not None
        and symb_strength is not None
        and len(symb_trait) >= n_blobs
        and len(symb_strength) >= n_blobs
    )
    st_arr = symb_trait if has_symb else _EMPTY_I8_FOOD
    ss_arr = symb_strength if has_symb else _EMPTY_F32
    has_bh = blob_hues is not None and len(blob_hues) >= n_blobs
    bh_arr = blob_hues if has_bh else _EMPTY_F32
    has_bsp = blob_speeds is not None and len(blob_speeds) >= n_blobs
    bsp_arr = blob_speeds if has_bsp else _EMPTY_F32
    has_bsn = blob_senses is not None and len(blob_senses) >= n_blobs
    bsn_arr = blob_senses if has_bsn else _EMPTY_F32
    oce = out_carc_eaters if out_carc_eaters is not None else _EMPTY_I32
    ocec = out_carc_eater_count if out_carc_eater_count is not None else _EMPTY_I32

    sh_arr = soil_humus if (soil_humus is not None and soil_humus.ndim == 2) else _EMPTY_2D_F64
    sd_arr = soil_detritus if (soil_detritus is not None and soil_detritus.ndim == 2) else _EMPTY_2D_F64
    smo_arr = soil_mineral_org if (soil_mineral_org is not None and soil_mineral_org.ndim == 2) else _EMPTY_2D_F64

    diss, s_e, s_m, f_cnt, d_cnt, s_cnt = _fused_foraging_detox_phase2_serial(
        n_blobs, n_foods, c1, c2, cmask,
        blob_ids, blob_xs, blob_ys, energies, max_energies, minerals, max_minerals,
        foods_today, surplus_foods, gene_sizes, enz_flora, enz_carrion, enz_fungus,
        detox_vec, g_detox, is_torpor, disgust_cooldowns, disgust_pain, mutagen_stress,
        food_eaten_lifetime, ticks_since_meal, mem_xs, mem_ys, mem_strengths, actions_batch,
        food_xs, food_ys, food_kinds, food_energies, food_minerals, food_ages, food_creator_ids,
        food_toxin_vec, food_toxin_conc, food_palatability, food_inf_strain,
        sh_arr, sd_arr, smo_arr, tile_size, repro_need, has_soil,
        legacy_stash_lock, np.uint64(rng_seed if rng_seed >= 0 else 1),
        sb, sf, se, sm, inf_exp,
        oei, oec, oib, oic,
        eem, has_epi_enz, st_arr, ss_arr, has_symb,
        bool(enable_gut_seeds), int(stash_grace_ticks),
        float(toxin_energy_lock_frac), float(palatability_detox_mask), float(seed_endozoochory_energy),
        bh_arr, has_bh, bsp_arr, has_bsp, bsn_arr, has_bsn,
        oce, ocec,
    )
    return cmask, diss, s_e, s_m, f_cnt, d_cnt, s_cnt


# ---------------------------------------------------------------------------
# 4. Fused Interactions, Venom, Pheromones, Mining, Shelters, Bonding & Pathogens
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def _fused_interactions_multicell_pathogen_inner(
    n_blobs: int,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    max_energies: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    body_radii: np.ndarray,
    gene_sizes: np.ndarray,
    gene_speeds: np.ndarray,
    gene_senses: np.ndarray,
    gene_hues: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    g_armor: np.ndarray,
    g_venom: np.ndarray,
    venom_vec: np.ndarray,
    g_detox: np.ndarray,
    detox_vec: np.ndarray,
    colony_sizes: np.ndarray,
    bond_degrees: np.ndarray,
    bond_peer: np.ndarray,
    inf_strain: np.ndarray,
    inf_load: np.ndarray,
    is_torpor: np.ndarray,
    icds: np.ndarray,
    ecds: np.ndarray,
    min_p_idxs: np.ndarray,
    min_p_dists: np.ndarray,
    actions_batch: np.ndarray,
    voluntary_e: np.ndarray,
    disgust_pain: np.ndarray,
    kin_bonus: np.ndarray,
    mutagen_stress: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_hp: np.ndarray,
    rock_stored_energy: np.ndarray,
    rock_mineral_store: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    soil_nutrients: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_inorg: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_pheromones: np.ndarray,
    tile_size: float,
    world_w: float,
    world_h: float,
    dt_scale: float,
    nest_e_cost: float,
    nest_m_cost: float,
    max_new_nests: int,
    out_adhesion_cmd: np.ndarray,
    out_nest_blob: np.ndarray,
    out_nest_coords: np.ndarray,
    out_nest_e: np.ndarray,
    out_nest_m: np.ndarray,
    out_contact_src: np.ndarray,
    out_contact_dst: np.ndarray,
    out_contact_bonded: np.ndarray,
    out_hgt_src: np.ndarray,
    out_hgt_dst: np.ndarray,
    foods_today: np.ndarray,
    surplus_foods: np.ndarray,
    out_carc_victim: np.ndarray,
    out_carc_e: np.ndarray,
    out_carc_m: np.ndarray,
    out_carc_count: np.ndarray,
    age_ticks: np.ndarray,
    has_parent: np.ndarray,
    out_adhesion_cands: np.ndarray,
    out_stash_cands: np.ndarray,
    out_mine_broken: np.ndarray,
    out_mine_breaker: np.ndarray,
    out_troph_blobs: np.ndarray,
    out_bite_blobs: np.ndarray,
    out_counts_ext: np.ndarray,
    has_soil_flag: bool,
    epi_armor_mult: np.ndarray,
    has_epi_armor: bool,
    blob_ids: np.ndarray,
    rock_creator_ids: np.ndarray,
    rock_is_nest: np.ndarray,
    has_self_nest_guard: bool,
    out_pher_diss: np.ndarray,
    pheromone_emit_cost: float,
    venom_self_tox_thresh: float,
    predation_refuge_coeff: float,
) -> Tuple[float, int, int, int, int, int, int, int, int]:
    tot_diss = 0.0
    comp_diss = 0.0
    pher_diss = 0.0
    comp_pher_diss = 0.0
    pher_mask = 0
    troph_cnt = 0
    bite_cnt = 0
    venom_cnt = 0
    mine_break_cnt = 0
    shove_cnt = 0
    nest_cnt = 0
    contact_cnt = 0
    hgt_cnt = 0
    carc_cnt = 0
    adh_cnt = 0
    stash_cnt = 0
    mine_brk_l_cnt = 0
    troph_l_cnt = 0
    bite_l_cnt = 0
    rock_hit_cnt = 0

    has_ftod = len(foods_today) >= n_blobs
    has_surp = len(surplus_foods) >= n_blobs
    has_nb_grace = len(age_ticks) >= n_blobs and len(has_parent) >= n_blobs
    carc_cap = len(out_carc_victim)
    if len(out_carc_e) < carc_cap:
        carc_cap = len(out_carc_e)
    if len(out_carc_m) < carc_cap:
        carc_cap = len(out_carc_m)
    adh_cap = len(out_adhesion_cands)
    stash_cap = len(out_stash_cands)
    mine_brk_cap = len(out_mine_broken)
    if len(out_mine_breaker) < mine_brk_cap:
        mine_brk_cap = len(out_mine_breaker)
    troph_cap = len(out_troph_blobs)
    bite_cap = len(out_bite_blobs)

    if n_blobs <= 0:
        if len(out_carc_count) > 0:
            out_carc_count[0] = 0
        if len(out_pher_diss) > 0:
            out_pher_diss[0] = 0.0
        if len(out_counts_ext) >= 6:
            for k_z in range(6):
                out_counts_ext[k_z] = 0
        if len(out_counts_ext) >= 7:
            out_counts_ext[6] = 0
        return 0.0, 0, 0, 0, 0, 0, 0, 0, 0

    n_cols = actions_batch.shape[1]
    gh_s = soil_detritus.shape[0]
    gw_s = soil_detritus.shape[1]
    has_soil = has_soil_flag and gh_s > 0 and gw_s > 0 and tile_size > 0.0
    has_humus = has_soil and soil_humus.shape[0] == gh_s and soil_humus.shape[1] == gw_s
    has_nutr = has_soil and soil_nutrients.shape[0] == gh_s and soil_nutrients.shape[1] == gw_s
    has_soil_mi = has_soil and soil_mineral_inorg.shape[0] == gh_s and soil_mineral_inorg.shape[1] == gw_s
    has_soil_mo = has_soil and soil_mineral_org.shape[0] == gh_s and soil_mineral_org.shape[1] == gw_s
    has_pher = has_soil and soil_pheromones.shape[0] >= 3 and soil_pheromones.shape[1] == gh_s and soil_pheromones.shape[2] == gw_s
    inv_ts = (1.0 / tile_size) if tile_size > 0.0 else 0.01
    n_rocks = len(rock_x1)
    use_rock_csr = rock_gw > 0 and rock_gh > 0 and len(rock_offsets) > 0 and len(rock_indices) > 0
    has_bonds = bond_peer.shape[0] >= n_blobs and bond_peer.shape[1] > 0
    max_bonds = bond_peer.shape[1] if has_bonds else 0

    nest_cap = max_new_nests if max_new_nests > 0 else 0
    if len(out_nest_blob) < nest_cap:
        nest_cap = len(out_nest_blob)
    if out_nest_coords.shape[0] < nest_cap or out_nest_coords.shape[1] < 4:
        nest_cap = out_nest_coords.shape[0] if out_nest_coords.shape[1] >= 4 else 0
    if len(out_nest_e) < nest_cap:
        nest_cap = len(out_nest_e)
    if len(out_nest_m) < nest_cap:
        nest_cap = len(out_nest_m)

    contact_cap = len(out_contact_src)
    if len(out_contact_dst) < contact_cap:
        contact_cap = len(out_contact_dst)
    if len(out_contact_bonded) < contact_cap:
        contact_cap = len(out_contact_bonded)

    hgt_cap = len(out_hgt_src)
    if len(out_hgt_dst) < hgt_cap:
        hgt_cap = len(out_hgt_dst)

    for i in range(n_blobs):
        out_adhesion_cmd[i] = np.int8(0)
        ei = float(energies[i])
        if ei <= 0.0:
            continue
        torp_i = bool(is_torpor[i])
        bx = float(xs[i])
        by = float(ys[i])

        # Soil tile index for blob i
        if has_soil:
            ci = int(bx * inv_ts)
            ri = int(by * inv_ts)
            if ci < 0:
                ci = 0
            elif ci >= gw_s:
                ci = gw_s - 1
            if ri < 0:
                ri = 0
            elif ri >= gh_s:
                ri = gh_s - 1
        else:
            ri = 0
            ci = 0

        # 1. Adhesion intent extraction (o_14) + compact candidate list
        if not torp_i and n_cols > 14:
            o14 = float(actions_batch[i, 14])
            if o14 > 0.40:
                out_adhesion_cmd[i] = np.int8(1)
                if adh_cnt < adh_cap:
                    out_adhesion_cands[adh_cnt] = i
                    adh_cnt += 1
            elif o14 < -0.50:
                out_adhesion_cmd[i] = np.int8(-1)

        # 2. Centered-deadzone pheromone secretion (o_13): <-0.42 Ch0, [-0.42,+0.35] silent, +0.35..+0.72 Ch1, >+0.72 Ch2
        if not torp_i and has_pher and n_cols > 13 and ei > 1.0:
            o13 = float(actions_batch[i, 13])
            p_ch = -1
            p_int = 0.0
            if o13 < -0.42:
                p_ch = 0
                p_int = (-0.42 - o13) / 0.58
            elif o13 > 0.72:
                p_ch = 2
                p_int = (o13 - 0.72) / 0.28
            elif o13 > 0.35:
                p_ch = 1
                p_int = (o13 - 0.35) / 0.37
            if p_ch >= 0 and p_int > 0.0:
                if p_int > 1.0:
                    p_int = 1.0
                req_pc = pheromone_emit_cost * p_int * dt_scale
                ded_pc = req_pc if req_pc < ei else ei
                energies[i] = ei - ded_pc
                actual_pc = ei - float(energies[i])
                ei = float(energies[i])
                if actual_pc > 0.0:
                    t_d = tot_diss + actual_pc
                    if abs(tot_diss) >= abs(actual_pc):
                        comp_diss += (tot_diss - t_d) + actual_pc
                    else:
                        comp_diss += (actual_pc - t_d) + tot_diss
                    tot_diss = t_d
                    t_p = pher_diss + actual_pc
                    if abs(pher_diss) >= abs(actual_pc):
                        comp_pher_diss += (pher_diss - t_p) + actual_pc
                    else:
                        comp_pher_diss += (actual_pc - t_p) + pher_diss
                    pher_diss = t_p
                    dep_scale = 0.12 if p_ch == 0 else (0.020 if p_ch == 1 else 0.004)
                    dep = p_int * (actual_pc / (req_pc if req_pc > 1e-12 else 1e-12)) * dep_scale
                    if dep > 0.0:
                        nv_p = float(soil_pheromones[p_ch, ri, ci]) + dep
                        soil_pheromones[p_ch, ri, ci] = np.float32(4.0 if nv_p > 4.0 else nv_p)
                        pher_mask |= (1 << p_ch)

        # Nearest peer info for contact interactions, shove, and pathogen hook (recompute post-kinematics pdist!)
        j = int(min_p_idxs[i])
        has_valid_peer = 0 <= j < n_blobs and j != i and float(energies[j]) > 0.0
        # Caller-supplied distance gates non-contact decisions (nest clearance); fresh distance drives contact physics
        pdist_gate = float(min_p_dists[i]) if i < len(min_p_dists) else 999999.0
        if has_valid_peer:
            pdist = math.hypot(float(xs[j]) - bx, float(ys[j]) - by)
        else:
            pdist = 999999.0

        # 3. Contact pathogen exposure pair detection (deduplicated: only i->j when inf_i, plus all bonded peers bp!=j)
        inf_i = int(inf_strain[i]) >= 0 and float(inf_load[i]) > 0.01
        if inf_i and contact_cnt < contact_cap:
            j_emitted = -1
            if has_valid_peer:
                c_reach = float(body_radii[i]) + float(body_radii[j]) + 14.0
                if pdist <= c_reach:
                    is_bnd = np.uint8(0)
                    if has_bonds:
                        deg_i = int(bond_degrees[i])
                        lim_d = deg_i if deg_i < max_bonds else max_bonds
                        for s in range(lim_d):
                            if int(bond_peer[i, s]) == j:
                                is_bnd = np.uint8(1)
                                break
                    out_contact_src[contact_cnt] = i
                    out_contact_dst[contact_cnt] = j
                    out_contact_bonded[contact_cnt] = is_bnd
                    contact_cnt += 1
                    j_emitted = j
            if has_bonds:
                deg_i = int(bond_degrees[i])
                lim_d = deg_i if deg_i < max_bonds else max_bonds
                for s in range(lim_d):
                    if contact_cnt >= contact_cap:
                        break
                    bp = int(bond_peer[i, s])
                    if 0 <= bp < n_blobs and bp != i and bp != j_emitted and float(energies[bp]) > 0.0:
                        out_contact_src[contact_cnt] = i
                        out_contact_dst[contact_cnt] = bp
                        out_contact_bonded[contact_cnt] = np.uint8(1)
                        contact_cnt += 1

        # 4. Trophallaxis (o_3 > 0.35) & Predation + Auto-Venom (o_4 > 0.35)
        if not torp_i and has_valid_peer and int(icds[i]) <= 0 and pdist < 62.0:
            act_feed = float(actions_batch[i, 3]) if n_cols > 3 else 0.0
            act_bite = float(actions_batch[i, 4]) if n_cols > 4 else 0.0
            want_feed = act_feed > 0.35 and ei > 36.0 and pdist < 32.0
            bite_reach = 22.0 + float(body_radii[i]) + float(body_radii[j])
            want_bite = act_bite > 0.35 and ei > 18.0 and pdist < bite_reach
            # Inline newborn grace shield (age < 90 ticks & has_parent shielded vs predators < 1.35x size)
            if want_bite and has_nb_grace:
                if int(age_ticks[j]) < 90 and int(has_parent[j]) > 0 and float(gene_sizes[i]) < 1.35 * float(gene_sizes[j]):
                    want_bite = False

            if want_feed or want_bite:
                # Compute kinship(i, j)
                dhue = abs(float(gene_hues[i]) - float(gene_hues[j])) % 360.0
                if dhue > 180.0:
                    dhue = 360.0 - dhue
                df_k = float(enz_flora[i]) - float(enz_flora[j])
                dc_k = float(enz_carrion[i]) - float(enz_carrion[j])
                dm_k = float(enz_fungus[i]) - float(enz_fungus[j])
                dg_k = (
                    dhue / 180.0
                    + abs(float(gene_speeds[i]) - float(gene_speeds[j])) / 1.3
                    + abs(float(gene_senses[i]) - float(gene_senses[j])) / 1.3
                    + abs(float(gene_sizes[i]) - float(gene_sizes[j])) / 0.95
                    + 1.2 * math.sqrt(df_k * df_k + dc_k * dc_k + dm_k * dm_k)
                )
                kin_ij = 2.0 * math.exp(-dg_k) - 1.0
                bite_prio = want_bite and ((not want_feed) or (act_bite > act_feed))

                if want_feed and not bite_prio:
                    ej = float(energies[j])
                    max_ej = float(max_energies[j])
                    feed_loss = 6.0 if 6.0 < ei else ei
                    energies[i] = ei - feed_loss
                    actual_loss_i = ei - float(energies[i])
                    ei = float(energies[i])
                    e_j_next = ej + 0.90 * actual_loss_i
                    if e_j_next > max_ej:
                        e_j_next = max_ej
                    energies[j] = e_j_next
                    gained_j = float(energies[j]) - ej
                    diss_t = actual_loss_i - gained_j
                    if diss_t > 0.0:
                        t_d = tot_diss + diss_t
                        if abs(tot_diss) >= abs(diss_t):
                            comp_diss += (tot_diss - t_d) + diss_t
                        else:
                            comp_diss += (diss_t - t_d) + tot_diss
                        tot_diss = t_d
                    # Optional zero-loss mineral sharing during trophallaxis
                    mi = float(minerals[i])
                    mj = float(minerals[j])
                    m_room_j = float(max_minerals[j]) - mj
                    if mi > 0.15 and m_room_j > 0.005:
                        m_gift = 0.08 * mi
                        if m_gift > 0.05:
                            m_gift = 0.05
                        if m_gift > m_room_j:
                            m_gift = m_room_j
                        minerals[i] = mi - m_gift
                        actual_mg = mi - float(minerals[i])
                        minerals[j] = mj + actual_mg
                    voluntary_e[i] += np.float32(actual_loss_i)
                    if kin_ij > 0.0:
                        kin_bonus[i] += np.float32(0.22 * kin_ij * max(0.0, 1.0 - ej / (max_ej if max_ej > 1.0 else 1.0)))
                    icds[i] = 15
                    troph_cnt += 1
                    if troph_l_cnt < troph_cap:
                        out_troph_blobs[troph_l_cnt] = i
                        troph_l_cnt += 1
                    if kin_ij < 0.65 and hgt_cnt < hgt_cap:
                        out_hgt_src[hgt_cnt] = i
                        out_hgt_dst[hgt_cnt] = j
                        hgt_cnt += 1

                elif want_bite:
                    ej = float(energies[j])
                    ec_i = float(enz_carrion[i])
                    arm_j = float(g_armor[j])
                    if has_epi_armor:
                        ea_j = float(epi_armor_mult[j])
                        if ea_j < 0.35:
                            ea_j = 0.35
                        elif ea_j > 1.80:
                            ea_j = 1.80
                        arm_j *= ea_j
                    if arm_j < 0.0:
                        arm_j = 0.0
                    elif arm_j > 1.0:
                        arm_j = 1.0
                    col_j = int(colony_sizes[j])
                    if col_j < 1:
                        col_j = 1

                    # Physical biomechanics: combat power + PPMR (size_i/size_j) + pursuit speed ratio (speed_i/speed_j)
                    sz_i = float(gene_sizes[i])
                    sz_j = float(gene_sizes[j])
                    spd_i = float(gene_speeds[i])
                    spd_j = float(gene_speeds[j])
                    atk_cp = _effective_combat_power(sz_i, ei, ec_i, 0.0, 1)
                    def_cp = _effective_combat_power(sz_j, ej, float(enz_carrion[j]), 0.0, 1)

                    ppmr_r = sz_i / (sz_j if sz_j > 0.35 else 0.35)
                    ppmr_mult = ppmr_r ** 1.10
                    if ppmr_mult < 0.35:
                        ppmr_mult = 0.35
                    elif ppmr_mult > 1.85:
                        ppmr_mult = 1.85

                    spd_r = spd_i / (spd_j if spd_j > 0.30 else 0.30)
                    spd_mult = spd_r ** 0.90
                    if spd_mult < 0.28:
                        spd_mult = 0.28
                    elif spd_mult > 1.45:
                        spd_mult = 1.45

                    strike_req = 3.5 * (1.0 - 0.50 * (ec_i if ec_i < 1.0 else 1.0))
                    strike_ded = strike_req if strike_req < ei else ei
                    energies[i] = ei - strike_ded
                    strike_act = ei - float(energies[i])
                    ei = float(energies[i])
                    if strike_act > 0.0:
                        t_d = tot_diss + strike_act
                        if abs(tot_diss) >= abs(strike_act):
                            comp_diss += (tot_diss - t_d) + strike_act
                        else:
                            comp_diss += (strike_act - t_d) + tot_diss
                        tot_diss = t_d
                    if kin_ij <= 0.35:
                        voluntary_e[i] += np.float32(0.45 * strike_act)
                    else:
                        disgust_pain[i] += np.float32(0.22 * (kin_ij - 0.35))

                    # Armor damage reduction *(1 - 0.65*arm_j), log colony refuge, & 0.25x core shield
                    armor_mult = 1.0 - 0.65 * arm_j
                    col_refuge = 1.0 / (1.0 + predation_refuge_coeff * math.log1p(float(col_j - 1)))
                    core_shield = 0.25 if (int(bond_degrees[j]) >= 3 and col_j >= 4) else 1.0
                    base_dmg = 16.0 if ec_i >= 0.40 else 9.5
                    raw_dmg = (
                        base_dmg
                        * (atk_cp / (def_cp if def_cp > 0.35 else 0.35))
                        * ppmr_mult
                        * spd_mult
                        * armor_mult
                        * col_refuge
                        * core_shield
                    )
                    dmg = raw_dmg if raw_dmg < ej else ej
                    energies[j] = ej - dmg
                    actual_dmg = ej - float(energies[j])
                    ej_after = float(energies[j])

                    # Soil tile for victim j
                    if has_soil:
                        cj = int(float(xs[j]) * inv_ts)
                        rj = int(float(ys[j]) * inv_ts)
                        if cj < 0:
                            cj = 0
                        elif cj >= gw_s:
                            cj = gw_s - 1
                        if rj < 0:
                            rj = 0
                        elif rj >= gh_s:
                            rj = gh_s - 1
                    else:
                        rj = 0
                        cj = 0

                    # Exact E assimilation (carnivore meat-to-food_today reserve + direct ATP)
                    bite_assim = 0.08 + 0.88 * (ec_i ** 1.15)
                    if bite_assim > 0.92:
                        bite_assim = 0.92
                    if kin_ij > 0.35:
                        ka = 1.0 - 0.80 * kin_ij
                        bite_assim *= ka if ka > 0.20 else 0.20
                    assim_e = bite_assim * actual_dmg

                    actual_meat_e = 0.0
                    if has_ftod and ec_i >= 0.40 and assim_e > 0.0 and ei >= 42.0:
                        meat_share = 0.25 + 0.25 * ec_i
                        if meat_share > 0.45:
                            meat_share = 0.45
                        old_ft_i = float(foods_today[i])
                        old_sp_i = float(surplus_foods[i]) if has_surp else 0.0
                        max_fc_i = 3.4 * sz_i
                        room_fc_i = max_fc_i - (old_ft_i + old_sp_i)
                        if room_fc_i > 0.0:
                            meat_f_req = (assim_e * meat_share) / ENERGY_PER_FOOD
                            meat_f_add = meat_f_req if meat_f_req < room_fc_i else room_fc_i
                            foods_today[i] = old_ft_i + meat_f_add
                            actual_meat_e = (float(foods_today[i]) - old_ft_i) * ENERGY_PER_FOOD

                    direct_e_req = assim_e - actual_meat_e
                    if direct_e_req < 0.0:
                        direct_e_req = 0.0
                    max_ei = float(max_energies[i])
                    e_i_next = ei + direct_e_req
                    if e_i_next > max_ei:
                        e_i_next = max_ei
                    energies[i] = e_i_next
                    gained_i = float(energies[i]) - ei
                    ei = float(energies[i])
                    rem_v_e = actual_dmg - gained_i - actual_meat_e
                    if rem_v_e < 0.0:
                        rem_v_e = 0.0

                    # Exact zero-loss mineral transfer from victim bite wound
                    m_ovf_b = 0.0
                    if actual_dmg > 0.0 and ej > 1e-9:
                        mj_old = float(minerals[j])
                        m_taken = mj_old * (actual_dmg / ej)
                        if m_taken > mj_old:
                            m_taken = mj_old
                        minerals[j] = mj_old - m_taken
                        actual_mt = mj_old - float(minerals[j])
                        if actual_mt > 0.0:
                            mi_old = float(minerals[i])
                            m_room_i = float(max_minerals[i]) - mi_old
                            if m_room_i < 0.0:
                                m_room_i = 0.0
                            m_abs_i = actual_mt if actual_mt < m_room_i else m_room_i
                            minerals[i] = mi_old + m_abs_i
                            actual_m_abs = float(minerals[i]) - mi_old
                            m_ovf_b = actual_mt - actual_m_abs

                    # Lethal kill -> emit exact (E, M) floor carcass; non-lethal bite -> 50/50 humus/detritus + heat
                    is_lethal_carc = ej_after <= 0.0 and carc_cap > 0 and carc_cnt < carc_cap and (rem_v_e > 0.0 or m_ovf_b > 0.0)
                    if is_lethal_carc:
                        out_carc_victim[carc_cnt] = j
                        out_carc_e[carc_cnt] = rem_v_e
                        out_carc_m[carc_cnt] = m_ovf_b
                        carc_cnt += 1
                    else:
                        if rem_v_e > 0.0:
                            if has_soil:
                                scrap_e = 0.82 * rem_v_e
                                scrap_f = scrap_e / ENERGY_PER_FOOD
                                if has_humus:
                                    soil_humus[rj, cj] += 0.50 * scrap_f
                                    soil_detritus[rj, cj] += scrap_f - 0.50 * scrap_f
                                else:
                                    soil_detritus[rj, cj] += scrap_f
                                rem_heat = rem_v_e - scrap_e
                            else:
                                rem_heat = rem_v_e
                            if rem_heat > 0.0:
                                t_d = tot_diss + rem_heat
                                if abs(tot_diss) >= abs(rem_heat):
                                    comp_diss += (tot_diss - t_d) + rem_heat
                                else:
                                    comp_diss += (rem_heat - t_d) + tot_diss
                                tot_diss = t_d
                        if m_ovf_b > 0.0:
                            if has_soil_mo:
                                soil_mineral_org[rj, cj] += m_ovf_b
                            else:
                                minerals[j] = float(minerals[j]) + m_ovf_b

                    # Auto-Venom on bite hit (Spec §3.7): exact (dE_ven, dM_ven = (0.15/44)*dE_ven); skip corpses!
                    gv_i = float(g_venom[i])
                    if gv_i > 0.01 and actual_dmg > 0.0 and ei > 0.5 and ej_after > 0.0:
                        req_ve = 2.5 * gv_i
                        req_vm = (0.15 / ENERGY_PER_FOOD) * req_ve
                        avail_ve = ei if ei < req_ve else req_ve
                        mi_cur = float(minerals[i])
                        avail_vm = (mi_cur if mi_cur < req_vm else req_vm) if has_soil_mo else req_vm
                        phi_e = avail_ve / req_ve
                        phi_m = avail_vm / (req_vm if req_vm > 1e-12 else 1e-12)
                        phi_v = phi_e if phi_e < phi_m else phi_m
                        if phi_v > 0.0:
                            spend_ve = req_ve * phi_v
                            if spend_ve > ei:
                                spend_ve = ei
                            energies[i] = ei - spend_ve
                            act_ve = ei - float(energies[i])
                            ei = float(energies[i])
                            if act_ve > 0.0:
                                t_d = tot_diss + act_ve
                                if abs(tot_diss) >= abs(act_ve):
                                    comp_diss += (tot_diss - t_d) + act_ve
                                else:
                                    comp_diss += (act_ve - t_d) + tot_diss
                                tot_diss = t_d
                            if has_soil_mo:
                                spend_vm = req_vm * phi_v
                                if spend_vm > mi_cur:
                                    spend_vm = mi_cur
                                minerals[i] = mi_cur - spend_vm
                                act_vm = mi_cur - float(minerals[i])
                                if act_vm > 0.0:
                                    soil_mineral_org[ri, ci] += act_vm

                            # Self-toxicity guard if match(detox_attacker, venom_attacker) < venom_self_tox_thresh!
                            self_match = _detox_match_4d_scalar(
                                float(detox_vec[i, 0]), float(detox_vec[i, 1]),
                                float(detox_vec[i, 2]), float(detox_vec[i, 3]),
                                float(g_detox[i]),
                                float(venom_vec[i, 0]), float(venom_vec[i, 1]),
                                float(venom_vec[i, 2]), float(venom_vec[i, 3]),
                            )
                            if self_match < venom_self_tox_thresh and ei > 0.0:
                                s_gap = venom_self_tox_thresh - self_match
                                s_dmg = 4.5 * gv_i * phi_v * s_gap
                                if s_dmg > ei:
                                    s_dmg = ei
                                energies[i] = ei - s_dmg
                                act_sd = ei - float(energies[i])
                                ei = float(energies[i])
                                if act_sd > 0.0:
                                    t_d = tot_diss + act_sd
                                    if abs(tot_diss) >= abs(act_sd):
                                        comp_diss += (tot_diss - t_d) + act_sd
                                    else:
                                        comp_diss += (act_sd - t_d) + tot_diss
                                    tot_diss = t_d
                                disgust_pain[i] += np.float32(0.50 * s_gap)
                                mutagen_stress[i] += np.float32(0.80 * s_gap)

                            # Victim 4D detox defense (Taylor's Transdomain Bridge)
                            vic_match = _detox_match_4d_scalar(
                                float(detox_vec[j, 0]), float(detox_vec[j, 1]),
                                float(detox_vec[j, 2]), float(detox_vec[j, 3]),
                                float(g_detox[j]),
                                float(venom_vec[i, 0]), float(venom_vec[i, 1]),
                                float(venom_vec[i, 2]), float(venom_vec[i, 3]),
                            )
                            res_ven = 1.0 - vic_match
                            v_dmg = 11.0 * gv_i * phi_v * res_ven
                            if v_dmg > ej_after:
                                v_dmg = ej_after
                            energies[j] = ej_after - v_dmg
                            act_vd = ej_after - float(energies[j])
                            if act_vd > 0.0:
                                t_d = tot_diss + act_vd
                                if abs(tot_diss) >= abs(act_vd):
                                    comp_diss += (tot_diss - t_d) + act_vd
                                else:
                                    comp_diss += (act_vd - t_d) + tot_diss
                                tot_diss = t_d
                            disgust_pain[j] += np.float32(0.60 * res_ven)
                            mutagen_stress[j] += np.float32(1.10 * res_ven)
                            venom_cnt += 1

                    icds[i] = 9 if ec_i >= 0.40 else 18
                    bite_cnt += 1
                    if bite_l_cnt < bite_cap:
                        out_bite_blobs[bite_l_cnt] = i
                        bite_l_cnt += 1

        # 5. Anti-crowding shove (o_8 > 0.25)
        if not torp_i and has_valid_peer and n_cols > 8 and ei > 5.0 and pdist < 36.0:
            act_sh = float(actions_batch[i, 8])
            if act_sh > 0.25:
                dx_s = float(xs[j]) - bx
                dy_s = float(ys[j]) - by
                ds_mag = math.hypot(dx_s, dy_s)
                if ds_mag < 36.0:
                    if ds_mag < 1e-4:
                        nx_s = math.cos(float(headings[i]))
                        ny_s = math.sin(float(headings[i]))
                        ds_mag = 1.0
                    else:
                        nx_s = dx_s / ds_mag
                        ny_s = dy_s / ds_mag
                    ov = 1.0 - ds_mag / 36.0
                    f_sh = 3.6 * ov * act_sh * dt_scale
                    mr = float(gene_sizes[i]) / (float(gene_sizes[j]) if float(gene_sizes[j]) > 0.35 else 0.35)
                    if mr < 0.35:
                        mr = 0.35
                    elif mr > 2.2:
                        mr = 2.2
                    vxs[j] += nx_s * (f_sh * mr)
                    vys[j] += ny_s * (f_sh * mr)
                    vxs[i] -= nx_s * (f_sh * 0.35 / mr)
                    vys[i] -= ny_s * (f_sh * 0.35 / mr)
                    sc_req = 0.05 * act_sh * dt_scale
                    sc_ded = sc_req if sc_req < ei else ei
                    energies[i] = ei - sc_ded
                    act_sc = ei - float(energies[i])
                    ei = float(energies[i])
                    if act_sc > 0.0:
                        t_d = tot_diss + act_sc
                        if abs(tot_diss) >= abs(act_sc):
                            comp_diss += (tot_diss - t_d) + act_sc
                        else:
                            comp_diss += (act_sc - t_d) + tot_diss
                        tot_diss = t_d
                        voluntary_e[i] += np.float32(act_sc)
                    shove_cnt += 1

        # 6. Shelter / Nest Construction (o_9 > 0.55, Liebig E + M transfer into new rock)
        built_this_tick = False
        if not torp_i and n_cols > 9 and int(ecds[i]) <= 0 and nest_cnt < nest_cap:
            if float(actions_batch[i, 9]) > 0.55 and ei > 55.0 and pdist_gate > 38.0:
                mi_cur = float(minerals[i])
                if ei > nest_e_cost + 5.0 and mi_cur >= nest_m_cost:
                    hd_i = float(headings[i])
                    wdist = float(body_radii[i]) + 22.0
                    cx_n = bx - math.cos(hd_i) * wdist
                    cy_n = by - math.sin(hd_i) * wdist
                    if cx_n < 60.0:
                        cx_n = 60.0
                    elif cx_n > world_w - 60.0:
                        cx_n = world_w - 60.0
                    if cy_n < 60.0:
                        cy_n = 60.0
                    elif cy_n > world_h - 60.0:
                        cy_n = world_h - 60.0
                    tx_n = -math.sin(hd_i) * 14.0
                    ty_n = math.cos(hd_i) * 14.0
                    x1_n = cx_n - tx_n
                    y1_n = cy_n - ty_n
                    x2_n = cx_n + tx_n
                    y2_n = cy_n + ty_n
                    energies[i] = ei - nest_e_cost
                    inv_e = ei - float(energies[i])
                    ei = float(energies[i])
                    minerals[i] = mi_cur - nest_m_cost
                    inv_m = mi_cur - float(minerals[i])
                    out_nest_blob[nest_cnt] = i
                    out_nest_coords[nest_cnt, 0] = np.float32(x1_n)
                    out_nest_coords[nest_cnt, 1] = np.float32(y1_n)
                    out_nest_coords[nest_cnt, 2] = np.float32(x2_n)
                    out_nest_coords[nest_cnt, 3] = np.float32(y2_n)
                    out_nest_e[nest_cnt] = inv_e
                    out_nest_m[nest_cnt] = inv_m
                    nest_cnt += 1
                    ecds[i] = 240
                    voluntary_e[i] += np.float32(0.85 * inv_e)
                    built_this_tick = True

        # 6b. Compact stash candidate extraction (o_5 > 0.45, post-nest ecds check)
        if stash_cap > 0 and not torp_i and n_cols > 5 and has_surp:
            if float(actions_batch[i, 5]) > 0.45 and int(ecds[i]) <= 0 and float(surplus_foods[i]) >= 0.28:
                if stash_cnt < stash_cap:
                    out_stash_cands[stash_cnt] = i
                    stash_cnt += 1

        # 7. Rock Mining (o_7 > 0.35): exact E + M extraction from depleted rock store
        if not torp_i and not built_this_tick and n_cols > 7 and n_rocks > 0 and ei > 10.0:
            act_mine = float(actions_batch[i, 7])
            if act_mine > 0.35:
                reach_m = float(body_radii[i]) + 22.0
                best_r = -1
                best_rd2 = 1e30
                if use_rock_csr and reach_m <= 64.0:
                    gx_r = int(bx * rock_inv_cell)
                    gy_r = int(by * rock_inv_cell)
                    if 0 <= gx_r < rock_gw and 0 <= gy_r < rock_gh:
                        rcell = gx_r * rock_gh + gy_r
                        for k in range(rock_offsets[rcell], rock_offsets[rcell + 1]):
                            r_idx = int(rock_indices[k])
                            if float(rock_hp[r_idx]) <= 0.0:
                                continue
                            _, _, d2_r = _capsule_closest_d2(
                                bx, by, rock_x1[r_idx], rock_y1[r_idx], rock_dx[r_idx], rock_dy[r_idx], rock_inv_l2[r_idx]
                            )
                            thr_r = float(rock_r[r_idx]) + reach_m
                            if d2_r <= thr_r * thr_r and d2_r < best_rd2:
                                best_rd2 = d2_r
                                best_r = r_idx
                else:
                    for r_idx in range(n_rocks):
                        if float(rock_hp[r_idx]) <= 0.0:
                            continue
                        rx1_m = float(rock_x1[r_idx])
                        ry1_m = float(rock_y1[r_idx])
                        rdx_m = float(rock_dx[r_idx])
                        rdy_m = float(rock_dy[r_idx])
                        thr_r = float(rock_r[r_idx]) + reach_m
                        if rdx_m >= 0.0:
                            if bx < rx1_m - thr_r or bx > rx1_m + rdx_m + thr_r:
                                continue
                        else:
                            if bx < rx1_m + rdx_m - thr_r or bx > rx1_m + thr_r:
                                continue
                        if rdy_m >= 0.0:
                            if by < ry1_m - thr_r or by > ry1_m + rdy_m + thr_r:
                                continue
                        else:
                            if by < ry1_m + rdy_m - thr_r or by > ry1_m + thr_r:
                                continue
                        _, _, d2_r = _capsule_closest_d2(
                            bx, by, rx1_m, ry1_m, rdx_m, rdy_m, rock_inv_l2[r_idx]
                        )
                        if d2_r <= thr_r * thr_r and d2_r < best_rd2:
                            best_rd2 = d2_r
                            best_r = r_idx

                if best_r >= 0:
                    rock_hit_cnt += 1
                    mc_req = 0.45 * act_mine * dt_scale
                    mc_ded = mc_req if mc_req < ei else ei
                    energies[i] = ei - mc_ded
                    act_mc = ei - float(energies[i])
                    ei = float(energies[i])
                    if act_mc > 0.0:
                        t_d = tot_diss + act_mc
                        if abs(tot_diss) >= abs(act_mc):
                            comp_diss += (tot_diss - t_d) + act_mc
                        else:
                            comp_diss += (act_mc - t_d) + tot_diss
                        tot_diss = t_d
                        voluntary_e[i] += np.float32(act_mc)

                    cp_m = _effective_combat_power(
                        float(gene_sizes[i]), ei, float(enz_carrion[i]), 0.0, 1
                    )
                    new_hp = float(rock_hp[best_r]) - (12.0 + 6.0 * cp_m) * act_mine * dt_scale
                    rock_hp[best_r] = new_hp if new_hp > 0.0 else 0.0

                    if rock_hp[best_r] <= 0.0:
                        mine_break_cnt += 1
                        if mine_brk_l_cnt < mine_brk_cap:
                            out_mine_broken[mine_brk_l_cnt] = best_r
                            out_mine_breaker[mine_brk_l_cnt] = i
                            mine_brk_l_cnt += 1
                        mid_x = float(rock_x1[best_r]) + 0.5 * float(rock_dx[best_r])
                        mid_y = float(rock_y1[best_r]) + 0.5 * float(rock_dy[best_r])
                        if has_soil:
                            rc_m = int(mid_x * inv_ts)
                            rr_m = int(mid_y * inv_ts)
                            if rc_m < 0:
                                rc_m = 0
                            elif rc_m >= gw_s:
                                rc_m = gw_s - 1
                            if rr_m < 0:
                                rr_m = 0
                            elif rr_m >= gh_s:
                                rr_m = gh_s - 1
                        else:
                            rr_m = 0
                            rc_m = 0

                        ef_m = float(enz_fungus[i])
                        is_self_nest = (
                            has_self_nest_guard
                            and int(rock_is_nest[best_r]) != 0
                            and int(rock_creator_ids[best_r]) > 0
                            and int(rock_creator_ids[best_r]) == int(blob_ids[i])
                        )
                        # Exact E extraction from rock_stored_energy (in blob-E); self-nest returns 0 E (anti-wireheading!)
                        st_e = float(rock_stored_energy[best_r])
                        if st_e > 0.0:
                            rock_stored_energy[best_r] = 0.0
                            if is_self_nest:
                                act_ge = 0.0
                                voluntary_e[i] = np.float32(0.0)
                            else:
                                ashare = 0.20 + 0.35 * ef_m
                                if ashare > 0.55:
                                    ashare = 0.55
                                room_e = float(max_energies[i]) - ei
                                if room_e < 0.0:
                                    room_e = 0.0
                                gain_e = st_e * ashare
                                if gain_e > room_e:
                                    gain_e = room_e
                                energies[i] = ei + gain_e
                                act_ge = float(energies[i]) - ei
                                ei = float(energies[i])
                            rem_re = st_e - act_ge
                            if rem_re > 0.0:
                                if has_nutr:
                                    rec_e = 0.85 * rem_re
                                    soil_nutrients[rr_m, rc_m] += rec_e / ENERGY_PER_FOOD
                                    diss_re = rem_re - rec_e
                                else:
                                    diss_re = rem_re
                                if diss_re > 0.0:
                                    t_d = tot_diss + diss_re
                                    if abs(tot_diss) >= abs(diss_re):
                                        comp_diss += (tot_diss - t_d) + diss_re
                                    else:
                                        comp_diss += (diss_re - t_d) + tot_diss
                                    tot_diss = t_d

                        # Exact zero-loss M extraction from rock_mineral_store (in M_std)
                        st_m = float(rock_mineral_store[best_r])
                        if st_m > 0.0:
                            rock_mineral_store[best_r] = 0.0
                            mshare = 0.25 + 0.40 * ef_m
                            if mshare > 0.65:
                                mshare = 0.65
                            mi_old = float(minerals[i])
                            room_m = float(max_minerals[i]) - mi_old
                            if room_m < 0.0:
                                room_m = 0.0
                            gain_m = st_m * mshare
                            if gain_m > room_m:
                                gain_m = room_m
                            minerals[i] = mi_old + gain_m
                            act_gm = float(minerals[i]) - mi_old
                            rem_rm = st_m - act_gm
                            if rem_rm > 0.0:
                                if has_soil_mi:
                                    soil_mineral_inorg[rr_m, rc_m] += rem_rm
                                else:
                                    minerals[i] = float(minerals[i]) + rem_rm

    if len(out_carc_count) > 0:
        out_carc_count[0] = carc_cnt
    if len(out_pher_diss) > 0:
        out_pher_diss[0] = pher_diss + comp_pher_diss
    if len(out_counts_ext) >= 6:
        out_counts_ext[0] = adh_cnt
        out_counts_ext[1] = stash_cnt
        out_counts_ext[2] = mine_brk_l_cnt
        out_counts_ext[3] = troph_l_cnt
        out_counts_ext[4] = bite_l_cnt
        out_counts_ext[5] = rock_hit_cnt
    if len(out_counts_ext) >= 7:
        out_counts_ext[6] = pher_mask
    return (
        tot_diss + comp_diss,
        troph_cnt,
        bite_cnt,
        venom_cnt,
        mine_break_cnt,
        shove_cnt,
        nest_cnt,
        contact_cnt,
        hgt_cnt,
    )


def fused_interactions_multicell_pathogen_numba(
    n_blobs: int,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: np.ndarray,
    vys: np.ndarray,
    headings: np.ndarray,
    energies: np.ndarray,
    max_energies: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    body_radii: np.ndarray,
    gene_sizes: np.ndarray,
    gene_speeds: np.ndarray,
    gene_senses: np.ndarray,
    gene_hues: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    g_armor: np.ndarray,
    g_venom: np.ndarray,
    venom_vec: np.ndarray,
    g_detox: np.ndarray,
    detox_vec: np.ndarray,
    colony_sizes: np.ndarray,
    bond_degrees: np.ndarray,
    bond_peer: np.ndarray,
    inf_strain: np.ndarray,
    inf_load: np.ndarray,
    is_torpor: np.ndarray,
    icds: np.ndarray,
    ecds: np.ndarray,
    min_p_idxs: np.ndarray,
    min_p_dists: np.ndarray,
    actions_batch: np.ndarray,
    voluntary_e: np.ndarray,
    disgust_pain: np.ndarray,
    kin_bonus: np.ndarray,
    mutagen_stress: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_hp: np.ndarray,
    rock_stored_energy: np.ndarray,
    rock_mineral_store: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    rock_inv_cell: float,
    rock_gw: int,
    rock_gh: int,
    soil_nutrients: np.ndarray,
    soil_humus: np.ndarray,
    soil_detritus: np.ndarray,
    soil_mineral_inorg: np.ndarray,
    soil_mineral_org: np.ndarray,
    soil_pheromones: np.ndarray,
    tile_size: float,
    world_w: float,
    world_h: float,
    dt_scale: float,
    nest_e_cost: float,
    nest_m_cost: float,
    max_new_nests: int,
    out_adhesion_cmd: np.ndarray,
    out_nest_blob: np.ndarray,
    out_nest_coords: np.ndarray,
    out_nest_e: np.ndarray,
    out_nest_m: np.ndarray,
    out_contact_src: np.ndarray,
    out_contact_dst: np.ndarray,
    out_contact_bonded: np.ndarray,
    out_hgt_src: np.ndarray,
    out_hgt_dst: np.ndarray,
    foods_today: np.ndarray = _EMPTY_F64,
    surplus_foods: np.ndarray = _EMPTY_F64,
    out_carc_victim: np.ndarray = _EMPTY_I32,
    out_carc_e: np.ndarray = _EMPTY_F64,
    out_carc_m: np.ndarray = _EMPTY_F64,
    out_carc_count: np.ndarray = _EMPTY_I32,
    # Opt #6 backward-compatible trailing extensions
    age_ticks: np.ndarray = _EMPTY_I32,
    has_parent: np.ndarray = _EMPTY_I32,
    out_adhesion_cands: np.ndarray = _EMPTY_I32,
    out_stash_cands: np.ndarray = _EMPTY_I32,
    out_mine_broken: np.ndarray = _EMPTY_I32,
    out_mine_breaker: np.ndarray = _EMPTY_I32,
    out_troph_blobs: np.ndarray = _EMPTY_I32,
    out_bite_blobs: np.ndarray = _EMPTY_I32,
    out_counts_ext: np.ndarray = _EMPTY_I32,
    # Phase 2 backward-compatible trailing extensions
    has_soil: Optional[bool] = None,
    epi_armor_mult: Optional[np.ndarray] = None,
    blob_ids: Optional[np.ndarray] = None,
    rock_creator_ids: Optional[np.ndarray] = None,
    rock_is_nest: Optional[np.ndarray] = None,
    out_pher_diss: Optional[np.ndarray] = None,
    pheromone_emit_cost: float = 0.0035,
    venom_self_tox_thresh: float = 0.70,
    predation_refuge_coeff: float = 0.35,
) -> Tuple[float, int, int, int, int, int, int, int, int]:
    """
    Zero-descriptor SoA Step-8 interaction kernel with strict IEEE-754 float64 dual E+M conservation:
    - Trophallaxis (``o_3 > 0.35``): exact E+M gift + kinship bonus + HGT pair hook
    - Predation + Auto-Venom (``o_4 > 0.35``) + optional defender ``epi_armor_mult`` & inline newborn grace shield
    - Rock mining (``o_7 > 0.35``): exact E+M extraction + inline self-nest anti-wireheading guard
    - Anti-crowding shove (``o_8 > 0.25``): mass-weighted repulsive impulse + recoil
    - Shelter/nest construction (``o_9 > 0.55``): Liebig exact ``(E, M)`` transfer into new rock
    - Pheromone secretion (``o_13`` centered deadzone ``[-0.42, +0.35]``): exact ``pheromone_emit_cost*intensity``
      with optional separate ``out_pher_diss[0]`` sub-portion and 3-bit emission mask in ``out_counts_ext[6]``
    - Deduplicated contact pathogen emission (``i -> j`` + all bonded peers ``bp != j``).
    Returns ``(diss_blob_e, troph_cnt, bite_cnt, venom_cnt, mine_break_cnt, shove_cnt, nest_cnt, contact_cnt, hgt_cnt)``.
    """
    s_det = soil_detritus if (soil_detritus is not None and soil_detritus.ndim == 2) else _EMPTY_2D_F64
    s_hum = soil_humus if (soil_humus is not None and soil_humus.ndim == 2) else _EMPTY_2D_F64
    s_nut = soil_nutrients if (soil_nutrients is not None and soil_nutrients.ndim == 2) else _EMPTY_2D_F64
    s_mi = soil_mineral_inorg if (soil_mineral_inorg is not None and soil_mineral_inorg.ndim == 2) else _EMPTY_2D_F64
    s_mo = soil_mineral_org if (soil_mineral_org is not None and soil_mineral_org.ndim == 2) else _EMPTY_2D_F64
    s_ph = soil_pheromones if (soil_pheromones is not None and soil_pheromones.ndim == 3) else _EMPTY_3D_F32
    bp_arr = bond_peer if (bond_peer is not None and bond_peer.ndim == 2) else _EMPTY_2D_I32
    nc_arr = out_nest_coords if (out_nest_coords is not None and out_nest_coords.ndim == 2) else _EMPTY_2D_F32

    inferred_soil = s_det.shape[0] > 0 and s_det.shape[1] > 0 and float(tile_size) > 0.0
    eff_has_soil = inferred_soil if has_soil is None else (bool(has_soil) and inferred_soil)

    has_epi_arm = epi_armor_mult is not None and len(epi_armor_mult) >= n_blobs
    eam = epi_armor_mult if has_epi_arm else _EMPTY_F32

    n_rocks = len(rock_x1)
    has_sng = (
        blob_ids is not None
        and rock_creator_ids is not None
        and rock_is_nest is not None
        and len(blob_ids) >= n_blobs
        and len(rock_creator_ids) >= n_rocks
        and len(rock_is_nest) >= n_rocks
    )
    bids_arr = blob_ids if has_sng else _EMPTY_U32
    rcid_arr = rock_creator_ids if has_sng else _EMPTY_I32
    rnest_arr = rock_is_nest if has_sng else _EMPTY_U8
    opd_arr = out_pher_diss if out_pher_diss is not None else _EMPTY_F64

    return _fused_interactions_multicell_pathogen_inner(
        n_blobs,
        xs, ys, vxs, vys, headings,
        energies, max_energies, minerals, max_minerals,
        body_radii, gene_sizes, gene_speeds, gene_senses, gene_hues,
        enz_flora, enz_carrion, enz_fungus,
        g_armor, g_venom, venom_vec, g_detox, detox_vec,
        colony_sizes, bond_degrees, bp_arr,
        inf_strain, inf_load, is_torpor, icds, ecds,
        min_p_idxs, min_p_dists, actions_batch,
        voluntary_e, disgust_pain, kin_bonus, mutagen_stress,
        rock_x1, rock_y1, rock_dx, rock_dy, rock_inv_l2, rock_r,
        rock_hp, rock_stored_energy, rock_mineral_store,
        rock_offsets, rock_indices, float(rock_inv_cell), int(rock_gw), int(rock_gh),
        s_nut, s_hum, s_det, s_mi, s_mo, s_ph,
        float(tile_size), float(world_w), float(world_h), float(dt_scale),
        float(nest_e_cost), float(nest_m_cost), int(max_new_nests),
        out_adhesion_cmd, out_nest_blob, nc_arr, out_nest_e, out_nest_m,
        out_contact_src, out_contact_dst, out_contact_bonded,
        out_hgt_src, out_hgt_dst,
        foods_today if foods_today is not None else _EMPTY_F64,
        surplus_foods if surplus_foods is not None else _EMPTY_F64,
        out_carc_victim if out_carc_victim is not None else _EMPTY_I32,
        out_carc_e if out_carc_e is not None else _EMPTY_F64,
        out_carc_m if out_carc_m is not None else _EMPTY_F64,
        out_carc_count if out_carc_count is not None else _EMPTY_I32,
        age_ticks if age_ticks is not None else _EMPTY_I32,
        has_parent if has_parent is not None else _EMPTY_I32,
        out_adhesion_cands if out_adhesion_cands is not None else _EMPTY_I32,
        out_stash_cands if out_stash_cands is not None else _EMPTY_I32,
        out_mine_broken if out_mine_broken is not None else _EMPTY_I32,
        out_mine_breaker if out_mine_breaker is not None else _EMPTY_I32,
        out_troph_blobs if out_troph_blobs is not None else _EMPTY_I32,
        out_bite_blobs if out_bite_blobs is not None else _EMPTY_I32,
        out_counts_ext if out_counts_ext is not None else _EMPTY_I32,
        eff_has_soil, eam, has_epi_arm,
        bids_arr, rcid_arr, rnest_arr, has_sng,
        opd_arr,
        float(pheromone_emit_cost), float(venom_self_tox_thresh), float(predation_refuge_coeff),
    )


# ---------------------------------------------------------------------------
# 5. Fused Vectorized Mate Scan Kernel (`fused_mate_scan_numba`)
# ---------------------------------------------------------------------------

@njit(inline="always", fastmath=True)
def _mhc_diploid_dissim_s5(
    mhc_a: np.ndarray, mhc_b: np.ndarray, i: int, j: int,
) -> float:
    """Mean normalized pairwise Euclidean dissimilarity across diploid S^5 (R=1.6) MHC alleles in [0, 1]."""
    d_aa = 0.0
    d_ab = 0.0
    d_ba = 0.0
    d_bb = 0.0
    for k in range(6):
        ai = float(mhc_a[i, k])
        bi = float(mhc_b[i, k])
        aj = float(mhc_a[j, k])
        bj = float(mhc_b[j, k])
        v0 = ai - aj
        v1 = ai - bj
        v2 = bi - aj
        v3 = bi - bj
        d_aa += v0 * v0
        d_ab += v1 * v1
        d_ba += v2 * v2
        d_bb += v3 * v3
    mean_d = 0.25 * (math.sqrt(d_aa) + math.sqrt(d_ab) + math.sqrt(d_ba) + math.sqrt(d_bb))
    # Max diameter on S^5 radius 1.6 is 3.2
    norm_d = mean_d * (1.0 / 3.2)
    return 1.0 if norm_d > 1.0 else norm_d


@njit(nogil=True, fastmath=True)
def _fused_mate_scan_one(
    k: int,
    cand_indices: np.ndarray,
    n_living: int,
    xs: np.ndarray,
    ys: np.ndarray,
    energies: np.ndarray,
    minerals: np.ndarray,
    hues: np.ndarray,
    speeds: np.ndarray,
    senses: np.ndarray,
    sizes: np.ndarray,
    ef: np.ndarray,
    ec: np.ndarray,
    em: np.ndarray,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    has_mhc: bool,
    inf_load: np.ndarray,
    is_torpor: np.ndarray,
    life_stage: np.ndarray,
    act_bite: np.ndarray,
    act_mate: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    kin_min: float,
    mate_thresh: float,
    has_mate_gate: bool,
    min_partner_energy: float,
    min_partner_mineral: float,
    mhc_pref_weight: float,
    hz_health_weight: float,
    lock_juveniles: bool,
    out: np.ndarray,
    use_blob_csr: bool,
    b_csr_offsets: np.ndarray,
    b_csr_idx: np.ndarray,
    b_csr_x: np.ndarray,
    b_csr_y: np.ndarray,
) -> None:
    c_i = int(cand_indices[k])
    if c_i < 0 or c_i >= n_living:
        out[k] = -1
        return
    if is_torpor[c_i] or (lock_juveniles and int(life_stage[c_i]) == 0):
        out[k] = -1
        return
    ec_i = float(ec[c_i])
    if has_mate_gate:
        bite_cap_i = 0.92 if ec_i >= 0.40 else 0.68
        if float(act_mate[c_i]) < mate_thresh or float(act_bite[c_i]) > bite_cap_i:
            out[k] = -1
            return

    ef_i = float(ef[c_i])
    em_i = float(em[c_i])
    base_rad = 260.0 if n_living >= 45 else (225.0 if n_living >= 5 else 165.0)
    mate_rad = 360.0 if ec_i >= 0.45 else (320.0 if em_i >= 0.45 else base_rad)
    mate_r2 = mate_rad * mate_rad
    inv_rad = 1.0 / mate_rad

    xi = float(xs[c_i])
    yi = float(ys[c_i])
    hue_i = float(hues[c_i])
    spd_i = float(speeds[c_i])
    sns_i = float(senses[c_i])
    sz_i = float(sizes[c_i])

    if gw <= 0 or gh <= 0:
        out[k] = -1
        return
    max_gx = gw - 1
    max_gy = gh - 1
    inv_c = inv_cell if inv_cell > 1e-9 else (1.0 / 256.0)
    cell_size = 1.0 / inv_c
    gx0 = int((xi - mate_rad) * inv_c)
    gx1 = int((xi + mate_rad) * inv_c)
    gy0 = int((yi - mate_rad) * inv_c)
    gy1 = int((yi + mate_rad) * inv_c)
    if gx0 < 0:
        gx0 = 0
    if gx1 > max_gx:
        gx1 = max_gx
    if gy0 < 0:
        gy0 = 0
    if gy1 > max_gy:
        gy1 = max_gy

    best_j = -1
    best_score = -1.0

    if use_blob_csr:
        for gx in range(gx0, gx1 + 1):
            dx_c = 0.0
            if gx > 0:
                x_lo = float(gx) * cell_size
                if xi < x_lo:
                    dx_c = x_lo - xi
            if gx < max_gx:
                x_hi = float(gx + 1) * cell_size
                if xi > x_hi:
                    dx_c = xi - x_hi
            dx_c2 = dx_c * dx_c
            if dx_c2 > mate_r2:
                continue
            col_off = gx * gh
            for gy in range(gy0, gy1 + 1):
                dy_c = 0.0
                if gy > 0:
                    y_lo = float(gy) * cell_size
                    if yi < y_lo:
                        dy_c = y_lo - yi
                if gy < max_gy:
                    y_hi = float(gy + 1) * cell_size
                    if yi > y_hi:
                        dy_c = yi - y_hi
                if dx_c2 + dy_c * dy_c > mate_r2:
                    continue
                cell_id = col_off + gy
                for m_k in range(int(b_csr_offsets[cell_id]), int(b_csr_offsets[cell_id + 1])):
                    dx = float(b_csr_x[m_k]) - xi
                    dy = float(b_csr_y[m_k]) - yi
                    d2 = dx * dx + dy * dy
                    if d2 <= mate_r2:
                        j = int(b_csr_idx[m_k])
                        if (
                            j != c_i
                            and float(energies[j]) > min_partner_energy
                            and float(minerals[j]) >= min_partner_mineral
                            and (not is_torpor[j])
                            and (not (lock_juveniles and int(life_stage[j]) == 0))
                        ):
                            ok = True
                            if has_mate_gate:
                                bite_cap_j = 0.92 if float(ec[j]) >= 0.40 else 0.68
                                if float(act_mate[j]) < mate_thresh or float(act_bite[j]) > bite_cap_j:
                                    ok = False
                            if ok:
                                raw_dh = abs(hue_i - float(hues[j])) % 360.0
                                dh = raw_dh if raw_dh <= 360.0 - raw_dh else 360.0 - raw_dh
                                df = ef_i - float(ef[j])
                                dc = ec_i - float(ec[j])
                                dm = em_i - float(em[j])
                                dg = (
                                    dh / 180.0
                                    + abs(spd_i - float(speeds[j])) / 1.3
                                    + abs(sns_i - float(senses[j])) / 1.3
                                    + abs(sz_i - float(sizes[j])) / 0.95
                                    + 1.2 * math.sqrt(df * df + dc * dc + dm * dm)
                                )
                                if 2.0 * math.exp(-dg) - 1.0 >= kin_min:
                                    dist = math.sqrt(d2)
                                    prox = 1.0 - dist * inv_rad
                                    if prox < 0.05:
                                        prox = 0.05
                                    hz = 1.0 - 1.2 * float(inf_load[j])
                                    if hz < 0.0:
                                        hz = 0.0
                                    elif hz > 1.0:
                                        hz = 1.0
                                    mhc_d = _mhc_diploid_dissim_s5(mhc_a, mhc_b, c_i, j) if has_mhc else 0.5
                                    score = prox * (0.40 + mhc_pref_weight * mhc_d + hz_health_weight * hz)
                                    if score > best_score:
                                        best_score = score
                                        best_j = j
    else:
        for gx in range(gx0, gx1 + 1):
            dx_c = 0.0
            if gx > 0:
                x_lo = float(gx) * cell_size
                if xi < x_lo:
                    dx_c = x_lo - xi
            if gx < max_gx:
                x_hi = float(gx + 1) * cell_size
                if xi > x_hi:
                    dx_c = xi - x_hi
            dx_c2 = dx_c * dx_c
            if dx_c2 > mate_r2:
                continue
            col_off = gx * gh
            for gy in range(gy0, gy1 + 1):
                dy_c = 0.0
                if gy > 0:
                    y_lo = float(gy) * cell_size
                    if yi < y_lo:
                        dy_c = y_lo - yi
                if gy < max_gy:
                    y_hi = float(gy + 1) * cell_size
                    if yi > y_hi:
                        dy_c = yi - y_hi
                if dx_c2 + dy_c * dy_c > mate_r2:
                    continue
                j = int(b_head[col_off + gy])
                while j != -1:
                    if (
                        j != c_i
                        and float(energies[j]) > min_partner_energy
                        and float(minerals[j]) >= min_partner_mineral
                        and (not is_torpor[j])
                        and (not (lock_juveniles and int(life_stage[j]) == 0))
                    ):
                        dx = float(xs[j]) - xi
                        dy = float(ys[j]) - yi
                        d2 = dx * dx + dy * dy
                        if d2 <= mate_r2:
                            ok = True
                            if has_mate_gate:
                                bite_cap_j = 0.92 if float(ec[j]) >= 0.40 else 0.68
                                if float(act_mate[j]) < mate_thresh or float(act_bite[j]) > bite_cap_j:
                                    ok = False
                            if ok:
                                raw_dh = abs(hue_i - float(hues[j])) % 360.0
                                dh = raw_dh if raw_dh <= 360.0 - raw_dh else 360.0 - raw_dh
                                df = ef_i - float(ef[j])
                                dc = ec_i - float(ec[j])
                                dm = em_i - float(em[j])
                                dg = (
                                    dh / 180.0
                                    + abs(spd_i - float(speeds[j])) / 1.3
                                    + abs(sns_i - float(senses[j])) / 1.3
                                    + abs(sz_i - float(sizes[j])) / 0.95
                                    + 1.2 * math.sqrt(df * df + dc * dc + dm * dm)
                                )
                                if 2.0 * math.exp(-dg) - 1.0 >= kin_min:
                                    dist = math.sqrt(d2)
                                    prox = 1.0 - dist * inv_rad
                                    if prox < 0.05:
                                        prox = 0.05
                                    hz = 1.0 - 1.2 * float(inf_load[j])
                                    if hz < 0.0:
                                        hz = 0.0
                                    elif hz > 1.0:
                                        hz = 1.0
                                    mhc_d = _mhc_diploid_dissim_s5(mhc_a, mhc_b, c_i, j) if has_mhc else 0.5
                                    score = prox * (0.40 + mhc_pref_weight * mhc_d + hz_health_weight * hz)
                                    if score > best_score:
                                        best_score = score
                                        best_j = j
                    j = int(b_next[j])
    out[k] = best_j


@njit(nogil=True, fastmath=True, cache=True)
def _fused_mate_scan_serial(
    cand_indices: np.ndarray, n_living: int, xs: np.ndarray, ys: np.ndarray,
    energies: np.ndarray, minerals: np.ndarray, hues: np.ndarray, speeds: np.ndarray,
    senses: np.ndarray, sizes: np.ndarray, ef: np.ndarray, ec: np.ndarray, em: np.ndarray,
    mhc_a: np.ndarray, mhc_b: np.ndarray, has_mhc: bool, inf_load: np.ndarray,
    is_torpor: np.ndarray, life_stage: np.ndarray, act_bite: np.ndarray, act_mate: np.ndarray,
    b_head: np.ndarray, b_next: np.ndarray, inv_cell: float, gw: int, gh: int,
    kin_min: float, mate_thresh: float, has_mate_gate: bool,
    min_partner_energy: float, min_partner_mineral: float,
    mhc_pref_weight: float, hz_health_weight: float, lock_juveniles: bool,
    out: np.ndarray,
    use_blob_csr: bool, b_csr_offsets: np.ndarray, b_csr_idx: np.ndarray, b_csr_x: np.ndarray, b_csr_y: np.ndarray,
) -> None:
    n_cands = len(cand_indices)
    for k in range(n_cands):
        _fused_mate_scan_one(
            k, cand_indices, n_living, xs, ys, energies, minerals, hues, speeds, senses, sizes,
            ef, ec, em, mhc_a, mhc_b, has_mhc, inf_load, is_torpor, life_stage, act_bite, act_mate,
            b_head, b_next, inv_cell, gw, gh, kin_min, mate_thresh, has_mate_gate,
            min_partner_energy, min_partner_mineral, mhc_pref_weight, hz_health_weight, lock_juveniles, out,
            use_blob_csr, b_csr_offsets, b_csr_idx, b_csr_x, b_csr_y,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _fused_mate_scan_parallel(
    cand_indices: np.ndarray, n_living: int, xs: np.ndarray, ys: np.ndarray,
    energies: np.ndarray, minerals: np.ndarray, hues: np.ndarray, speeds: np.ndarray,
    senses: np.ndarray, sizes: np.ndarray, ef: np.ndarray, ec: np.ndarray, em: np.ndarray,
    mhc_a: np.ndarray, mhc_b: np.ndarray, has_mhc: bool, inf_load: np.ndarray,
    is_torpor: np.ndarray, life_stage: np.ndarray, act_bite: np.ndarray, act_mate: np.ndarray,
    b_head: np.ndarray, b_next: np.ndarray, inv_cell: float, gw: int, gh: int,
    kin_min: float, mate_thresh: float, has_mate_gate: bool,
    min_partner_energy: float, min_partner_mineral: float,
    mhc_pref_weight: float, hz_health_weight: float, lock_juveniles: bool,
    out: np.ndarray,
    use_blob_csr: bool, b_csr_offsets: np.ndarray, b_csr_idx: np.ndarray, b_csr_x: np.ndarray, b_csr_y: np.ndarray,
) -> None:
    n_cands = len(cand_indices)
    for k in prange(n_cands):
        _fused_mate_scan_one(
            k, cand_indices, n_living, xs, ys, energies, minerals, hues, speeds, senses, sizes,
            ef, ec, em, mhc_a, mhc_b, has_mhc, inf_load, is_torpor, life_stage, act_bite, act_mate,
            b_head, b_next, inv_cell, gw, gh, kin_min, mate_thresh, has_mate_gate,
            min_partner_energy, min_partner_mineral, mhc_pref_weight, hz_health_weight, lock_juveniles, out,
            use_blob_csr, b_csr_offsets, b_csr_idx, b_csr_x, b_csr_y,
        )


def fused_mate_scan_numba(
    cand_indices: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    energies: np.ndarray,
    minerals: np.ndarray,
    hues: np.ndarray,
    speeds: np.ndarray,
    senses: np.ndarray,
    sizes: np.ndarray,
    ef: np.ndarray,
    ec: np.ndarray,
    em: np.ndarray,
    mhc_a: Optional[np.ndarray],
    mhc_b: Optional[np.ndarray],
    inf_load: np.ndarray,
    is_torpor: np.ndarray,
    life_stage: np.ndarray,
    act_bite: np.ndarray,
    act_mate: np.ndarray,
    b_head: np.ndarray,
    b_next: np.ndarray,
    inv_cell: float,
    gw: int,
    gh: int,
    kin_min: float,
    mate_thresh: float = MATE_THRESHOLD_V5,
    has_mate_gate: bool = True,
    min_partner_energy: float = 20.0,
    min_partner_mineral: float = 0.0,
    mhc_pref_weight: float = 0.45,
    hz_health_weight: float = 0.55,
    lock_juveniles: bool = True,
    out_buf: Optional[np.ndarray] = None,
    # Opt #3/6 backward-compatible CSR spatial bucket extension
    b_csr_offsets: Optional[np.ndarray] = None,
    b_csr_idx: Optional[np.ndarray] = None,
    b_csr_x: Optional[np.ndarray] = None,
    b_csr_y: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    O(1) spatial-grid mate scan supporting calibrated positive ``o_11 > +0.15`` (or legacy
    ``-0.58``), kinship speciation floor ``kin_min``, diploid S^5 MHC dissimilarity bonus,
    Hamilton-Zuk health weighting, torpor/juvenile locks, exact cell circle pruning,
    optional contiguous CSR blob buckets, and ``n_cands < 128`` serial guard.
    """
    n_cands = len(cand_indices)
    n_living = len(xs)
    out = out_buf if (out_buf is not None and len(out_buf) >= n_cands) else np.full(n_cands, -1, dtype=np.int32)
    if n_cands == 0 or n_living <= 1:
        if n_cands > 0:
            out[:n_cands] = -1
        return out
    has_mhc = (
        mhc_a is not None
        and mhc_b is not None
        and mhc_a.ndim == 2
        and mhc_b.ndim == 2
        and mhc_a.shape[0] >= n_living
        and mhc_b.shape[0] >= n_living
        and mhc_a.shape[1] >= 6
        and mhc_b.shape[1] >= 6
    )
    ma = mhc_a if has_mhc else _EMPTY_2D_F32
    mb = mhc_b if has_mhc else _EMPTY_2D_F32
    use_b_csr = (
        b_csr_offsets is not None
        and b_csr_idx is not None
        and b_csr_x is not None
        and b_csr_y is not None
        and len(b_csr_offsets) > gw * gh
    )
    bco = b_csr_offsets if use_b_csr else _EMPTY_I32
    bci = b_csr_idx if use_b_csr else _EMPTY_I32
    bcx = b_csr_x if use_b_csr else _EMPTY_F64
    bcy = b_csr_y if use_b_csr else _EMPTY_F64
    fn = _fused_mate_scan_serial if n_cands < PARALLEL_N_THRESHOLD else _fused_mate_scan_parallel
    fn(
        cand_indices, n_living, xs, ys, energies, minerals, hues, speeds, senses, sizes,
        ef, ec, em, ma, mb, has_mhc, inf_load, is_torpor, life_stage, act_bite, act_mate,
        b_head, b_next, inv_cell, gw, gh, kin_min, mate_thresh, has_mate_gate,
        min_partner_energy, min_partner_mineral, mhc_pref_weight, hz_health_weight, lock_juveniles, out,
        use_b_csr, bco, bci, bcx, bcy,
    )
    return out


# ---------------------------------------------------------------------------
# 6. Zero-Alloc Compiled Reproduction & Starvation Candidate Scan (Opt #7)
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def scan_repro_and_starvation_numba(
    n: int,
    repro_cooldown: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    food_today: np.ndarray,
    size: np.ndarray,
    mineral: np.ndarray,
    is_torpor: np.ndarray,
    life_stage: np.ndarray,
    ticks_since_meal: np.ndarray,
    repro_target: float,
    legacy: bool,
    stoichiometry_enabled: bool,
    life_stage_adult: int,
    max_starve: int,
    eff_starve: int,
    allow_repro: bool,
    out_repro_cands: np.ndarray,
    out_starve_cands: np.ndarray,
    check_starve: bool = True,
) -> Tuple[int, int]:
    """Single-pass zero-allocation scan returning ``(n_repro_cands, n_starve_cands)`` into preallocated ``int32`` buffers."""
    repro_cnt = 0
    starve_cnt = 0
    repro_cap = len(out_repro_cands)
    starve_cap = len(out_starve_cands)
    rt32 = np.float32(repro_target)

    for i in range(n):
        e_i = float(energy[i])
        sz_f32 = np.float32(size[i])

        if allow_repro and int(repro_cooldown[i]) <= 0 and repro_cnt < repro_cap:
            e_req = float(np.float32(0.60) * np.float32(max_energy[i]))
            if e_req < 52.0:
                e_req = 52.0
            if e_i >= e_req:
                sf_r = sz_f32 if sz_f32 >= np.float32(0.84) else np.float32(0.84)
                f_req = float((rt32 * sf_r) * np.float32(0.55))
                if float(food_today[i]) >= f_req:
                    ok = True
                    if not legacy:
                        if is_torpor[i] or int(life_stage[i]) < life_stage_adult:
                            ok = False
                        elif stoichiometry_enabled and float(mineral[i]) < 0.08:
                            ok = False
                    if ok:
                        out_repro_cands[repro_cnt] = i
                        repro_cnt += 1

        if check_starve and starve_cnt < starve_cap:
            is_dead = e_i <= 0.0
            if (not is_dead) and max_starve > 0:
                soma_fl = float(np.float32(14.0) * sz_f32)
                if soma_fl < 8.0:
                    soma_fl = 8.0
                if e_i <= soma_fl and int(ticks_since_meal[i]) >= eff_starve:
                    is_dead = True
            if is_dead:
                out_starve_cands[starve_cnt] = i
                starve_cnt += 1

    return repro_cnt, starve_cnt


# ===========================================================================
# WebSocket Binary Protocol v2 Packer (`magic = 0x424C4F32`, Spec §7.1)
# ===========================================================================

@njit(nogil=True, cache=True)
def pack_binary_v2_kernel(
    blobs_f32: np.ndarray,         # (n_blobs, 10) float32 view of Section A
    blobs_u32: np.ndarray,         # (n_blobs, 10) uint32 view of SAME Section A memory
    n_blobs: int,
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    radii: np.ndarray,
    energies: np.ndarray,
    max_energies: np.ndarray,
    blob_ids: np.ndarray,          # uint32 / int64 exact IDs (fixes float32 2^24 loss!)
    gene_rgbs: np.ndarray,         # uint32 0xRRGGBB
    in_swamps: np.ndarray,
    is_torpor: np.ndarray,
    inf_load: np.ndarray,
    symb_strength: np.ndarray,
    life_stage: np.ndarray,        # 0=Juv, 1=Adult, 2=Elder
    g_armor: np.ndarray,
    g_venom: np.ndarray,
    guild_flags: np.ndarray,
    bond_degrees: np.ndarray,
    active_h_counts: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    signals: np.ndarray,
    sprints: np.ndarray,
    surplus_foods: np.ndarray,
    foods_f32: np.ndarray,         # (n_foods, 4) float32 view of Section B
    foods_u32: np.ndarray,         # (n_foods, 4) uint32 view of SAME Section B memory
    n_foods: int,
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_kinds: np.ndarray,
    food_palatability: np.ndarray,
    food_toxin_conc: np.ndarray,
    food_toxin_vec: np.ndarray,    # (n_foods, 4) float32
    food_inf_strain: np.ndarray,
    food_energies: np.ndarray,
    bonds_u32: np.ndarray,         # (n_bonds, 2) uint32 view of Section C
    n_bonds: int,
    bond_idx_a: np.ndarray,
    bond_idx_b: np.ndarray,
) -> None:
    """
    Zero-copy compiled WebSocket Binary Protocol v2 payload packer (Spec §7.1):
    - Section A (``n_blobs * 40 B``): ``f32[x,y,heading,radius,energy_ratio]``, exact
      ``u32 blob_id``, ``u32 color_status`` (R|G|B|status), ``u32 meta_packed``
      (guild|bond_deg|active_h_div4|inf_load_u8|mineral_ratio_u8), ``f32 signal``,
      ``u32 sprint_surplus`` (u16|u16).
    - Section B (``n_foods * 16 B``): ``f32[x,y]``, ``u32 kind_traits``
      (kind[4]|pal[6]|tox[6]|chem_hue[8]|infectious[1]), ``f32 energy_norm``.
    - Section C (``n_bonds * 8 B``): ``u32[idx_a, idx_b]``.
    """
    two_pi = 6.283185307179586
    pi_v = 3.141592653589793

    nb_lim = n_blobs
    if blobs_f32.shape[0] < nb_lim:
        nb_lim = blobs_f32.shape[0]
    if blobs_u32.shape[0] < nb_lim:
        nb_lim = blobs_u32.shape[0]

    # Section A: Blobs (40 bytes / blob)
    for i in range(nb_lim):
        blobs_f32[i, 0] = np.float32(xs[i])
        blobs_f32[i, 1] = np.float32(ys[i])
        blobs_f32[i, 2] = np.float32(headings[i])
        blobs_f32[i, 3] = np.float32(radii[i])
        me = float(max_energies[i])
        er = float(energies[i]) / (me if me > 1.0 else 1.0)
        if not (er >= 0.0):
            er = 0.0
        elif er > 2.0:
            er = 2.0
        blobs_f32[i, 4] = np.float32(er)
        bid_i = int(blob_ids[i])
        blobs_u32[i, 5] = np.uint32(bid_i & 0xFFFFFFFF) if bid_i >= 0 else np.uint32(0)

        rgb = np.uint32(gene_rgbs[i])
        r_b = (rgb >> np.uint32(16)) & np.uint32(0xFF)
        g_b = (rgb >> np.uint32(8)) & np.uint32(0xFF)
        b_b = rgb & np.uint32(0xFF)

        st = np.uint32(0)
        if in_swamps[i]:
            st |= np.uint32(1)
        if is_torpor[i]:
            st |= np.uint32(2)
        il = float(inf_load[i])
        if il > 0.01:
            st |= np.uint32(4)
        if float(symb_strength[i]) > 0.01:
            st |= np.uint32(8)
        stg = int(life_stage[i])
        if stg < 0:
            stg = 0
        elif stg > 3:
            stg = 3
        st |= np.uint32(stg & 3) << np.uint32(4)
        if float(g_armor[i]) > 0.15:
            st |= np.uint32(64)
        if float(g_venom[i]) > 0.15:
            st |= np.uint32(128)

        blobs_u32[i, 6] = r_b | (g_b << np.uint32(8)) | (b_b << np.uint32(16)) | (st << np.uint32(24))

        gf_raw = int(guild_flags[i])
        if gf_raw >= 64:
            if (gf_raw & 256) != 0:
                g_code = 3
            elif (gf_raw & 128) != 0:
                g_code = 2
            elif (gf_raw & 64) != 0:
                g_code = 1
            else:
                g_code = 0
        elif 1 <= gf_raw <= 3:
            g_code = gf_raw
        else:
            g_code = 0
        bdeg = int(bond_degrees[i])
        if bdeg < 0:
            bdeg = 0
        elif bdeg > 7:
            bdeg = 7
        ah4 = int(active_h_counts[i]) >> 2
        if ah4 < 0:
            ah4 = 0
        elif ah4 > 511:
            ah4 = 511
        if not (il >= 0.0):
            il_c = 0.0
        elif il > 1.0:
            il_c = 1.0
        else:
            il_c = il
        il_u8 = int(il_c * 255.0 + 0.5)
        if il_u8 < 0:
            il_u8 = 0
        elif il_u8 > 255:
            il_u8 = 255
        mm = float(max_minerals[i])
        mr = float(minerals[i]) / (mm if mm > 1e-6 else 1e-6)
        if not (mr >= 0.0):
            mr_c = 0.0
        elif mr > 1.0:
            mr_c = 1.0
        else:
            mr_c = mr
        mr_u8 = int(mr_c * 255.0 + 0.5)
        if mr_u8 < 0:
            mr_u8 = 0
        elif mr_u8 > 255:
            mr_u8 = 255

        blobs_u32[i, 7] = (
            np.uint32(g_code)
            | (np.uint32(bdeg) << np.uint32(4))
            | (np.uint32(ah4) << np.uint32(7))
            | (np.uint32(il_u8) << np.uint32(16))
            | (np.uint32(mr_u8) << np.uint32(24))
        )

        blobs_f32[i, 8] = np.float32(signals[i])

        sp_v = float(sprints[i])
        if not (sp_v >= 0.0):
            sp_c = 0.0
        elif sp_v > 1.0:
            sp_c = 1.0
        else:
            sp_c = sp_v
        sp_u16 = int(sp_c * 65535.0 + 0.5)
        if sp_u16 < 0:
            sp_u16 = 0
        elif sp_u16 > 65535:
            sp_u16 = 65535
        surp_v = float(surplus_foods[i]) / 1.5
        if not (surp_v >= 0.0):
            surp_c = 0.0
        elif surp_v > 1.0:
            surp_c = 1.0
        else:
            surp_c = surp_v
        surp_u16 = int(surp_c * 65535.0 + 0.5)
        if surp_u16 < 0:
            surp_u16 = 0
        elif surp_u16 > 65535:
            surp_u16 = 65535
        blobs_u32[i, 9] = np.uint32(sp_u16) | (np.uint32(surp_u16) << np.uint32(16))

    # Section B: Foods / Flora (16 bytes / food)
    nf_lim = n_foods
    if foods_f32.shape[0] < nf_lim:
        nf_lim = foods_f32.shape[0]
    if foods_u32.shape[0] < nf_lim:
        nf_lim = foods_u32.shape[0]
    if len(food_xs) < nf_lim:
        nf_lim = len(food_xs)
    if len(food_ys) < nf_lim:
        nf_lim = len(food_ys)
    n_fk = len(food_kinds)
    n_fpal = len(food_palatability)
    n_ftox = len(food_toxin_conc)
    n_finf = len(food_inf_strain)
    n_fe = len(food_energies)
    has_tvec = food_toxin_vec.ndim == 2 and food_toxin_vec.shape[1] >= 2
    n_tvec = food_toxin_vec.shape[0] if has_tvec else 0
    for f in range(nf_lim):
        foods_f32[f, 0] = np.float32(food_xs[f])
        foods_f32[f, 1] = np.float32(food_ys[f])
        fk = (int(food_kinds[f]) & 0xF) if f < n_fk else 0
        pal_v = float(food_palatability[f]) if f < n_fpal else 0.0
        if not (pal_v >= 0.0):
            pal = 0.0
        elif pal_v > 1.0:
            pal = 1.0
        else:
            pal = pal_v
        pal_u6 = int(pal * 63.0 + 0.5)
        if pal_u6 < 0:
            pal_u6 = 0
        elif pal_u6 > 63:
            pal_u6 = 63
        tox_v = float(food_toxin_conc[f]) if f < n_ftox else 0.0
        if not (tox_v >= 0.0):
            tox = 0.0
        elif tox_v > 1.0:
            tox = 1.0
        else:
            tox = tox_v
        tox_u6 = int(tox * 63.0 + 0.5)
        if tox_u6 < 0:
            tox_u6 = 0
        elif tox_u6 > 63:
            tox_u6 = 63
        hue_u8 = 0
        if f < n_tvec and tox > 1e-4:
            ang = math.atan2(float(food_toxin_vec[f, 1]), float(food_toxin_vec[f, 0]))
            if not math.isnan(ang):
                hue_u8 = int(((ang + pi_v) / two_pi) * 255.0 + 0.5) & 0xFF
        inf_bit = (1 if int(food_inf_strain[f]) >= 0 else 0) if f < n_finf else 0
        foods_u32[f, 2] = (
            np.uint32(fk)
            | (np.uint32(pal_u6) << np.uint32(4))
            | (np.uint32(tox_u6) << np.uint32(10))
            | (np.uint32(hue_u8) << np.uint32(16))
            | (np.uint32(inf_bit) << np.uint32(24))
        )
        foods_f32[f, 3] = np.float32(food_energies[f]) if f < n_fe else np.float32(0.0)

    # Section C: Multicellular Bond Edges (8 bytes / bond)
    nbd_lim = n_bonds
    if bonds_u32.shape[0] < nbd_lim:
        nbd_lim = bonds_u32.shape[0]
    if len(bond_idx_a) < nbd_lim:
        nbd_lim = len(bond_idx_a)
    if len(bond_idx_b) < nbd_lim:
        nbd_lim = len(bond_idx_b)
    for b in range(nbd_lim):
        ba = int(bond_idx_a[b])
        bb = int(bond_idx_b[b])
        bonds_u32[b, 0] = np.uint32(ba) if ba >= 0 else np.uint32(0)
        bonds_u32[b, 1] = np.uint32(bb) if bb >= 0 else np.uint32(0)


def pack_binary_v2_frame(
    tick_count: int,
    n_blobs: int,
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    radii: np.ndarray,
    energies: np.ndarray,
    max_energies: np.ndarray,
    blob_ids: np.ndarray,
    gene_rgbs: np.ndarray,
    in_swamps: np.ndarray,
    is_torpor: np.ndarray,
    inf_load: np.ndarray,
    symb_strength: np.ndarray,
    life_stage: np.ndarray,
    g_armor: np.ndarray,
    g_venom: np.ndarray,
    guild_flags: np.ndarray,
    bond_degrees: np.ndarray,
    active_h_counts: np.ndarray,
    minerals: np.ndarray,
    max_minerals: np.ndarray,
    signals: np.ndarray,
    sprints: np.ndarray,
    surplus_foods: np.ndarray,
    n_foods: int = 0,
    food_xs: Optional[np.ndarray] = None,
    food_ys: Optional[np.ndarray] = None,
    food_kinds: Optional[np.ndarray] = None,
    food_palatability: Optional[np.ndarray] = None,
    food_toxin_conc: Optional[np.ndarray] = None,
    food_toxin_vec: Optional[np.ndarray] = None,
    food_inf_strain: Optional[np.ndarray] = None,
    food_energies: Optional[np.ndarray] = None,
    n_bonds: int = 0,
    bond_idx_a: Optional[np.ndarray] = None,
    bond_idx_b: Optional[np.ndarray] = None,
    map_mask: int = 0,
    grid_maps_bytes: bytes = b"",
    viewport_culled: bool = False,
    out_buf: Optional[np.ndarray] = None,
) -> bytes:
    """
    Build a complete little-endian WebSocket Binary Protocol v2 frame (``magic = 0x424C4F32``):
    32-byte 8-byte-aligned header (with ``uint64 tick_count``) + Section A (blobs, ``40 B``)
    + Section B (foods, ``16 B``) + Section C (bonds, ``8 B``) + Section D (raw ``uint8`` grids).
    """
    nb = max(0, int(n_blobs))
    if nb > 0:
        nb = min(
            nb,
            len(xs), len(ys), len(headings), len(radii), len(energies), len(max_energies),
            len(blob_ids), len(gene_rgbs), len(in_swamps), len(is_torpor), len(inf_load),
            len(symb_strength), len(life_stage), len(g_armor), len(g_venom), len(guild_flags),
            len(bond_degrees), len(active_h_counts), len(minerals), len(max_minerals),
            len(signals), len(sprints), len(surplus_foods),
        )
    if food_xs is not None and food_ys is not None:
        nf = min(max(0, int(n_foods)), len(food_xs), len(food_ys))
    else:
        nf = 0
    if bond_idx_a is not None and bond_idx_b is not None:
        nbd = min(max(0, int(n_bonds)), len(bond_idx_a), len(bond_idx_b))
    else:
        nbd = 0
    mmask = int(map_mask) if grid_maps_bytes else 0
    map_len = len(grid_maps_bytes) if mmask else 0

    flags = 0
    if nf > 0:
        flags |= WS_V2_FLAG_HAS_FOODS
    if nbd > 0:
        flags |= WS_V2_FLAG_HAS_BONDS
    if map_len > 0:
        flags |= WS_V2_FLAG_HAS_GRID_MAPS
    if viewport_culled:
        flags |= WS_V2_FLAG_VIEWPORT_CULLED

    off_a = WS_V2_HEADER_BYTES
    off_b = off_a + nb * WS_V2_BLOB_STRIDE
    off_c = off_b + nf * WS_V2_FOOD_STRIDE
    off_d = off_c + nbd * WS_V2_BOND_STRIDE
    total_bytes = off_d + map_len

    if out_buf is not None and out_buf.dtype == np.uint8 and len(out_buf) >= total_bytes:
        buf = out_buf[:total_bytes]
    else:
        buf = np.empty(total_bytes, dtype=np.uint8)

    struct.pack_into(
        "<IIQIIII",
        buf,
        0,
        WS_V2_MAGIC,
        flags,
        int(tick_count) & 0xFFFFFFFFFFFFFFFF,
        nb,
        nf,
        nbd,
        mmask & 0xFFFFFFFF,
    )

    if nb > 0:
        blobs_f32 = buf[off_a:off_b].view(np.float32).reshape(nb, 10)
        blobs_u32 = buf[off_a:off_b].view(np.uint32).reshape(nb, 10)
    else:
        blobs_f32 = np.empty((0, 10), dtype=np.float32)
        blobs_u32 = np.empty((0, 10), dtype=np.uint32)

    if nf > 0:
        foods_f32 = buf[off_b:off_c].view(np.float32).reshape(nf, 4)
        foods_u32 = buf[off_b:off_c].view(np.uint32).reshape(nf, 4)
    else:
        foods_f32 = np.empty((0, 4), dtype=np.float32)
        foods_u32 = np.empty((0, 4), dtype=np.uint32)

    if nbd > 0:
        bonds_u32 = buf[off_c:off_d].view(np.uint32).reshape(nbd, 2)
    else:
        bonds_u32 = np.empty((0, 2), dtype=np.uint32)

    pack_binary_v2_kernel(
        blobs_f32, blobs_u32, nb,
        xs, ys, headings, radii, energies, max_energies, blob_ids, gene_rgbs,
        in_swamps, is_torpor, inf_load, symb_strength, life_stage, g_armor, g_venom,
        guild_flags, bond_degrees, active_h_counts, minerals, max_minerals, signals,
        sprints, surplus_foods,
        foods_f32, foods_u32, nf,
        food_xs if food_xs is not None else _EMPTY_F32,
        food_ys if food_ys is not None else _EMPTY_F32,
        food_kinds if food_kinds is not None else _EMPTY_I8_FOOD,
        food_palatability if food_palatability is not None else _EMPTY_F32,
        food_toxin_conc if food_toxin_conc is not None else _EMPTY_F32,
        food_toxin_vec if food_toxin_vec is not None else _EMPTY_2D_F32,
        food_inf_strain if food_inf_strain is not None else _EMPTY_I32,
        food_energies if food_energies is not None else _EMPTY_F64,
        bonds_u32, nbd,
        bond_idx_a if bond_idx_a is not None else _EMPTY_I32,
        bond_idx_b if bond_idx_b is not None else _EMPTY_I32,
    )

    if map_len > 0:
        buf[off_d:total_bytes] = np.frombuffer(grid_maps_bytes, dtype=np.uint8)

    return buf.tobytes()


def unpack_binary_v2_header(data: bytes) -> Tuple[int, int, int, int, int, int, int]:
    """Unpack the 32-byte little-endian WS Binary v2 header -> ``(magic, flags, tick_count, n_blobs, n_foods, n_bonds, map_mask)``."""
    if len(data) < WS_V2_HEADER_BYTES:
        raise ValueError(f"WS v2 frame truncated: {len(data)} < {WS_V2_HEADER_BYTES}")
    return struct.unpack_from("<IIQIIII", data, 0)


def warmup_all_jit_kernels() -> None:
    """Pre-warm core 48x16 JIT kernels, trace/ABCD flushes, fused SoA kernels, and WS v1/v2 packers."""
    try:
        configure_numba_threads()
        _dw = np.zeros((1, 1), dtype=np.float32)
        _db = np.zeros((1,), dtype=np.float32)
        mutate_neural_layer_numba(_dw, _db, _dw, _db, False, 0.05, 0.1, 42)
        mutate_neural_layer_numba(_dw, _db, _dw, _db, True, 0.05, 0.1, 42)

        # Warm up 48x16 (rec=16 -> in=64, h=48, out=32) + fan_out=16 specialization
        w_in = np.zeros((4, 64, 48), dtype=np.float32)
        b_h = np.zeros((4, 48), dtype=np.float32)
        a_in = np.zeros((4, 64), dtype=np.float32)
        h_out = np.zeros((4, 48), dtype=np.float32)
        w_out = np.zeros((4, 48, 32), dtype=np.float32)
        b_out = np.zeros((4, 32), dtype=np.float32)
        y_out = np.zeros((4, 32), dtype=np.float32)
        noise32 = np.zeros((4, 32), dtype=np.float32)
        parallel_mlp_layer_forward(a_in, w_in, b_h, h_out, 0, False, noise32, False)
        parallel_mlp_layer_forward(h_out, w_out, b_out, y_out, 0, True, noise32, True)

        d_in32 = np.zeros((4, 32), dtype=np.float32)
        d_in16 = np.zeros((4, 16), dtype=np.float32)
        w_out16 = np.zeros((4, 48, 16), dtype=np.float32)
        d_out_h = np.zeros((4, 48), dtype=np.float32)
        parallel_mlp_backprop_delta(w_out, d_in32, h_out, d_out_h, 0)
        parallel_mlp_backprop_delta(w_out16, d_in16, h_out, d_out_h, 0)

        # Warm up compiled trace recording & ABCD flush
        w_h1 = np.zeros((4, 48, 48), dtype=np.float32)
        nm_h = np.ones((4, 48), dtype=np.float32)
        rm_r = np.ones((4, 16), dtype=np.float32)
        a0_h = np.zeros((4, 13, 64), dtype=np.float32)
        d0_h = np.zeros((4, 13, 48), dtype=np.float32)
        tb0 = np.zeros((4, 48), dtype=np.float32)
        a1_h = np.zeros((4, 13, 48), dtype=np.float32)
        d1_h = np.zeros((4, 13, 48), dtype=np.float32)
        tb1 = np.zeros((4, 48), dtype=np.float32)
        a2_h = np.zeros((4, 13, 48), dtype=np.float32)
        d2_h = np.zeros((4, 13, 32), dtype=np.float32)
        tb2 = np.zeros((4, 32), dtype=np.float32)
        y_h = np.zeros((4, 13, 32), dtype=np.float32)
        tw = np.zeros((4, 13), dtype=np.float32)
        rs = np.ones((4,), dtype=np.float32)
        record_ring_traces_numba(
            4, 0, (a_in, h_out, h_out), y_out, (w_in, w_h1, w_out),
            (nm_h, nm_h), rm_r, noise32, True, 0,
            (a0_h, a1_h, a2_h), (d0_h, d1_h, d2_h), (tb0, tb1, tb2), y_h, tw, rs,
        )
        cm = np.ones((4, 48, 32), dtype=np.uint8)
        m_hist = np.zeros((4, 2), dtype=np.float32)
        abcd_p = np.zeros((4, 3), dtype=np.float32)
        stage_m = np.ones((4,), dtype=np.float32)
        flush_abcd_baldwin_numba(
            4, w_out, w_out, b_out, b_out, cm, a2_h, y_h, m_hist,
            abcd_p, abcd_p, abcd_p, abcd_p, abcd_p, stage_m, 2, 2, True, True,
        )

        # Warm up rock CSR, WS v1 & WS v2 packers, and egocentric rotation
        dummy_pts = np.zeros(16, dtype=np.float32)
        dummy_f = np.zeros(2, dtype=np.float32)
        dummy_i = np.zeros(2, dtype=np.int32)
        batch_point_hits_rock_csr(dummy_pts, dummy_pts, 10.0, dummy_f, dummy_f, dummy_f, dummy_f, dummy_f, dummy_f, dummy_i, dummy_i, 1.0, 1, 1)

        dummy_out = np.zeros((2, 8), dtype=np.float32)
        dummy_f64 = np.zeros(2, dtype=np.float64)
        dummy_f32 = np.zeros(2, dtype=np.float32)
        dummy_u32 = np.zeros(2, dtype=np.uint32)
        dummy_u16 = np.zeros(2, dtype=np.uint16)
        dummy_i8 = np.zeros(2, dtype=np.int8)
        dummy_bool = np.zeros(2, dtype=np.bool_)
        pack_binary_blobs_kernel(
            dummy_out, dummy_f64, dummy_f64, dummy_f32, dummy_f32,
            dummy_f32, dummy_f64, dummy_u32, dummy_bool, dummy_f32,
            dummy_f32, dummy_f32, 2,
        )
        pack_binary_blobs_kernel(
            dummy_out, dummy_f64, dummy_f64, dummy_f32, dummy_f32,
            dummy_f64, dummy_f64, dummy_u32, dummy_bool, dummy_f64,
            dummy_f32, dummy_f32, 2, dummy_u16,
        )
        pack_binary_v2_frame(
            1, 2, dummy_f64, dummy_f64, dummy_f32, dummy_f32,
            dummy_f64, np.ones(2, dtype=np.float64), dummy_u32, dummy_u32,
            dummy_bool, dummy_bool, dummy_f32, dummy_f32, dummy_i8,
            dummy_f32, dummy_f32, dummy_u16, dummy_i, dummy_i,
            dummy_f64, np.ones(2, dtype=np.float64), dummy_f32, dummy_f32, dummy_f64,
            n_foods=1, food_xs=dummy_f32, food_ys=dummy_f32, food_kinds=dummy_i8,
            food_palatability=dummy_f32, food_toxin_conc=dummy_f32,
            food_toxin_vec=np.zeros((2, 4), dtype=np.float32),
            food_inf_strain=np.full(2, -1, dtype=np.int32), food_energies=dummy_f64,
            n_bonds=1, bond_idx_a=dummy_i, bond_idx_b=dummy_i,
        )

        dummy_obs = np.zeros((2, INPUT_DIM), dtype=np.float32)
        transform_observations_to_egocentric_numba(dummy_obs, dummy_f32)
    except (RuntimeError, ValueError, TypeError, OSError):
        pass


@njit(nogil=True, fastmath=True, cache=True)
def find_nearest_mineable_rocks_csr_numba(
    mine_indices: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    body_radii: np.ndarray,
    rock_x1: np.ndarray,
    rock_y1: np.ndarray,
    rock_dx: np.ndarray,
    rock_dy: np.ndarray,
    rock_inv_l2: np.ndarray,
    rock_r: np.ndarray,
    rock_offsets: np.ndarray,
    rock_indices: np.ndarray,
    inv_c: float,
    rgw: int,
    rgh: int,
    use_csr: bool,
) -> np.ndarray:
    """Return index into rock arrays of nearest mineable rock within reach for each miner, or -1."""
    n_m = len(mine_indices)
    out = np.full(n_m, -1, dtype=np.int32)
    n_rocks = len(rock_x1)
    if n_rocks == 0 or n_m == 0:
        return out
    for m in range(n_m):
        idx_i = int(mine_indices[m])
        bx = float(xs[idx_i])
        by = float(ys[idx_i])
        reach = float(body_radii[idx_i]) + 22.0
        best_r = -1
        best_d2 = 1e30
        if use_csr and reach <= 64.0:
            gx = int(bx * inv_c)
            gy = int(by * inv_c)
            if 0 <= gx < rgw and 0 <= gy < rgh:
                mcell = gx * rgh + gy
                start = int(rock_offsets[mcell])
                end = int(rock_offsets[mcell + 1])
                for k in range(start, end):
                    r_idx = int(rock_indices[k])
                    sx1 = float(rock_x1[r_idx])
                    sy1 = float(rock_y1[r_idx])
                    sdx = float(rock_dx[r_idx])
                    sdy = float(rock_dy[r_idx])
                    t = ((bx - sx1) * sdx + (by - sy1) * sdy) * float(rock_inv_l2[r_idx])
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    ex = bx - (sx1 + t * sdx)
                    ey = by - (sy1 + t * sdy)
                    d2 = ex * ex + ey * ey
                    thresh = float(rock_r[r_idx]) + reach
                    if d2 <= thresh * thresh and d2 < best_d2:
                        best_d2 = d2
                        best_r = r_idx
        else:
            for r_idx in range(n_rocks):
                sx1 = float(rock_x1[r_idx])
                sy1 = float(rock_y1[r_idx])
                sdx = float(rock_dx[r_idx])
                sdy = float(rock_dy[r_idx])
                t = ((bx - sx1) * sdx + (by - sy1) * sdy) * float(rock_inv_l2[r_idx])
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                ex = bx - (sx1 + t * sdx)
                ey = by - (sy1 + t * sdy)
                d2 = ex * ex + ey * ey
                thresh = float(rock_r[r_idx]) + reach
                if d2 <= thresh * thresh and d2 < best_d2:
                    best_d2 = d2
                    best_r = r_idx
        out[m] = best_r
    return out


def warmup_simulation_engine() -> None:
    """Pre-warm spatial, soil, observation, peer, kinematics, parallel, day-rollover, and neural kernels."""
    from blob_sim.config import NetworkConfig, WorldConfig
    from blob_sim.world import SimulationWorld

    cfg = WorldConfig(initial_blobs=136, ticks_per_day=2, num_rock_formations=1, num_swamps=1)
    ncfg = NetworkConfig(depth=2, width=48, recurrent_dim=16, baldwin_plasticity=True, activation="tanh")
    w_mini = SimulationWorld(world_cfg=cfg, net_cfg=ncfg, seed=1)
    w_mini.step(3)
    w_mini.close()
    del w_mini



