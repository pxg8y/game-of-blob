"""Pillar 7: Major Evolutionary Transitions — Multicellularity, Division of Labor, Policing & HGT.

Implements the spec-compliant fixed-slot undirected adhesion graph (``MAX_BONDS = 4``),
Numba-accelerated Hookean spring-damper solver, anti-Leviathan colony physics & trade-offs,
exact positivity-capped vascular gap-junction transport (1st-Law ``E`` with 0.2% friction heat
and strict zero-loss ``M``), ``3x5`` heritable epigenetic soma/germ differentiation, Goldsby
dirty-work germline mutagenesis with ``0.5x`` core germ shielding, West et al. cheater autotomy
policing, Soucy et al. horizontal gene transfer (HGT) module splicing, and compact WebSocket v2
bond-edge packing.
"""

from __future__ import annotations

import math
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union

import numpy as np
from numba import njit

try:
    from .thermodynamics import ENERGY_PER_FOOD
except ImportError:
    ENERGY_PER_FOOD = 44.0

# ---------------------------------------------------------------------------
# Calibrated Pillar 7 Constants (architecture_spec.md §3.8 & §7.1)
# ---------------------------------------------------------------------------
MAX_BONDS: int = 4

# Physical spring-damper bond constants
SPRING_STIFFNESS: float = 0.12
SPRING_DAMPING: float = 0.18
BOND_BREAK_FORCE: float = 14.0
BOND_MAX_STRETCH_RATIO: float = 3.5
MAX_BOND_IMPULSE_DV: float = 12.0

# Neural actuator o_14 thresholds (Section 4.2)
ADHESION_BOND_THRESHOLD: float = 0.40
ADHESION_SEVER_THRESHOLD: float = -0.50
ADHESION_CLONAL_FORCE_SEVER_THRESHOLD: float = -0.85

# Anti-Leviathan colony physics & ecological trade-offs
COLONY_DRAG_CAP: int = 12
COLONY_DRAG_EXPONENT: float = -0.30
COLONY_REFUGE_COEFF: float = 0.35
CORE_PREDATION_SHIELD: float = 0.25
INTRA_COLONY_PATHOGEN_MULT: float = 2.0

# Exact positivity-capped vascular transport & 2-channel morphogen diffusion
VASCULAR_OUTFLOW_CAP: float = 0.15
VASCULAR_HEAT_LOSS: float = 0.002
VASCULAR_RATE_E: float = 0.15
VASCULAR_RATE_M: float = 0.15
MORPHOGEN_DIFFUSION: float = 0.12
MORPHOGEN_DECAY: float = 0.02
MORPHOGEN_SIGNAL_GAIN: float = 0.12
RECIP_EMA_ALPHA: float = 0.05

# Cheater / digital-cancer autotomy policing (West et al., 2015)
AUTOTOMY_RECIP_THRESHOLD: float = -0.35
AUTOTOMY_DRAIN_TICKS: int = 120
AUTOTOMY_CHEATER_VASC_FLOOR: float = 0.05
AUTOTOMY_CLONAL_KINSHIP_FLOOR: float = 0.72

# Epigenetic 3x5 regulatory switch (Goldsby et al., 2014)
EPIGENETIC_IN_DIM: int = 3   # [is_tip (deg==1), is_core (deg>=3), u_0]
EPIGENETIC_OUT_DIM: int = 5  # [armor, thrust, enzyme, repro/germ, sensory]
EPIGENETIC_MULT_MIN: float = 0.35
EPIGENETIC_MULT_MAX: float = 1.80
_EPIGENETIC_SPAN: float = EPIGENETIC_MULT_MAX - EPIGENETIC_MULT_MIN  # 1.45
_EPIGENETIC_LOGISTIC_RATIO: float = (EPIGENETIC_MULT_MAX - 1.0) / (1.0 - EPIGENETIC_MULT_MIN)  # 16/13

TRAIT_ARMOR: int = 0
TRAIT_THRUST: int = 1
TRAIT_ENZYME: int = 2
TRAIT_REPRO: int = 3
TRAIT_SENSORY: int = 4

ROLE_SOLITARY: int = 0
ROLE_UNDIFFERENTIATED: int = 1
ROLE_GUARD: int = 2
ROLE_MOTILE: int = 3
ROLE_DIGESTIVE: int = 4
ROLE_GERM: int = 5
ROLE_SENSORY: int = 6

ROLE_NAMES: Tuple[str, ...] = (
    "solitary",
    "undifferentiated",
    "guard",
    "motile",
    "digestive",
    "germ",
    "sensory",
)

# Dirty-work UV/toxin germline mutagenesis (Goldsby et al., 2014)
CORE_GERM_MUTATION_SHIELD: float = 0.5
UV_MUTAGEN_WEIGHT: float = 0.85
TOXIN_MUTAGEN_WEIGHT: float = 1.25
GERMLINE_DAMAGE_ACCUM_RATE: float = 0.0025
GERMLINE_DAMAGE_REPAIR_RATE: float = 0.0004
GERMLINE_DAMAGE_CAP: float = 4.0

# Horizontal Gene Transfer (Soucy et al., 2015)
MAX_HGT_PROB: float = 0.005
MHC_SPHERE_RADIUS: float = 1.6
HGT_MODULE_NONE: int = 0
HGT_MODULE_DETOX: int = 1
HGT_MODULE_MHC: int = 2
HGT_MODULE_ENZYME: int = 3

HGT_SOURCE_CARCASS: int = 1
HGT_SOURCE_PATHOGEN: int = 2
HGT_SOURCE_TROPHALLAXIS: int = 3

_EMPTY_F32 = np.zeros(1, dtype=np.float32)
_EMPTY_F64 = np.zeros(1, dtype=np.float64)
_EMPTY_I32 = np.zeros(1, dtype=np.int32)
_EMPTY_F32_3D = np.zeros((1, EPIGENETIC_IN_DIM, EPIGENETIC_OUT_DIM), dtype=np.float32)


class BondStepStats(NamedTuple):
    """Per-tick conservation and bond-event telemetry from the spring + vascular step."""

    heat_blob_e: float
    heat_food_e: float
    broken_stress: int
    broken_voluntary: int
    broken_autotomy: int


# ---------------------------------------------------------------------------
# Low-level Numba Graph Primitives (O(1) slot ops & swap-remove)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True, inline="always")
def _find_bond_slot_numba(
    bond_peer: np.ndarray,
    bond_deg: np.ndarray,
    owner: int,
    target: int,
) -> int:
    deg = int(bond_deg[owner])
    for s in range(deg):
        if bond_peer[owner, s] == target:
            return s
    return -1


@njit(nogil=True, cache=True)
def are_bonded_numba(
    i: int,
    j: int,
    bond_peer: np.ndarray,
    bond_deg: np.ndarray,
) -> bool:
    """Return True iff blobs ``i`` and ``j`` share an active bond."""
    if i < 0 or j < 0 or i == j:
        return False
    return _find_bond_slot_numba(bond_peer, bond_deg, i, j) >= 0


@njit(nogil=True, cache=True, inline="always")
def _remove_slot_local_numba(
    owner: int,
    slot: int,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
) -> None:
    """Remove bond slot ``slot`` from ``owner`` by O(1) swap-with-last compaction."""
    deg = int(bond_deg[owner])
    if slot < 0 or slot >= deg:
        return
    last = deg - 1
    if slot != last:
        bond_peer[owner, slot] = bond_peer[owner, last]
        bond_rest[owner, slot] = bond_rest[owner, last]
        bond_age[owner, slot] = bond_age[owner, last]
        bond_clonal[owner, slot] = bond_clonal[owner, last]
        bond_recip[owner, slot] = bond_recip[owner, last]
        bond_drain_ticks[owner, slot] = bond_drain_ticks[owner, last]
    bond_peer[owner, last] = -1
    bond_rest[owner, last] = np.float32(0.0)
    bond_age[owner, last] = 0
    bond_clonal[owner, last] = 0
    bond_recip[owner, last] = np.float32(0.0)
    bond_drain_ticks[owner, last] = 0
    bond_deg[owner] = last


@njit(nogil=True, cache=True)
def add_bond_numba(
    i: int,
    j: int,
    rest_len: float,
    clonal: int,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
) -> bool:
    """Create a symmetric undirected bond ``(i, j)`` if both slots have capacity < max_bonds."""
    cap = bond_deg.shape[0]
    max_b = bond_peer.shape[1]
    if i < 0 or j < 0 or i == j or i >= cap or j >= cap:
        return False
    di = int(bond_deg[i])
    dj = int(bond_deg[j])
    if di >= max_b or dj >= max_b:
        return False
    if _find_bond_slot_numba(bond_peer, bond_deg, i, j) >= 0:
        return False
    rl = np.float32(rest_len if rest_len > 1.0 else 1.0)
    cl = np.int8(1 if clonal != 0 else 0)

    bond_peer[i, di] = j
    bond_rest[i, di] = rl
    bond_age[i, di] = 0
    bond_clonal[i, di] = cl
    bond_recip[i, di] = np.float32(0.0)
    bond_drain_ticks[i, di] = 0
    bond_deg[i] = di + 1

    bond_peer[j, dj] = i
    bond_rest[j, dj] = rl
    bond_age[j, dj] = 0
    bond_clonal[j, dj] = cl
    bond_recip[j, dj] = np.float32(0.0)
    bond_drain_ticks[j, dj] = 0
    bond_deg[j] = dj + 1
    return True


@njit(nogil=True, cache=True)
def remove_bond_numba(
    i: int,
    j: int,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
) -> bool:
    """Symmetrically sever bond ``(i, j)`` from both endpoints."""
    cap = bond_deg.shape[0]
    if i < 0 or j < 0 or i == j or i >= cap or j >= cap:
        return False
    si = _find_bond_slot_numba(bond_peer, bond_deg, i, j)
    sj = _find_bond_slot_numba(bond_peer, bond_deg, j, i)
    if si < 0 and sj < 0:
        return False
    if si >= 0:
        _remove_slot_local_numba(
            i, si, bond_peer, bond_rest, bond_age, bond_clonal, bond_recip, bond_drain_ticks, bond_deg
        )
    if sj >= 0:
        _remove_slot_local_numba(
            j, sj, bond_peer, bond_rest, bond_age, bond_clonal, bond_recip, bond_drain_ticks, bond_deg
        )
    return True


@njit(nogil=True, cache=True)
def reset_blob_numba(
    idx: int,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
    colony_id: np.ndarray,
    colony_size: np.ndarray,
    is_clonal_colony: np.ndarray,
    morphogen: np.ndarray,
    epigenetic_role: np.ndarray,
    trait_mult: np.ndarray,
    germline_damage: np.ndarray,
) -> None:
    """Reset slot ``idx`` cleanly to solitary neutral state (severs any leftover bonds safely)."""
    cap = bond_deg.shape[0]
    if idx < 0 or idx >= cap:
        return
    max_b = bond_peer.shape[1]
    while int(bond_deg[idx]) > 0:
        peer = int(bond_peer[idx, int(bond_deg[idx]) - 1])
        if 0 <= peer < cap and peer != idx:
            ps = _find_bond_slot_numba(bond_peer, bond_deg, peer, idx)
            if ps >= 0:
                _remove_slot_local_numba(
                    peer, ps, bond_peer, bond_rest, bond_age, bond_clonal, bond_recip, bond_drain_ticks, bond_deg
                )
            if int(bond_deg[peer]) <= 0:
                colony_id[peer] = peer
                colony_size[peer] = 1
                is_clonal_colony[peer] = 0
                epigenetic_role[peer] = ROLE_SOLITARY
                for k in range(EPIGENETIC_OUT_DIM):
                    trait_mult[peer, k] = np.float32(1.0)
        last = int(bond_deg[idx]) - 1
        bond_peer[idx, last] = -1
        bond_rest[idx, last] = np.float32(0.0)
        bond_age[idx, last] = 0
        bond_clonal[idx, last] = 0
        bond_recip[idx, last] = np.float32(0.0)
        bond_drain_ticks[idx, last] = 0
        bond_deg[idx] = last

    for s in range(max_b):
        bond_peer[idx, s] = -1
        bond_rest[idx, s] = np.float32(0.0)
        bond_age[idx, s] = 0
        bond_clonal[idx, s] = 0
        bond_recip[idx, s] = np.float32(0.0)
        bond_drain_ticks[idx, s] = 0

    bond_deg[idx] = 0
    colony_id[idx] = idx
    colony_size[idx] = 1
    is_clonal_colony[idx] = 0
    morphogen[idx, 0] = np.float32(0.0)
    morphogen[idx, 1] = np.float32(0.0)
    epigenetic_role[idx] = ROLE_SOLITARY
    for k in range(EPIGENETIC_OUT_DIM):
        trait_mult[idx, k] = np.float32(1.0)
    germline_damage[idx] = np.float32(0.0)


@njit(nogil=True, cache=True)
def swap_remove_blob_numba(
    idx: int,
    last_idx: int,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
    colony_id: np.ndarray,
    colony_size: np.ndarray,
    is_clonal_colony: np.ndarray,
    morphogen: np.ndarray,
    epigenetic_role: np.ndarray,
    trait_mult: np.ndarray,
    germline_damage: np.ndarray,
) -> None:
    """Exact O(1) swap-remove of blob ``idx`` using ``last_idx``, preserving full bond symmetry.

    Safely handles every edge case including:
    - ``idx == last_idx``
    - ``idx`` bonded directly to ``last_idx`` (zero self-loops)
    - ``idx`` and ``last_idx`` sharing one or more common bonded neighbors (zero duplicate edges)
    - Peers whose bond_deg drops to 0 are immediately reset to solitary neutral state.
    """
    cap = bond_deg.shape[0]
    max_b = bond_peer.shape[1]
    if idx < 0 or last_idx < 0 or idx > last_idx or last_idx >= cap:
        return

    # Step 1: Sever all bonds incident to `idx` FIRST.
    # If `idx` was bonded to `last_idx`, this removes `idx` from `last_idx` right away.
    while int(bond_deg[idx]) > 0:
        slot = int(bond_deg[idx]) - 1
        peer = int(bond_peer[idx, slot])
        if 0 <= peer < cap and peer != idx:
            ps = _find_bond_slot_numba(bond_peer, bond_deg, peer, idx)
            if ps >= 0:
                _remove_slot_local_numba(
                    peer, ps, bond_peer, bond_rest, bond_age, bond_clonal, bond_recip, bond_drain_ticks, bond_deg
                )
            if int(bond_deg[peer]) <= 0:
                colony_id[peer] = peer
                colony_size[peer] = 1
                is_clonal_colony[peer] = 0
                epigenetic_role[peer] = ROLE_SOLITARY
                for k in range(EPIGENETIC_OUT_DIM):
                    trait_mult[peer, k] = np.float32(1.0)
        bond_peer[idx, slot] = -1
        bond_rest[idx, slot] = np.float32(0.0)
        bond_age[idx, slot] = 0
        bond_clonal[idx, slot] = 0
        bond_recip[idx, slot] = np.float32(0.0)
        bond_drain_ticks[idx, slot] = 0
        bond_deg[idx] = slot

    if idx == last_idx:
        colony_id[idx] = idx
        colony_size[idx] = 1
        is_clonal_colony[idx] = 0
        morphogen[idx, 0] = np.float32(0.0)
        morphogen[idx, 1] = np.float32(0.0)
        epigenetic_role[idx] = ROLE_SOLITARY
        for k in range(EPIGENETIC_OUT_DIM):
            trait_mult[idx, k] = np.float32(1.0)
        germline_damage[idx] = np.float32(0.0)
        return

    # Step 2: Move `last_idx`'s bond table and state into slot `idx`.
    deg_last = int(bond_deg[last_idx])
    bond_deg[idx] = deg_last
    for s in range(max_b):
        if s < deg_last:
            bond_peer[idx, s] = bond_peer[last_idx, s]
            bond_rest[idx, s] = bond_rest[last_idx, s]
            bond_age[idx, s] = bond_age[last_idx, s]
            bond_clonal[idx, s] = bond_clonal[last_idx, s]
            bond_recip[idx, s] = bond_recip[last_idx, s]
            bond_drain_ticks[idx, s] = bond_drain_ticks[last_idx, s]
        else:
            bond_peer[idx, s] = -1
            bond_rest[idx, s] = np.float32(0.0)
            bond_age[idx, s] = 0
            bond_clonal[idx, s] = 0
            bond_recip[idx, s] = np.float32(0.0)
            bond_drain_ticks[idx, s] = 0

    cid = int(colony_id[last_idx])
    if deg_last <= 0:
        colony_id[idx] = idx
        colony_size[idx] = 1
        is_clonal_colony[idx] = 0
        epigenetic_role[idx] = ROLE_SOLITARY
        for k in range(EPIGENETIC_OUT_DIM):
            trait_mult[idx, k] = np.float32(1.0)
    else:
        colony_id[idx] = idx if cid == last_idx else cid
        colony_size[idx] = colony_size[last_idx]
        is_clonal_colony[idx] = is_clonal_colony[last_idx]
        epigenetic_role[idx] = epigenetic_role[last_idx]
        for k in range(EPIGENETIC_OUT_DIM):
            trait_mult[idx, k] = trait_mult[last_idx, k]
    morphogen[idx, 0] = morphogen[last_idx, 0]
    morphogen[idx, 1] = morphogen[last_idx, 1]
    germline_damage[idx] = germline_damage[last_idx]

    # Step 3: Rewrite all reciprocal peer pointers from `last_idx` -> `idx` (and direct peer colony_id if needed).
    for s in range(deg_last):
        peer = int(bond_peer[idx, s])
        if 0 <= peer < cap:
            ps = _find_bond_slot_numba(bond_peer, bond_deg, peer, last_idx)
            if ps >= 0:
                bond_peer[peer, ps] = idx
            if cid == last_idx and int(colony_id[peer]) == last_idx:
                colony_id[peer] = idx

    # Step 4: Clear vacated `last_idx` completely.
    for s in range(max_b):
        bond_peer[last_idx, s] = -1
        bond_rest[last_idx, s] = np.float32(0.0)
        bond_age[last_idx, s] = 0
        bond_clonal[last_idx, s] = 0
        bond_recip[last_idx, s] = np.float32(0.0)
        bond_drain_ticks[last_idx, s] = 0
    bond_deg[last_idx] = 0
    colony_id[last_idx] = last_idx
    colony_size[last_idx] = 1
    is_clonal_colony[last_idx] = 0
    morphogen[last_idx, 0] = np.float32(0.0)
    morphogen[last_idx, 1] = np.float32(0.0)
    epigenetic_role[last_idx] = ROLE_SOLITARY
    for k in range(EPIGENETIC_OUT_DIM):
        trait_mult[last_idx, k] = np.float32(1.0)
    germline_damage[last_idx] = np.float32(0.0)


@njit(nogil=True, cache=True)
def _remap_slots_numba(
    old_n: int,
    new_n: int,
    old_to_new: np.ndarray,
    # Source arrays
    src_peer: np.ndarray,
    src_rest: np.ndarray,
    src_age: np.ndarray,
    src_clonal: np.ndarray,
    src_recip: np.ndarray,
    src_drain: np.ndarray,
    src_deg: np.ndarray,
    src_cid: np.ndarray,
    src_csz: np.ndarray,
    src_cclonal: np.ndarray,
    src_morph: np.ndarray,
    src_role: np.ndarray,
    src_tmult: np.ndarray,
    src_gdmg: np.ndarray,
    # Destination arrays (freshly initialized to neutral solitary state for [0..new_n-1])
    dst_peer: np.ndarray,
    dst_rest: np.ndarray,
    dst_age: np.ndarray,
    dst_clonal: np.ndarray,
    dst_recip: np.ndarray,
    dst_drain: np.ndarray,
    dst_deg: np.ndarray,
    dst_cid: np.ndarray,
    dst_csz: np.ndarray,
    dst_cclonal: np.ndarray,
    dst_morph: np.ndarray,
    dst_role: np.ndarray,
    dst_tmult: np.ndarray,
    dst_gdmg: np.ndarray,
) -> int:
    """Remap all bond & per-blob arrays through `old_to_new`, pruning dead/asymmetric edges."""
    max_b = src_peer.shape[1]
    lim_old = old_n if old_n <= src_deg.shape[0] else src_deg.shape[0]
    map_len = old_to_new.shape[0]
    if lim_old > map_len:
        lim_old = map_len

    for oi in range(lim_old):
        ni = int(old_to_new[oi])
        if ni < 0 or ni >= new_n:
            continue
        dst_morph[ni, 0] = src_morph[oi, 0]
        dst_morph[ni, 1] = src_morph[oi, 1]
        dst_gdmg[ni] = src_gdmg[oi]

        deg_old = int(src_deg[oi])
        if deg_old > max_b:
            deg_old = max_b
        out_d = 0
        for s in range(deg_old):
            op = int(src_peer[oi, s])
            if op < 0 or op >= lim_old:
                continue
            np_idx = int(old_to_new[op])
            if np_idx < 0 or np_idx >= new_n or np_idx == ni:
                continue
            # Deduplicate guard
            dup = False
            for c_s in range(out_d):
                if int(dst_peer[ni, c_s]) == np_idx:
                    dup = True
                    break
            if dup or out_d >= max_b:
                continue
            dst_peer[ni, out_d] = np_idx
            dst_rest[ni, out_d] = src_rest[oi, s]
            dst_age[ni, out_d] = src_age[oi, s]
            dst_clonal[ni, out_d] = src_clonal[oi, s]
            dst_recip[ni, out_d] = src_recip[oi, s]
            dst_drain[ni, out_d] = src_drain[oi, s]
            out_d += 1

        dst_deg[ni] = out_d
        if out_d > 0:
            ocid = int(src_cid[oi])
            ncid = int(old_to_new[ocid]) if (0 <= ocid < lim_old) else -1
            dst_cid[ni] = ncid if (0 <= ncid < new_n) else ni
            dst_csz[ni] = src_csz[oi]
            dst_cclonal[ni] = src_cclonal[oi]
            dst_role[ni] = src_role[oi]
            for k in range(EPIGENETIC_OUT_DIM):
                dst_tmult[ni, k] = src_tmult[oi, k]
        else:
            dst_cid[ni] = ni
            dst_csz[ni] = 1
            dst_cclonal[ni] = 0
            dst_role[ni] = ROLE_SOLITARY
            for k in range(EPIGENETIC_OUT_DIM):
                dst_tmult[ni, k] = np.float32(1.0)

    # Enforce strict symmetry (prune any half-edge whose reciprocal is missing)
    deg_sum = 0
    for i in range(new_n):
        s = 0
        while s < int(dst_deg[i]):
            p = int(dst_peer[i, s])
            if p < 0 or p >= new_n or p == i or _find_bond_slot_numba(dst_peer, dst_deg, p, i) < 0:
                _remove_slot_local_numba(
                    i, s, dst_peer, dst_rest, dst_age, dst_clonal, dst_recip, dst_drain, dst_deg
                )
            else:
                s += 1
        di = int(dst_deg[i])
        deg_sum += di
        if di <= 0:
            dst_cid[i] = i
            dst_csz[i] = 1
            dst_cclonal[i] = 0
            dst_role[i] = ROLE_SOLITARY
            for k in range(EPIGENETIC_OUT_DIM):
                dst_tmult[i, k] = np.float32(1.0)

    return deg_sum // 2


# ---------------------------------------------------------------------------
# Pathway A (Clonal Stay-Together Bottleneck) & Pathway B (Aggregative)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def try_clonal_bond_numba(
    parent_idx: int,
    child_idx: int,
    rest_len: float,
    stay_attached_prob: float,
    rng_u: float,
    parent_adhesion_out: float,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
    morphogen: np.ndarray,
) -> bool:
    """Pathway A: Clonal stay-together adhesion on reproduction with single-cell propagule release.

    If ``bond_deg[parent_idx] == MAX_BONDS`` (4), returns False so the daughter is
    automatically released as a free-swimming single-cell propagule (single-cell bottleneck).
    """
    if parent_idx < 0 or child_idx < 0 or parent_idx == child_idx:
        return False
    # Single-cell propagule bottleneck when parent is saturated (deg == max_bonds)
    max_b = bond_peer.shape[1]
    if int(bond_deg[parent_idx]) >= max_b or int(bond_deg[child_idx]) >= max_b:
        return False
    # Parent actively rejecting adhesion releases propagule
    if parent_adhesion_out < ADHESION_SEVER_THRESHOLD:
        return False
    # Adhesion actuator boost gently reinforces clonal attachment when active
    p_eff = stay_attached_prob
    if parent_adhesion_out > ADHESION_BOND_THRESHOLD:
        p_eff = p_eff + 0.25 * (1.0 - p_eff) * (parent_adhesion_out - ADHESION_BOND_THRESHOLD) / 0.60
    if p_eff <= 0.0:
        return False
    if p_eff > 1.0:
        p_eff = 1.0
    if rng_u >= p_eff:
        return False

    ok = add_bond_numba(
        parent_idx,
        child_idx,
        rest_len,
        1,
        bond_peer,
        bond_rest,
        bond_age,
        bond_clonal,
        bond_recip,
        bond_drain_ticks,
        bond_deg,
    )
    if ok:
        morphogen[child_idx, 0] = morphogen[parent_idx, 0]
        morphogen[child_idx, 1] = morphogen[parent_idx, 1]
    return ok


@njit(nogil=True, cache=True)
def try_aggregative_bond_numba(
    i: int,
    j: int,
    dist: float,
    r_i: float,
    r_j: float,
    o14_i: float,
    o14_j: float,
    contact_mult: float,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
) -> bool:
    """Pathway B: Mutual aggregative/symbiotic adhesion on physical contact (``o_14 > 0.40``)."""
    if i < 0 or j < 0 or i == j:
        return False
    if o14_i <= ADHESION_BOND_THRESHOLD or o14_j <= ADHESION_BOND_THRESHOLD:
        return False
    rest_len = r_i + r_j
    if dist > rest_len * contact_mult:
        return False
    return add_bond_numba(
        i,
        j,
        rest_len,
        0,
        bond_peer,
        bond_rest,
        bond_age,
        bond_clonal,
        bond_recip,
        bond_drain_ticks,
        bond_deg,
    )


@njit(nogil=True, cache=True)
def try_aggregative_bonds_batch_numba(
    n_blobs: int,
    adhesion_cmd: np.ndarray,
    min_p_idxs: np.ndarray,
    min_p_dists: np.ndarray,
    body_radius: np.ndarray,
    adhesion_out: np.ndarray,
    contact_mult: float,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
    cand_indices: np.ndarray,
    n_cands: int,
    has_unbonded_peers: bool = False,
    unbonded_p_idxs: np.ndarray = _EMPTY_I32,
    unbonded_p_dists: np.ndarray = _EMPTY_F32,
    has_csr: bool = False,
    x: np.ndarray = _EMPTY_F32,
    y: np.ndarray = _EMPTY_F32,
    csr_offsets: np.ndarray = _EMPTY_I32,
    csr_idx: np.ndarray = _EMPTY_I32,
    inv_cell: float = 0.0,
    grid_w: int = 0,
    grid_h: int = 0,
) -> int:
    """Batch Pathway B mutual aggregative adhesion across all candidate pairs in ONE Numba call.

    When ``n_cands >= 0``, iterates only compact ``cand_indices[:n_cands]``; otherwise scans
    ``0..n_blobs`` for slots with ``adhesion_cmd[ai] > 0``. To prevent Pathway B from stalling
    at size-2 dimers when ``min_p_idxs[ai]`` is already bonded to ``ai``, automatically falls back
    to ``unbonded_p_idxs[ai]`` (if provided) or a 3x3 CSR neighborhood scan (if ``has_csr`` is True)
    to find the nearest *unbonded*, willing, non-saturated peer within contact reach.
    """
    formed = 0
    if n_blobs <= 1:
        return 0
    max_b = bond_peer.shape[1]
    use_cands = n_cands >= 0
    limit = n_cands if use_cands else n_blobs
    for k in range(limit):
        ai = int(cand_indices[k]) if use_cands else k
        if ai < 0 or ai >= n_blobs:
            continue
        if adhesion_cmd[ai] <= 0:
            continue
        if int(bond_deg[ai]) >= max_b:
            continue
        if float(adhesion_out[ai]) <= ADHESION_BOND_THRESHOLD:
            continue

        r_ai = float(body_radius[ai])
        target_aj = -1
        target_rl = 0.0

        # 1. Try primary nearest peer if valid, unbonded, willing, and within reach
        aj = int(min_p_idxs[ai])
        if (
            0 <= aj < n_blobs
            and aj != ai
            and adhesion_cmd[aj] > 0
            and int(bond_deg[aj]) < max_b
            and float(adhesion_out[aj]) > ADHESION_BOND_THRESHOLD
            and _find_bond_slot_numba(bond_peer, bond_deg, ai, aj) < 0
        ):
            rl = r_ai + float(body_radius[aj])
            if float(min_p_dists[ai]) <= rl * contact_mult:
                target_aj = aj
                target_rl = rl

        # 2. Fallback A: explicit nearest-unbonded peer array from spatial kernel
        if target_aj < 0 and has_unbonded_peers:
            uj = int(unbonded_p_idxs[ai])
            if (
                0 <= uj < n_blobs
                and uj != ai
                and adhesion_cmd[uj] > 0
                and int(bond_deg[uj]) < max_b
                and float(adhesion_out[uj]) > ADHESION_BOND_THRESHOLD
                and _find_bond_slot_numba(bond_peer, bond_deg, ai, uj) < 0
            ):
                rl = r_ai + float(body_radius[uj])
                if float(unbonded_p_dists[ai]) <= rl * contact_mult:
                    target_aj = uj
                    target_rl = rl

        # 3. Fallback B: 3x3 spatial CSR scan for nearest unbonded willing peer (enables colonies > 2)
        if target_aj < 0 and has_csr and grid_w > 0 and grid_h > 0 and inv_cell > 0.0:
            xi = float(x[ai])
            yi = float(y[ai])
            cx = int(xi * inv_cell)
            cy = int(yi * inv_cell)
            if cx < 0:
                cx = 0
            elif cx >= grid_w:
                cx = grid_w - 1
            if cy < 0:
                cy = 0
            elif cy >= grid_h:
                cy = grid_h - 1
            best_d2 = 1e30
            y0 = cy - 1 if cy > 0 else 0
            y1 = cy + 1 if cy + 1 < grid_h else grid_h - 1
            x0 = cx - 1 if cx > 0 else 0
            x1 = cx + 1 if cx + 1 < grid_w else grid_w - 1
            for gy in range(y0, y1 + 1):
                row_off = gy * grid_w
                for gx in range(x0, x1 + 1):
                    cell_id = row_off + gx
                    c_start = int(csr_offsets[cell_id])
                    c_end = int(csr_offsets[cell_id + 1])
                    for p_pos in range(c_start, c_end):
                        bj = int(csr_idx[p_pos])
                        if bj == ai or bj < 0 or bj >= n_blobs:
                            continue
                        if adhesion_cmd[bj] <= 0 or int(bond_deg[bj]) >= max_b:
                            continue
                        if float(adhesion_out[bj]) <= ADHESION_BOND_THRESHOLD:
                            continue
                        if _find_bond_slot_numba(bond_peer, bond_deg, ai, bj) >= 0:
                            continue
                        dx = float(x[bj]) - xi
                        dy = float(y[bj]) - yi
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            rl = r_ai + float(body_radius[bj])
                            max_d = rl * contact_mult
                            if d2 <= max_d * max_d:
                                best_d2 = d2
                                target_aj = bj
                                target_rl = rl

        if target_aj >= 0:
            if add_bond_numba(
                ai,
                target_aj,
                target_rl,
                0,
                bond_peer,
                bond_rest,
                bond_age,
                bond_clonal,
                bond_recip,
                bond_drain_ticks,
                bond_deg,
            ):
                formed += 1
    return formed


# ---------------------------------------------------------------------------
# Phenotypic Kinship (exact match to entities.py:Genes.kinship_with)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True, inline="always")
def compute_kinship_numba(
    hue_i: float,
    speed_i: float,
    sense_i: float,
    size_i: float,
    ef_i: float,
    ec_i: float,
    em_i: float,
    hue_j: float,
    speed_j: float,
    sense_j: float,
    size_j: float,
    ef_j: float,
    ec_j: float,
    em_j: float,
) -> float:
    """Compute phenotypic kinship in (-1, +1] matching ``entities.Genes.kinship_with``."""
    raw_dhue = abs(hue_i - hue_j) % 360.0
    dhue = raw_dhue if raw_dhue <= 180.0 else 360.0 - raw_dhue
    df = ef_i - ef_j
    dc = ec_i - ec_j
    dm = em_i - em_j
    dist_genes = (
        dhue / 180.0
        + abs(speed_i - speed_j) / 1.3
        + abs(sense_i - sense_j) / 1.3
        + abs(size_i - size_j) / 0.95
        + 1.2 * math.sqrt(df * df + dc * dc + dm * dm)
    )
    return 2.0 * math.exp(-dist_genes) - 1.0


# ---------------------------------------------------------------------------
# Combined Spring-Damper, Positivity-Capped Vascular & Autotomy Solver
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def solve_bonds_and_vascular_numba(
    n_blobs: int,
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    mass: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    mineral: np.ndarray,
    max_mineral: np.ndarray,
    g_vasc: np.ndarray,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
    morphogen: np.ndarray,
    e_snap: np.ndarray,
    m_snap: np.ndarray,
    de_buf: np.ndarray,
    dm_buf: np.ndarray,
    u_next: np.ndarray,
    break_a: np.ndarray,
    break_b: np.ndarray,
    has_adhesion: bool,
    adhesion_out: np.ndarray,
    has_signal: bool,
    signal_out: np.ndarray,
    has_genes: bool,
    hue: np.ndarray,
    speed: np.ndarray,
    sense: np.ndarray,
    size: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    k_spring: float = SPRING_STIFFNESS,
    c_damp: float = SPRING_DAMPING,
    f_break: float = BOND_BREAK_FORCE,
    max_stretch_ratio: float = BOND_MAX_STRETCH_RATIO,
    vasc_rate_e: float = VASCULAR_RATE_E,
    vasc_rate_m: float = VASCULAR_RATE_M,
    enable_autotomy: bool = True,
    vasc_outflow_cap: float = VASCULAR_OUTFLOW_CAP,
    vasc_heat_loss: float = VASCULAR_HEAT_LOSS,
    autotomy_recip_thresh: float = AUTOTOMY_RECIP_THRESHOLD,
    autotomy_drain_ticks: int = AUTOTOMY_DRAIN_TICKS,
) -> Tuple[float, int, int, int]:
    """Execute one physical + vascular + cheater-autotomy tick over all active bonds.

    Returns
    -------
    (heat_blob_e, broken_stress, broken_voluntary, broken_autotomy)
        ``heat_blob_e`` is the exact Neumaier-compensated vascular transport heat
        dissipation (default 0.2% of ``|J_E|``) natively in **canonical v4 blob-energy units**
        (feeding ``DualConservationLedger.vascular_dissipation_energy`` directly;
        ``BondStepStats.heat_food_e`` divides by ``ENERGY_PER_FOOD = 44.0``).
        Mineral transport is strictly zero-loss (``sum(dM) == 0``).
    """
    if n_blobs <= 0:
        return (0.0, np.int32(0), np.int32(0), np.int32(0))

    # ------------------------------------------------------------------
    # Phase 1: Physical Hookean Spring-Damper Forces + Snapping / Sever
    # ------------------------------------------------------------------
    n_break = 0
    broken_stress = 0
    broken_voluntary = 0
    max_breaks = break_a.shape[0]

    for i in range(n_blobs):
        deg_i = int(bond_deg[i])
        if deg_i <= 0:
            continue
        xi = float(x[i])
        yi = float(y[i])
        vxi = float(vx[i])
        vyi = float(vy[i])
        mi_raw = float(mass[i])
        inv_mi = 1.0 / (mi_raw if (math.isfinite(mi_raw) and mi_raw > 0.25) else 0.25)
        i_finite = math.isfinite(xi) and math.isfinite(yi) and math.isfinite(vxi) and math.isfinite(vyi)
        o14_i = float(adhesion_out[i]) if has_adhesion else 0.0

        for s in range(deg_i):
            j = int(bond_peer[i, s])
            if j <= i or j >= n_blobs:
                continue

            xj = float(x[j])
            yj = float(y[j])
            vxj = float(vx[j])
            vyj = float(vy[j])
            j_finite = math.isfinite(xj) and math.isfinite(yj) and math.isfinite(vxj) and math.isfinite(vyj)
            if not (i_finite and j_finite):
                if n_break < max_breaks:
                    break_a[n_break] = i
                    break_b[n_break] = j
                    n_break += 1
                    broken_stress += 1
                continue

            dx = xj - xi
            dy = yj - yi
            dist = math.sqrt(dx * dx + dy * dy)
            rest = float(bond_rest[i, s])
            stretch = dist - rest
            is_clonal = int(bond_clonal[i, s]) != 0

            # Voluntary severing via o_14 < -0.50
            sever_vol = False
            if has_adhesion:
                o14_j = float(adhesion_out[j])
                if not is_clonal:
                    if o14_i < ADHESION_SEVER_THRESHOLD or o14_j < ADHESION_SEVER_THRESHOLD:
                        sever_vol = True
                else:
                    if (o14_i < ADHESION_SEVER_THRESHOLD and o14_j < ADHESION_SEVER_THRESHOLD) or (
                        o14_i < ADHESION_CLONAL_FORCE_SEVER_THRESHOLD
                        or o14_j < ADHESION_CLONAL_FORCE_SEVER_THRESHOLD
                    ):
                        sever_vol = True

            if sever_vol:
                if n_break < max_breaks:
                    break_a[n_break] = i
                    break_b[n_break] = j
                    n_break += 1
                    broken_voluntary += 1
                continue

            # Compute Hookean spring + axial damping force
            if dist > 1e-6:
                nx = dx / dist
                ny = dy / dist
            else:
                nx = 1.0
                ny = 0.0

            rvx = vxj - vxi
            rvy = vyj - vyi
            v_rel = rvx * nx + rvy * ny
            f_total = k_spring * stretch + c_damp * v_rel

            # NaN/Inf guard + over-stress or stretch-limit snap check
            non_finite = not (math.isfinite(f_total) and math.isfinite(dist) and math.isfinite(nx) and math.isfinite(ny))
            over_force = non_finite or abs(f_total) > f_break
            over_stretch = (not math.isfinite(rest)) or (rest > 0.0 and dist > rest * max_stretch_ratio)
            if over_force or over_stretch:
                if n_break < max_breaks:
                    break_a[n_break] = i
                    break_b[n_break] = j
                    n_break += 1
                    broken_stress += 1
                continue

            # Equal-and-opposite Newton 3rd-Law impulse with low-mass dv safety clamp
            mj_raw = float(mass[j])
            inv_mj = 1.0 / (mj_raw if (math.isfinite(mj_raw) and mj_raw > 0.25) else 0.25)
            max_inv = inv_mi if inv_mi > inv_mj else inv_mj
            max_f = MAX_BOND_IMPULSE_DV / max_inv
            f_eff = f_total
            if f_eff > max_f:
                f_eff = max_f
            elif f_eff < -max_f:
                f_eff = -max_f
            fx = f_eff * nx
            fy = f_eff * ny

            vx[i] = vx[i] + fx * inv_mi
            vy[i] = vy[i] + fy * inv_mi
            vx[j] = vx[j] - fx * inv_mj
            vy[j] = vy[j] - fy * inv_mj

            # Increment bond age symmetrically
            bond_age[i, s] = bond_age[i, s] + 1
            rs = _find_bond_slot_numba(bond_peer, bond_deg, j, i)
            if rs >= 0:
                bond_age[j, rs] = bond_age[j, rs] + 1

    # Symmetric teardown of snapped / voluntarily severed bonds
    for b in range(n_break):
        remove_bond_numba(
            int(break_a[b]),
            int(break_b[b]),
            bond_peer,
            bond_rest,
            bond_age,
            bond_clonal,
            bond_recip,
            bond_drain_ticks,
            bond_deg,
        )

    # ------------------------------------------------------------------
    # Phase 2: Exact Positivity-Capped Vascular E, M & Morphogen Exchange
    # ------------------------------------------------------------------
    for i in range(n_blobs):
        e_snap[i] = float(energy[i])
        m_snap[i] = float(mineral[i])
        de_buf[i] = 0.0
        dm_buf[i] = 0.0

        deg_i = int(bond_deg[i])
        if deg_i <= 0:
            # Solitary cells gently clear residual morphogen
            u_next[i, 0] = np.float32(float(morphogen[i, 0]) * 0.90)
            u_next[i, 1] = np.float32(float(morphogen[i, 1]) * 0.90)
        else:
            u0 = float(morphogen[i, 0])
            u1 = float(morphogen[i, 1])
            if has_signal:
                u0 = u0 + MORPHOGEN_SIGNAL_GAIN * (float(signal_out[i]) - u0)
            else:
                u0 = u0 * (1.0 - MORPHOGEN_DECAY)
            # Channel 1 tracks mild core-vs-tip topological + energy-state source
            max_ei = float(max_energy[i]) if float(max_energy[i]) > 1e-9 else 1.0
            e_bias = (e_snap[i] / max_ei - 0.5) * 0.10
            topo_bias = 0.08 if deg_i >= 3 else (-0.06 if deg_i == 1 else 0.0)
            u1 = u1 * (1.0 - MORPHOGEN_DECAY) + 0.08 * (topo_bias + e_bias)
            u_next[i, 0] = np.float32(u0)
            u_next[i, 1] = np.float32(u1)

    heat_total = 0.0
    heat_comp = 0.0
    eff_outflow_cap = vasc_outflow_cap if vasc_outflow_cap > 0.0 else 0.0
    if eff_outflow_cap > 0.95:
        eff_outflow_cap = 0.95
    eff_heat_loss = vasc_heat_loss if vasc_heat_loss > 0.0 else 0.0
    if eff_heat_loss > 0.5:
        eff_heat_loss = 0.5

    for i in range(n_blobs):
        deg_i = int(bond_deg[i])
        if deg_i <= 0:
            continue
        ei = e_snap[i]
        mi = m_snap[i]
        max_ei = float(max_energy[i]) if float(max_energy[i]) > 1e-9 else 1e-9
        max_mi = float(max_mineral[i]) if float(max_mineral[i]) > 1e-9 else 1e-9
        f_ei = ei / max_ei
        f_mi = mi / max_mi
        gi = float(g_vasc[i])
        if gi < 0.0:
            gi = 0.0
        elif gi > 1.0:
            gi = 1.0
        cap_e_i = eff_outflow_cap * (ei if ei > 0.0 else 0.0) / float(deg_i)
        cap_m_i = eff_outflow_cap * (mi if mi > 0.0 else 0.0) / float(deg_i)
        ui0 = float(morphogen[i, 0])
        ui1 = float(morphogen[i, 1])

        for s in range(deg_i):
            j = int(bond_peer[i, s])
            if j <= i or j >= n_blobs:
                continue
            deg_j = int(bond_deg[j])
            if deg_j <= 0:
                continue

            ej = e_snap[j]
            mj = m_snap[j]
            max_ej = float(max_energy[j]) if float(max_energy[j]) > 1e-9 else 1e-9
            max_mj = float(max_mineral[j]) if float(max_mineral[j]) > 1e-9 else 1e-9
            f_ej = ej / max_ej
            f_mj = mj / max_mj
            gj = float(g_vasc[j])
            if gj < 0.0:
                gj = 0.0
            elif gj > 1.0:
                gj = 1.0

            # ---- Energy flux J_E (with configurable exact heat dissipation) ----
            signed_je_into_i = 0.0
            signed_je_into_j = 0.0
            diff_e = f_ei - f_ej
            ref_e = max_ei if max_ei < max_ej else max_ej
            if diff_e > 0.0 and gi > 0.0 and cap_e_i > 0.0:
                raw_je = vasc_rate_e * gi * diff_e * ref_e
                mag_je = raw_je if raw_je < cap_e_i else cap_e_i
                if mag_je > 0.0:
                    heat = eff_heat_loss * mag_je
                    net_recv = mag_je - heat
                    exact_heat = mag_je - net_recv
                    de_buf[i] -= mag_je
                    de_buf[j] += net_recv
                    signed_je_into_i = -mag_je
                    signed_je_into_j = net_recv
                    # Neumaier compensated accumulation of exact heat dissipation
                    t_h = heat_total + exact_heat
                    if abs(heat_total) >= abs(exact_heat):
                        heat_comp += (heat_total - t_h) + exact_heat
                    else:
                        heat_comp += (exact_heat - t_h) + heat_total
                    heat_total = t_h
            elif diff_e < 0.0 and gj > 0.0:
                cap_e_j = eff_outflow_cap * (ej if ej > 0.0 else 0.0) / float(deg_j)
                if cap_e_j > 0.0:
                    raw_je = vasc_rate_e * gj * (-diff_e) * ref_e
                    mag_je = raw_je if raw_je < cap_e_j else cap_e_j
                    if mag_je > 0.0:
                        heat = eff_heat_loss * mag_je
                        net_recv = mag_je - heat
                        exact_heat = mag_je - net_recv
                        de_buf[j] -= mag_je
                        de_buf[i] += net_recv
                        signed_je_into_i = net_recv
                        signed_je_into_j = -mag_je
                        t_h = heat_total + exact_heat
                        if abs(heat_total) >= abs(exact_heat):
                            heat_comp += (heat_total - t_h) + exact_heat
                        else:
                            heat_comp += (exact_heat - t_h) + heat_total
                        heat_total = t_h

            # ---- Mineral flux J_M (strict zero-loss conservation) ----
            signed_jm_into_i = 0.0
            signed_jm_into_j = 0.0
            diff_m = f_mi - f_mj
            ref_m = max_mi if max_mi < max_mj else max_mj
            if diff_m > 0.0 and gi > 0.0 and cap_m_i > 0.0:
                raw_jm = vasc_rate_m * gi * diff_m * ref_m
                mag_jm = raw_jm if raw_jm < cap_m_i else cap_m_i
                if mag_jm > 0.0:
                    dm_buf[i] -= mag_jm
                    dm_buf[j] += mag_jm
                    signed_jm_into_i = -mag_jm
                    signed_jm_into_j = mag_jm
            elif diff_m < 0.0 and gj > 0.0:
                cap_m_j = eff_outflow_cap * (mj if mj > 0.0 else 0.0) / float(deg_j)
                if cap_m_j > 0.0:
                    raw_jm = vasc_rate_m * gj * (-diff_m) * ref_m
                    mag_jm = raw_jm if raw_jm < cap_m_j else cap_m_j
                    if mag_jm > 0.0:
                        dm_buf[j] -= mag_jm
                        dm_buf[i] += mag_jm
                        signed_jm_into_i = mag_jm
                        signed_jm_into_j = -mag_jm

            # ---- 2-Channel Intercellular Morphogen Laplacian Diffusion ----
            du0 = MORPHOGEN_DIFFUSION * (float(morphogen[j, 0]) - ui0)
            du1 = MORPHOGEN_DIFFUSION * (float(morphogen[j, 1]) - ui1)
            u_next[i, 0] = np.float32(float(u_next[i, 0]) + du0)
            u_next[j, 0] = np.float32(float(u_next[j, 0]) - du0)
            u_next[i, 1] = np.float32(float(u_next[i, 1]) + du1)
            u_next[j, 1] = np.float32(float(u_next[j, 1]) - du1)

            # ---- EMA Vascular Reciprocity Update (for Cheater Autotomy) ----
            scale_ei = 0.01 * max_ei if 0.01 * max_ei > 1e-6 else 1e-6
            scale_mi = 0.01 * max_mi if 0.01 * max_mi > 1e-6 else 1e-6
            inst_i = math.tanh(signed_je_into_i / scale_ei + signed_jm_into_i / scale_mi)
            new_recip_i = (1.0 - RECIP_EMA_ALPHA) * float(bond_recip[i, s]) + RECIP_EMA_ALPHA * inst_i
            bond_recip[i, s] = np.float32(new_recip_i)
            if new_recip_i < autotomy_recip_thresh:
                bond_drain_ticks[i, s] = bond_drain_ticks[i, s] + 1
            else:
                bond_drain_ticks[i, s] = 0

            rs = _find_bond_slot_numba(bond_peer, bond_deg, j, i)
            if rs >= 0:
                scale_ej = 0.01 * max_ej if 0.01 * max_ej > 1e-6 else 1e-6
                scale_mj = 0.01 * max_mj if 0.01 * max_mj > 1e-6 else 1e-6
                inst_j = math.tanh(signed_je_into_j / scale_ej + signed_jm_into_j / scale_mj)
                new_recip_j = (1.0 - RECIP_EMA_ALPHA) * float(bond_recip[j, rs]) + RECIP_EMA_ALPHA * inst_j
                bond_recip[j, rs] = np.float32(new_recip_j)
                if new_recip_j < autotomy_recip_thresh:
                    bond_drain_ticks[j, rs] = bond_drain_ticks[j, rs] + 1
                else:
                    bond_drain_ticks[j, rs] = 0

    # Apply exact float64 vascular deltas & clamp morphogen channels to [-1, 1]
    for i in range(n_blobs):
        if int(bond_deg[i]) > 0:
            energy[i] = energy[i] + de_buf[i]
            mineral[i] = mineral[i] + dm_buf[i]
        u0 = float(u_next[i, 0])
        u1 = float(u_next[i, 1])
        if u0 > 1.0:
            u0 = 1.0
        elif u0 < -1.0:
            u0 = -1.0
        if u1 > 1.0:
            u1 = 1.0
        elif u1 < -1.0:
            u1 = -1.0
        morphogen[i, 0] = np.float32(u0)
        morphogen[i, 1] = np.float32(u1)

    # ------------------------------------------------------------------
    # Phase 3: Cheater / Digital-Cancer Autotomy Policing (West et al., 2015)
    # ------------------------------------------------------------------
    broken_autotomy = 0
    if enable_autotomy:
        n_auto = 0
        for i in range(n_blobs):
            deg_i = int(bond_deg[i])
            if deg_i <= 0:
                continue
            gi = float(g_vasc[i])
            for s in range(deg_i):
                j = int(bond_peer[i, s])
                if j <= i or j >= n_blobs:
                    continue
                rs = _find_bond_slot_numba(bond_peer, bond_deg, j, i)
                gj = float(g_vasc[j])
                is_clonal = int(bond_clonal[i, s]) != 0

                i_drained = (
                    float(bond_recip[i, s]) < autotomy_recip_thresh
                    and int(bond_drain_ticks[i, s]) > autotomy_drain_ticks
                )
                j_drained = (
                    rs >= 0
                    and float(bond_recip[j, rs]) < autotomy_recip_thresh
                    and int(bond_drain_ticks[j, rs]) > autotomy_drain_ticks
                )

                if not (i_drained or j_drained):
                    continue

                kin_diverged = False
                if is_clonal and has_genes:
                    kin = compute_kinship_numba(
                        float(hue[i]),
                        float(speed[i]),
                        float(sense[i]),
                        float(size[i]),
                        float(enz_flora[i]),
                        float(enz_carrion[i]),
                        float(enz_fungus[i]),
                        float(hue[j]),
                        float(speed[j]),
                        float(sense[j]),
                        float(size[j]),
                        float(enz_flora[j]),
                        float(enz_carrion[j]),
                        float(enz_fungus[j]),
                    )
                    kin_diverged = kin < AUTOTOMY_CLONAL_KINSHIP_FLOOR

                sever_auto = False
                if i_drained and (gj < AUTOTOMY_CHEATER_VASC_FLOOR or kin_diverged):
                    sever_auto = True
                elif j_drained and (gi < AUTOTOMY_CHEATER_VASC_FLOOR or kin_diverged):
                    sever_auto = True

                if sever_auto:
                    if n_auto < max_breaks:
                        break_a[n_auto] = i
                        break_b[n_auto] = j
                        n_auto += 1
                        broken_autotomy += 1

        for b in range(n_auto):
            remove_bond_numba(
                int(break_a[b]),
                int(break_b[b]),
                bond_peer,
                bond_rest,
                bond_age,
                bond_clonal,
                bond_recip,
                bond_drain_ticks,
                bond_deg,
            )

    return (
        heat_total + heat_comp,
        np.int32(broken_stress),
        np.int32(broken_voluntary),
        np.int32(broken_autotomy),
    )


# ---------------------------------------------------------------------------
# Colony Connected-Component Labeling & Ecological Trade-Off Multipliers
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def label_colonies_numba(
    n_blobs: int,
    bond_peer: np.ndarray,
    bond_clonal: np.ndarray,
    bond_deg: np.ndarray,
    colony_id: np.ndarray,
    colony_size: np.ndarray,
    is_clonal_colony: np.ndarray,
    bfs_queue: np.ndarray,
    visited: np.ndarray,
) -> Tuple[int, int]:
    """Label connected components in O(N) time; returns ``(n_multicell_colonies, max_colony_size)``."""
    if n_blobs <= 0:
        return (np.int32(0), np.int32(0))

    for i in range(n_blobs):
        visited[i] = 0

    n_colonies = 0
    max_size = 1

    for start in range(n_blobs):
        if visited[start] != 0:
            continue
        if int(bond_deg[start]) <= 0:
            visited[start] = 1
            colony_id[start] = start
            colony_size[start] = 1
            is_clonal_colony[start] = 0
            continue

        visited[start] = 1
        bfs_queue[0] = start
        head = 0
        tail = 1
        min_id = start
        all_clonal = 1

        while head < tail:
            u = int(bfs_queue[head])
            head += 1
            if u < min_id:
                min_id = u
            deg_u = int(bond_deg[u])
            for s in range(deg_u):
                v = int(bond_peer[u, s])
                if v < 0 or v >= n_blobs:
                    continue
                if int(bond_clonal[u, s]) == 0:
                    all_clonal = 0
                if visited[v] == 0:
                    visited[v] = 1
                    bfs_queue[tail] = v
                    tail += 1

        comp_size = tail
        if comp_size > max_size:
            max_size = comp_size
        if comp_size >= 2:
            n_colonies += 1
            clonal_flag = np.int8(1 if all_clonal != 0 else 0)
        else:
            clonal_flag = np.int8(0)

        for k in range(tail):
            u = int(bfs_queue[k])
            colony_id[u] = min_id
            colony_size[u] = comp_size
            is_clonal_colony[u] = clonal_flag

    return (np.int32(n_colonies), np.int32(max_size))


@njit(nogil=True, cache=True)
def _clear_solitary_epigenetics_numba(
    n_blobs: int,
    bond_deg: np.ndarray,
    trait_mult: np.ndarray,
    epigenetic_role: np.ndarray,
) -> None:
    """Reset stale epigenetic role & trait multipliers to neutral 1.0 for all solitary blobs."""
    for i in range(n_blobs):
        if int(bond_deg[i]) <= 0:
            for k in range(EPIGENETIC_OUT_DIM):
                trait_mult[i, k] = np.float32(1.0)
            epigenetic_role[i] = ROLE_SOLITARY


@njit(nogil=True, cache=True, inline="always")
def colony_drag_multiplier_numba(
    colony_size_i: int,
    drag_cap: int = COLONY_DRAG_CAP,
    drag_exp: float = COLONY_DRAG_EXPONENT,
) -> float:
    """Capped collective hydrodynamic drag multiplier ``min(N, drag_cap) ** drag_exp``."""
    n = colony_size_i
    if n <= 1:
        return 1.0
    cap = drag_cap if drag_cap >= 1 else 1
    if n > cap:
        n = cap
    return float(n) ** drag_exp


@njit(nogil=True, cache=True)
def colony_drag_multipliers_batch_numba(
    n_blobs: int,
    colony_size: np.ndarray,
    out_drag: np.ndarray,
    drag_cap: int = COLONY_DRAG_CAP,
    drag_exp: float = COLONY_DRAG_EXPONENT,
) -> None:
    """Fill ``out_drag[:n_blobs]`` with ``min(colony_size[i], drag_cap) ** drag_exp``."""
    for i in range(n_blobs):
        out_drag[i] = np.float32(colony_drag_multiplier_numba(int(colony_size[i]), drag_cap, drag_exp))


@njit(nogil=True, cache=True, inline="always")
def colony_predation_refuge_numba(
    colony_size_i: int,
    refuge_coeff: float = COLONY_REFUGE_COEFF,
) -> float:
    """Logarithmic predation damage refuge multiplier ``1 / (1 + refuge_coeff * log1p(N - 1))``."""
    if colony_size_i <= 1:
        return 1.0
    return 1.0 / (1.0 + refuge_coeff * math.log1p(float(colony_size_i - 1)))


@njit(nogil=True, cache=True, inline="always")
def colony_core_predation_mult_numba(
    colony_size_i: int,
    bond_deg_i: int,
    refuge_coeff: float = COLONY_REFUGE_COEFF,
) -> float:
    """Predation damage multiplier including interior core shielding while exterior cells live."""
    base = colony_predation_refuge_numba(colony_size_i, refuge_coeff)
    if bond_deg_i >= 3 and colony_size_i >= 4:
        return base * CORE_PREDATION_SHIELD
    return base


@njit(nogil=True, cache=True)
def colony_predation_refuge_batch_numba(
    n_blobs: int,
    colony_size: np.ndarray,
    bond_deg: np.ndarray,
    include_core_shield: bool,
    out_refuge: np.ndarray,
    refuge_coeff: float = COLONY_REFUGE_COEFF,
) -> None:
    """Fill ``out_refuge[:n_blobs]`` with logarithmic predation refuge (optionally core-shielded)."""
    for i in range(n_blobs):
        if include_core_shield:
            out_refuge[i] = np.float32(
                colony_core_predation_mult_numba(int(colony_size[i]), int(bond_deg[i]), refuge_coeff)
            )
        else:
            out_refuge[i] = np.float32(colony_predation_refuge_numba(int(colony_size[i]), refuge_coeff))


@njit(nogil=True, cache=True, inline="always")
def colony_pathogen_transmission_mult_numba(
    i: int,
    j: int,
    bond_peer: np.ndarray,
    bond_deg: np.ndarray,
    colony_id: np.ndarray,
    colony_size: np.ndarray,
    colony_tx_mult: float = INTRA_COLONY_PATHOGEN_MULT,
) -> float:
    """Return ``colony_tx_mult`` (default ``2.0``) for bonded/intra-colony contacts and ``1.0`` otherwise."""
    if i < 0 or j < 0 or i == j:
        return 1.0
    if are_bonded_numba(i, j, bond_peer, bond_deg):
        return colony_tx_mult
    if int(colony_size[i]) >= 2 and int(colony_id[i]) == int(colony_id[j]):
        return colony_tx_mult
    return 1.0


# ---------------------------------------------------------------------------
# Epigenetic 3x5 Soma/Germ Regulatory Switch & Dirty-Work Mutagenesis
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True, inline="always")
def _epigenetic_activation_numba(z: float) -> float:
    """Smooth monotone map from R -> [0.35, 1.80] with exact f(0.0) == 1.0."""
    if z > 20.0:
        return EPIGENETIC_MULT_MAX
    if z < -20.0:
        return EPIGENETIC_MULT_MIN
    val = EPIGENETIC_MULT_MIN + _EPIGENETIC_SPAN / (
        1.0 + _EPIGENETIC_LOGISTIC_RATIO * math.exp(-z)
    )
    if val < EPIGENETIC_MULT_MIN:
        return EPIGENETIC_MULT_MIN
    if val > EPIGENETIC_MULT_MAX:
        return EPIGENETIC_MULT_MAX
    return val


@njit(nogil=True, cache=True)
def evaluate_epigenetics_numba(
    n_blobs: int,
    bond_deg: np.ndarray,
    morphogen: np.ndarray,
    epigenetic_mat: np.ndarray,
    trait_mult: np.ndarray,
    epigenetic_role: np.ndarray,
) -> None:
    """Evaluate heritable ``3x5`` epigenetic switch for all blobs.

    Inputs per bonded cell: ``[is_tip (deg==1), is_core (deg>=3), u_0]``.
    Outputs: 5 trait multipliers ``[armor, thrust, enzyme, repro, sensory]`` in ``[0.35, 1.80]``
    plus discrete ``epigenetic_role`` tag in ``0..6``. Solitary blobs remain strictly neutral ``1.0``.
    """
    for i in range(n_blobs):
        deg = int(bond_deg[i])
        if deg <= 0:
            for k in range(EPIGENETIC_OUT_DIM):
                trait_mult[i, k] = np.float32(1.0)
            epigenetic_role[i] = ROLE_SOLITARY
            continue

        f0 = 1.0 if deg == 1 else 0.0
        f1 = 1.0 if deg >= 3 else 0.0
        f2 = float(morphogen[i, 0])

        best_k = 0
        best_val = -1.0
        min_val = 10.0
        for k in range(EPIGENETIC_OUT_DIM):
            z = (
                f0 * float(epigenetic_mat[i, 0, k])
                + f1 * float(epigenetic_mat[i, 1, k])
                + f2 * float(epigenetic_mat[i, 2, k])
            )
            m = _epigenetic_activation_numba(z)
            trait_mult[i, k] = np.float32(m)
            if m > best_val:
                best_val = m
                best_k = k
            if m < min_val:
                min_val = m

        if (best_val - 1.0) >= 0.08 or (best_val - min_val) >= 0.12:
            epigenetic_role[i] = np.int8(ROLE_GUARD + best_k)
        else:
            epigenetic_role[i] = ROLE_UNDIFFERENTIATED


@njit(nogil=True, cache=True)
def update_colonies_and_epigenetics_numba(
    n_blobs: int,
    bond_peer: np.ndarray,
    bond_clonal: np.ndarray,
    bond_deg: np.ndarray,
    morphogen: np.ndarray,
    epigenetic_mat: np.ndarray,
    colony_id: np.ndarray,
    colony_size: np.ndarray,
    is_clonal_colony: np.ndarray,
    trait_mult: np.ndarray,
    epigenetic_role: np.ndarray,
    bfs_queue: np.ndarray,
    visited: np.ndarray,
) -> Tuple[int, int]:
    """Combined O(N) connected-component colony labeling and ``3x5`` epigenetic switch update."""
    n_col, max_sz = label_colonies_numba(
        n_blobs,
        bond_peer,
        bond_clonal,
        bond_deg,
        colony_id,
        colony_size,
        is_clonal_colony,
        bfs_queue,
        visited,
    )
    evaluate_epigenetics_numba(
        n_blobs,
        bond_deg,
        morphogen,
        epigenetic_mat,
        trait_mult,
        epigenetic_role,
    )
    return (n_col, max_sz)


@njit(nogil=True, cache=True)
def solve_bonds_vascular_and_colonies_numba(
    n_blobs: int,
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    mass: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    mineral: np.ndarray,
    max_mineral: np.ndarray,
    g_vasc: np.ndarray,
    bond_peer: np.ndarray,
    bond_rest: np.ndarray,
    bond_age: np.ndarray,
    bond_clonal: np.ndarray,
    bond_recip: np.ndarray,
    bond_drain_ticks: np.ndarray,
    bond_deg: np.ndarray,
    morphogen: np.ndarray,
    e_snap: np.ndarray,
    m_snap: np.ndarray,
    de_buf: np.ndarray,
    dm_buf: np.ndarray,
    u_next: np.ndarray,
    break_a: np.ndarray,
    break_b: np.ndarray,
    has_adhesion: bool,
    adhesion_out: np.ndarray,
    has_signal: bool,
    signal_out: np.ndarray,
    has_genes: bool,
    hue: np.ndarray,
    speed: np.ndarray,
    sense: np.ndarray,
    size: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    k_spring: float,
    c_damp: float,
    f_break: float,
    max_stretch_ratio: float,
    vasc_rate_e: float,
    vasc_rate_m: float,
    enable_autotomy: bool,
    force_colonies: bool,
    has_epigenetic_mat: bool,
    epigenetic_mat: np.ndarray,
    colony_id: np.ndarray,
    colony_size: np.ndarray,
    is_clonal_colony: np.ndarray,
    trait_mult: np.ndarray,
    epigenetic_role: np.ndarray,
    bfs_queue: np.ndarray,
    visited: np.ndarray,
    vasc_outflow_cap: float = VASCULAR_OUTFLOW_CAP,
    vasc_heat_loss: float = VASCULAR_HEAT_LOSS,
    autotomy_recip_thresh: float = AUTOTOMY_RECIP_THRESHOLD,
    autotomy_drain_ticks: int = AUTOTOMY_DRAIN_TICKS,
) -> Tuple[float, int, int, int, int, int, bool]:
    """Fused single-call spring-damper + exact float64 vascular E/M + optional colony/epigenetic update.

    Strictly ``fastmath=False`` to guarantee exact 1st-Law E + zero-loss M conservation.
    """
    heat_blob_e, b_stress, b_vol, b_auto = solve_bonds_and_vascular_numba(
        n_blobs,
        x,
        y,
        vx,
        vy,
        mass,
        energy,
        max_energy,
        mineral,
        max_mineral,
        g_vasc,
        bond_peer,
        bond_rest,
        bond_age,
        bond_clonal,
        bond_recip,
        bond_drain_ticks,
        bond_deg,
        morphogen,
        e_snap,
        m_snap,
        de_buf,
        dm_buf,
        u_next,
        break_a,
        break_b,
        has_adhesion,
        adhesion_out,
        has_signal,
        signal_out,
        has_genes,
        hue,
        speed,
        sense,
        size,
        enz_flora,
        enz_carrion,
        enz_fungus,
        k_spring,
        c_damp,
        f_break,
        max_stretch_ratio,
        vasc_rate_e,
        vasc_rate_m,
        enable_autotomy,
        vasc_outflow_cap,
        vasc_heat_loss,
        autotomy_recip_thresh,
        autotomy_drain_ticks,
    )
    did_colonies = False
    n_col = 0
    max_sz = 1 if n_blobs > 0 else 0
    if force_colonies or b_stress > 0 or b_vol > 0 or b_auto > 0:
        did_colonies = True
        if has_epigenetic_mat:
            n_col, max_sz = update_colonies_and_epigenetics_numba(
                n_blobs,
                bond_peer,
                bond_clonal,
                bond_deg,
                morphogen,
                epigenetic_mat,
                colony_id,
                colony_size,
                is_clonal_colony,
                trait_mult,
                epigenetic_role,
                bfs_queue,
                visited,
            )
        else:
            n_col, max_sz = label_colonies_numba(
                n_blobs,
                bond_peer,
                bond_clonal,
                bond_deg,
                colony_id,
                colony_size,
                is_clonal_colony,
                bfs_queue,
                visited,
            )
            _clear_solitary_epigenetics_numba(n_blobs, bond_deg, trait_mult, epigenetic_role)
    return (
        heat_blob_e,
        b_stress,
        b_vol,
        b_auto,
        np.int32(n_col),
        np.int32(max_sz),
        did_colonies,
    )


@njit(nogil=True, cache=True, inline="always")
def dirty_work_mutation_mult_numba(
    bond_deg_i: int,
    uv_exposure: float,
    residual_toxin: float,
    germline_damage_i: float = 0.0,
    core_shield_mult: float = CORE_GERM_MUTATION_SHIELD,
) -> float:
    """UV/toxin germline mutation multiplier with configurable core germ shielding (``deg >= 3``)."""
    uv = uv_exposure if uv_exposure > 0.0 else 0.0
    tox = residual_toxin if residual_toxin > 0.0 else 0.0
    dmg = germline_damage_i if germline_damage_i > 0.0 else 0.0
    shield = core_shield_mult if bond_deg_i >= 3 else 1.0
    return shield * (1.0 + UV_MUTAGEN_WEIGHT * uv + TOXIN_MUTAGEN_WEIGHT * tox) + dmg


@njit(nogil=True, cache=True)
def update_germline_damage_numba(
    n_blobs: int,
    bond_deg: np.ndarray,
    uv_exposure: np.ndarray,
    residual_toxin: np.ndarray,
    germline_damage: np.ndarray,
    out_mut_mult: np.ndarray,
    accum_rate: float = GERMLINE_DAMAGE_ACCUM_RATE,
    repair_rate: float = GERMLINE_DAMAGE_REPAIR_RATE,
    core_shield_mult: float = CORE_GERM_MUTATION_SHIELD,
) -> None:
    """Accumulate shielded lifetime UV/toxin germline damage and output effective mutation multipliers."""
    keep = 1.0 - repair_rate
    if keep < 0.0:
        keep = 0.0
    for i in range(n_blobs):
        deg = int(bond_deg[i])
        shield = core_shield_mult if deg >= 3 else 1.0
        uv = float(uv_exposure[i])
        if uv < 0.0:
            uv = 0.0
        tox = float(residual_toxin[i])
        if tox < 0.0:
            tox = 0.0
        env_hazard = UV_MUTAGEN_WEIGHT * uv + TOXIN_MUTAGEN_WEIGHT * tox
        dmg = float(germline_damage[i]) * keep + shield * env_hazard * accum_rate
        if dmg < 0.0:
            dmg = 0.0
        elif dmg > GERMLINE_DAMAGE_CAP:
            dmg = GERMLINE_DAMAGE_CAP
        germline_damage[i] = np.float32(dmg)
        out_mut_mult[i] = np.float32(shield * (1.0 + env_hazard) + dmg)


# ---------------------------------------------------------------------------
# Horizontal Gene Transfer (HGT) — Zero-Conservation Module Splicing
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True, inline="always")
def _normalize_enzymes_3_numba(ef: float, ec: float, em: float) -> Tuple[float, float, float]:
    """Clamp enzyme weights >= 0.02 and normalize onto the positive 3-simplex (matches entities.py)."""
    v0 = ef if ef > 0.0 else 0.0
    v1 = ec if ec > 0.0 else 0.0
    v2 = em if em > 0.0 else 0.0
    s = v0 + v1 + v2
    if s <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    v0 /= s
    v1 /= s
    v2 /= s
    floor = 0.02
    for _ in range(3):
        f0 = v0 < floor
        f1 = v1 < floor
        f2 = v2 < floor
        if not (f0 or f1 or f2):
            break
        n_fixed = (1 if f0 else 0) + (1 if f1 else 0) + (1 if f2 else 0)
        rem_target = 1.0 - floor * float(n_fixed)
        rem_sum = (0.0 if f0 else v0) + (0.0 if f1 else v1) + (0.0 if f2 else v2)
        if rem_sum <= 0.0:
            free_val = rem_target / float(3 - n_fixed) if n_fixed < 3 else (1.0 / 3.0)
            v0 = floor if f0 else free_val
            v1 = floor if f1 else free_val
            v2 = floor if f2 else free_val
            break
        scale = rem_target / rem_sum
        v0 = floor if f0 else v0 * scale
        v1 = floor if f1 else v1 * scale
        v2 = floor if f2 else v2 * scale
    return (v0, v1, v2)


@njit(nogil=True, cache=True)
def apply_hgt_module_numba(
    dst_idx: int,
    p_hgt: float,
    u_roll: float,
    module_choice: int,
    allele_slot: int,
    blend: float,
    donor_detox: np.ndarray,
    donor_mhc: np.ndarray,
    donor_ef: float,
    donor_ec: float,
    donor_em: float,
    detox_vec: np.ndarray,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    max_hgt_prob: float = MAX_HGT_PROB,
) -> int:
    """Numba zero-overhead HGT module splicer with strict ``p_hgt <= max_hgt_prob`` cap and zero E/M impact.

    ``module_choice``: 1=4D detox vector (S^3 unit norm), 2=diploid MHC allele (S^5 radius 1.6),
    3=3-simplex enzyme triad (floor 0.02). Returns spliced module code (0 if not triggered).
    """
    p_eff = p_hgt
    cap_p = max_hgt_prob if max_hgt_prob > 0.0 else 0.0
    if p_eff <= 0.0 or cap_p <= 0.0:
        return np.int32(HGT_MODULE_NONE)
    if p_eff > cap_p:
        p_eff = cap_p
    if u_roll >= p_eff:
        return np.int32(HGT_MODULE_NONE)

    w = blend
    if w <= 0.0:
        return np.int32(HGT_MODULE_NONE)
    if w > 1.0:
        w = 1.0
    inv_w = 1.0 - w

    if module_choice == HGT_MODULE_DETOX:
        norm_sq = 0.0
        for d in range(4):
            val = inv_w * float(detox_vec[dst_idx, d]) + w * float(donor_detox[d])
            detox_vec[dst_idx, d] = np.float32(val)
            norm_sq += val * val
        if norm_sq > 1e-12:
            inv_n = 1.0 / math.sqrt(norm_sq)
            for d in range(4):
                detox_vec[dst_idx, d] = np.float32(float(detox_vec[dst_idx, d]) * inv_n)
        else:
            for d in range(4):
                detox_vec[dst_idx, d] = np.float32(0.5)
        return np.int32(HGT_MODULE_DETOX)

    if module_choice == HGT_MODULE_MHC:
        target = mhc_b if allele_slot == 1 else mhc_a
        norm_sq = 0.0
        for d in range(6):
            val = inv_w * float(target[dst_idx, d]) + w * float(donor_mhc[d])
            target[dst_idx, d] = np.float32(val)
            norm_sq += val * val
        if norm_sq > 1e-12:
            scale = MHC_SPHERE_RADIUS / math.sqrt(norm_sq)
            for d in range(6):
                target[dst_idx, d] = np.float32(float(target[dst_idx, d]) * scale)
        else:
            fill = MHC_SPHERE_RADIUS / math.sqrt(6.0)
            for d in range(6):
                target[dst_idx, d] = np.float32(fill)
        return np.int32(HGT_MODULE_MHC)

    if module_choice == HGT_MODULE_ENZYME:
        ef = inv_w * float(enz_flora[dst_idx]) + w * donor_ef
        ec = inv_w * float(enz_carrion[dst_idx]) + w * donor_ec
        em = inv_w * float(enz_fungus[dst_idx]) + w * donor_em
        nf, nc, nm = _normalize_enzymes_3_numba(ef, ec, em)
        enz_flora[dst_idx] = np.float32(nf)
        enz_carrion[dst_idx] = np.float32(nc)
        enz_fungus[dst_idx] = np.float32(nm)
        return np.int32(HGT_MODULE_ENZYME)

    return np.int32(HGT_MODULE_NONE)


def apply_hgt_module(
    dst_idx: int,
    p_hgt: float,
    *,
    detox_vec: Optional[np.ndarray] = None,
    mhc_a: Optional[np.ndarray] = None,
    mhc_b: Optional[np.ndarray] = None,
    enz_flora: Optional[np.ndarray] = None,
    enz_carrion: Optional[np.ndarray] = None,
    enz_fungus: Optional[np.ndarray] = None,
    donor_detox: Optional[np.ndarray] = None,
    donor_mhc: Optional[np.ndarray] = None,
    donor_enz: Optional[Tuple[float, float, float]] = None,
    src_idx: Optional[int] = None,
    source_kind: int = HGT_SOURCE_CARCASS,
    module_choice: int = 0,
    blend: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    u_roll: Optional[float] = None,
    max_hgt_prob: float = MAX_HGT_PROB,
) -> int:
    """Horizontally splice ONE functional metabolic/immune module into recipient ``dst_idx``.

    Supports carcass consumption, pathogen viral transduction, and non-kin trophallaxis.
    Strictly caps transfer probability at ``max_hgt_prob`` (default ``0.005``) and has exact zero
    energy/mineral conservation impact.

    Returns the spliced module code (``HGT_MODULE_NONE=0``, ``DETOX=1``, ``MHC=2``, ``ENZYME=3``).
    """
    cap_p = max(0.0, float(max_hgt_prob))
    p_eff = min(cap_p, max(0.0, float(p_hgt)))
    if p_eff <= 0.0:
        return HGT_MODULE_NONE

    if rng is None:
        rng = np.random.default_rng()
    roll = float(u_roll) if u_roll is not None else float(rng.random())
    if roll >= p_eff:
        return HGT_MODULE_NONE

    # Resolve donor vectors from `src_idx` when not passed explicitly
    if src_idx is not None:
        if donor_detox is None and detox_vec is not None:
            donor_detox = detox_vec[src_idx]
        if donor_mhc is None and mhc_a is not None:
            if mhc_b is not None and int(rng.integers(0, 2)) == 1:
                donor_mhc = mhc_b[src_idx]
            else:
                donor_mhc = mhc_a[src_idx]
        if donor_enz is None and enz_flora is not None and enz_carrion is not None and enz_fungus is not None:
            donor_enz = (
                float(enz_flora[src_idx]),
                float(enz_carrion[src_idx]),
                float(enz_fungus[src_idx]),
            )

    avail = []
    if detox_vec is not None and donor_detox is not None:
        avail.append(HGT_MODULE_DETOX)
    if mhc_a is not None and donor_mhc is not None:
        avail.append(HGT_MODULE_MHC)
    if (
        enz_flora is not None
        and enz_carrion is not None
        and enz_fungus is not None
        and donor_enz is not None
    ):
        avail.append(HGT_MODULE_ENZYME)

    if not avail:
        return HGT_MODULE_NONE

    chosen = int(module_choice)
    if chosen not in avail:
        # Pathogen viral transduction favors MHC/detox if available
        if source_kind == HGT_SOURCE_PATHOGEN and HGT_MODULE_MHC in avail and float(rng.random()) < 0.60:
            chosen = HGT_MODULE_MHC
        else:
            chosen = avail[int(rng.integers(0, len(avail)))]

    allele_slot = 0
    if chosen == HGT_MODULE_MHC and mhc_b is not None:
        allele_slot = int(rng.integers(0, 2))

    # Prepare arrays for the compiled splicer
    d_detox = (
        np.ascontiguousarray(donor_detox, dtype=np.float32)
        if donor_detox is not None
        else np.zeros(4, dtype=np.float32)
    )
    d_mhc = (
        np.ascontiguousarray(donor_mhc, dtype=np.float32)
        if donor_mhc is not None
        else np.zeros(6, dtype=np.float32)
    )
    d_ef, d_ec, d_em = (
        (float(donor_enz[0]), float(donor_enz[1]), float(donor_enz[2]))
        if donor_enz is not None
        else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    )

    dummy_detox = np.zeros((1, 4), dtype=np.float32)
    dummy_mhc = np.zeros((1, 6), dtype=np.float32)
    dummy_enz = np.zeros(1, dtype=np.float32)

    return int(
        apply_hgt_module_numba(
            int(dst_idx),
            p_eff,
            0.0,  # roll already passed above
            chosen,
            allele_slot,
            float(blend),
            d_detox,
            d_mhc,
            d_ef,
            d_ec,
            d_em,
            detox_vec if detox_vec is not None else dummy_detox,
            mhc_a if mhc_a is not None else dummy_mhc,
            mhc_b if mhc_b is not None else (mhc_a if mhc_a is not None else dummy_mhc),
            enz_flora if enz_flora is not None else dummy_enz,
            enz_carrion if enz_carrion is not None else dummy_enz,
            enz_fungus if enz_fungus is not None else dummy_enz,
            cap_p,
        )
    )


# ---------------------------------------------------------------------------
# WebSocket Binary v2 Compact Bond-Edge Packers (n_bonds * 8 bytes)
# ---------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def pack_bond_edges_numba(
    n_blobs: int,
    bond_peer: np.ndarray,
    bond_deg: np.ndarray,
    out_edges: np.ndarray,
) -> int:
    """Emit each active undirected edge once as ``(uint32(i), uint32(j))`` with ``i < j``."""
    k = 0
    cap_edges = out_edges.shape[0]
    for i in range(n_blobs):
        deg_i = int(bond_deg[i])
        for s in range(deg_i):
            j = int(bond_peer[i, s])
            if j > i and j < n_blobs and k < cap_edges:
                out_edges[k, 0] = np.uint32(i)
                out_edges[k, 1] = np.uint32(j)
                k += 1
    return np.int32(k)


@njit(nogil=True, cache=True)
def pack_bond_edges_remapped_numba(
    n_blobs: int,
    bond_peer: np.ndarray,
    bond_deg: np.ndarray,
    index_map: np.ndarray,
    out_edges: np.ndarray,
) -> int:
    """Emit viewport-culled undirected edges remapped into Section A packed indices."""
    k = 0
    cap_edges = out_edges.shape[0]
    for i in range(n_blobs):
        ma = int(index_map[i])
        if ma < 0:
            continue
        deg_i = int(bond_deg[i])
        for s in range(deg_i):
            j = int(bond_peer[i, s])
            if j > i and j < n_blobs:
                mb = int(index_map[j])
                if mb >= 0 and k < cap_edges:
                    if ma < mb:
                        out_edges[k, 0] = np.uint32(ma)
                        out_edges[k, 1] = np.uint32(mb)
                    else:
                        out_edges[k, 0] = np.uint32(mb)
                        out_edges[k, 1] = np.uint32(ma)
                    k += 1
    return np.int32(k)


# ---------------------------------------------------------------------------
# Epigenetic Genome & Clonal Positional-R^2 DoL Helpers
# ---------------------------------------------------------------------------
def default_epigenetic_mat(dtype: Any = np.float32) -> np.ndarray:
    """Return a neutral zero ``(3, 5)`` epigenetic switch matrix (exact 1.0 multipliers)."""
    return np.zeros((EPIGENETIC_IN_DIM, EPIGENETIC_OUT_DIM), dtype=dtype)


def mutate_epigenetic_mat(
    mat: np.ndarray,
    sigma: float,
    rng: Optional[np.random.Generator] = None,
    clip_val: float = 3.5,
) -> np.ndarray:
    """Return a Gaussian-mutated copy of a ``(3, 5)`` heritable epigenetic switch."""
    if rng is None:
        rng = np.random.default_rng()
    out = np.asarray(mat, dtype=np.float32).copy()
    if sigma > 0.0:
        out += rng.normal(0.0, float(sigma), size=out.shape).astype(np.float32)
        np.clip(out, -clip_val, clip_val, out=out)
    return out


def crossover_epigenetic_mat(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Uniform element-wise sexual crossover of two ``(3, 5)`` epigenetic switch matrices."""
    if rng is None:
        rng = np.random.default_rng()
    mask = rng.random((EPIGENETIC_IN_DIM, EPIGENETIC_OUT_DIM)) < 0.5
    return np.where(mask, np.asarray(mat_a, dtype=np.float32), np.asarray(mat_b, dtype=np.float32))


def compute_clonal_dol_metrics(
    n_blobs: int,
    bond_deg: np.ndarray,
    colony_id: np.ndarray,
    colony_size: np.ndarray,
    is_clonal_colony: np.ndarray,
    trait_mult: np.ndarray,
    hue: Optional[np.ndarray] = None,
    speed: Optional[np.ndarray] = None,
    sense: Optional[np.ndarray] = None,
    size: Optional[np.ndarray] = None,
    enz_flora: Optional[np.ndarray] = None,
    enz_carrion: Optional[np.ndarray] = None,
    enz_fungus: Optional[np.ndarray] = None,
    min_colony_size: int = 3,
    min_kinship: float = 0.85,
) -> Dict[str, float]:
    """Compute Goldsby et al. (2014) clonal positional-R^2 Division of Labor (DoL).

    Strictly evaluates clonal colonies (``is_clonal_colony == 1``, ``size >= min_colony_size``,
    and ``mean_kinship >= min_kinship`` when genes are supplied) as the fraction of within-colony
    trait variance explained by topological position tier (tip ``deg==1``, trunk ``deg==2``,
    core ``deg>=3``). Eliminates noise and chimeric-colony inflation.
    """
    if n_blobs <= 0:
        return {
            "dol_r2": 0.0,
            "clonal_colonies_evaluated": 0.0,
            "multicell_biomass_fraction": 0.0,
        }

    # Group eligible clonal colony members by canonical colony_id
    members_by_col: Dict[int, list] = {}
    in_persistent_colony = 0
    for i in range(n_blobs):
        csz = int(colony_size[i])
        if csz >= min_colony_size:
            in_persistent_colony += 1
            if int(is_clonal_colony[i]) == 1:
                cid = int(colony_id[i])
                if cid not in members_by_col:
                    members_by_col[cid] = [i]
                else:
                    members_by_col[cid].append(i)

    has_genes = (
        hue is not None
        and speed is not None
        and sense is not None
        and size is not None
        and enz_flora is not None
        and enz_carrion is not None
        and enz_fungus is not None
    )

    r2_values = []
    for members in members_by_col.values():
        m_cnt = len(members)
        if m_cnt < min_colony_size:
            continue

        if has_genes:
            kin_sum = 0.0
            pair_cnt = 0
            for a_pos in range(m_cnt):
                ia = members[a_pos]
                for b_pos in range(a_pos + 1, m_cnt):
                    ib = members[b_pos]
                    kin_sum += compute_kinship_numba(
                        float(hue[ia]),
                        float(speed[ia]),
                        float(sense[ia]),
                        float(size[ia]),
                        float(enz_flora[ia]),
                        float(enz_carrion[ia]),
                        float(enz_fungus[ia]),
                        float(hue[ib]),
                        float(speed[ib]),
                        float(sense[ib]),
                        float(size[ib]),
                        float(enz_flora[ib]),
                        float(enz_carrion[ib]),
                        float(enz_fungus[ib]),
                    )
                    pair_cnt += 1
            if pair_cnt > 0 and (kin_sum / pair_cnt) < min_kinship:
                continue

        idx_arr = np.asarray(members, dtype=np.int32)
        y = np.asarray(trait_mult[idx_arr], dtype=np.float64)
        mean_all = y.mean(axis=0)
        ss_total = float(np.sum((y - mean_all) ** 2))
        if ss_total <= 1e-8:
            r2_values.append(0.0)
            continue

        degs = bond_deg[idx_arr]
        # Positional tiers: 0=tip (deg<=1), 1=trunk (deg==2), 2=core (deg>=3)
        ss_between = 0.0
        for tier in (0, 1, 2):
            if tier == 0:
                mask = degs <= 1
            elif tier == 1:
                mask = degs == 2
            else:
                mask = degs >= 3
            cnt = int(np.sum(mask))
            if cnt > 0:
                mean_tier = y[mask].mean(axis=0)
                ss_between += cnt * float(np.sum((mean_tier - mean_all) ** 2))

        r2_values.append(min(1.0, max(0.0, ss_between / ss_total)))

    return {
        "dol_r2": float(np.mean(r2_values)) if r2_values else 0.0,
        "clonal_colonies_evaluated": float(len(r2_values)),
        "multicell_biomass_fraction": float(in_persistent_colony) / float(n_blobs),
    }


# ---------------------------------------------------------------------------
# MulticellularGraph Container (Fixed-Slot SoA Graph)
# ---------------------------------------------------------------------------
class MulticellularGraph:
    """Fixed-slot (``MAX_BONDS = 4``) NumPy/Numba multicellular adhesion & vascular graph.

    Maintains exact O(1) swap-remove synchronization with ``BlobSoA``, connected-component
    colony labels, 2-channel intercellular morphogens, ``3x5`` epigenetic role expression,
    lifetime shielded germline damage, and compact WebSocket v2 bond-edge extraction.
    """

    __slots__ = (
        "capacity",
        "max_bonds",
        "drag_size_cap",
        "drag_exponent",
        "predation_refuge_coeff",
        "vascular_max_outflow_frac",
        "vascular_heat_loss_frac",
        "core_germ_shield_mult",
        "cheater_recip_threshold",
        "cheater_grace_ticks",
        "colony_transmission_mult",
        "active_bond_count",
        "_dirty",
        "bond_peer",
        "bond_rest",
        "bond_age",
        "bond_clonal",
        "bond_recip",
        "bond_drain_ticks",
        "bond_deg",
        "colony_id",
        "colony_size",
        "is_clonal_colony",
        "morphogen",
        "epigenetic_role",
        "trait_mult",
        "germline_damage",
        "_e_snap",
        "_m_snap",
        "_de_buf",
        "_dm_buf",
        "_u_next",
        "_bfs_queue",
        "_visited",
        "_break_a",
        "_break_b",
        "_edges_buf",
    )

    def __init__(
        self,
        capacity: int = 512,
        *,
        max_bonds: int = MAX_BONDS,
        drag_size_cap: int = COLONY_DRAG_CAP,
        drag_exponent: float = COLONY_DRAG_EXPONENT,
        predation_refuge_coeff: float = COLONY_REFUGE_COEFF,
        vascular_max_outflow_frac: float = VASCULAR_OUTFLOW_CAP,
        vascular_heat_loss_frac: float = VASCULAR_HEAT_LOSS,
        core_germ_shield_mult: float = CORE_GERM_MUTATION_SHIELD,
        cheater_recip_threshold: float = AUTOTOMY_RECIP_THRESHOLD,
        cheater_grace_ticks: int = AUTOTOMY_DRAIN_TICKS,
        colony_transmission_mult: float = INTRA_COLONY_PATHOGEN_MULT,
    ) -> None:
        cap = max(16, int(capacity))
        mb = max(1, int(max_bonds))
        self.capacity: int = cap
        self.max_bonds: int = mb
        self.drag_size_cap: int = max(1, int(drag_size_cap))
        self.drag_exponent: float = float(drag_exponent)
        self.predation_refuge_coeff: float = max(0.0, float(predation_refuge_coeff))
        self.vascular_max_outflow_frac: float = float(np.clip(vascular_max_outflow_frac, 0.0, 0.95))
        self.vascular_heat_loss_frac: float = float(np.clip(vascular_heat_loss_frac, 0.0, 0.5))
        self.core_germ_shield_mult: float = float(np.clip(core_germ_shield_mult, 0.0, 2.0))
        self.cheater_recip_threshold: float = float(cheater_recip_threshold)
        self.cheater_grace_ticks: int = max(1, int(cheater_grace_ticks))
        self.colony_transmission_mult: float = max(0.0, float(colony_transmission_mult))
        self.active_bond_count: int = 0
        self._dirty: bool = False

        # Core persistent graph arrays
        self.bond_peer: np.ndarray = np.full((cap, mb), -1, dtype=np.int32)
        self.bond_rest: np.ndarray = np.zeros((cap, mb), dtype=np.float32)
        self.bond_age: np.ndarray = np.zeros((cap, mb), dtype=np.int32)
        self.bond_clonal: np.ndarray = np.zeros((cap, mb), dtype=np.int8)
        self.bond_recip: np.ndarray = np.zeros((cap, mb), dtype=np.float32)
        self.bond_drain_ticks: np.ndarray = np.zeros((cap, mb), dtype=np.int32)
        self.bond_deg: np.ndarray = np.zeros(cap, dtype=np.int32)

        self.colony_id: np.ndarray = np.arange(cap, dtype=np.int32)
        self.colony_size: np.ndarray = np.ones(cap, dtype=np.int32)
        self.is_clonal_colony: np.ndarray = np.zeros(cap, dtype=np.int8)

        self.morphogen: np.ndarray = np.zeros((cap, 2), dtype=np.float32)
        self.epigenetic_role: np.ndarray = np.full(cap, ROLE_SOLITARY, dtype=np.int8)
        self.trait_mult: np.ndarray = np.ones((cap, EPIGENETIC_OUT_DIM), dtype=np.float32)
        self.germline_damage: np.ndarray = np.zeros(cap, dtype=np.float32)

        self._alloc_scratch(cap)

    def _alloc_scratch(self, cap: int) -> None:
        self._e_snap = np.zeros(cap, dtype=np.float64)
        self._m_snap = np.zeros(cap, dtype=np.float64)
        self._de_buf = np.zeros(cap, dtype=np.float64)
        self._dm_buf = np.zeros(cap, dtype=np.float64)
        self._u_next = np.zeros((cap, 2), dtype=np.float32)
        self._bfs_queue = np.zeros(cap, dtype=np.int32)
        self._visited = np.zeros(cap, dtype=np.int8)
        max_edges = max(1, cap * max(1, (self.max_bonds + 1) // 2))
        self._break_a = np.zeros(max_edges, dtype=np.int32)
        self._break_b = np.zeros(max_edges, dtype=np.int32)
        self._edges_buf = np.zeros((max_edges, 2), dtype=np.dtype("<u4"))

    @property
    def bond_nbr(self) -> np.ndarray:
        """Spec §1.1 alias for ``bond_peer``."""
        return self.bond_peer

    def ensure_capacity(self, cap: int) -> None:
        """Grow all backing and scratch arrays geometrically to hold at least ``cap`` blob slots."""
        needed = int(cap)
        if needed <= self.capacity:
            return
        old_cap = self.capacity
        new_cap = max(needed, old_cap * 2 if old_cap > 0 else 64)

        def _grow_2d(arr: np.ndarray, fill: Any) -> np.ndarray:
            out = np.full((new_cap, arr.shape[1]), fill, dtype=arr.dtype)
            out[:old_cap] = arr
            return out

        def _grow_1d(arr: np.ndarray, fill: Any) -> np.ndarray:
            out = np.full(new_cap, fill, dtype=arr.dtype)
            out[:old_cap] = arr
            return out

        self.bond_peer = _grow_2d(self.bond_peer, -1)
        self.bond_rest = _grow_2d(self.bond_rest, 0.0)
        self.bond_age = _grow_2d(self.bond_age, 0)
        self.bond_clonal = _grow_2d(self.bond_clonal, 0)
        self.bond_recip = _grow_2d(self.bond_recip, 0.0)
        self.bond_drain_ticks = _grow_2d(self.bond_drain_ticks, 0)
        self.bond_deg = _grow_1d(self.bond_deg, 0)

        new_cid = np.arange(new_cap, dtype=np.int32)
        new_cid[:old_cap] = self.colony_id
        self.colony_id = new_cid
        self.colony_size = _grow_1d(self.colony_size, 1)
        self.is_clonal_colony = _grow_1d(self.is_clonal_colony, 0)

        self.morphogen = _grow_2d(self.morphogen, 0.0)
        self.epigenetic_role = _grow_1d(self.epigenetic_role, ROLE_SOLITARY)
        self.trait_mult = _grow_2d(self.trait_mult, 1.0)
        self.germline_damage = _grow_1d(self.germline_damage, 0.0)

        self.capacity = new_cap
        self._alloc_scratch(new_cap)

    def reset_all(self, n_blobs: Optional[int] = None) -> None:
        """Reset the entire graph cleanly to neutral solitary state (e.g. disabling multicellularity or import)."""
        lim = self.capacity if n_blobs is None else max(0, min(int(n_blobs), self.capacity))
        if lim <= 0:
            self.active_bond_count = 0
            self._dirty = False
            return
        self.bond_peer[:lim].fill(-1)
        self.bond_rest[:lim].fill(0.0)
        self.bond_age[:lim].fill(0)
        self.bond_clonal[:lim].fill(0)
        self.bond_recip[:lim].fill(0.0)
        self.bond_drain_ticks[:lim].fill(0)
        self.bond_deg[:lim].fill(0)
        self.colony_id[:lim] = np.arange(lim, dtype=np.int32)
        self.colony_size[:lim].fill(1)
        self.is_clonal_colony[:lim].fill(0)
        self.morphogen[:lim].fill(0.0)
        self.epigenetic_role[:lim].fill(ROLE_SOLITARY)
        self.trait_mult[:lim].fill(1.0)
        self.germline_damage[:lim].fill(0.0)
        self.active_bond_count = 0 if n_blobs is None or lim >= self.capacity else int(np.sum(self.bond_deg)) // 2
        self._dirty = False

    def remap_slots(
        self,
        old_to_new: np.ndarray,
        new_n: int,
        *,
        epigenetic_mat: Optional[np.ndarray] = None,
    ) -> int:
        """
        Remap/compact all multicellular graph & per-blob state through `old_to_new` (`old_i -> new_i`,
        or `< 0` for removed blobs) whenever `world.py` compacts or rebinds `BlobSoA`.

        Prunes dead/asymmetric endpoints, updates `bond_peer`, `bond_deg`, `active_bond_count`,
        `germline_damage`, `morphogen`, `trait_mult`, `colony_id`, `colony_size`, `epigenetic_role`,
        clears `[new_n:]`, relabels colonies cleanly, and sets `_dirty = True`.
        """
        nn = max(0, int(new_n))
        if nn > self.capacity:
            self.ensure_capacity(nn)
        cap = self.capacity
        mb = self.max_bonds

        if nn == 0:
            self.reset_all()
            self._dirty = True
            return 0

        map_arr = np.ascontiguousarray(old_to_new, dtype=np.int32)
        old_n = int(len(map_arr))

        dst_peer = np.full((cap, mb), -1, dtype=np.int32)
        dst_rest = np.zeros((cap, mb), dtype=np.float32)
        dst_age = np.zeros((cap, mb), dtype=np.int32)
        dst_clonal = np.zeros((cap, mb), dtype=np.int8)
        dst_recip = np.zeros((cap, mb), dtype=np.float32)
        dst_drain = np.zeros((cap, mb), dtype=np.int32)
        dst_deg = np.zeros(cap, dtype=np.int32)
        dst_cid = np.arange(cap, dtype=np.int32)
        dst_csz = np.ones(cap, dtype=np.int32)
        dst_cclonal = np.zeros(cap, dtype=np.int8)
        dst_morph = np.zeros((cap, 2), dtype=np.float32)
        dst_role = np.full(cap, ROLE_SOLITARY, dtype=np.int8)
        dst_tmult = np.ones((cap, EPIGENETIC_OUT_DIM), dtype=np.float32)
        dst_gdmg = np.zeros(cap, dtype=np.float32)

        active_bonds = int(
            _remap_slots_numba(
                old_n,
                nn,
                map_arr,
                self.bond_peer,
                self.bond_rest,
                self.bond_age,
                self.bond_clonal,
                self.bond_recip,
                self.bond_drain_ticks,
                self.bond_deg,
                self.colony_id,
                self.colony_size,
                self.is_clonal_colony,
                self.morphogen,
                self.epigenetic_role,
                self.trait_mult,
                self.germline_damage,
                dst_peer,
                dst_rest,
                dst_age,
                dst_clonal,
                dst_recip,
                dst_drain,
                dst_deg,
                dst_cid,
                dst_csz,
                dst_cclonal,
                dst_morph,
                dst_role,
                dst_tmult,
                dst_gdmg,
            )
        )

        self.bond_peer = dst_peer
        self.bond_rest = dst_rest
        self.bond_age = dst_age
        self.bond_clonal = dst_clonal
        self.bond_recip = dst_recip
        self.bond_drain_ticks = dst_drain
        self.bond_deg = dst_deg
        self.colony_id = dst_cid
        self.colony_size = dst_csz
        self.is_clonal_colony = dst_cclonal
        self.morphogen = dst_morph
        self.epigenetic_role = dst_role
        self.trait_mult = dst_tmult
        self.germline_damage = dst_gdmg
        self.active_bond_count = active_bonds

        # Immediately recompute connected components & clear any newly-solitary stale metadata
        self.update_colonies_and_epigenetics(nn, epigenetic_mat=epigenetic_mat)
        self._dirty = True
        return active_bonds

    def recount_active_bonds(self, n_blobs: Optional[int] = None) -> int:
        """Recompute and sync ``active_bond_count`` from ``bond_deg`` (useful after external edits)."""
        lim = self.capacity if n_blobs is None else max(0, min(int(n_blobs), self.capacity))
        cnt = int(np.sum(self.bond_deg[:lim])) // 2
        self.active_bond_count = cnt
        return cnt

    def reset_blob(self, idx: int) -> None:
        """Reset blob slot ``idx`` to a clean solitary neutral state."""
        i = int(idx)
        if i < 0:
            return
        if i >= self.capacity:
            self.ensure_capacity(i + 1)
        removed = int(self.bond_deg[i])
        reset_blob_numba(
            i,
            self.bond_peer,
            self.bond_rest,
            self.bond_age,
            self.bond_clonal,
            self.bond_recip,
            self.bond_drain_ticks,
            self.bond_deg,
            self.colony_id,
            self.colony_size,
            self.is_clonal_colony,
            self.morphogen,
            self.epigenetic_role,
            self.trait_mult,
            self.germline_damage,
        )
        if removed > 0:
            self.active_bond_count = max(0, self.active_bond_count - removed)
            self._dirty = True

    def swap_remove_blob(self, idx: int, last_idx: int) -> None:
        """Exact O(1) swap-remove of blob ``idx`` using ``last_idx`` (updates all reciprocal pointers)."""
        i = int(idx)
        li = int(last_idx)
        if i < 0 or li < 0 or i > li or li >= self.capacity:
            return
        removed = int(self.bond_deg[i])
        moved_bonded = i != li and int(self.bond_deg[li]) > 0
        swap_remove_blob_numba(
            i,
            li,
            self.bond_peer,
            self.bond_rest,
            self.bond_age,
            self.bond_clonal,
            self.bond_recip,
            self.bond_drain_ticks,
            self.bond_deg,
            self.colony_id,
            self.colony_size,
            self.is_clonal_colony,
            self.morphogen,
            self.epigenetic_role,
            self.trait_mult,
            self.germline_damage,
        )
        if removed > 0:
            self.active_bond_count = max(0, self.active_bond_count - removed)
            self._dirty = True
        elif moved_bonded:
            self._dirty = True

    def add_bond(self, i: int, j: int, rest_len: float, clonal: bool = False) -> bool:
        """Add an undirected bond between blobs ``i`` and ``j``."""
        need = max(int(i), int(j)) + 1
        if need > self.capacity:
            self.ensure_capacity(need)
        ok = bool(
            add_bond_numba(
                int(i),
                int(j),
                float(rest_len),
                1 if clonal else 0,
                self.bond_peer,
                self.bond_rest,
                self.bond_age,
                self.bond_clonal,
                self.bond_recip,
                self.bond_drain_ticks,
                self.bond_deg,
            )
        )
        if ok:
            self.active_bond_count += 1
            self._dirty = True
        return ok

    def remove_bond(self, i: int, j: int) -> bool:
        """Symmetrically remove the bond between blobs ``i`` and ``j``."""
        ok = bool(
            remove_bond_numba(
                int(i),
                int(j),
                self.bond_peer,
                self.bond_rest,
                self.bond_age,
                self.bond_clonal,
                self.bond_recip,
                self.bond_drain_ticks,
                self.bond_deg,
            )
        )
        if ok:
            self.active_bond_count = max(0, self.active_bond_count - 1)
            self._dirty = True
        return ok

    def are_bonded(self, i: int, j: int) -> bool:
        """Return True iff blobs ``i`` and ``j`` are currently bonded."""
        if i < 0 or j < 0 or i >= self.capacity or j >= self.capacity:
            return False
        return bool(are_bonded_numba(int(i), int(j), self.bond_peer, self.bond_deg))

    def try_clonal_bond(
        self,
        parent_idx: int,
        child_idx: int,
        rest_len: float,
        stay_attached_prob: float,
        rng_u: float,
        parent_adhesion_out: float = 0.0,
    ) -> bool:
        """Attempt Pathway A clonal stay-together bond (auto-releases propagule when deg == max_bonds)."""
        need = max(int(parent_idx), int(child_idx)) + 1
        if need > self.capacity:
            self.ensure_capacity(need)
        ok = bool(
            try_clonal_bond_numba(
                int(parent_idx),
                int(child_idx),
                float(rest_len),
                float(stay_attached_prob),
                float(rng_u),
                float(parent_adhesion_out),
                self.bond_peer,
                self.bond_rest,
                self.bond_age,
                self.bond_clonal,
                self.bond_recip,
                self.bond_drain_ticks,
                self.bond_deg,
                self.morphogen,
            )
        )
        if ok:
            self.active_bond_count += 1
            self._dirty = True
        return ok

    def try_aggregative_bond(
        self,
        i: int,
        j: int,
        dist: float,
        r_i: float,
        r_j: float,
        o14_i: float,
        o14_j: float,
        contact_mult: float = 1.35,
    ) -> bool:
        """Attempt Pathway B mutual aggregative/symbiotic adhesion on physical contact."""
        need = max(int(i), int(j)) + 1
        if need > self.capacity:
            self.ensure_capacity(need)
        ok = bool(
            try_aggregative_bond_numba(
                int(i),
                int(j),
                float(dist),
                float(r_i),
                float(r_j),
                float(o14_i),
                float(o14_j),
                float(contact_mult),
                self.bond_peer,
                self.bond_rest,
                self.bond_age,
                self.bond_clonal,
                self.bond_recip,
                self.bond_drain_ticks,
                self.bond_deg,
            )
        )
        if ok:
            self.active_bond_count += 1
            self._dirty = True
        return ok

    def try_aggregative_bonds_batch(
        self,
        n_blobs: int,
        adhesion_cmd: np.ndarray,
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
        body_radius: np.ndarray,
        adhesion_out: np.ndarray,
        *,
        contact_mult: float = 1.35,
        cand_indices: Optional[np.ndarray] = None,
        n_cands: int = -1,
        unbonded_p_idxs: Optional[np.ndarray] = None,
        unbonded_p_dists: Optional[np.ndarray] = None,
        x: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        csr_offsets: Optional[np.ndarray] = None,
        csr_idx: Optional[np.ndarray] = None,
        inv_cell: float = 0.0,
        grid_w: int = 0,
        grid_h: int = 0,
    ) -> int:
        """
        Batch Pathway B aggregative bonding across all candidate pairs in ONE Numba call.

        Supports nearest unbonded peer fallback (`unbonded_p_idxs`/`unbonded_p_dists`) or
        3x3 spatial CSR neighborhood scan (`x`, `y`, `csr_offsets`, `csr_idx`, `inv_cell`,
        `grid_w`, `grid_h`) so Pathway B forms colonies > 2 without stalling on bonded peers.
        """
        n = int(n_blobs)
        if n <= 1:
            return 0
        if n > self.capacity:
            self.ensure_capacity(n)
        c_arr = cand_indices if (cand_indices is not None and n_cands >= 0) else _EMPTY_I32
        c_len = int(n_cands) if (cand_indices is not None and n_cands >= 0) else -1
        has_unbonded = unbonded_p_idxs is not None and unbonded_p_dists is not None
        has_csr = (
            x is not None
            and y is not None
            and csr_offsets is not None
            and csr_idx is not None
            and inv_cell > 0.0
            and grid_w > 0
            and grid_h > 0
        )
        formed = int(
            try_aggregative_bonds_batch_numba(
                n,
                adhesion_cmd,
                min_p_idxs,
                min_p_dists,
                body_radius,
                adhesion_out,
                float(contact_mult),
                self.bond_peer,
                self.bond_rest,
                self.bond_age,
                self.bond_clonal,
                self.bond_recip,
                self.bond_drain_ticks,
                self.bond_deg,
                c_arr,
                c_len,
                has_unbonded,
                unbonded_p_idxs if has_unbonded else _EMPTY_I32,
                unbonded_p_dists if has_unbonded else _EMPTY_F32,
                has_csr,
                x if has_csr else _EMPTY_F64,
                y if has_csr else _EMPTY_F64,
                csr_offsets if has_csr else _EMPTY_I32,
                csr_idx if has_csr else _EMPTY_I32,
                float(inv_cell),
                int(grid_w),
                int(grid_h),
            )
        )
        if formed > 0:
            self.active_bond_count += formed
            self._dirty = True
        return formed

    def step_bonds_and_vascular(
        self,
        n_blobs: int,
        x: np.ndarray,
        y: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        mass: np.ndarray,
        energy: np.ndarray,
        max_energy: np.ndarray,
        mineral: np.ndarray,
        max_mineral: np.ndarray,
        g_vasc: np.ndarray,
        *,
        adhesion_out: Optional[np.ndarray] = None,
        signal_out: Optional[np.ndarray] = None,
        hue: Optional[np.ndarray] = None,
        speed: Optional[np.ndarray] = None,
        sense: Optional[np.ndarray] = None,
        size: Optional[np.ndarray] = None,
        enz_flora: Optional[np.ndarray] = None,
        enz_carrion: Optional[np.ndarray] = None,
        enz_fungus: Optional[np.ndarray] = None,
        k_spring: float = SPRING_STIFFNESS,
        c_damp: float = SPRING_DAMPING,
        f_break: float = BOND_BREAK_FORCE,
        max_stretch_ratio: float = BOND_MAX_STRETCH_RATIO,
        vasc_rate_e: float = VASCULAR_RATE_E,
        vasc_rate_m: float = VASCULAR_RATE_M,
        enable_autotomy: bool = True,
        vasc_outflow_cap: Optional[float] = None,
        vasc_heat_loss: Optional[float] = None,
        autotomy_recip_thresh: Optional[float] = None,
        autotomy_drain_ticks: Optional[int] = None,
    ) -> BondStepStats:
        """Run one full spring-damper + positivity-capped vascular + autotomy policing tick."""
        if n_blobs <= 0:
            return BondStepStats(0.0, 0.0, 0, 0, 0)
        if n_blobs > self.capacity:
            self.ensure_capacity(n_blobs)

        has_adhesion = adhesion_out is not None
        has_signal = signal_out is not None
        has_genes = (
            hue is not None
            and speed is not None
            and sense is not None
            and size is not None
            and enz_flora is not None
            and enz_carrion is not None
            and enz_fungus is not None
        )

        heat_blob_e, b_stress, b_vol, b_auto = solve_bonds_and_vascular_numba(
            int(n_blobs),
            x,
            y,
            vx,
            vy,
            mass,
            energy,
            max_energy,
            mineral,
            max_mineral,
            g_vasc,
            self.bond_peer,
            self.bond_rest,
            self.bond_age,
            self.bond_clonal,
            self.bond_recip,
            self.bond_drain_ticks,
            self.bond_deg,
            self.morphogen,
            self._e_snap,
            self._m_snap,
            self._de_buf,
            self._dm_buf,
            self._u_next,
            self._break_a,
            self._break_b,
            has_adhesion,
            adhesion_out if has_adhesion else _EMPTY_F32,
            has_signal,
            signal_out if has_signal else _EMPTY_F32,
            has_genes,
            hue if has_genes else _EMPTY_F32,
            speed if has_genes else _EMPTY_F32,
            sense if has_genes else _EMPTY_F32,
            size if has_genes else _EMPTY_F32,
            enz_flora if has_genes else _EMPTY_F32,
            enz_carrion if has_genes else _EMPTY_F32,
            enz_fungus if has_genes else _EMPTY_F32,
            float(k_spring),
            float(c_damp),
            float(f_break),
            float(max_stretch_ratio),
            float(vasc_rate_e),
            float(vasc_rate_m),
            bool(enable_autotomy),
            float(self.vascular_max_outflow_frac if vasc_outflow_cap is None else vasc_outflow_cap),
            float(self.vascular_heat_loss_frac if vasc_heat_loss is None else vasc_heat_loss),
            float(self.cheater_recip_threshold if autotomy_recip_thresh is None else autotomy_recip_thresh),
            int(self.cheater_grace_ticks if autotomy_drain_ticks is None else autotomy_drain_ticks),
        )
        hb = float(heat_blob_e)
        bs = int(b_stress)
        bv = int(b_vol)
        ba = int(b_auto)
        broken_tot = bs + bv + ba
        if broken_tot > 0:
            self.active_bond_count = max(0, self.active_bond_count - broken_tot)
            self._dirty = True
        return BondStepStats(
            heat_blob_e=hb,
            heat_food_e=hb / ENERGY_PER_FOOD,
            broken_stress=bs,
            broken_voluntary=bv,
            broken_autotomy=ba,
        )

    def step_bonds_vascular_and_colonies(
        self,
        n_blobs: int,
        x: np.ndarray,
        y: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        mass: np.ndarray,
        energy: np.ndarray,
        max_energy: np.ndarray,
        mineral: np.ndarray,
        max_mineral: np.ndarray,
        g_vasc: np.ndarray,
        *,
        adhesion_out: Optional[np.ndarray] = None,
        signal_out: Optional[np.ndarray] = None,
        hue: Optional[np.ndarray] = None,
        speed: Optional[np.ndarray] = None,
        sense: Optional[np.ndarray] = None,
        size: Optional[np.ndarray] = None,
        enz_flora: Optional[np.ndarray] = None,
        enz_carrion: Optional[np.ndarray] = None,
        enz_fungus: Optional[np.ndarray] = None,
        epigenetic_mat: Optional[np.ndarray] = None,
        force_colonies: bool = False,
        k_spring: float = SPRING_STIFFNESS,
        c_damp: float = SPRING_DAMPING,
        f_break: float = BOND_BREAK_FORCE,
        max_stretch_ratio: float = BOND_MAX_STRETCH_RATIO,
        vasc_rate_e: float = VASCULAR_RATE_E,
        vasc_rate_m: float = VASCULAR_RATE_M,
        enable_autotomy: bool = True,
        vasc_outflow_cap: Optional[float] = None,
        vasc_heat_loss: Optional[float] = None,
        autotomy_recip_thresh: Optional[float] = None,
        autotomy_drain_ticks: Optional[int] = None,
    ) -> Tuple[BondStepStats, int, int, bool]:
        """Fused single-call bond spring-damper + vascular E/M + conditional colony/epigenetic update."""
        if n_blobs <= 0:
            return BondStepStats(0.0, 0.0, 0, 0, 0), 0, 0, False
        if n_blobs > self.capacity:
            self.ensure_capacity(n_blobs)

        run_colonies = bool(force_colonies or self._dirty)
        if self.active_bond_count <= 0:
            if run_colonies:
                n_col, max_sz = self.update_colonies_and_epigenetics(n_blobs, epigenetic_mat=epigenetic_mat)
                return BondStepStats(0.0, 0.0, 0, 0, 0), n_col, max_sz, True
            return BondStepStats(0.0, 0.0, 0, 0, 0), 0, 1, False

        has_adhesion = adhesion_out is not None
        has_signal = signal_out is not None
        has_genes = (
            hue is not None
            and speed is not None
            and sense is not None
            and size is not None
            and enz_flora is not None
            and enz_carrion is not None
            and enz_fungus is not None
        )
        has_epi = epigenetic_mat is not None

        heat_blob_e, b_stress, b_vol, b_auto, n_col, max_sz, did_col = (
            solve_bonds_vascular_and_colonies_numba(
                int(n_blobs),
                x,
                y,
                vx,
                vy,
                mass,
                energy,
                max_energy,
                mineral,
                max_mineral,
                g_vasc,
                self.bond_peer,
                self.bond_rest,
                self.bond_age,
                self.bond_clonal,
                self.bond_recip,
                self.bond_drain_ticks,
                self.bond_deg,
                self.morphogen,
                self._e_snap,
                self._m_snap,
                self._de_buf,
                self._dm_buf,
                self._u_next,
                self._break_a,
                self._break_b,
                has_adhesion,
                adhesion_out if has_adhesion else _EMPTY_F32,
                has_signal,
                signal_out if has_signal else _EMPTY_F32,
                has_genes,
                hue if has_genes else _EMPTY_F32,
                speed if has_genes else _EMPTY_F32,
                sense if has_genes else _EMPTY_F32,
                size if has_genes else _EMPTY_F32,
                enz_flora if has_genes else _EMPTY_F32,
                enz_carrion if has_genes else _EMPTY_F32,
                enz_fungus if has_genes else _EMPTY_F32,
                float(k_spring),
                float(c_damp),
                float(f_break),
                float(max_stretch_ratio),
                float(vasc_rate_e),
                float(vasc_rate_m),
                bool(enable_autotomy),
                run_colonies,
                has_epi,
                epigenetic_mat if has_epi else _EMPTY_F32_3D,
                self.colony_id,
                self.colony_size,
                self.is_clonal_colony,
                self.trait_mult,
                self.epigenetic_role,
                self._bfs_queue,
                self._visited,
                float(self.vascular_max_outflow_frac if vasc_outflow_cap is None else vasc_outflow_cap),
                float(self.vascular_heat_loss_frac if vasc_heat_loss is None else vasc_heat_loss),
                float(self.cheater_recip_threshold if autotomy_recip_thresh is None else autotomy_recip_thresh),
                int(self.cheater_grace_ticks if autotomy_drain_ticks is None else autotomy_drain_ticks),
            )
        )
        hb = float(heat_blob_e)
        bs = int(b_stress)
        bv = int(b_vol)
        ba = int(b_auto)
        broken_tot = bs + bv + ba
        if broken_tot > 0:
            self.active_bond_count = max(0, self.active_bond_count - broken_tot)
        if did_col:
            self._dirty = False
        elif broken_tot > 0:
            self._dirty = True
        return (
            BondStepStats(
                heat_blob_e=hb,
                heat_food_e=hb / ENERGY_PER_FOOD,
                broken_stress=bs,
                broken_voluntary=bv,
                broken_autotomy=ba,
            ),
            int(n_col),
            int(max_sz),
            bool(did_col),
        )

    def update_colonies_and_epigenetics(
        self,
        n_blobs: int,
        epigenetic_mat: Optional[np.ndarray] = None,
    ) -> Tuple[int, int]:
        """Recompute connected components and evaluate ``3x5`` epigenetic role differentiation."""
        if n_blobs <= 0:
            self._dirty = False
            return (0, 0)
        if n_blobs > self.capacity:
            self.ensure_capacity(n_blobs)
        if self.active_bond_count <= 0:
            # Fast clear of stale colony_id/colony_size/trait_mult/epigenetic_role when no bonds exist
            n_i = int(n_blobs)
            self.colony_id[:n_i] = np.arange(n_i, dtype=np.int32)
            self.colony_size[:n_i].fill(1)
            self.is_clonal_colony[:n_i].fill(0)
            self.epigenetic_role[:n_i].fill(ROLE_SOLITARY)
            self.trait_mult[:n_i].fill(1.0)
            self._dirty = False
            return (0, 1)
        if epigenetic_mat is None:
            n_col, max_sz = label_colonies_numba(
                int(n_blobs),
                self.bond_peer,
                self.bond_clonal,
                self.bond_deg,
                self.colony_id,
                self.colony_size,
                self.is_clonal_colony,
                self._bfs_queue,
                self._visited,
            )
            _clear_solitary_epigenetics_numba(int(n_blobs), self.bond_deg, self.trait_mult, self.epigenetic_role)
            self._dirty = False
            return (int(n_col), int(max_sz))
        n_col, max_sz = update_colonies_and_epigenetics_numba(
            int(n_blobs),
            self.bond_peer,
            self.bond_clonal,
            self.bond_deg,
            self.morphogen,
            epigenetic_mat,
            self.colony_id,
            self.colony_size,
            self.is_clonal_colony,
            self.trait_mult,
            self.epigenetic_role,
            self._bfs_queue,
            self._visited,
        )
        self._dirty = False
        return (int(n_col), int(max_sz))

    def step_germline_damage(
        self,
        n_blobs: int,
        uv_exposure: np.ndarray,
        residual_toxin: np.ndarray,
        out_mut_mult: Optional[np.ndarray] = None,
        *,
        accum_rate: float = GERMLINE_DAMAGE_ACCUM_RATE,
        repair_rate: float = GERMLINE_DAMAGE_REPAIR_RATE,
    ) -> np.ndarray:
        """Accumulate shielded lifetime UV/toxin germline damage and return effective mutation multipliers."""
        n = max(0, int(n_blobs))
        if out_mut_mult is None or len(out_mut_mult) < n:
            out_mut_mult = np.ones(n, dtype=np.float32)
        if n <= 0:
            return out_mut_mult[:0]
        if n > self.capacity:
            self.ensure_capacity(n)
        update_germline_damage_numba(
            n,
            self.bond_deg,
            uv_exposure,
            residual_toxin,
            self.germline_damage,
            out_mut_mult,
            float(accum_rate),
            float(repair_rate),
            float(self.core_germ_shield_mult),
        )
        return out_mut_mult[:n]

    def compute_drag_multipliers(self, n_blobs: int) -> np.ndarray:
        """Return float32 array of capped collective drag multipliers ``min(N, drag_size_cap) ** drag_exponent``."""
        out = np.ones(max(0, int(n_blobs)), dtype=np.float32)
        if n_blobs > 0:
            colony_drag_multipliers_batch_numba(
                int(n_blobs), self.colony_size, out, self.drag_size_cap, self.drag_exponent
            )
        return out

    def compute_predation_refuge_multipliers(
        self,
        n_blobs: int,
        include_core_shield: bool = False,
    ) -> np.ndarray:
        """Return float32 array of logarithmic predation refuge multipliers."""
        n = max(0, int(n_blobs))
        out = np.ones(n, dtype=np.float32)
        if n > 0:
            colony_predation_refuge_batch_numba(
                n,
                self.colony_size,
                self.bond_deg,
                bool(include_core_shield),
                out,
                self.predation_refuge_coeff,
            )
        return out

    def pathogen_transmission_mult(self, i: int, j: int) -> float:
        """Return ``colony_transmission_mult`` (default ``2.0``) for bonded/intra-colony contacts and ``1.0`` otherwise."""
        if i < 0 or j < 0 or i >= self.capacity or j >= self.capacity:
            return 1.0
        return float(
            colony_pathogen_transmission_mult_numba(
                int(i),
                int(j),
                self.bond_peer,
                self.bond_deg,
                self.colony_id,
                self.colony_size,
                self.colony_transmission_mult,
            )
        )

    def pack_bond_edges(
        self,
        n_blobs: int,
        index_map: Optional[np.ndarray] = None,
        as_bytes: bool = False,
    ) -> Union[np.ndarray, bytes]:
        """Extract compact WebSocket v2 Section C undirected edges (``uint32[n_bonds, 2]``).

        When ``as_bytes=True``, returns the raw little-endian bytes (``n_bonds * 8`` bytes).
        """
        n = max(0, int(n_blobs))
        if n == 0:
            empty = np.empty((0, 2), dtype=np.dtype("<u4"))
            return b"" if as_bytes else empty
        if n > self.capacity:
            self.ensure_capacity(n)

        if index_map is None:
            cnt = int(pack_bond_edges_numba(n, self.bond_peer, self.bond_deg, self._edges_buf))
        else:
            cnt = int(
                pack_bond_edges_remapped_numba(
                    n, self.bond_peer, self.bond_deg, index_map, self._edges_buf
                )
            )
        view = self._edges_buf[:cnt]
        if as_bytes:
            return view.tobytes()
        return view.copy()

    def pack_bond_edges_bytes(
        self,
        n_blobs: int,
        index_map: Optional[np.ndarray] = None,
    ) -> Tuple[int, bytes]:
        """Return ``(n_bonds, raw_little_endian_bytes)`` ready for WS Binary v2 Section C."""
        edges = self.pack_bond_edges(n_blobs, index_map=index_map, as_bytes=False)
        if not isinstance(edges, np.ndarray):
            raise ValueError(f"Expected ndarray from pack_bond_edges(as_bytes=False), got {type(edges).__name__}")
        return int(edges.shape[0]), edges.tobytes()

    def verify_invariants(self, n_blobs: int) -> None:
        """Assert complete structural integrity of the undirected fixed-slot bond graph."""
        n = int(n_blobs)
        if n > self.capacity:
            raise AssertionError(f"n_blobs ({n}) exceeds capacity ({self.capacity})")
        mb = self.max_bonds
        for i in range(n):
            deg = int(self.bond_deg[i])
            if deg < 0 or deg > mb:
                raise AssertionError(f"blob {i}: invalid bond_deg {deg}")
            seen = set()
            for s in range(mb):
                p = int(self.bond_peer[i, s])
                if s < deg:
                    if p < 0 or p >= n:
                        raise AssertionError(f"blob {i} slot {s}: out-of-range peer {p} (n={n})")
                    if p == i:
                        raise AssertionError(f"blob {i} slot {s}: self-loop")
                    if p in seen:
                        raise AssertionError(f"blob {i} slot {s}: duplicate peer {p}")
                    seen.add(p)
                    # Verify reciprocal edge exists with matching rest_len, age, clonal flag
                    rs = int(_find_bond_slot_numba(self.bond_peer, self.bond_deg, p, i))
                    if rs < 0:
                        raise AssertionError(f"asymmetric bond: {i} -> {p} missing reciprocal {p} -> {i}")
                    if int(self.bond_clonal[i, s]) != int(self.bond_clonal[p, rs]):
                        raise AssertionError(f"clonal flag mismatch on bond ({i}, {p})")
                    if abs(float(self.bond_rest[i, s]) - float(self.bond_rest[p, rs])) > 1e-4:
                        raise AssertionError(f"rest_len mismatch on bond ({i}, {p})")
                else:
                    if p != -1:
                        raise AssertionError(f"blob {i} inactive slot {s} not -1 (got {p})")
        exact_bonds = int(np.sum(self.bond_deg[:n])) // 2
        if self.active_bond_count != exact_bonds:
            raise AssertionError(
                f"active_bond_count ({self.active_bond_count}) != exact bond count ({exact_bonds})"
            )

    # ------------------------------------------------------------------
    # Compact Checkpoint Serialization (strips transient scratch buffers)
    # ------------------------------------------------------------------
    def __getstate__(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity,
            "max_bonds": self.max_bonds,
            "drag_size_cap": self.drag_size_cap,
            "drag_exponent": self.drag_exponent,
            "predation_refuge_coeff": self.predation_refuge_coeff,
            "vascular_max_outflow_frac": self.vascular_max_outflow_frac,
            "vascular_heat_loss_frac": self.vascular_heat_loss_frac,
            "core_germ_shield_mult": self.core_germ_shield_mult,
            "cheater_recip_threshold": self.cheater_recip_threshold,
            "cheater_grace_ticks": self.cheater_grace_ticks,
            "colony_transmission_mult": self.colony_transmission_mult,
            "active_bond_count": self.active_bond_count,
            "_dirty": self._dirty,
            "bond_peer": self.bond_peer,
            "bond_rest": self.bond_rest,
            "bond_age": self.bond_age,
            "bond_clonal": self.bond_clonal,
            "bond_recip": self.bond_recip,
            "bond_drain_ticks": self.bond_drain_ticks,
            "bond_deg": self.bond_deg,
            "colony_id": self.colony_id,
            "colony_size": self.colony_size,
            "is_clonal_colony": self.is_clonal_colony,
            "morphogen": self.morphogen,
            "epigenetic_role": self.epigenetic_role,
            "trait_mult": self.trait_mult,
            "germline_damage": self.germline_damage,
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        cap = int(state["capacity"])
        self.capacity = cap
        self.bond_peer = state["bond_peer"]
        self.max_bonds = int(state.get("max_bonds", self.bond_peer.shape[1] if self.bond_peer.ndim == 2 else MAX_BONDS))
        self.drag_size_cap = int(state.get("drag_size_cap", COLONY_DRAG_CAP))
        self.drag_exponent = float(state.get("drag_exponent", COLONY_DRAG_EXPONENT))
        self.predation_refuge_coeff = float(state.get("predation_refuge_coeff", COLONY_REFUGE_COEFF))
        self.vascular_max_outflow_frac = float(state.get("vascular_max_outflow_frac", VASCULAR_OUTFLOW_CAP))
        self.vascular_heat_loss_frac = float(state.get("vascular_heat_loss_frac", VASCULAR_HEAT_LOSS))
        self.core_germ_shield_mult = float(state.get("core_germ_shield_mult", CORE_GERM_MUTATION_SHIELD))
        self.cheater_recip_threshold = float(state.get("cheater_recip_threshold", AUTOTOMY_RECIP_THRESHOLD))
        self.cheater_grace_ticks = int(state.get("cheater_grace_ticks", AUTOTOMY_DRAIN_TICKS))
        self.colony_transmission_mult = float(state.get("colony_transmission_mult", INTRA_COLONY_PATHOGEN_MULT))
        self.bond_rest = state["bond_rest"]
        self.bond_age = state["bond_age"]
        self.bond_clonal = state["bond_clonal"]
        self.bond_recip = state["bond_recip"]
        self.bond_drain_ticks = state["bond_drain_ticks"]
        self.bond_deg = state["bond_deg"]
        self.colony_id = state["colony_id"]
        self.colony_size = state["colony_size"]
        self.is_clonal_colony = state["is_clonal_colony"]
        self.morphogen = state["morphogen"]
        self.epigenetic_role = state["epigenetic_role"]
        self.trait_mult = state["trait_mult"]
        self.germline_damage = state.get("germline_damage", np.zeros(cap, dtype=np.float32))
        self.active_bond_count = int(state.get("active_bond_count", int(np.sum(self.bond_deg)) // 2))
        self._dirty = bool(state.get("_dirty", False))
        self._alloc_scratch(cap)


__all__ = [
    "ENERGY_PER_FOOD",
    "MAX_BONDS",
    "SPRING_STIFFNESS",
    "SPRING_DAMPING",
    "BOND_BREAK_FORCE",
    "BOND_MAX_STRETCH_RATIO",
    "ADHESION_BOND_THRESHOLD",
    "ADHESION_SEVER_THRESHOLD",
    "ADHESION_CLONAL_FORCE_SEVER_THRESHOLD",
    "COLONY_DRAG_CAP",
    "COLONY_DRAG_EXPONENT",
    "COLONY_REFUGE_COEFF",
    "CORE_PREDATION_SHIELD",
    "INTRA_COLONY_PATHOGEN_MULT",
    "VASCULAR_OUTFLOW_CAP",
    "VASCULAR_HEAT_LOSS",
    "VASCULAR_RATE_E",
    "VASCULAR_RATE_M",
    "MORPHOGEN_DIFFUSION",
    "MORPHOGEN_DECAY",
    "MORPHOGEN_SIGNAL_GAIN",
    "RECIP_EMA_ALPHA",
    "AUTOTOMY_RECIP_THRESHOLD",
    "AUTOTOMY_DRAIN_TICKS",
    "AUTOTOMY_CHEATER_VASC_FLOOR",
    "AUTOTOMY_CLONAL_KINSHIP_FLOOR",
    "EPIGENETIC_IN_DIM",
    "EPIGENETIC_OUT_DIM",
    "EPIGENETIC_MULT_MIN",
    "EPIGENETIC_MULT_MAX",
    "TRAIT_ARMOR",
    "TRAIT_THRUST",
    "TRAIT_ENZYME",
    "TRAIT_REPRO",
    "TRAIT_SENSORY",
    "ROLE_SOLITARY",
    "ROLE_UNDIFFERENTIATED",
    "ROLE_GUARD",
    "ROLE_MOTILE",
    "ROLE_DIGESTIVE",
    "ROLE_GERM",
    "ROLE_SENSORY",
    "ROLE_NAMES",
    "CORE_GERM_MUTATION_SHIELD",
    "UV_MUTAGEN_WEIGHT",
    "TOXIN_MUTAGEN_WEIGHT",
    "GERMLINE_DAMAGE_ACCUM_RATE",
    "GERMLINE_DAMAGE_REPAIR_RATE",
    "GERMLINE_DAMAGE_CAP",
    "MAX_HGT_PROB",
    "MHC_SPHERE_RADIUS",
    "HGT_MODULE_NONE",
    "HGT_MODULE_DETOX",
    "HGT_MODULE_MHC",
    "HGT_MODULE_ENZYME",
    "HGT_SOURCE_CARCASS",
    "HGT_SOURCE_PATHOGEN",
    "HGT_SOURCE_TROPHALLAXIS",
    "BondStepStats",
    "MulticellularGraph",
    "are_bonded_numba",
    "add_bond_numba",
    "remove_bond_numba",
    "reset_blob_numba",
    "swap_remove_blob_numba",
    "try_clonal_bond_numba",
    "try_aggregative_bond_numba",
    "try_aggregative_bonds_batch_numba",
    "compute_kinship_numba",
    "solve_bonds_and_vascular_numba",
    "solve_bonds_vascular_and_colonies_numba",
    "label_colonies_numba",
    "evaluate_epigenetics_numba",
    "update_colonies_and_epigenetics_numba",
    "colony_drag_multiplier_numba",
    "colony_drag_multipliers_batch_numba",
    "colony_predation_refuge_numba",
    "colony_core_predation_mult_numba",
    "colony_predation_refuge_batch_numba",
    "colony_pathogen_transmission_mult_numba",
    "dirty_work_mutation_mult_numba",
    "update_germline_damage_numba",
    "apply_hgt_module_numba",
    "apply_hgt_module",
    "pack_bond_edges_numba",
    "pack_bond_edges_remapped_numba",
    "default_epigenetic_mat",
    "mutate_epigenetic_mat",
    "crossover_epigenetic_mat",
    "compute_clonal_dol_metrics",
]
