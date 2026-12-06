"""Pillar 1: Exact Dual Conservation Laws (Energy E & Mineral M), Neumaier Summation & Stoichiometry.

Canonical Unit Convention (v4 & v5 Compatible):
- ``ENERGY_PER_FOOD = 44.0`` links Food-Energy units (``E_food``, stored in soil grids, food items,
  and seeds) to Blob-Energy units (``E_blob``, stored in blob somatic/surplus energy, pathogen
  energy, obstacle ``stored_energy``, and metabolic dissipation).
- ``DualConservationLedger.energy_ledger()`` reports all pools and fluxes in canonical v4
  ``E_blob`` (identical to ``world.py:4955-5014`` and Category-A thermodynamic tests), preserving
  all 20 exact v4 keys plus new P1-P7 sub-pools with ``|drift_error| < 1e-9``.
- ``DualConservationLedger.mineral_ledger()`` tracks closed zero-loss mineral mass in uniform
  Food-Equivalent Mineral Units (``M_std``) across 7 ``float64`` pools with
  ``|mineral_drift| < 1e-9``. Every mineral transfer proportional to a blob-energy flux
  converts via ``blob_e_to_mineral(dE_blob, r_m) = r_m * (dE_blob / ENERGY_PER_FOOD)``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
from numba import njit


# Canonical unit bridge constant (1.0 E_food == 44.0 E_blob)
ENERGY_PER_FOOD: float = 44.0
INV_ENERGY_PER_FOOD: float = 1.0 / ENERGY_PER_FOOD
CONSERVATION_TOL: float = 1e-9

# Exact 20 v4 energy_ledger() keys (verified against blob_sim/world.py:4993-5014)
V4_ENERGY_LEDGER_KEYS: Tuple[str, ...] = (
    "system_energy",
    "soil_energy",
    "soil_nutrients_energy",
    "soil_humus_energy",
    "soil_detritus_energy",
    "fruits_energy",
    "sprouts_energy",
    "ripe_fruits_energy",
    "carcasses_energy",
    "fungi_energy",
    "stashes_energy",
    "biomass_energy",
    "nest_obstacles_energy",
    "initial_energy",
    "solar_absorbed",
    "external_in",
    "soil_abiotic_loss",
    "metabolic_dissipation",
    "expected_energy",
    "drift_error",
)

# Additional v5 P1-P7 keys exposed alongside the 20 v4 keys
V5_EXTRA_ENERGY_LEDGER_KEYS: Tuple[str, ...] = (
    "soil_chem_toxin_energy",
    "seed_bank_energy",
    "pathogens_energy",
    "natural_rocks_energy",
    "built_nests_energy",
    "geothermal_energy_in",
    "pheromone_dissipation_energy",
    "vascular_dissipation_energy",
    "drift_error_exact",
    "conservation_ok",
)

# Exact 7-pool mineral_ledger() keys (Spec §2.2)
MINERAL_LEDGER_KEYS: Tuple[str, ...] = (
    "soil_inorg_M",
    "soil_org_M",
    "rocks_M",
    "natural_rocks_M",
    "built_nests_M",
    "foods_M",
    "seeds_M",
    "blobs_M",
    "pathogens_M",
    "system_mineral",
    "initial_mineral",
    "external_mineral_in",
    "expected_mineral",
    "mineral_drift",
    "mineral_ok",
)


# ---------------------------------------------------------------------------
# Canonical Unit-Bridge Helpers (Eliminating 44x Scale Mismatch)
# ---------------------------------------------------------------------------

def food_e_to_blob_e(e_food: float) -> float:
    """Convert Food-Energy units (``E_food``) to canonical Blob-Energy units (``E_blob``)."""
    return float(e_food) * ENERGY_PER_FOOD


def blob_e_to_food_e(e_blob: float) -> float:
    """Convert Blob-Energy units (``E_blob``) to Food-Energy units (``E_food``)."""
    return float(e_blob) * INV_ENERGY_PER_FOOD


def food_e_to_mineral(e_food: float, r_m: float) -> float:
    """Compute Food-Equivalent Mineral mass (``M_std``) associated with ``e_food`` at ratio ``r_m``."""
    return float(r_m) * float(e_food)


def blob_e_to_mineral(e_blob: float, r_m: float) -> float:
    """Compute Food-Equivalent Mineral mass (``M_std``) associated with ``e_blob`` at ratio ``r_m``.

    Enforces exact canonical conversion: ``dM_std = r_m * (dE_blob / 44.0)``.
    """
    return float(r_m) * (float(e_blob) * INV_ENERGY_PER_FOOD)


def mineral_to_food_e(m_std: float, r_m: float) -> float:
    """Convert mineral mass ``m_std`` to equivalent ``E_food`` at stoichiometric ratio ``r_m``."""
    rm = float(r_m)
    if rm <= 0.0:
        return 0.0
    return float(m_std) / rm


def mineral_to_blob_e(m_std: float, r_m: float) -> float:
    """Convert mineral mass ``m_std`` to equivalent ``E_blob`` at stoichiometric ratio ``r_m``."""
    rm = float(r_m)
    if rm <= 0.0:
        return 0.0
    return (float(m_std) / rm) * ENERGY_PER_FOOD


# ---------------------------------------------------------------------------
# Kahan-Babuska-Neumaier Compensated Float64 Summation
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def neumaier_sum_1d_numba(arr: np.ndarray, n: int) -> float:
    """Kahan-Babuska-Neumaier compensated float64 sum of ``arr[:n]``."""
    total = 0.0
    comp = 0.0
    for i in range(n):
        v = float(arr[i])
        if not math.isfinite(v):
            continue
        t = total + v
        if abs(total) >= abs(v):
            comp += (total - t) + v
        else:
            comp += (v - t) + total
        total = t
    return total + comp


@njit(nogil=True, cache=True)
def neumaier_sum_food_kinds_numba(
    energies: np.ndarray,
    kinds: np.ndarray,
    n: int,
) -> Tuple[float, float, float, float, float]:
    """Single-pass Neumaier sum of ``FoodSoA`` energies partitioned by ``FOOD_KIND_CODES (0..5)``.

    Returns ``(sprouts_e, ripe_fruits_e, carcasses_e, fungi_e, stashes_e)`` in native array units
    (``E_food``). Code mapping: ``0=fruit, 1=golden, 2=sprout, 3=carcass, 4=fungus, 5=stash``.
    """
    sp_t = 0.0
    sp_c = 0.0
    rf_t = 0.0
    rf_c = 0.0
    ca_t = 0.0
    ca_c = 0.0
    fu_t = 0.0
    fu_c = 0.0
    st_t = 0.0
    st_c = 0.0

    for i in range(n):
        v = float(energies[i])
        if not math.isfinite(v):
            continue
        k = int(kinds[i])
        if k == 2:
            t = sp_t + v
            sp_c += (sp_t - t) + v if abs(sp_t) >= abs(v) else (v - t) + sp_t
            sp_t = t
        elif k == 3:
            t = ca_t + v
            ca_c += (ca_t - t) + v if abs(ca_t) >= abs(v) else (v - t) + ca_t
            ca_t = t
        elif k == 4:
            t = fu_t + v
            fu_c += (fu_t - t) + v if abs(fu_t) >= abs(v) else (v - t) + fu_t
            fu_t = t
        elif k == 5:
            t = st_t + v
            st_c += (st_t - t) + v if abs(st_t) >= abs(v) else (v - t) + st_t
            st_t = t
        else:
            # 0 = fruit, 1 = golden fruit
            t = rf_t + v
            rf_c += (rf_t - t) + v if abs(rf_t) >= abs(v) else (v - t) + rf_t
            rf_t = t

    return (sp_t + sp_c, rf_t + rf_c, ca_t + ca_c, fu_t + fu_c, st_t + st_c)


def neumaier_sum(values: Any, n: Optional[int] = None) -> float:
    """Compute Kahan-Babuska-Neumaier compensated float64 sum of a scalar, ndarray, or iterable."""
    if values is None:
        return 0.0
    if isinstance(values, (int, float, np.floating, np.integer)):
        fv = float(values)
        return fv if math.isfinite(fv) else 0.0
    if isinstance(values, NeumaierAccumulator):
        return values.value
    if isinstance(values, np.ndarray):
        if values.size == 0:
            return 0.0
        if n is not None:
            cnt = max(0, min(int(n), int(values.shape[0])))
            if cnt == 0:
                return 0.0
            sliced = values[:cnt]
        else:
            sliced = values
        flat = np.ascontiguousarray(sliced.ravel(), dtype=np.float64)
        return float(neumaier_sum_1d_numba(flat, flat.size))

    # Generic Python iterable
    total = 0.0
    comp = 0.0
    limit = -1 if n is None else max(0, int(n))
    for idx, item in enumerate(values):
        if limit >= 0 and idx >= limit:
            break
        v = float(item)
        if not math.isfinite(v):
            continue
        t = total + v
        if abs(total) >= abs(v):
            comp += (total - t) + v
        else:
            comp += (v - t) + total
        total = t
    return total + comp


class NeumaierAccumulator:
    """Compensated ``float64`` accumulator preventing rounding drift over ``>1e7`` tick updates."""

    __slots__ = ("total", "comp")

    def __init__(self, initial: float = 0.0, comp: float = 0.0) -> None:
        self.total: float = float(initial)
        self.comp: float = float(comp)

    def add(self, value: float) -> float:
        """Add ``value`` with Kahan-Babuska-Neumaier compensation and return current sum."""
        v = float(value)
        if v == 0.0 or not math.isfinite(v):
            return self.total + self.comp
        t = self.total + v
        if abs(self.total) >= abs(v):
            self.comp += (self.total - t) + v
        else:
            self.comp += (v - t) + self.total
        self.total = t
        return self.total + self.comp

    def sub(self, value: float) -> float:
        """Subtract ``value`` with compensation."""
        return self.add(-float(value))

    def add_many(self, values: Iterable[float]) -> float:
        """Add a sequence or ndarray of values via compensated summation."""
        return self.add(neumaier_sum(values))

    def reset(self, initial: float = 0.0) -> None:
        self.total = float(initial)
        self.comp = 0.0

    @property
    def value(self) -> float:
        return self.total + self.comp

    def to_dict(self) -> Dict[str, float]:
        return {"total": float(self.total), "comp": float(self.comp)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NeumaierAccumulator":
        return cls(
            initial=float(data.get("total", 0.0)),
            comp=float(data.get("comp", 0.0)),
        )

    def __float__(self) -> float:
        return self.value

    def __repr__(self) -> str:
        return f"NeumaierAccumulator(value={self.value:.12g}, total={self.total:.12g}, comp={self.comp:.3e})"

    def __getstate__(self) -> Tuple[float, float]:
        return (self.total, self.comp)

    def __setstate__(self, state: Tuple[float, float]) -> None:
        self.total = float(state[0])
        self.comp = float(state[1])


# ---------------------------------------------------------------------------
# Ecological Stoichiometry & Liebig's Law of the Minimum
# ---------------------------------------------------------------------------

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
    """Flexible autotroph stoichiometry (Sterner & Elser 2002), ``r_M in [0.12, 0.55]``."""
    tc = toxin_conc
    if tc < 0.0:
        tc = 0.0
    elif tc > 1.0:
        tc = 1.0
    m = mineral_inorg if mineral_inorg > 0.0 else 0.0
    r_target = base_ratio + toxin_slope * (tc ** 1.6)
    denom = m + km
    sat = (m / denom) if denom > 0.0 else 0.0
    r_real = r_target * sat
    if r_real < r_min:
        r_real = r_min
    elif r_real > r_max:
        r_real = r_max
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
    """Flexible autotroph mineral-to-energy uptake ratio ``r_M in [0.12, 0.55]``.

    ``r_target = 0.22 + 0.28 * toxin_conc**1.6``,
    ``r_realized = clip(r_target * M_inorg / (M_inorg + 0.35), 0.12, 0.55)``.
    """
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


@njit(nogil=True, cache=True)
def liebig_allocation_numba(
    e_avail: float,
    m_avail: float,
    e_req: float,
    m_req: float,
) -> Tuple[float, float, float]:
    """Liebig's Law of the Minimum: ``phi = min(1.0, E_avail/E_req, M_avail/M_req)``.

    Returns ``(phi, e_used, m_used)`` strictly bounded so ``0 <= e_used <= max(0, e_avail)``
    and ``0 <= m_used <= max(0, m_avail)``.
    """
    ea = e_avail if e_avail > 0.0 else 0.0
    ma = m_avail if m_avail > 0.0 else 0.0
    er = e_req if e_req > 0.0 else 0.0
    mr = m_req if m_req > 0.0 else 0.0

    phi = 1.0
    if er > 0.0:
        fe = ea / er
        if fe < phi:
            phi = fe
    if mr > 0.0:
        fm = ma / mr
        if fm < phi:
            phi = fm
    if phi < 0.0:
        phi = 0.0

    e_used = phi * er
    if e_used > ea:
        e_used = ea
    m_used = phi * mr
    if m_used > ma:
        m_used = ma
    return phi, e_used, m_used


def liebig_allocation(
    e_avail: float,
    m_avail: float,
    e_req: float,
    m_req: float,
) -> Tuple[float, float, float]:
    """Compute Liebig bottleneck scale ``phi in [0, 1]`` and exact ``(e_used, m_used)`` draws."""
    phi, e_used, m_used = liebig_allocation_numba(
        float(e_avail), float(m_avail), float(e_req), float(m_req)
    )
    return float(phi), float(e_used), float(m_used)


@njit(nogil=True, cache=True)
def blob_birth_mineral_requirement_numba(
    size: float,
    g_armor: float = 0.0,
    g_venom: float = 0.0,
    g_imm: float = 0.0,
    n_act_neurons: int = 0,
    n_act_syn: int = 0,
) -> float:
    """Exact heterotroph somatic mineral requirement ``M_need,birth`` (Spec §2.2, in ``M_std``)."""
    sz = size if size > 0.1 else 0.1
    ga = g_armor if g_armor > 0.0 else 0.0
    gv = g_venom if g_venom > 0.0 else 0.0
    gi = g_imm if g_imm > 0.0 else 0.0
    nn = n_act_neurons if n_act_neurons > 0 else 0
    ns = n_act_syn if n_act_syn > 0 else 0
    return (
        0.25
        * (sz ** 1.5)
        * (1.0 + 2.0 * ga + 0.6 * gv + 0.5 * gi + 0.012 * float(nn) + 0.0003 * float(ns))
    )


def blob_birth_mineral_requirement(
    size: float,
    g_armor: float = 0.0,
    g_venom: float = 0.0,
    g_imm: float = 0.0,
    n_act_neurons: int = 0,
    n_act_syn: int = 0,
) -> float:
    """Compute structural mineral mass ``M_need,birth`` (in ``M_std``) for birth/maturation."""
    return float(
        blob_birth_mineral_requirement_numba(
            float(size),
            float(g_armor),
            float(g_venom),
            float(g_imm),
            int(n_act_neurons),
            int(n_act_syn),
        )
    )


# ---------------------------------------------------------------------------
# Strict Zero-Loss Conserved Transfer Helpers
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def transfer_conserved_numba(
    src_val: float,
    dst_val: float,
    amount: float,
) -> Tuple[float, float, float]:
    """Strictly non-negative, zero-loss scalar transfer ``src -> dst``.

    Returns ``(new_src, new_dst, actual_transferred)`` with
    ``new_src >= 0`` and ``(new_src + new_dst) == (src_val + dst_val)``.
    """
    if amount <= 0.0 or src_val <= 0.0:
        return src_val, dst_val, 0.0
    actual = amount if amount <= src_val else src_val
    new_src = src_val - actual
    if new_src < 0.0:
        new_src = 0.0
        actual = src_val
    new_dst = dst_val + actual
    return new_src, new_dst, actual


def transfer_conserved(
    src_val: float,
    dst_val: float,
    amount: float,
) -> Tuple[float, float, float]:
    """Strictly non-negative, zero-loss scalar transfer ``src -> dst``."""
    ns, nd, act = transfer_conserved_numba(float(src_val), float(dst_val), float(amount))
    return float(ns), float(nd), float(act)


@njit(nogil=True, cache=True)
def transfer_with_dissipation_numba(
    src_val: float,
    dst_val: float,
    amount: float,
    loss_fraction: float,
) -> Tuple[float, float, float, float]:
    """1st-Law conservative transfer with irreversible heat fraction ``loss_fraction in [0, 1]``.

    Returns ``(new_src, new_dst, dst_gain, heat_loss)`` where
    ``dst_gain + heat_loss == src_val - new_src`` exactly (zero rounding leak).
    """
    if amount <= 0.0 or src_val <= 0.0:
        return src_val, dst_val, 0.0, 0.0
    actual = amount if amount <= src_val else src_val
    new_src = src_val - actual
    if new_src < 0.0:
        new_src = 0.0
        actual = src_val
    lf = loss_fraction
    if lf < 0.0:
        lf = 0.0
    elif lf > 1.0:
        lf = 1.0
    dst_gain = actual * (1.0 - lf)
    heat_loss = actual - dst_gain
    new_dst = dst_val + dst_gain
    return new_src, new_dst, dst_gain, heat_loss


def transfer_with_dissipation(
    src_val: float,
    dst_val: float,
    amount: float,
    loss_fraction: float,
) -> Tuple[float, float, float, float]:
    """1st-Law conservative transfer splitting ``actual = dst_gain + heat_loss`` exactly."""
    ns, nd, dg, hl = transfer_with_dissipation_numba(
        float(src_val), float(dst_val), float(amount), float(loss_fraction)
    )
    return float(ns), float(nd), float(dg), float(hl)


def transfer_array_cell(
    src_arr: np.ndarray,
    src_idx: Any,
    dst_arr: np.ndarray,
    dst_idx: Any,
    amount: float,
) -> float:
    """Zero-loss in-place ``float64`` transfer between two array slots (clamped to ``[0, src]``)."""
    src_v = float(src_arr[src_idx])
    dst_v = float(dst_arr[dst_idx])
    new_src, new_dst, actual = transfer_conserved_numba(src_v, dst_v, float(amount))
    if actual > 0.0:
        src_arr[src_idx] = new_src
        dst_arr[dst_idx] = new_dst
    return float(actual)


def reconcile_zero_sum_pair(a: float, b: float, delta: float) -> Tuple[float, float, float]:
    """Bidirectional zero-sum transfer: ``delta > 0`` moves ``a -> b``; ``delta < 0`` moves ``b -> a``."""
    d = float(delta)
    if d >= 0.0:
        na, nb, moved = transfer_conserved_numba(float(a), float(b), d)
        return float(na), float(nb), float(moved)
    nb, na, moved = transfer_conserved_numba(float(b), float(a), -d)
    return float(na), float(nb), -float(moved)


# ---------------------------------------------------------------------------
# Dual Conservation Ledger (1st-Law Energy E + Closed Zero-Loss Mineral M)
# ---------------------------------------------------------------------------

class DualConservationLedger:
    """Compensated ``float64`` dual accounting ledger for Energy (``E_blob``) and Minerals (``M_std``).

    - Preserves all 20 exact v4 ``world.get_energy_ledger()`` keys in canonical ``E_blob`` units
      plus P1-P7 pools (``soil_chem_toxin_energy``, ``seed_bank_energy``, ``pathogens_energy``,
      ``natural_rocks_energy``, ``built_nests_energy``, ``geothermal_energy_in``,
      ``pheromone_dissipation_energy``, ``vascular_dissipation_energy``, ``drift_error_exact``,
      ``conservation_ok``).
    - Tracks 7 zero-loss mineral pools (``soil_inorg_M``, ``soil_org_M``, ``rocks_M``
      [``natural_rocks_M`` + ``built_nests_M``], ``foods_M``, ``seeds_M``, ``blobs_M``,
      ``pathogens_M``) with exact ``|mineral_drift| < 1e-9``.
    """

    def __init__(
        self,
        initial_energy: float = 0.0,
        initial_mineral: float = 0.0,
        tolerance: float = CONSERVATION_TOL,
    ) -> None:
        self.tolerance: float = float(tolerance)
        self.initial_energy: float = float(initial_energy)
        self.initial_mineral: float = float(initial_mineral)

        # Energy boundary accumulators (canonical E_blob)
        self.solar_absorbed: NeumaierAccumulator = NeumaierAccumulator(0.0)
        self.external_in: NeumaierAccumulator = NeumaierAccumulator(0.0)
        self.geothermal_energy_in: NeumaierAccumulator = NeumaierAccumulator(0.0)
        self.soil_abiotic_loss: NeumaierAccumulator = NeumaierAccumulator(0.0)
        self.metabolic_dissipation: NeumaierAccumulator = NeumaierAccumulator(0.0)

        # Sub-category breakdowns of metabolic_dissipation (never double-subtracted!)
        self.pheromone_dissipation_energy: NeumaierAccumulator = NeumaierAccumulator(0.0)
        self.vascular_dissipation_energy: NeumaierAccumulator = NeumaierAccumulator(0.0)

        # Closed mineral boundary (always 0.0 unless explicit external god-tool injection)
        self.external_mineral_in: NeumaierAccumulator = NeumaierAccumulator(0.0)

    def reset(self, initial_energy: float = 0.0, initial_mineral: float = 0.0) -> None:
        """Reset all accumulators and baselines to a new initial state."""
        self.initial_energy = float(initial_energy)
        self.initial_mineral = float(initial_mineral)
        self.solar_absorbed.reset(0.0)
        self.external_in.reset(0.0)
        self.geothermal_energy_in.reset(0.0)
        self.soil_abiotic_loss.reset(0.0)
        self.metabolic_dissipation.reset(0.0)
        self.pheromone_dissipation_energy.reset(0.0)
        self.vascular_dissipation_energy.reset(0.0)
        self.external_mineral_in.reset(0.0)

    def set_initial_energy(self, total_energy_blob: float) -> None:
        self.initial_energy = float(total_energy_blob)

    def set_initial_mineral(self, total_mineral_std: float) -> None:
        self.initial_mineral = float(total_mineral_std)

    # --- Unit-Explicit Energy Flux Recording (Canonical E_blob) ---

    def record_solar_food_energy(self, delta_e_food: float) -> float:
        """Record solar energy absorbed by soil (given in ``E_food``, stored in ``E_blob``)."""
        return self.solar_absorbed.add(float(delta_e_food) * ENERGY_PER_FOOD)

    def record_solar_blob_energy(self, delta_e_blob: float) -> float:
        """Record solar energy absorbed by soil (already in ``E_blob``)."""
        return self.solar_absorbed.add(float(delta_e_blob))

    def record_soil_loss_food_energy(self, delta_e_food: float) -> float:
        """Record soil abiotic radiative loss (given in ``E_food``, stored in ``E_blob``)."""
        return self.soil_abiotic_loss.add(float(delta_e_food) * ENERGY_PER_FOOD)

    def record_soil_loss_blob_energy(self, delta_e_blob: float) -> float:
        """Record soil abiotic radiative loss (already in ``E_blob``)."""
        return self.soil_abiotic_loss.add(float(delta_e_blob))

    def record_external_food_energy(self, delta_e_food: float) -> float:
        """Record explicit external energy injection (given in ``E_food``, stored in ``E_blob``)."""
        return self.external_in.add(float(delta_e_food) * ENERGY_PER_FOOD)

    def record_external_blob_energy(self, delta_e_blob: float) -> float:
        """Record explicit external energy injection (already in ``E_blob``)."""
        return self.external_in.add(float(delta_e_blob))

    def record_geothermal_energy(self, delta_e_blob: float) -> float:
        """Record geothermal energy input into conserved pools (already in ``E_blob``)."""
        return self.geothermal_energy_in.add(float(delta_e_blob))

    def record_dissipation(self, delta_e_blob: float, category: str = "metabolic") -> float:
        """Record irreversible heat dissipation (in ``E_blob``).

        ``category`` may be ``"metabolic"`` (default), ``"pheromone"``, or ``"vascular"``.
        Sub-category accumulators track telemetry breakdowns without double-subtracting from
        ``expected_energy``.
        """
        v = float(delta_e_blob)
        tot = self.metabolic_dissipation.add(v)
        if category == "pheromone":
            self.pheromone_dissipation_energy.add(v)
        elif category == "vascular":
            self.vascular_dissipation_energy.add(v)
        return tot

    def record_pheromone_dissipation(self, delta_e_blob: float) -> float:
        """Record pheromone synthesis heat into both total dissipation and pheromone breakdown."""
        return self.record_dissipation(delta_e_blob, category="pheromone")

    def record_vascular_dissipation(self, delta_e_blob: float) -> float:
        """Record multicellular vascular friction heat into both total dissipation and vascular breakdown."""
        return self.record_dissipation(delta_e_blob, category="vascular")

    def record_external_mineral(self, delta_m_std: float) -> float:
        """Record explicit external mineral injection (only for god-tools/tests; 0 in closed runs)."""
        return self.external_mineral_in.add(float(delta_m_std))

    # --- 1st-Law Energy Ledger Computation ---

    def energy_ledger(
        self,
        *,
        soil_nutrients: Any = 0.0,
        soil_humus: Any = 0.0,
        soil_detritus: Any = 0.0,
        soil_chem_toxin: Any = 0.0,
        food_energies: Optional[np.ndarray] = None,
        food_kinds: Optional[np.ndarray] = None,
        n_foods: Optional[int] = None,
        sprouts_food: float = 0.0,
        ripe_fruits_food: float = 0.0,
        carcasses_food: float = 0.0,
        fungi_food: float = 0.0,
        stashes_food: float = 0.0,
        seed_energies: Any = 0.0,
        n_seeds: Optional[int] = None,
        blob_energies: Any = 0.0,
        blob_surplus_energies: Any = 0.0,
        blob_stomach_food: Any = 0.0,
        pathogen_energies: Any = 0.0,
        n_blobs: Optional[int] = None,
        natural_rocks_energy: Any = 0.0,
        built_nests_energy: Any = 0.0,
        nest_obstacles_energy: Optional[float] = None,
        solar_absorbed_override: Optional[float] = None,
        soil_abiotic_loss_override: Optional[float] = None,
        round_display: bool = False,
    ) -> Dict[str, Any]:
        """Compute exact 1st-Law energy ledger in canonical ``E_blob`` units.

        Soil, food, and seed inputs are provided in their native ``E_food`` storage units and
        multiplied by ``ENERGY_PER_FOOD = 44.0``. Blob, pathogen, obstacle, and dissipation values
        are natively in ``E_blob``.
        """
        # 1. Soil reservoirs (E_food -> E_blob)
        e_nutr = neumaier_sum(soil_nutrients) * ENERGY_PER_FOOD
        e_humus = neumaier_sum(soil_humus) * ENERGY_PER_FOOD
        e_detr = neumaier_sum(soil_detritus) * ENERGY_PER_FOOD
        e_tox = neumaier_sum(soil_chem_toxin) * ENERGY_PER_FOOD
        soil_acc = NeumaierAccumulator(e_nutr)
        soil_acc.add(e_humus)
        soil_acc.add(e_detr)
        soil_acc.add(e_tox)
        e_soil = soil_acc.value

        # 2. Food / Flora reservoirs (E_food -> E_blob)
        if food_energies is not None and food_kinds is not None:
            fe_arr = np.ascontiguousarray(food_energies, dtype=np.float64)
            fk_arr = np.ascontiguousarray(food_kinds, dtype=np.int8)
            cnt = int(fe_arr.size) if n_foods is None else max(0, min(int(n_foods), int(fe_arr.size)))
            sp_f, rf_f, ca_f, fu_f, st_f = neumaier_sum_food_kinds_numba(fe_arr, fk_arr, cnt)
            e_sprouts = (sp_f + float(sprouts_food)) * ENERGY_PER_FOOD
            e_ripe = (rf_f + float(ripe_fruits_food)) * ENERGY_PER_FOOD
            e_carcasses = (ca_f + float(carcasses_food)) * ENERGY_PER_FOOD
            e_fungi = (fu_f + float(fungi_food)) * ENERGY_PER_FOOD
            e_stashes = (st_f + float(stashes_food)) * ENERGY_PER_FOOD
        else:
            e_sprouts = float(sprouts_food) * ENERGY_PER_FOOD
            e_ripe = float(ripe_fruits_food) * ENERGY_PER_FOOD
            e_carcasses = float(carcasses_food) * ENERGY_PER_FOOD
            e_fungi = float(fungi_food) * ENERGY_PER_FOOD
            e_stashes = float(stashes_food) * ENERGY_PER_FOOD

        fruits_acc = NeumaierAccumulator(e_sprouts)
        fruits_acc.add(e_ripe)
        fruits_acc.add(e_carcasses)
        fruits_acc.add(e_fungi)
        fruits_acc.add(e_stashes)
        e_fruits = fruits_acc.value

        # 3. Underground seed bank (E_food -> E_blob)
        e_seeds = neumaier_sum(seed_energies, n=n_seeds) * ENERGY_PER_FOOD

        # 4. Living blob biomass & intra-host pathogens (natively E_blob; optional stomach in E_food)
        bio_acc = NeumaierAccumulator(neumaier_sum(blob_energies, n=n_blobs))
        bio_acc.add(neumaier_sum(blob_surplus_energies, n=n_blobs))
        bio_acc.add(neumaier_sum(blob_stomach_food, n=n_blobs) * ENERGY_PER_FOOD)
        e_biomass = bio_acc.value
        e_pathogens = neumaier_sum(pathogen_energies, n=n_blobs)

        # 5. Obstacles (natural rock veins + built nests, natively E_blob via obs.stored_energy)
        e_nat_rocks = neumaier_sum(natural_rocks_energy)
        e_built_nests = neumaier_sum(built_nests_energy)
        if nest_obstacles_energy is not None:
            e_obstacles = float(nest_obstacles_energy)
        else:
            e_obstacles = e_nat_rocks + e_built_nests

        # 6. Total system energy via compensated summation
        sys_acc = NeumaierAccumulator(e_soil)
        sys_acc.add(e_fruits)
        sys_acc.add(e_seeds)
        sys_acc.add(e_biomass)
        sys_acc.add(e_pathogens)
        sys_acc.add(e_obstacles)
        e_system = sys_acc.value

        # 7. Boundary fluxes & expected 1st-Law balance
        solar_in = float(solar_absorbed_override) if solar_absorbed_override is not None else self.solar_absorbed.value
        ext_in = self.external_in.value
        geo_in = self.geothermal_energy_in.value
        soil_loss = float(soil_abiotic_loss_override) if soil_abiotic_loss_override is not None else self.soil_abiotic_loss.value
        diss = self.metabolic_dissipation.value
        pher_diss = self.pheromone_dissipation_energy.value
        vasc_diss = self.vascular_dissipation_energy.value

        exp_acc = NeumaierAccumulator(self.initial_energy)
        exp_acc.add(solar_in)
        exp_acc.add(ext_in)
        exp_acc.add(geo_in)
        exp_acc.sub(soil_loss)
        exp_acc.sub(diss)
        e_expected = exp_acc.value

        drift_exact = e_system - e_expected
        ok = abs(drift_exact) < self.tolerance

        def _fmt(val: float, digits: int = 2) -> float:
            return round(val, digits) if round_display else float(val)

        return {
            # --- Exact 20 v4 keys (world.py:4993-5014) ---
            "system_energy": _fmt(e_system),
            "soil_energy": _fmt(e_soil),
            "soil_nutrients_energy": _fmt(e_nutr),
            "soil_humus_energy": _fmt(e_humus),
            "soil_detritus_energy": _fmt(e_detr),
            "fruits_energy": _fmt(e_fruits),
            "sprouts_energy": _fmt(e_sprouts),
            "ripe_fruits_energy": _fmt(e_ripe),
            "carcasses_energy": _fmt(e_carcasses),
            "fungi_energy": _fmt(e_fungi),
            "stashes_energy": _fmt(e_stashes),
            "biomass_energy": _fmt(e_biomass),
            "nest_obstacles_energy": _fmt(e_obstacles),
            "initial_energy": _fmt(self.initial_energy),
            "solar_absorbed": _fmt(solar_in),
            "external_in": _fmt(ext_in),
            "soil_abiotic_loss": _fmt(soil_loss),
            "metabolic_dissipation": _fmt(diss),
            "expected_energy": _fmt(e_expected),
            "drift_error": round(drift_exact, 4) if round_display else float(drift_exact),
            # --- New P1-P7 pools & exact diagnostics ---
            "soil_chem_toxin_energy": _fmt(e_tox),
            "seed_bank_energy": _fmt(e_seeds),
            "pathogens_energy": _fmt(e_pathogens),
            "natural_rocks_energy": _fmt(e_nat_rocks),
            "built_nests_energy": _fmt(e_built_nests),
            "geothermal_energy_in": _fmt(geo_in),
            "pheromone_dissipation_energy": _fmt(pher_diss),
            "vascular_dissipation_energy": _fmt(vasc_diss),
            "drift_error_exact": float(drift_exact),
            "conservation_ok": bool(ok),
        }

    # --- Zero-Loss 7-Pool Closed Mineral Ledger ---

    def mineral_ledger(
        self,
        *,
        soil_inorg_m: Any = 0.0,
        soil_org_m: Any = 0.0,
        natural_rocks_m: Any = 0.0,
        built_nests_m: Any = 0.0,
        rocks_m: Optional[float] = None,
        foods_m: Any = 0.0,
        n_foods: Optional[int] = None,
        seeds_m: Any = 0.0,
        n_seeds: Optional[int] = None,
        blobs_m: Any = 0.0,
        blobs_surplus_m: Any = 0.0,
        pathogens_m: Any = 0.0,
        n_blobs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compute exact closed 7-pool mineral conservation ledger in uniform ``M_std`` units."""
        m_inorg = neumaier_sum(soil_inorg_m)
        m_org = neumaier_sum(soil_org_m)
        m_nat_rocks = neumaier_sum(natural_rocks_m)
        m_built_nests = neumaier_sum(built_nests_m)
        m_rocks = float(rocks_m) if rocks_m is not None else (m_nat_rocks + m_built_nests)
        m_foods = neumaier_sum(foods_m, n=n_foods)
        m_seeds = neumaier_sum(seeds_m, n=n_seeds)

        blobs_acc = NeumaierAccumulator(neumaier_sum(blobs_m, n=n_blobs))
        blobs_acc.add(neumaier_sum(blobs_surplus_m, n=n_blobs))
        m_blobs = blobs_acc.value
        m_pathogens = neumaier_sum(pathogens_m, n=n_blobs)

        tot_acc = NeumaierAccumulator(m_inorg)
        tot_acc.add(m_org)
        tot_acc.add(m_rocks)
        tot_acc.add(m_foods)
        tot_acc.add(m_seeds)
        tot_acc.add(m_blobs)
        tot_acc.add(m_pathogens)
        m_system = tot_acc.value

        expected_m = self.initial_mineral + self.external_mineral_in.value
        m_drift = m_system - expected_m
        m_ok = abs(m_drift) < self.tolerance

        return {
            "soil_inorg_M": float(m_inorg),
            "soil_org_M": float(m_org),
            "rocks_M": float(m_rocks),
            "natural_rocks_M": float(m_nat_rocks),
            "built_nests_M": float(m_built_nests),
            "foods_M": float(m_foods),
            "seeds_M": float(m_seeds),
            "blobs_M": float(m_blobs),
            "pathogens_M": float(m_pathogens),
            "system_mineral": float(m_system),
            "initial_mineral": float(self.initial_mineral),
            "external_mineral_in": float(self.external_mineral_in.value),
            "expected_mineral": float(expected_m),
            "mineral_drift": float(m_drift),
            "mineral_ok": bool(m_ok),
        }

    # --- Serialization (Checkpoint v5 Support) ---

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tolerance": float(self.tolerance),
            "initial_energy": float(self.initial_energy),
            "initial_mineral": float(self.initial_mineral),
            "solar_absorbed": self.solar_absorbed.to_dict(),
            "external_in": self.external_in.to_dict(),
            "geothermal_energy_in": self.geothermal_energy_in.to_dict(),
            "soil_abiotic_loss": self.soil_abiotic_loss.to_dict(),
            "metabolic_dissipation": self.metabolic_dissipation.to_dict(),
            "pheromone_dissipation_energy": self.pheromone_dissipation_energy.to_dict(),
            "vascular_dissipation_energy": self.vascular_dissipation_energy.to_dict(),
            "external_mineral_in": self.external_mineral_in.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DualConservationLedger":
        ledger = cls(
            initial_energy=float(data.get("initial_energy", 0.0)),
            initial_mineral=float(data.get("initial_mineral", 0.0)),
            tolerance=float(data.get("tolerance", CONSERVATION_TOL)),
        )
        for field_name in (
            "solar_absorbed",
            "external_in",
            "geothermal_energy_in",
            "soil_abiotic_loss",
            "metabolic_dissipation",
            "pheromone_dissipation_energy",
            "vascular_dissipation_energy",
            "external_mineral_in",
        ):
            raw = data.get(field_name)
            if isinstance(raw, dict):
                setattr(ledger, field_name, NeumaierAccumulator.from_dict(raw))
            elif raw is not None:
                setattr(ledger, field_name, NeumaierAccumulator(float(raw)))
        return ledger
