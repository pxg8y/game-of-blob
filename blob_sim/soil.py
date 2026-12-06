"""Closed-loop dual-conserved soil energy (E) and mineral (M) cycle with strided 2D PDEs.

Preserves 100% backward compatibility with v4 ``SoilGrid`` properties, methods, and Numba kernels
while adding Pillar 1-6 v5 extensions:
- Dual conserved ``float64`` soil reservoirs:
  - Energy (``E_food``, ``1.0 == 44.0 E_blob``): ``nutrients``, ``humus``, ``detritus``,
    ``chem_toxin_energy`` (exact 1:1 decay into ``detritus``).
  - Closed Zero-Loss Minerals (``M_std``): ``mineral_inorg``, ``mineral_org`` (exact 1:1
    mineralization and symmetric zero-sum 2D diffusion; zero creation, zero destruction).
- Ecological & niche layers: ``chem_toxin_vec[H,W,4]``, ``last_flora_vec[H,W,4]``,
  ``jc_fouling[H,W]``, 3-channel diffusive ``pheromones[3,H,W]`` (fast ~60t, med ~240t,
  slow ~1200t, clamped ``[0, 4.0]``), ``shelter_buffer[H,W]`` (``[0, 0.40]``), and
  ``canopy_biomass[H,W]`` feeding ``PlanetaryClimateEngine`` Scheffer hysteresis.
- 4-tick strided slow PDEs (``slow_pde_stride = 4``): per-tick solar influx + fast Ch0 pheromone,
  with ``dt``-compensated exact conservation on slow mineral/toxin/JC/Ch1-Ch2/perception updates
  (achieving ``<= 0.18 ms/tick`` on ``60x80``).
- Vectorized Numba samplers with ``n < 128`` serial guard for ``grad E``, ``grad det``,
  ``grad M``, priority-softmax ``grad P`` (Ch0 > Ch1 > Ch2), and local ecological fields, plus
  compact WS Binary v2 ``export_uint8_layer()`` / ``export_binary_layers()``.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import numpy as np
from numba import njit, prange

from .thermodynamics import (
    ENERGY_PER_FOOD,
    NeumaierAccumulator,
    neumaier_sum_1d_numba,
)


_EMPTY_MOISTURE = np.empty((1, 1), dtype=np.float32)
_EMPTY_SOLAR = np.empty((1, 1), dtype=np.float32)
_EMPTY_ROW_DL = np.empty(1, dtype=np.float32)
_EMPTY_CANOPY = np.empty(0, dtype=np.float32)

# Pillar 6 & Pillar 3 soil constants (Spec §3.4, §3.7)
PHEROMONE_MAX: float = 4.0
PHEROMONE_TAU_FAST: float = 60.0
PHEROMONE_TAU_MED: float = 240.0
PHEROMONE_TAU_SLOW: float = 1200.0
PHEROMONE_DEPOSIT_AMPLITUDES: Tuple[float, float, float] = (0.12, 0.020, 0.004)
_PHEROMONE_DECAY_FAST_1T: float = math.exp(-1.0 / PHEROMONE_TAU_FAST)
PHEROMONE_DIFF_FAST: float = 0.08
PHEROMONE_DIFF_MED: float = 0.05
PHEROMONE_DIFF_SLOW: float = 0.02
SHELTER_BUFFER_MAX: float = 0.40

# WS Binary v2 layer bitmask constants (Spec §7.1 Section D)
MAP_BIT_HUMUS: int = 1 << 0
MAP_BIT_DETRITUS: int = 1 << 1
MAP_BIT_NUTRIENTS: int = 1 << 2
MAP_BIT_MINERAL_INORG: int = 1 << 3
MAP_BIT_TEMPERATURE: int = 1 << 4
MAP_BIT_ELEVATION: int = 1 << 5
MAP_BIT_CHEM_TOXIN: int = 1 << 6
MAP_BIT_PHEROMONE_CH0: int = 1 << 7
MAP_BIT_PHEROMONE_CH1: int = 1 << 8
MAP_BIT_PHEROMONE_CH2: int = 1 << 9


# ---------------------------------------------------------------------------
# Fast-Tick Solar & Abiotic Loss Kernels (Compensated Float64)
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def soil_fast_tick_kernel(
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    f: np.ndarray,
    K: np.ndarray,
    I_sun: float,
    lambda_soil: float,
    det_inhib: float,
    solar_field: np.ndarray,
    has_solar_field: bool,
) -> Tuple[float, float]:
    """Per-tick logistically capped solar absorption & abiotic nutrient leaching.

    Uses Neumaier compensated float64 summation and exact per-tile net reconciliation so
    ``sum(nutrients_after - nutrients_before) == total_sun - total_loss`` bit-exactly.
    Returns ``(total_sun_absorbed, total_soil_loss)`` in ``E_food`` units.
    """
    H, W = nutrients.shape
    sun_tot = 0.0
    sun_comp = 0.0
    loss_tot = 0.0
    loss_comp = 0.0

    for y in range(H):
        for x in range(W):
            cur_n = float(nutrients[y, x])
            cur_h = float(humus[y, x])
            cur_d = float(detritus[y, x])
            cur_k = float(K[y, x])
            if cur_k > 1e-4:
                inv_k = 1.0 / cur_k
                occ = (cur_n + 0.45 * cur_h + 0.85 * cur_d) * inv_k
                sat_room = 1.0 - occ
                if sat_room < 0.0:
                    sat_room = 0.0
                foul_mult = 1.0 / (1.0 + det_inhib * (cur_d * inv_k))
            else:
                sat_room = 0.0
                foul_mult = 1.0

            if I_sun > 0.0 and sat_room > 0.0:
                s_mod = float(solar_field[y, x]) if has_solar_field else 1.0
                if s_mod < 0.0:
                    s_mod = 0.0
                dn_sun = I_sun * s_mod * float(f[y, x]) * sat_room * foul_mult
            else:
                dn_sun = 0.0
            dn_loss = lambda_soil * cur_n

            new_n = cur_n + (dn_sun - dn_loss)
            if new_n <= 0.0:
                nutrients[y, x] = 0.0
                dn_loss = cur_n + dn_sun
            else:
                nutrients[y, x] = new_n
                actual_net = float(nutrients[y, x]) - cur_n
                reconciled_loss = dn_sun - actual_net
                if reconciled_loss >= 0.0:
                    dn_loss = reconciled_loss
                else:
                    dn_sun = actual_net
                    dn_loss = 0.0

            # Neumaier compensated accumulation for both boundary fluxes
            ts = sun_tot + dn_sun
            sun_comp += (sun_tot - ts) + dn_sun if abs(sun_tot) >= abs(dn_sun) else (dn_sun - ts) + sun_tot
            sun_tot = ts

            tl = loss_tot + dn_loss
            loss_comp += (loss_tot - tl) + dn_loss if abs(loss_tot) >= abs(dn_loss) else (dn_loss - tl) + loss_tot
            loss_tot = tl

    return sun_tot + sun_comp, loss_tot + loss_comp


@njit(nogil=True, cache=True)
def step_soil_sun_fouling_numba(
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    f: np.ndarray,
    K: np.ndarray,
    I_sun: float,
    lambda_soil: float,
    det_inhib: float,
) -> Tuple[float, float]:
    """Legacy v4 signature wrapper for fouling-inhibited solar absorption and abiotic loss."""
    return soil_fast_tick_kernel(
        nutrients, humus, detritus, f, K, I_sun, lambda_soil, det_inhib, _EMPTY_SOLAR, False
    )


@njit(nogil=True, cache=True)
def step_soil_three_pool_mineralization_numba(
    detritus: np.ndarray,
    humus: np.ndarray,
    nutrients: np.ndarray,
    K: np.ndarray,
    alpha_det_to_hum: float,
    alpha_hum_to_nutr: float,
) -> Tuple[float, float]:
    """Three-stage conservative mineralization (exact 1:1 mass conservation)."""
    H, W = detritus.shape
    total_d2h = 0.0
    total_h2n = 0.0

    for y in range(H):
        for x in range(W):
            det = float(detritus[y, x])
            if det > 0.0 and alpha_det_to_hum > 0.0:
                d2h = alpha_det_to_hum * det
                if d2h > det:
                    d2h = det
                hum_before = float(humus[y, x])
                humus[y, x] = hum_before + d2h
                actual_d2h = float(humus[y, x]) - hum_before
                if actual_d2h > det:
                    actual_d2h = det
                    humus[y, x] = hum_before + actual_d2h
                    actual_d2h = float(humus[y, x]) - hum_before
                detritus[y, x] = det - actual_d2h
                total_d2h += actual_d2h

            hum = float(humus[y, x])
            if hum > 0.0 and alpha_hum_to_nutr > 0.0:
                cur_n = float(nutrients[y, x])
                room = float(K[y, x]) - cur_n
                if room > 0.0:
                    h2n = alpha_hum_to_nutr * hum
                    if h2n > room:
                        h2n = room
                    if h2n > hum:
                        h2n = hum
                    nutrients[y, x] = cur_n + h2n
                    actual_h2n = float(nutrients[y, x]) - cur_n
                    if actual_h2n > hum:
                        actual_h2n = hum
                        nutrients[y, x] = cur_n + actual_h2n
                        actual_h2n = float(nutrients[y, x]) - cur_n
                    humus[y, x] = hum - actual_h2n
                    total_h2n += actual_h2n

    return total_d2h, total_h2n


@njit(nogil=True, cache=True)
def step_soil_sun_and_loss_numba(
    nutrients: np.ndarray,
    f: np.ndarray,
    K: np.ndarray,
    I_sun: float,
    lambda_soil: float,
) -> Tuple[float, float]:
    """Legacy 2-pool logistically capped solar absorption and abiotic loss."""
    H, W = nutrients.shape
    total_sun = 0.0
    total_loss = 0.0

    for y in range(H):
        for x in range(W):
            cur_n = float(nutrients[y, x])
            cur_k = float(K[y, x])
            if cur_k > 1e-4:
                sat_room = 1.0 - (cur_n / cur_k)
                if sat_room < 0.0:
                    sat_room = 0.0
            else:
                sat_room = 0.0

            dn_sun = I_sun * float(f[y, x]) * sat_room
            dn_loss = lambda_soil * cur_n

            new_n = cur_n + (dn_sun - dn_loss)
            if new_n <= 0.0:
                nutrients[y, x] = 0.0
                dn_loss = cur_n + dn_sun
            else:
                nutrients[y, x] = new_n
                actual_net = float(nutrients[y, x]) - cur_n
                reconciled_loss = dn_sun - actual_net
                if reconciled_loss >= 0.0:
                    dn_loss = reconciled_loss
                else:
                    dn_sun = actual_net
                    dn_loss = 0.0

            total_sun += dn_sun
            total_loss += dn_loss

    return total_sun, total_loss


@njit(nogil=True, cache=True)
def step_soil_mineralization_numba(
    detritus: np.ndarray,
    nutrients: np.ndarray,
    K: np.ndarray,
    alpha: float,
) -> float:
    """Legacy 2-stage detritus -> nutrients mineralization (exact 1:1 conservation)."""
    H, W = detritus.shape
    total_transferred = 0.0

    for y in range(H):
        for x in range(W):
            det = float(detritus[y, x])
            if det <= 0.0:
                continue
            cur_n = float(nutrients[y, x])
            room = float(K[y, x]) - cur_n
            if room <= 0.0:
                continue

            trans = alpha * det
            if trans > room:
                trans = room
            if trans > det:
                trans = det

            nutrients[y, x] = cur_n + trans
            actual_trans = float(nutrients[y, x]) - cur_n
            if actual_trans > det:
                actual_trans = det
                nutrients[y, x] = cur_n + actual_trans
                actual_trans = float(nutrients[y, x]) - cur_n
            detritus[y, x] = det - actual_trans
            total_transferred += actual_trans

    return total_transferred


# ---------------------------------------------------------------------------
# Fused Strided Slow PDE Kernels (Exact E + M Conservation)
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def soil_slow_local_kernel_numba(
    detritus: np.ndarray,
    humus: np.ndarray,
    nutrients: np.ndarray,
    K: np.ndarray,
    chem_toxin_energy: np.ndarray,
    chem_toxin_vec: np.ndarray,
    mineral_org: np.ndarray,
    mineral_inorg: np.ndarray,
    jc_fouling: np.ndarray,
    alpha_det_to_hum: float,
    alpha_hum_to_nutr: float,
    alpha_tox_to_det: float,
    alpha_m_org_to_inorg: float,
    jc_decay_mult: float,
) -> Tuple[float, float, float, float, float]:
    """Single-pass fused slow local reactions (all conserved transfers strictly 1:1 exact).

    Executes per tile:
      1) ``chem_toxin_energy -> detritus`` (exact 1st-Law decay of allelopathic exudates)
      2) ``detritus -> humus -> nutrients`` (3-pool energy mineralization)
      3) ``mineral_org -> mineral_inorg`` (exact zero-loss abiotic mineralization floor)
      4) ``jc_fouling *= jc_decay_mult`` (Janzen-Connell conspecific fouling decay)

    Returns ``(total_d2h, total_h2n, total_tox2det, total_m_min, max_tox_remaining)``.
    """
    H, W = detritus.shape
    total_d2h = 0.0
    total_h2n = 0.0
    total_tox2det = 0.0
    total_m_min = 0.0
    max_tox = 0.0

    for y in range(H):
        for x in range(W):
            # 1. Exact 1:1 chem_toxin_energy -> detritus decay
            tox = float(chem_toxin_energy[y, x])
            if tox > 0.0 and alpha_tox_to_det > 0.0:
                t2d = alpha_tox_to_det * tox
                if t2d > tox:
                    t2d = tox
                det_b = float(detritus[y, x])
                detritus[y, x] = det_b + t2d
                actual_t2d = float(detritus[y, x]) - det_b
                if actual_t2d > tox:
                    actual_t2d = tox
                    detritus[y, x] = det_b + actual_t2d
                    actual_t2d = float(detritus[y, x]) - det_b
                rem_tox = tox - actual_t2d
                chem_toxin_energy[y, x] = rem_tox
                total_tox2det += actual_t2d
                if rem_tox > max_tox:
                    max_tox = rem_tox
                elif rem_tox <= 1e-12:
                    chem_toxin_vec[y, x, 0] = np.float32(0.0)
                    chem_toxin_vec[y, x, 1] = np.float32(0.0)
                    chem_toxin_vec[y, x, 2] = np.float32(0.0)
                    chem_toxin_vec[y, x, 3] = np.float32(0.0)
            elif tox > max_tox:
                max_tox = tox

            # 2. 3-pool energy mineralization: detritus -> humus -> nutrients (1:1 exact)
            det = float(detritus[y, x])
            if det > 0.0 and alpha_det_to_hum > 0.0:
                d2h = alpha_det_to_hum * det
                if d2h > det:
                    d2h = det
                hum_b = float(humus[y, x])
                humus[y, x] = hum_b + d2h
                actual_d2h = float(humus[y, x]) - hum_b
                if actual_d2h > det:
                    actual_d2h = det
                    humus[y, x] = hum_b + actual_d2h
                    actual_d2h = float(humus[y, x]) - hum_b
                detritus[y, x] = det - actual_d2h
                total_d2h += actual_d2h

            hum = float(humus[y, x])
            if hum > 0.0 and alpha_hum_to_nutr > 0.0:
                cur_n = float(nutrients[y, x])
                room = float(K[y, x]) - cur_n
                if room > 0.0:
                    h2n = alpha_hum_to_nutr * hum
                    if h2n > room:
                        h2n = room
                    if h2n > hum:
                        h2n = hum
                    nutrients[y, x] = cur_n + h2n
                    actual_h2n = float(nutrients[y, x]) - cur_n
                    if actual_h2n > hum:
                        actual_h2n = hum
                        nutrients[y, x] = cur_n + actual_h2n
                        actual_h2n = float(nutrients[y, x]) - cur_n
                    humus[y, x] = hum - actual_h2n
                    total_h2n += actual_h2n

            # 3. Exact zero-loss mineral mineralization: mineral_org -> mineral_inorg
            mo = float(mineral_org[y, x])
            if mo > 0.0 and alpha_m_org_to_inorg > 0.0:
                dm = alpha_m_org_to_inorg * mo
                if dm > mo:
                    dm = mo
                mi_b = float(mineral_inorg[y, x])
                mineral_inorg[y, x] = mi_b + dm
                actual_dm = float(mineral_inorg[y, x]) - mi_b
                if actual_dm > mo:
                    actual_dm = mo
                    mineral_inorg[y, x] = mi_b + actual_dm
                    actual_dm = float(mineral_inorg[y, x]) - mi_b
                mineral_org[y, x] = mo - actual_dm
                total_m_min += actual_dm

            # 4. Janzen-Connell conspecific soil fouling decay
            jc = float(jc_fouling[y, x])
            if jc > 0.0:
                jc_new = jc * jc_decay_mult
                jc_fouling[y, x] = np.float32(jc_new if jc_new > 1e-6 else 0.0)

    return total_d2h, total_h2n, total_tox2det, total_m_min, max_tox


@njit(nogil=True, cache=True)
def step_soil_diffusion_numba(
    nutrients: np.ndarray,
    K: np.ndarray,
    delta_buf: np.ndarray,
    D_diff: float,
) -> None:
    """Capacity-weighted 2D diffusion with conservative symmetric flux & Neumann boundaries.

    Guarantees ``sum(delta_buf) == 0.0`` and non-negativity (per-edge outflow ``<= 0.22 * src``).
    """
    H, W = nutrients.shape
    delta_buf.fill(0.0)
    d_eff = D_diff if D_diff <= 0.24 else 0.24
    if d_eff <= 0.0:
        return

    for y in range(H):
        for x in range(W - 1):
            k_a = float(K[y, x])
            k_b = float(K[y, x + 1])
            if k_a <= 1e-4 or k_b <= 1e-4:
                continue
            n_a = float(nutrients[y, x])
            n_b = float(nutrients[y, x + 1])
            s_a = n_a / k_a
            s_b = n_b / k_b
            k_min = k_a if k_a < k_b else k_b
            flux = (s_a - s_b) * k_min * d_eff
            if flux > 0.0:
                max_out = 0.22 * n_a
                if flux > max_out:
                    flux = max_out
            elif flux < 0.0:
                max_out = 0.22 * n_b
                if -flux > max_out:
                    flux = -max_out

            delta_buf[y, x] -= flux
            delta_buf[y, x + 1] += flux

    for y in range(H - 1):
        for x in range(W):
            k_a = float(K[y, x])
            k_b = float(K[y + 1, x])
            if k_a <= 1e-4 or k_b <= 1e-4:
                continue
            n_a = float(nutrients[y, x])
            n_b = float(nutrients[y + 1, x])
            s_a = n_a / k_a
            s_b = n_b / k_b
            k_min = k_a if k_a < k_b else k_b
            flux = (s_a - s_b) * k_min * d_eff
            if flux > 0.0:
                max_out = 0.22 * n_a
                if flux > max_out:
                    flux = max_out
            elif flux < 0.0:
                max_out = 0.22 * n_b
                if -flux > max_out:
                    flux = -max_out

            delta_buf[y, x] -= flux
            delta_buf[y + 1, x] += flux

    for y in range(H):
        for x in range(W):
            n_val = float(nutrients[y, x]) + float(delta_buf[y, x])
            nutrients[y, x] = n_val if n_val >= 0.0 else 0.0


@njit(nogil=True, cache=True)
def step_mineral_diffusion_numba(
    mineral_inorg: np.ndarray,
    delta_buf: np.ndarray,
    D_diff: float,
) -> None:
    """Exact zero-loss symmetric 2D Neumann diffusion for bioavailable ``mineral_inorg`` (``M_std``).

    Per-edge outflow capped at ``0.22 * src`` (4 edges => ``<= 0.88 * src``), guaranteeing strict
    positivity and exact ``sum(delta_buf) == 0.0``.
    """
    H, W = mineral_inorg.shape
    delta_buf.fill(0.0)
    d_eff = D_diff if D_diff <= 0.22 else 0.22
    if d_eff <= 0.0:
        return

    for y in range(H):
        for x in range(W - 1):
            m_a = float(mineral_inorg[y, x])
            m_b = float(mineral_inorg[y, x + 1])
            flux = (m_a - m_b) * d_eff
            if flux > 0.0:
                cap = 0.22 * m_a
                if flux > cap:
                    flux = cap
            elif flux < 0.0:
                cap = 0.22 * m_b
                if -flux > cap:
                    flux = -cap
            delta_buf[y, x] -= flux
            delta_buf[y, x + 1] += flux

    for y in range(H - 1):
        for x in range(W):
            m_a = float(mineral_inorg[y, x])
            m_b = float(mineral_inorg[y + 1, x])
            flux = (m_a - m_b) * d_eff
            if flux > 0.0:
                cap = 0.22 * m_a
                if flux > cap:
                    flux = cap
            elif flux < 0.0:
                cap = 0.22 * m_b
                if -flux > cap:
                    flux = -cap
            delta_buf[y, x] -= flux
            delta_buf[y + 1, x] += flux

    for y in range(H):
        for x in range(W):
            val = float(mineral_inorg[y, x]) + float(delta_buf[y, x])
            mineral_inorg[y, x] = val if val >= 0.0 else 0.0


@njit(nogil=True, cache=True)
def step_chem_toxin_diffusion_numba(
    chem_toxin_energy: np.ndarray,
    chem_toxin_vec: np.ndarray,
    delta_buf: np.ndarray,
    vec_accum_buf: np.ndarray,
    D_diff: float,
) -> None:
    """Exact 1st-Law conservative diffusion of ``chem_toxin_energy`` with $S^3$ signature blending."""
    H, W = chem_toxin_energy.shape
    delta_buf.fill(0.0)
    d_eff = D_diff if D_diff <= 0.20 else 0.20
    if d_eff <= 0.0:
        return

    # Initialize energy-weighted vector accumulator only on active toxin tiles
    vec_accum_buf.fill(np.float32(0.0))
    for y in range(H):
        for x in range(W):
            e = float(chem_toxin_energy[y, x])
            if e > 0.0:
                vec_accum_buf[y, x, 0] = np.float32(e * float(chem_toxin_vec[y, x, 0]))
                vec_accum_buf[y, x, 1] = np.float32(e * float(chem_toxin_vec[y, x, 1]))
                vec_accum_buf[y, x, 2] = np.float32(e * float(chem_toxin_vec[y, x, 2]))
                vec_accum_buf[y, x, 3] = np.float32(e * float(chem_toxin_vec[y, x, 3]))

    # Horizontal conservative fluxes
    for y in range(H):
        for x in range(W - 1):
            ea = float(chem_toxin_energy[y, x])
            eb = float(chem_toxin_energy[y, x + 1])
            if ea <= 0.0 and eb <= 0.0:
                continue
            flux = (ea - eb) * d_eff
            if flux > 0.0:
                cap = 0.20 * ea
                if flux > cap:
                    flux = cap
                delta_buf[y, x] -= flux
                delta_buf[y, x + 1] += flux
                for k in range(4):
                    vf = np.float32(flux * float(chem_toxin_vec[y, x, k]))
                    vec_accum_buf[y, x, k] -= vf
                    vec_accum_buf[y, x + 1, k] += vf
            elif flux < 0.0:
                af = -flux
                cap = 0.20 * eb
                if af > cap:
                    af = cap
                delta_buf[y, x] += af
                delta_buf[y, x + 1] -= af
                for k in range(4):
                    vf = np.float32(af * float(chem_toxin_vec[y, x + 1, k]))
                    vec_accum_buf[y, x, k] += vf
                    vec_accum_buf[y, x + 1, k] -= vf

    # Vertical conservative fluxes
    for y in range(H - 1):
        for x in range(W):
            ea = float(chem_toxin_energy[y, x])
            eb = float(chem_toxin_energy[y + 1, x])
            if ea <= 0.0 and eb <= 0.0:
                continue
            flux = (ea - eb) * d_eff
            if flux > 0.0:
                cap = 0.20 * ea
                if flux > cap:
                    flux = cap
                delta_buf[y, x] -= flux
                delta_buf[y + 1, x] += flux
                for k in range(4):
                    vf = np.float32(flux * float(chem_toxin_vec[y, x, k]))
                    vec_accum_buf[y, x, k] -= vf
                    vec_accum_buf[y + 1, x, k] += vf
            elif flux < 0.0:
                af = -flux
                cap = 0.20 * eb
                if af > cap:
                    af = cap
                delta_buf[y, x] += af
                delta_buf[y + 1, x] -= af
                for k in range(4):
                    vf = np.float32(af * float(chem_toxin_vec[y + 1, x, k]))
                    vec_accum_buf[y, x, k] += vf
                    vec_accum_buf[y + 1, x, k] -= vf

    # Apply conserved energy deltas and re-normalize S^3 chemical signatures
    for y in range(H):
        for x in range(W):
            d = float(delta_buf[y, x])
            if d == 0.0:
                continue
            ne = float(chem_toxin_energy[y, x]) + d
            if ne <= 0.0:
                chem_toxin_energy[y, x] = 0.0
                chem_toxin_vec[y, x, 0] = np.float32(0.0)
                chem_toxin_vec[y, x, 1] = np.float32(0.0)
                chem_toxin_vec[y, x, 2] = np.float32(0.0)
                chem_toxin_vec[y, x, 3] = np.float32(0.0)
            else:
                chem_toxin_energy[y, x] = ne
                v0 = float(vec_accum_buf[y, x, 0])
                v1 = float(vec_accum_buf[y, x, 1])
                v2 = float(vec_accum_buf[y, x, 2])
                v3 = float(vec_accum_buf[y, x, 3])
                nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
                if nrm > 1e-9:
                    inv = 1.0 / nrm
                    chem_toxin_vec[y, x, 0] = np.float32(v0 * inv)
                    chem_toxin_vec[y, x, 1] = np.float32(v1 * inv)
                    chem_toxin_vec[y, x, 2] = np.float32(v2 * inv)
                    chem_toxin_vec[y, x, 3] = np.float32(v3 * inv)


@njit(nogil=True, fastmath=True, cache=True)
def step_pheromone_channel_numba(
    grid: np.ndarray,
    scratch: np.ndarray,
    diffusion_d: float,
    decay_mult: float,
    p_max: float,
) -> float:
    """Diffuse and decay one ``float32[H, W]`` pheromone channel with Neumann boundaries.

    Returns the post-step maximum concentration so silent channels can be skipped in O(1).
    """
    H, W = grid.shape
    d = diffusion_d
    if d < 0.0:
        d = 0.0
    elif d > 0.24:
        d = 0.24
    c_self = 1.0 - 4.0 * d
    max_val = 0.0

    for y in range(H):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y < H - 1 else H - 1
        for x in range(W):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x < W - 1 else W - 1
            val = (
                c_self * float(grid[y, x])
                + d * (float(grid[y, xm]) + float(grid[y, xp]) + float(grid[ym, x]) + float(grid[yp, x]))
            ) * decay_mult
            if val < 1e-6:
                val = 0.0
            elif val > p_max:
                val = p_max
            scratch[y, x] = np.float32(val)
            if val > max_val:
                max_val = val

    for y in range(H):
        for x in range(W):
            grid[y, x] = scratch[y, x]
    return max_val


@njit(inline="always")
def _mycelial_affinity_numba(m_val: float, s_val: float, det_val: float) -> float:
    """Compute tile mycelial affinity from moisture, swamp mask, and capped detritus."""
    d_cap = det_val if det_val < 2.0 else 2.0
    return m_val + 0.85 * s_val + 0.25 * d_cap


@njit(inline="always")
def _mycelial_pair_flux_numba(
    det_a: float,
    det_b: float,
    k_a: float,
    k_b: float,
    a_a: float,
    a_b: float,
    D_myc: float,
) -> float:
    """Signed conservative detritus flux from tile A to tile B (positive: A -> B, negative: B -> A)."""
    if a_b > a_a + 1e-4 and det_a > 0.0:
        avail = 0.20 * det_a
        room = (1.8 * k_b - det_b) * 0.25
        if room <= 0.0:
            return 0.0
        flux = D_myc * (a_b - a_a) * det_a
        if avail < flux:
            flux = avail
        if room < flux:
            flux = room
        return flux if flux > 0.0 else 0.0
    if a_a > a_b + 1e-4 and det_b > 0.0:
        avail = 0.20 * det_b
        room = (1.8 * k_a - det_a) * 0.25
        if room <= 0.0:
            return 0.0
        flux = D_myc * (a_a - a_b) * det_b
        if avail < flux:
            flux = avail
        if room < flux:
            flux = room
        return -(flux if flux > 0.0 else 0.0)
    return 0.0


@njit(nogil=True, cache=True)
def step_mycelial_aggregation_numba(
    detritus: np.ndarray,
    moisture: np.ndarray,
    swamp_mask: np.ndarray,
    K: np.ndarray,
    delta_buf: np.ndarray,
    D_myc: float,
) -> None:
    """Conservative mycelial detritus aggregation toward high-affinity (moist/swamp/detritus) tiles."""
    H, W = detritus.shape
    delta_buf.fill(0.0)
    if D_myc <= 0.0:
        return

    for y in range(H):
        for x in range(W - 1):
            det_l = float(detritus[y, x])
            det_r = float(detritus[y, x + 1])
            a_l = _mycelial_affinity_numba(float(moisture[y, x]), float(swamp_mask[y, x]), det_l)
            a_r = _mycelial_affinity_numba(float(moisture[y, x + 1]), float(swamp_mask[y, x + 1]), det_r)
            flux = _mycelial_pair_flux_numba(
                det_l, det_r, float(K[y, x]), float(K[y, x + 1]), a_l, a_r, D_myc
            )
            if flux != 0.0:
                delta_buf[y, x] -= flux
                delta_buf[y, x + 1] += flux

    for y in range(H - 1):
        for x in range(W):
            det_t = float(detritus[y, x])
            det_b = float(detritus[y + 1, x])
            a_t = _mycelial_affinity_numba(float(moisture[y, x]), float(swamp_mask[y, x]), det_t)
            a_b = _mycelial_affinity_numba(float(moisture[y + 1, x]), float(swamp_mask[y + 1, x]), det_b)
            flux = _mycelial_pair_flux_numba(
                det_t, det_b, float(K[y, x]), float(K[y + 1, x]), a_t, a_b, D_myc
            )
            if flux != 0.0:
                delta_buf[y, x] -= flux
                delta_buf[y + 1, x] += flux

    for y in range(H):
        for x in range(W):
            detritus[y, x] += delta_buf[y, x]


# ---------------------------------------------------------------------------
# Multiscale Perception & Gradient Rebuild Kernels (Strided Every 4 Ticks)
# ---------------------------------------------------------------------------

@njit(nogil=True, fastmath=True, cache=True)
def update_perception_field_numba(
    nutrients: np.ndarray,
    tile_fruit_counts: np.ndarray,
    E_fruit: float,
    temp_buf: np.ndarray,
    P_out: np.ndarray,
    grad_x_out: np.ndarray,
    grad_y_out: np.ndarray,
    tile_size: float,
) -> None:
    """5x5 separable blur over ``(nutrients + 0.5 * fruits_energy)`` & central-difference gradients."""
    H, W = nutrients.shape

    for y in range(H):
        for x in range(W):
            P_out[y, x] = nutrients[y, x] + 0.5 * (tile_fruit_counts[y, x] * E_fruit)

    inv_9 = 1.0 / 9.0
    for y in range(H):
        for x in range(W):
            xm2 = x - 2 if x >= 2 else 0
            xm1 = x - 1 if x >= 1 else 0
            xp1 = x + 1 if x + 1 < W else W - 1
            xp2 = x + 2 if x + 2 < W else W - 1
            val = (
                P_out[y, xm2]
                + 2.0 * P_out[y, xm1]
                + 3.0 * P_out[y, x]
                + 2.0 * P_out[y, xp1]
                + P_out[y, xp2]
            )
            temp_buf[y, x] = val * inv_9

    for y in range(H):
        ym2 = y - 2 if y >= 2 else 0
        ym1 = y - 1 if y >= 1 else 0
        yp1 = y + 1 if y + 1 < H else H - 1
        yp2 = y + 2 if y + 2 < H else H - 1
        for x in range(W):
            val = (
                temp_buf[ym2, x]
                + 2.0 * temp_buf[ym1, x]
                + 3.0 * temp_buf[y, x]
                + 2.0 * temp_buf[yp1, x]
                + temp_buf[yp2, x]
            )
            P_out[y, x] = val * inv_9

    inv_2ts = 1.0 / (2.0 * tile_size)
    inv_1ts = 1.0 / tile_size
    for y in range(H):
        y_prev = y - 1 if y > 0 else 0
        y_next = y + 1 if y < H - 1 else H - 1
        scale_y = inv_2ts if (0 < y < H - 1) else inv_1ts
        for x in range(W):
            x_prev = x - 1 if x > 0 else 0
            x_next = x + 1 if x < W - 1 else W - 1
            scale_x = inv_2ts if (0 < x < W - 1) else inv_1ts
            grad_x_out[y, x] = (P_out[y, x_next] - P_out[y, x_prev]) * scale_x
            grad_y_out[y, x] = (P_out[y_next, x] - P_out[y_prev, x]) * scale_y


@njit(nogil=True, fastmath=True, cache=True)
def update_detritus_perception_numba(
    detritus: np.ndarray,
    temp_buf: np.ndarray,
    det_field: np.ndarray,
    grad_x_out: np.ndarray,
    grad_y_out: np.ndarray,
    tile_size: float,
) -> None:
    """5x5 separable Gaussian-like smoothing on detritus and central-difference gradients."""
    H, W = detritus.shape
    inv_16 = 1.0 / 16.0

    for y in range(H):
        for x in range(W):
            xm2 = x - 2 if x >= 2 else 0
            xm1 = x - 1 if x >= 1 else 0
            xp1 = x + 1 if x + 1 < W else W - 1
            xp2 = x + 2 if x + 2 < W else W - 1
            val = (
                detritus[y, xm2]
                + 4.0 * detritus[y, xm1]
                + 6.0 * detritus[y, x]
                + 4.0 * detritus[y, xp1]
                + detritus[y, xp2]
            )
            temp_buf[y, x] = val * inv_16

    for y in range(H):
        ym2 = y - 2 if y >= 2 else 0
        ym1 = y - 1 if y >= 1 else 0
        yp1 = y + 1 if y + 1 < H else H - 1
        yp2 = y + 2 if y + 2 < H else H - 1
        for x in range(W):
            val = (
                temp_buf[ym2, x]
                + 4.0 * temp_buf[ym1, x]
                + 6.0 * temp_buf[y, x]
                + 4.0 * temp_buf[yp1, x]
                + temp_buf[yp2, x]
            )
            det_field[y, x] = val * inv_16

    inv_2ts = 1.0 / (2.0 * tile_size)
    inv_1ts = 1.0 / tile_size
    for y in range(H):
        y_prev = y - 1 if y > 0 else 0
        y_next = y + 1 if y < H - 1 else H - 1
        scale_y = inv_2ts if (0 < y < H - 1) else inv_1ts
        for x in range(W):
            x_prev = x - 1 if x > 0 else 0
            x_next = x + 1 if x < W - 1 else W - 1
            scale_x = inv_2ts if (0 < x < W - 1) else inv_1ts
            grad_x_out[y, x] = (det_field[y, x_next] - det_field[y, x_prev]) * scale_x
            grad_y_out[y, x] = (det_field[y_next, x] - det_field[y_prev, x]) * scale_y


@njit(nogil=True, fastmath=True, cache=True)
def update_mineral_perception_numba(
    mineral_inorg: np.ndarray,
    temp_buf: np.ndarray,
    min_field: np.ndarray,
    grad_x_out: np.ndarray,
    grad_y_out: np.ndarray,
    tile_size: float,
) -> None:
    """5x5 separable Gaussian smoothing on ``mineral_inorg`` & central-difference ``grad M``."""
    H, W = mineral_inorg.shape
    inv_16 = 1.0 / 16.0

    for y in range(H):
        for x in range(W):
            xm2 = x - 2 if x >= 2 else 0
            xm1 = x - 1 if x >= 1 else 0
            xp1 = x + 1 if x + 1 < W else W - 1
            xp2 = x + 2 if x + 2 < W else W - 1
            val = (
                mineral_inorg[y, xm2]
                + 4.0 * mineral_inorg[y, xm1]
                + 6.0 * mineral_inorg[y, x]
                + 4.0 * mineral_inorg[y, xp1]
                + mineral_inorg[y, xp2]
            )
            temp_buf[y, x] = val * inv_16

    for y in range(H):
        ym2 = y - 2 if y >= 2 else 0
        ym1 = y - 1 if y >= 1 else 0
        yp1 = y + 1 if y + 1 < H else H - 1
        yp2 = y + 2 if y + 2 < H else H - 1
        for x in range(W):
            val = (
                temp_buf[ym2, x]
                + 4.0 * temp_buf[ym1, x]
                + 6.0 * temp_buf[y, x]
                + 4.0 * temp_buf[yp1, x]
                + temp_buf[yp2, x]
            )
            min_field[y, x] = val * inv_16

    inv_2ts = 1.0 / (2.0 * tile_size)
    inv_1ts = 1.0 / tile_size
    for y in range(H):
        y_prev = y - 1 if y > 0 else 0
        y_next = y + 1 if y < H - 1 else H - 1
        scale_y = inv_2ts if (0 < y < H - 1) else inv_1ts
        for x in range(W):
            x_prev = x - 1 if x > 0 else 0
            x_next = x + 1 if x < W - 1 else W - 1
            scale_x = inv_2ts if (0 < x < W - 1) else inv_1ts
            grad_x_out[y, x] = (min_field[y, x_next] - min_field[y, x_prev]) * scale_x
            grad_y_out[y, x] = (min_field[y_next, x] - min_field[y_prev, x]) * scale_y


@njit(nogil=True, fastmath=True, cache=True)
def update_pheromone_gradients_numba(
    pheromones: np.ndarray,
    tile_size: float,
    grad_x_out: np.ndarray,
    grad_y_out: np.ndarray,
) -> None:
    """Compute smooth priority-softmax pheromone gradient ``grad P`` (``Ch0 > Ch1 > Ch2``).

    Eliminates ``argmax`` discontinuity jitter (Spec §4.1 Ch 43-44): active channels blend smoothly
    via ``a_c = s_c * exp(3.0 * s_c + prio_c)`` with ``prio = (1.0, 0.5, 0.0)`` where ``s_c`` is
    the local neighborhood presence of channel ``c``.
    """
    H = pheromones.shape[1]
    W = pheromones.shape[2]
    inv_2ts = 1.0 / (2.0 * tile_size)
    inv_1ts = 1.0 / tile_size

    for y in range(H):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y < H - 1 else H - 1
        scale_y = inv_2ts if (0 < y < H - 1) else inv_1ts
        for x in range(W):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x < W - 1 else W - 1
            scale_x = inv_2ts if (0 < x < W - 1) else inv_1ts

            p0 = float(pheromones[0, y, x])
            p0_l = float(pheromones[0, y, xm])
            p0_r = float(pheromones[0, y, xp])
            p0_u = float(pheromones[0, ym, x])
            p0_d = float(pheromones[0, yp, x])

            p1 = float(pheromones[1, y, x])
            p1_l = float(pheromones[1, y, xm])
            p1_r = float(pheromones[1, y, xp])
            p1_u = float(pheromones[1, ym, x])
            p1_d = float(pheromones[1, yp, x])

            p2 = float(pheromones[2, y, x])
            p2_l = float(pheromones[2, y, xm])
            p2_r = float(pheromones[2, y, xp])
            p2_u = float(pheromones[2, ym, x])
            p2_d = float(pheromones[2, yp, x])

            s0 = 0.5 * p0 + 0.125 * (p0_l + p0_r + p0_u + p0_d)
            s1 = 0.5 * p1 + 0.125 * (p1_l + p1_r + p1_u + p1_d)
            s2 = 0.5 * p2 + 0.125 * (p2_l + p2_r + p2_u + p2_d)

            if s0 <= 1e-7 and s1 <= 1e-7 and s2 <= 1e-7:
                grad_x_out[y, x] = np.float32(0.0)
                grad_y_out[y, x] = np.float32(0.0)
                continue

            # Shift logits by max for overflow-safe softmax weighting
            l0 = 3.0 * s0 + 1.0
            l1 = 3.0 * s1 + 0.5
            l2 = 3.0 * s2
            lmax = l0 if l0 >= l1 else l1
            if l2 > lmax:
                lmax = l2

            a0 = s0 * math.exp(l0 - lmax) if s0 > 1e-7 else 0.0
            a1 = s1 * math.exp(l1 - lmax) if s1 > 1e-7 else 0.0
            a2 = s2 * math.exp(l2 - lmax) if s2 > 1e-7 else 0.0
            denom = a0 + a1 + a2
            if denom <= 1e-12:
                grad_x_out[y, x] = np.float32(0.0)
                grad_y_out[y, x] = np.float32(0.0)
                continue

            inv_d = 1.0 / denom
            w0 = a0 * inv_d
            w1 = a1 * inv_d
            w2 = a2 * inv_d

            gx = (
                w0 * (p0_r - p0_l)
                + w1 * (p1_r - p1_l)
                + w2 * (p2_r - p2_l)
            ) * scale_x
            gy = (
                w0 * (p0_d - p0_u)
                + w1 * (p1_d - p1_u)
                + w2 * (p2_d - p2_u)
            ) * scale_y
            grad_x_out[y, x] = np.float32(gx)
            grad_y_out[y, x] = np.float32(gy)


# ---------------------------------------------------------------------------
# Vectorized Bilinear Sensory Samplers (With n < 128 Serial Guard)
# ---------------------------------------------------------------------------

@njit(inline="always")
def _bilinear_coords(
    x: float, y: float, inv_ts: float, H: int, W: int
) -> Tuple[int, int, int, int, float, float, float, float]:
    max_gx = float(W - 1) - 1e-3 if W > 1 else 0.0
    max_gy = float(H - 1) - 1e-3 if H > 1 else 0.0
    gx = x * inv_ts - 0.5
    gy = y * inv_ts - 0.5
    if gx < 0.0:
        gx = 0.0
    elif gx > max_gx:
        gx = max_gx
    if gy < 0.0:
        gy = 0.0
    elif gy > max_gy:
        gy = max_gy
    x0 = int(gx)
    y0 = int(gy)
    x1 = x0 + 1 if x0 < W - 1 else x0
    y1 = y0 + 1 if y0 < H - 1 else y0
    tx = gx - x0
    ty = gy - y0
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    return x0, y0, x1, y1, w00, w10, w01, w11


@njit(nogil=True, fastmath=True, cache=True)
def _sample_soil_sensory_serial(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    P: np.ndarray, K: np.ndarray, grad_x: np.ndarray, grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool,
    out_dx: np.ndarray, out_dy: np.ndarray, out_fert: np.ndarray,
) -> None:
    n = len(xs)
    H, W = P.shape
    inv_ts = 1.0 / tile_size
    for i in range(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        gx_i = w00 * grad_x[y0, x0] + w10 * grad_x[y0, x1] + w01 * grad_x[y1, x0] + w11 * grad_x[y1, x1]
        gy_i = w00 * grad_y[y0, x0] + w10 * grad_y[y0, x1] + w01 * grad_y[y1, x0] + w11 * grad_y[y1, x1]
        p_i = w00 * P[y0, x0] + w10 * P[y0, x1] + w01 * P[y1, x0] + w11 * P[y1, x1]
        k_i = w00 * K[y0, x0] + w10 * K[y0, x1] + w01 * K[y1, x0] + w11 * K[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        out_dx[i] = math.tanh(gain * edx)
        out_dy[i] = math.tanh(gain * edy)
        cap_safe = k_i if k_i > 0.1 else 0.1
        fert = p_i / cap_safe
        out_fert[i] = 0.0 if fert < 0.0 else (1.0 if fert > 1.0 else fert)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _sample_soil_sensory_parallel(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    P: np.ndarray, K: np.ndarray, grad_x: np.ndarray, grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool,
    out_dx: np.ndarray, out_dy: np.ndarray, out_fert: np.ndarray,
) -> None:
    n = len(xs)
    H, W = P.shape
    inv_ts = 1.0 / tile_size
    for i in prange(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        gx_i = w00 * grad_x[y0, x0] + w10 * grad_x[y0, x1] + w01 * grad_x[y1, x0] + w11 * grad_x[y1, x1]
        gy_i = w00 * grad_y[y0, x0] + w10 * grad_y[y0, x1] + w01 * grad_y[y1, x0] + w11 * grad_y[y1, x1]
        p_i = w00 * P[y0, x0] + w10 * P[y0, x1] + w01 * P[y1, x0] + w11 * P[y1, x1]
        k_i = w00 * K[y0, x0] + w10 * K[y0, x1] + w01 * K[y1, x0] + w11 * K[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        out_dx[i] = math.tanh(gain * edx)
        out_dy[i] = math.tanh(gain * edy)
        cap_safe = k_i if k_i > 0.1 else 0.1
        fert = p_i / cap_safe
        out_fert[i] = 0.0 if fert < 0.0 else (1.0 if fert > 1.0 else fert)


def sample_soil_sensory_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    P: np.ndarray,
    K: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    tile_size: float,
    gain: float,
    egocentric: bool,
    out_dx: np.ndarray,
    out_dy: np.ndarray,
    out_fert: np.ndarray,
) -> None:
    """Bilinearly interpolate smoothed perception gradient and relative fertility (``n < 128`` serial guard)."""
    if len(xs) < 128:
        _sample_soil_sensory_serial(
            xs, ys, headings, P, K, grad_x, grad_y, tile_size, gain, egocentric, out_dx, out_dy, out_fert
        )
    else:
        _sample_soil_sensory_parallel(
            xs, ys, headings, P, K, grad_x, grad_y, tile_size, gain, egocentric, out_dx, out_dy, out_fert
        )


@njit(nogil=True, fastmath=True, cache=True)
def _sample_detritus_sensory_serial(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    nutrients: np.ndarray, humus: np.ndarray, detritus: np.ndarray, K: np.ndarray,
    det_grad_x: np.ndarray, det_grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool,
    out_dx: np.ndarray, out_dy: np.ndarray, out_foul_bal: np.ndarray,
) -> None:
    n = len(xs)
    H, W = K.shape
    inv_ts = 1.0 / tile_size
    for i in range(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        gx_i = w00 * det_grad_x[y0, x0] + w10 * det_grad_x[y0, x1] + w01 * det_grad_x[y1, x0] + w11 * det_grad_x[y1, x1]
        gy_i = w00 * det_grad_y[y0, x0] + w10 * det_grad_y[y0, x1] + w01 * det_grad_y[y1, x0] + w11 * det_grad_y[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        out_dx[i] = math.tanh(gain * edx)
        out_dy[i] = math.tanh(gain * edy)
        cx = int(xs[i] * inv_ts)
        cy = int(ys[i] * inv_ts)
        cx = 0 if cx < 0 else (W - 1 if cx >= W else cx)
        cy = 0 if cy < 0 else (H - 1 if cy >= H else cy)
        k_val = float(K[cy, cx])
        k_safe = k_val if k_val > 0.2 else 0.2
        bal = ((float(nutrients[cy, cx]) + 1.5 * float(humus[cy, cx])) - 1.6 * float(detritus[cy, cx])) / k_safe
        out_foul_bal[i] = math.tanh(bal)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _sample_detritus_sensory_parallel(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray,
    nutrients: np.ndarray, humus: np.ndarray, detritus: np.ndarray, K: np.ndarray,
    det_grad_x: np.ndarray, det_grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool,
    out_dx: np.ndarray, out_dy: np.ndarray, out_foul_bal: np.ndarray,
) -> None:
    n = len(xs)
    H, W = K.shape
    inv_ts = 1.0 / tile_size
    for i in prange(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        gx_i = w00 * det_grad_x[y0, x0] + w10 * det_grad_x[y0, x1] + w01 * det_grad_x[y1, x0] + w11 * det_grad_x[y1, x1]
        gy_i = w00 * det_grad_y[y0, x0] + w10 * det_grad_y[y0, x1] + w01 * det_grad_y[y1, x0] + w11 * det_grad_y[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        out_dx[i] = math.tanh(gain * edx)
        out_dy[i] = math.tanh(gain * edy)
        cx = int(xs[i] * inv_ts)
        cy = int(ys[i] * inv_ts)
        cx = 0 if cx < 0 else (W - 1 if cx >= W else cx)
        cy = 0 if cy < 0 else (H - 1 if cy >= H else cy)
        k_val = float(K[cy, cx])
        k_safe = k_val if k_val > 0.2 else 0.2
        bal = ((float(nutrients[cy, cx]) + 1.5 * float(humus[cy, cx])) - 1.6 * float(detritus[cy, cx])) / k_safe
        out_foul_bal[i] = math.tanh(bal)


def sample_detritus_sensory_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    K: np.ndarray,
    det_grad_x: np.ndarray,
    det_grad_y: np.ndarray,
    tile_size: float,
    gain: float,
    egocentric: bool,
    out_dx: np.ndarray,
    out_dy: np.ndarray,
    out_foul_bal: np.ndarray,
) -> None:
    """Bilinear detritus chemotaxis vector + local humus/fouling balance (``n < 128`` serial guard)."""
    if len(xs) < 128:
        _sample_detritus_sensory_serial(
            xs, ys, headings, nutrients, humus, detritus, K, det_grad_x, det_grad_y,
            tile_size, gain, egocentric, out_dx, out_dy, out_foul_bal,
        )
    else:
        _sample_detritus_sensory_parallel(
            xs, ys, headings, nutrients, humus, detritus, K, det_grad_x, det_grad_y,
            tile_size, gain, egocentric, out_dx, out_dy, out_foul_bal,
        )


@njit(nogil=True, fastmath=True, cache=True)
def _sample_mineral_sensory_serial(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray, chemo_gains: np.ndarray,
    mineral_inorg: np.ndarray, min_grad_x: np.ndarray, min_grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool, has_chemo: bool,
    out_dx: np.ndarray, out_dy: np.ndarray, out_local_m: np.ndarray,
) -> None:
    n = len(xs)
    H, W = mineral_inorg.shape
    inv_ts = 1.0 / tile_size
    for i in range(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        gx_i = w00 * min_grad_x[y0, x0] + w10 * min_grad_x[y0, x1] + w01 * min_grad_x[y1, x0] + w11 * min_grad_x[y1, x1]
        gy_i = w00 * min_grad_y[y0, x0] + w10 * min_grad_y[y0, x1] + w01 * min_grad_y[y1, x0] + w11 * min_grad_y[y1, x1]
        m_i = w00 * mineral_inorg[y0, x0] + w10 * mineral_inorg[y0, x1] + w01 * mineral_inorg[y1, x0] + w11 * mineral_inorg[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        cg = float(chemo_gains[i]) if has_chemo else 1.0
        out_dx[i] = math.tanh(gain * cg * edx)
        out_dy[i] = math.tanh(gain * cg * edy)
        out_local_m[i] = m_i


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _sample_mineral_sensory_parallel(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray, chemo_gains: np.ndarray,
    mineral_inorg: np.ndarray, min_grad_x: np.ndarray, min_grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool, has_chemo: bool,
    out_dx: np.ndarray, out_dy: np.ndarray, out_local_m: np.ndarray,
) -> None:
    n = len(xs)
    H, W = mineral_inorg.shape
    inv_ts = 1.0 / tile_size
    for i in prange(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        gx_i = w00 * min_grad_x[y0, x0] + w10 * min_grad_x[y0, x1] + w01 * min_grad_x[y1, x0] + w11 * min_grad_x[y1, x1]
        gy_i = w00 * min_grad_y[y0, x0] + w10 * min_grad_y[y0, x1] + w01 * min_grad_y[y1, x0] + w11 * min_grad_y[y1, x1]
        m_i = w00 * mineral_inorg[y0, x0] + w10 * mineral_inorg[y0, x1] + w01 * mineral_inorg[y1, x0] + w11 * mineral_inorg[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        cg = float(chemo_gains[i]) if has_chemo else 1.0
        out_dx[i] = math.tanh(gain * cg * edx)
        out_dy[i] = math.tanh(gain * cg * edy)
        out_local_m[i] = m_i


def sample_mineral_sensory_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    mineral_inorg: np.ndarray,
    min_grad_x: np.ndarray,
    min_grad_y: np.ndarray,
    tile_size: float,
    gain: float,
    egocentric: bool,
    out_dx: np.ndarray,
    out_dy: np.ndarray,
    out_local_m: np.ndarray,
    chemo_gains: Optional[np.ndarray] = None,
) -> None:
    """Bilinear sampler for egocentric ``grad M`` (Ch 33-34) & local inorganic mineral (``n < 128`` guard)."""
    has_c = chemo_gains is not None and len(chemo_gains) >= len(xs)
    cg_arr = chemo_gains if has_c else np.empty(1, dtype=np.float32)
    if len(xs) < 128:
        _sample_mineral_sensory_serial(
            xs, ys, headings, cg_arr, mineral_inorg, min_grad_x, min_grad_y,
            tile_size, gain, egocentric, has_c, out_dx, out_dy, out_local_m,
        )
    else:
        _sample_mineral_sensory_parallel(
            xs, ys, headings, cg_arr, mineral_inorg, min_grad_x, min_grad_y,
            tile_size, gain, egocentric, has_c, out_dx, out_dy, out_local_m,
        )


@njit(nogil=True, fastmath=True, cache=True)
def _sample_pheromone_sensory_serial(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray, chemo_gains: np.ndarray,
    pheromones: np.ndarray, pher_grad_x: np.ndarray, pher_grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool, has_chemo: bool,
    out_ch0: np.ndarray, out_ch1: np.ndarray, out_ch2: np.ndarray,
    out_dx: np.ndarray, out_dy: np.ndarray,
) -> None:
    n = len(xs)
    H = pheromones.shape[1]
    W = pheromones.shape[2]
    inv_ts = 1.0 / tile_size
    for i in range(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        p0 = w00 * pheromones[0, y0, x0] + w10 * pheromones[0, y0, x1] + w01 * pheromones[0, y1, x0] + w11 * pheromones[0, y1, x1]
        p1 = w00 * pheromones[1, y0, x0] + w10 * pheromones[1, y0, x1] + w01 * pheromones[1, y1, x0] + w11 * pheromones[1, y1, x1]
        p2 = w00 * pheromones[2, y0, x0] + w10 * pheromones[2, y0, x1] + w01 * pheromones[2, y1, x0] + w11 * pheromones[2, y1, x1]
        gx_i = w00 * pher_grad_x[y0, x0] + w10 * pher_grad_x[y0, x1] + w01 * pher_grad_x[y1, x0] + w11 * pher_grad_x[y1, x1]
        gy_i = w00 * pher_grad_y[y0, x0] + w10 * pher_grad_y[y0, x1] + w01 * pher_grad_y[y1, x0] + w11 * pher_grad_y[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        cg = float(chemo_gains[i]) if has_chemo else 1.0
        v0 = math.tanh(p0 * 2.0) * cg
        v1 = math.tanh(p1 * 2.0) * cg
        v2 = math.tanh(p2 * 2.0) * cg
        out_ch0[i] = 1.0 if v0 > 1.0 else (0.0 if v0 < 0.0 else v0)
        out_ch1[i] = 1.0 if v1 > 1.0 else (0.0 if v1 < 0.0 else v1)
        out_ch2[i] = 1.0 if v2 > 1.0 else (0.0 if v2 < 0.0 else v2)
        out_dx[i] = math.tanh(gain * cg * edx)
        out_dy[i] = math.tanh(gain * cg * edy)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _sample_pheromone_sensory_parallel(
    xs: np.ndarray, ys: np.ndarray, headings: np.ndarray, chemo_gains: np.ndarray,
    pheromones: np.ndarray, pher_grad_x: np.ndarray, pher_grad_y: np.ndarray,
    tile_size: float, gain: float, egocentric: bool, has_chemo: bool,
    out_ch0: np.ndarray, out_ch1: np.ndarray, out_ch2: np.ndarray,
    out_dx: np.ndarray, out_dy: np.ndarray,
) -> None:
    n = len(xs)
    H = pheromones.shape[1]
    W = pheromones.shape[2]
    inv_ts = 1.0 / tile_size
    for i in prange(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        p0 = w00 * pheromones[0, y0, x0] + w10 * pheromones[0, y0, x1] + w01 * pheromones[0, y1, x0] + w11 * pheromones[0, y1, x1]
        p1 = w00 * pheromones[1, y0, x0] + w10 * pheromones[1, y0, x1] + w01 * pheromones[1, y1, x0] + w11 * pheromones[1, y1, x1]
        p2 = w00 * pheromones[2, y0, x0] + w10 * pheromones[2, y0, x1] + w01 * pheromones[2, y1, x0] + w11 * pheromones[2, y1, x1]
        gx_i = w00 * pher_grad_x[y0, x0] + w10 * pher_grad_x[y0, x1] + w01 * pher_grad_x[y1, x0] + w11 * pher_grad_x[y1, x1]
        gy_i = w00 * pher_grad_y[y0, x0] + w10 * pher_grad_y[y0, x1] + w01 * pher_grad_y[y1, x0] + w11 * pher_grad_y[y1, x1]
        if egocentric:
            th = float(headings[i])
            c_th = math.cos(th)
            s_th = math.sin(th)
            edx = c_th * gx_i + s_th * gy_i
            edy = -s_th * gx_i + c_th * gy_i
        else:
            edx = gx_i
            edy = gy_i
        cg = float(chemo_gains[i]) if has_chemo else 1.0
        v0 = math.tanh(p0 * 2.0) * cg
        v1 = math.tanh(p1 * 2.0) * cg
        v2 = math.tanh(p2 * 2.0) * cg
        out_ch0[i] = 1.0 if v0 > 1.0 else (0.0 if v0 < 0.0 else v0)
        out_ch1[i] = 1.0 if v1 > 1.0 else (0.0 if v1 < 0.0 else v1)
        out_ch2[i] = 1.0 if v2 > 1.0 else (0.0 if v2 < 0.0 else v2)
        out_dx[i] = math.tanh(gain * cg * edx)
        out_dy[i] = math.tanh(gain * cg * edy)


def sample_pheromone_sensory_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    headings: np.ndarray,
    pheromones: np.ndarray,
    pher_grad_x: np.ndarray,
    pher_grad_y: np.ndarray,
    tile_size: float,
    gain: float,
    egocentric: bool,
    out_ch0: np.ndarray,
    out_ch1: np.ndarray,
    out_ch2: np.ndarray,
    out_dx: np.ndarray,
    out_dy: np.ndarray,
    chemo_gains: Optional[np.ndarray] = None,
) -> None:
    """Bilinear sampler for 3-channel pheromones (Ch 40-42) and priority-softmax ``grad P`` (Ch 43-44)."""
    has_c = chemo_gains is not None and len(chemo_gains) >= len(xs)
    cg_arr = chemo_gains if has_c else np.empty(1, dtype=np.float32)
    if len(xs) < 128:
        _sample_pheromone_sensory_serial(
            xs, ys, headings, cg_arr, pheromones, pher_grad_x, pher_grad_y,
            tile_size, gain, egocentric, has_c, out_ch0, out_ch1, out_ch2, out_dx, out_dy,
        )
    else:
        _sample_pheromone_sensory_parallel(
            xs, ys, headings, cg_arr, pheromones, pher_grad_x, pher_grad_y,
            tile_size, gain, egocentric, has_c, out_ch0, out_ch1, out_ch2, out_dx, out_dy,
        )


@njit(nogil=True, fastmath=True, cache=True)
def _sample_local_ecological_serial(
    xs: np.ndarray, ys: np.ndarray,
    mineral_inorg: np.ndarray, chem_toxin_energy: np.ndarray,
    shelter_buffer: np.ndarray, jc_fouling: np.ndarray, canopy_biomass: np.ndarray,
    tile_size: float,
    out_mineral: np.ndarray, out_toxin: np.ndarray, out_shelter: np.ndarray,
    out_jc: np.ndarray, out_canopy: np.ndarray,
) -> None:
    n = len(xs)
    H, W = mineral_inorg.shape
    inv_ts = 1.0 / tile_size
    for i in range(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        out_mineral[i] = w00 * mineral_inorg[y0, x0] + w10 * mineral_inorg[y0, x1] + w01 * mineral_inorg[y1, x0] + w11 * mineral_inorg[y1, x1]
        out_toxin[i] = w00 * chem_toxin_energy[y0, x0] + w10 * chem_toxin_energy[y0, x1] + w01 * chem_toxin_energy[y1, x0] + w11 * chem_toxin_energy[y1, x1]
        out_shelter[i] = w00 * shelter_buffer[y0, x0] + w10 * shelter_buffer[y0, x1] + w01 * shelter_buffer[y1, x0] + w11 * shelter_buffer[y1, x1]
        out_jc[i] = w00 * jc_fouling[y0, x0] + w10 * jc_fouling[y0, x1] + w01 * jc_fouling[y1, x0] + w11 * jc_fouling[y1, x1]
        out_canopy[i] = w00 * canopy_biomass[y0, x0] + w10 * canopy_biomass[y0, x1] + w01 * canopy_biomass[y1, x0] + w11 * canopy_biomass[y1, x1]


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _sample_local_ecological_parallel(
    xs: np.ndarray, ys: np.ndarray,
    mineral_inorg: np.ndarray, chem_toxin_energy: np.ndarray,
    shelter_buffer: np.ndarray, jc_fouling: np.ndarray, canopy_biomass: np.ndarray,
    tile_size: float,
    out_mineral: np.ndarray, out_toxin: np.ndarray, out_shelter: np.ndarray,
    out_jc: np.ndarray, out_canopy: np.ndarray,
) -> None:
    n = len(xs)
    H, W = mineral_inorg.shape
    inv_ts = 1.0 / tile_size
    for i in prange(n):
        x0, y0, x1, y1, w00, w10, w01, w11 = _bilinear_coords(float(xs[i]), float(ys[i]), inv_ts, H, W)
        out_mineral[i] = w00 * mineral_inorg[y0, x0] + w10 * mineral_inorg[y0, x1] + w01 * mineral_inorg[y1, x0] + w11 * mineral_inorg[y1, x1]
        out_toxin[i] = w00 * chem_toxin_energy[y0, x0] + w10 * chem_toxin_energy[y0, x1] + w01 * chem_toxin_energy[y1, x0] + w11 * chem_toxin_energy[y1, x1]
        out_shelter[i] = w00 * shelter_buffer[y0, x0] + w10 * shelter_buffer[y0, x1] + w01 * shelter_buffer[y1, x0] + w11 * shelter_buffer[y1, x1]
        out_jc[i] = w00 * jc_fouling[y0, x0] + w10 * jc_fouling[y0, x1] + w01 * jc_fouling[y1, x0] + w11 * jc_fouling[y1, x1]
        out_canopy[i] = w00 * canopy_biomass[y0, x0] + w10 * canopy_biomass[y0, x1] + w01 * canopy_biomass[y1, x0] + w11 * canopy_biomass[y1, x1]


def sample_local_ecological_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    mineral_inorg: np.ndarray,
    chem_toxin_energy: np.ndarray,
    shelter_buffer: np.ndarray,
    jc_fouling: np.ndarray,
    canopy_biomass: np.ndarray,
    tile_size: float,
    out_mineral: np.ndarray,
    out_toxin: np.ndarray,
    out_shelter: np.ndarray,
    out_jc: np.ndarray,
    out_canopy: np.ndarray,
) -> None:
    """Bilinearly sample local ecological fields at ``(xs, ys)`` with ``n < 128`` serial guard."""
    if len(xs) < 128:
        _sample_local_ecological_serial(
            xs, ys, mineral_inorg, chem_toxin_energy, shelter_buffer, jc_fouling, canopy_biomass,
            tile_size, out_mineral, out_toxin, out_shelter, out_jc, out_canopy,
        )
    else:
        _sample_local_ecological_parallel(
            xs, ys, mineral_inorg, chem_toxin_energy, shelter_buffer, jc_fouling, canopy_biomass,
            tile_size, out_mineral, out_toxin, out_shelter, out_jc, out_canopy,
        )


@njit(nogil=True, cache=True)
def scatter_canopy_biomass_numba(
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_energies: np.ndarray,
    food_kinds: np.ndarray,
    n_foods: int,
    tile_size: float,
    out_canopy: np.ndarray,
) -> None:
    """Accumulate standing flora energy (``kind in {0, 1, 2}``) per tile for Scheffer hysteresis."""
    out_canopy.fill(np.float32(0.0))
    H, W = out_canopy.shape
    inv_ts = 1.0 / tile_size
    for i in range(n_foods):
        k = int(food_kinds[i])
        if k == 0 or k == 1 or k == 2:
            c = int(float(food_xs[i]) * inv_ts)
            r = int(float(food_ys[i]) * inv_ts)
            if c < 0:
                c = 0
            elif c >= W:
                c = W - 1
            if r < 0:
                r = 0
            elif r >= H:
                r = H - 1
            out_canopy[r, c] += np.float32(food_energies[i])


@njit(nogil=True, cache=True)
def scatter_canopy_biomass_weighted_numba(
    food_xs: np.ndarray,
    food_ys: np.ndarray,
    food_energies: np.ndarray,
    food_kinds: np.ndarray,
    food_canopy: np.ndarray,
    n_foods: int,
    tile_size: float,
    out_canopy: np.ndarray,
) -> None:
    """Accumulate canopy-trait-weighted flora biomass (neutral 1.0 at default canopy=0.35)."""
    out_canopy.fill(np.float32(0.0))
    H, W = out_canopy.shape
    inv_ts = 1.0 / tile_size
    for i in range(n_foods):
        k = int(food_kinds[i])
        if k == 0 or k == 1 or k == 2:
            c = int(float(food_xs[i]) * inv_ts)
            r = int(float(food_ys[i]) * inv_ts)
            if c < 0:
                c = 0
            elif c >= W:
                c = W - 1
            if r < 0:
                r = 0
            elif r >= H:
                r = H - 1
            can_w = 0.65 + float(food_canopy[i])
            if can_w < 0.25:
                can_w = 0.25
            out_canopy[r, c] += np.float32(float(food_energies[i]) * can_w)


@njit(inline="always")
def _flora_moisture_sprout_mult(m_val: float, climate_moisture: bool) -> float:
    """Moisture multiplier for spontaneous flora sprouting.

    - Under v5 Scheffer climate moisture (``climate_moisture=True``): monotonic moisture-gated
      curve (0.0 below arid desert threshold ``0.10``, rising smoothly to ``1.35`` at ``1.0``)
      so positive vegetation-moisture hysteresis reinforces lush canopy/humus tiles without
      spawning permanently stunted sprouts in arid deserts.
    - Under legacy v4 rotating dipole (``climate_moisture=False``): preserves ``1.30 - 0.60 * m``.
    """
    if climate_moisture:
        if m_val <= 0.10:
            return 0.0
        frac = (m_val - 0.10) / 0.90
        if frac > 1.0:
            frac = 1.0
        return 1.35 * (frac ** 0.65)
    return 1.30 - 0.60 * m_val


# ---------------------------------------------------------------------------
# Sprouting & Display Quantization Kernels (Preserved + Extended)
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def sprout_soil_tiles_numba(
    nutrients: np.ndarray,
    K: np.ndarray,
    tile_fruit_counts: np.ndarray,
    max_fruits_per_tile: int,
    e_fruit: float,
    p_max: float,
    rand_probs: np.ndarray,
    out_row: np.ndarray,
    out_col: np.ndarray,
) -> int:
    """Stochastically sprout new fruits on nutrient-rich tiles; deducts ``e_fruit`` 1:1."""
    if p_max <= 0.0:
        return 0
    H, W = nutrients.shape
    n_min = 1.25 * e_fruit
    cnt = 0

    for y in range(H):
        for x in range(W):
            if tile_fruit_counts[y, x] >= max_fruits_per_tile:
                continue
            nutr = float(nutrients[y, x])
            if nutr <= n_min:
                continue

            denom = float(K[y, x]) - n_min
            if denom < 1e-4:
                denom = 1e-4
            sat = (nutr - n_min) / denom
            if sat > 1.0:
                sat = 1.0
            p_sprout = p_max * sat

            if float(rand_probs[y, x]) < p_sprout:
                nutrients[y, x] = nutr - e_fruit
                tile_fruit_counts[y, x] += 1
                out_row[cnt] = y
                out_col[cnt] = x
                cnt += 1

    return cnt


@njit(nogil=True, cache=True)
def _sprout_flora_tiles_kernel_numba(
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    K: np.ndarray,
    tile_fruit_counts: np.ndarray,
    max_fruits_per_tile: int,
    n_min_ref: float,
    e_deduct: float,
    p_max: float,
    rand_probs: np.ndarray,
    out_row: np.ndarray,
    out_col: np.ndarray,
    moisture: np.ndarray,
    has_moisture: bool,
    climate_moisture: bool = False,
) -> int:
    """Stochastically sprout flora items on nutrient-rich tiles; deducts ``e_deduct`` 1:1."""
    if p_max <= 0.0:
        return 0
    H, W = nutrients.shape
    n_min = 1.25 * n_min_ref
    if n_min < e_deduct:
        n_min = e_deduct
    cnt = 0

    for y in range(H):
        for x in range(W):
            if tile_fruit_counts[y, x] >= max_fruits_per_tile:
                continue
            nutr = float(nutrients[y, x])
            if nutr <= n_min:
                continue

            k_val = float(K[y, x])
            inv_ks = 1.0 / (k_val if k_val > 0.1 else 0.1)
            denom = k_val - n_min
            if denom < 1e-4:
                denom = 1e-4
            sat = (nutr - n_min) / denom
            if sat > 1.0:
                sat = 1.0

            hum_boost = (1.0 + 0.85 * (float(humus[y, x]) * inv_ks)) / (1.0 + 0.75 * (float(detritus[y, x]) * inv_ks))
            p_sprout = p_max * sat * hum_boost
            if has_moisture and p_max < 0.99:
                p_sprout *= _flora_moisture_sprout_mult(float(moisture[y, x]), climate_moisture)
            if p_sprout > 1.0:
                p_sprout = 1.0

            if float(rand_probs[y, x]) < p_sprout:
                nutrients[y, x] = nutr - e_deduct
                tile_fruit_counts[y, x] += 1
                out_row[cnt] = y
                out_col[cnt] = x
                cnt += 1

    return cnt


def sprout_flora_tiles_numba(
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    K: np.ndarray,
    tile_fruit_counts: np.ndarray,
    max_fruits_per_tile: int,
    n_min_ref: float,
    e_deduct: float,
    p_max: float,
    rand_probs: np.ndarray,
    out_row: np.ndarray,
    out_col: np.ndarray,
    moisture: Optional[np.ndarray] = None,
    climate_moisture: bool = False,
) -> int:
    """Wrapper for compiled flora sprouting with optional spatial moisture gradient."""
    has_m = moisture is not None and moisture.shape == nutrients.shape
    return _sprout_flora_tiles_kernel_numba(
        nutrients,
        humus,
        detritus,
        K,
        tile_fruit_counts,
        max_fruits_per_tile,
        n_min_ref,
        e_deduct,
        p_max,
        rand_probs,
        out_row,
        out_col,
        moisture if has_m else _EMPTY_MOISTURE,
        has_m,
        bool(climate_moisture),
    )


@njit(nogil=True, cache=True)
def _sprout_fungi_tiles_kernel_numba(
    detritus: np.ndarray,
    K: np.ndarray,
    swamp_mask: np.ndarray,
    tile_fruit_counts: np.ndarray,
    max_fruits_per_tile: int,
    e_fungus: float,
    p_fungus_max: float,
    is_night: bool,
    rand_probs: np.ndarray,
    out_row: np.ndarray,
    out_col: np.ndarray,
    moisture: np.ndarray,
    has_moisture: bool,
) -> int:
    """Stochastically sprout detritus fungi on foul tiles; deducts ``e_fungus`` 1:1."""
    if p_fungus_max <= 0.0:
        return 0
    H, W = detritus.shape
    min_det = e_fungus if e_fungus > 0.55 else 0.55
    cnt = 0

    for y in range(H):
        for x in range(W):
            if tile_fruit_counts[y, x] >= max_fruits_per_tile:
                continue
            det = float(detritus[y, x])
            m_val = float(moisture[y, x]) if has_moisture else 0.5
            is_swamp = swamp_mask[y, x] > 0
            eff_min_det = (min_det * 1.22) if ((not is_swamp) and has_moisture and m_val < 0.40) else min_det
            if det < eff_min_det:
                continue

            k_val = float(K[y, x])
            k_safe = k_val if k_val > 0.1 else 0.1
            rel = det / (0.35 * k_safe)
            if rel > 1.8:
                rel = 1.8
            prob = p_fungus_max * rel
            if has_moisture:
                prob *= (0.22 + 1.45 * m_val * m_val)
            if is_night:
                prob *= 1.8
            if is_swamp:
                prob *= 2.2
            if prob > 0.65:
                prob = 0.65

            if float(rand_probs[y, x]) < prob:
                detritus[y, x] = det - e_fungus
                tile_fruit_counts[y, x] += 1
                out_row[cnt] = y
                out_col[cnt] = x
                cnt += 1

    return cnt


def sprout_fungi_tiles_numba(
    detritus: np.ndarray,
    K: np.ndarray,
    swamp_mask: np.ndarray,
    tile_fruit_counts: np.ndarray,
    max_fruits_per_tile: int,
    e_fungus: float,
    p_fungus_max: float,
    is_night: bool,
    rand_probs: np.ndarray,
    out_row: np.ndarray,
    out_col: np.ndarray,
    moisture: Optional[np.ndarray] = None,
) -> int:
    """Wrapper for compiled fungus sprouting with optional spatial moisture gradient."""
    has_m = moisture is not None and moisture.shape == detritus.shape
    return _sprout_fungi_tiles_kernel_numba(
        detritus,
        K,
        swamp_mask,
        tile_fruit_counts,
        max_fruits_per_tile,
        e_fungus,
        p_fungus_max,
        is_night,
        rand_probs,
        out_row,
        out_col,
        moisture if has_m else _EMPTY_MOISTURE,
        has_m,
    )


@njit(nogil=True, fastmath=True, cache=True)
def quantize_soil_display_3pool_numba(
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    K: np.ndarray,
    out_n_u8: np.ndarray,
    out_h_u8: np.ndarray,
    out_d_u8: np.ndarray,
) -> None:
    """Quantize soil nutrients, humus, and detritus into preallocated uint8 display buffers."""
    H, W = nutrients.shape
    for y in range(H):
        for x in range(W):
            k_val = float(K[y, x])
            k_safe = k_val if k_val > 0.1 else 0.1
            inv_k = 255.0 / k_safe
            inv_hk = 255.0 / (0.65 * k_safe)
            nv = float(nutrients[y, x]) * inv_k
            hv = float(humus[y, x]) * inv_hk
            dv = float(detritus[y, x]) * inv_k
            out_n_u8[y, x] = np.uint8(0.0 if nv < 0.0 else (255.0 if nv > 255.0 else nv))
            out_h_u8[y, x] = np.uint8(0.0 if hv < 0.0 else (255.0 if hv > 255.0 else hv))
            out_d_u8[y, x] = np.uint8(0.0 if dv < 0.0 else (255.0 if dv > 255.0 else dv))


@njit(nogil=True, fastmath=True, cache=True)
def quantize_soil_display_numba(
    nutrients: np.ndarray,
    detritus: np.ndarray,
    K: np.ndarray,
    out_n_u8: np.ndarray,
    out_d_u8: np.ndarray,
) -> None:
    """Quantize normalized soil nutrients and detritus directly into preallocated uint8 buffers."""
    H, W = nutrients.shape
    for y in range(H):
        for x in range(W):
            k_val = float(K[y, x])
            k_safe = k_val if k_val > 0.1 else 0.1
            inv_k = 255.0 / k_safe
            nv = float(nutrients[y, x]) * inv_k
            dv = float(detritus[y, x]) * inv_k
            out_n_u8[y, x] = np.uint8(0.0 if nv < 0.0 else (255.0 if nv > 255.0 else nv))
            out_d_u8[y, x] = np.uint8(0.0 if dv < 0.0 else (255.0 if dv > 255.0 else dv))


@njit(nogil=True, fastmath=True, cache=True)
def mean_soil_fertility_numba(nutrients: np.ndarray, K: np.ndarray) -> float:
    """Zero-allocation mean nutrient saturation ``nutrients / max(0.1, K)``."""
    H, W = nutrients.shape
    acc = 0.0
    for y in range(H):
        for x in range(W):
            k_val = float(K[y, x])
            k_safe = k_val if k_val > 0.1 else 0.1
            acc += float(nutrients[y, x]) / k_safe
    total = H * W
    return acc / total if total > 0 else 0.0


@njit(inline="always")
def _xorshift64_u01(state: np.uint64) -> Tuple[np.uint64, float]:
    """Fast deterministic xorshift64* PRNG returning (next_state, uniform float in [0, 1))."""
    x = state
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    r = (x * np.uint64(2685821657736338717)) >> np.uint64(11)
    return x, float(r) * (1.0 / 9007199254740992.0)


@njit(nogil=True, cache=True)
def _step_soil_diffusion_fast_numba(
    nutrients: np.ndarray,
    K: np.ndarray,
    inv_K: np.ndarray,
    delta_buf: np.ndarray,
    D_diff: float,
) -> None:
    """Zero-division capacity-weighted 2D diffusion using precomputed ``inv_K = 1/K``."""
    H, W = nutrients.shape
    delta_buf.fill(0.0)
    d_eff = D_diff if D_diff <= 0.24 else 0.24
    if d_eff <= 0.0:
        return

    for y in range(H):
        for x in range(W - 1):
            k_a = float(K[y, x])
            k_b = float(K[y, x + 1])
            if k_a <= 1e-4 or k_b <= 1e-4:
                continue
            n_a = float(nutrients[y, x])
            n_b = float(nutrients[y, x + 1])
            s_a = n_a * float(inv_K[y, x])
            s_b = n_b * float(inv_K[y, x + 1])
            k_min = k_a if k_a < k_b else k_b
            flux = (s_a - s_b) * k_min * d_eff
            if flux > 0.0:
                max_out = 0.22 * n_a
                if flux > max_out:
                    flux = max_out
            elif flux < 0.0:
                max_out = 0.22 * n_b
                if -flux > max_out:
                    flux = -max_out
            delta_buf[y, x] -= flux
            delta_buf[y, x + 1] += flux

    for y in range(H - 1):
        for x in range(W):
            k_a = float(K[y, x])
            k_b = float(K[y + 1, x])
            if k_a <= 1e-4 or k_b <= 1e-4:
                continue
            n_a = float(nutrients[y, x])
            n_b = float(nutrients[y + 1, x])
            s_a = n_a * float(inv_K[y, x])
            s_b = n_b * float(inv_K[y + 1, x])
            k_min = k_a if k_a < k_b else k_b
            flux = (s_a - s_b) * k_min * d_eff
            if flux > 0.0:
                max_out = 0.22 * n_a
                if flux > max_out:
                    flux = max_out
            elif flux < 0.0:
                max_out = 0.22 * n_b
                if -flux > max_out:
                    flux = -max_out
            delta_buf[y, x] -= flux
            delta_buf[y + 1, x] += flux

    for y in range(H):
        for x in range(W):
            n_val = float(nutrients[y, x]) + float(delta_buf[y, x])
            nutrients[y, x] = n_val if n_val >= 0.0 else 0.0


@njit(nogil=True, cache=True)
def _sprout_both_lazy_numba(
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    K: np.ndarray,
    moisture: np.ndarray,
    swamp_mask: np.ndarray,
    tile_fruit_counts: np.ndarray,
    do_flora: bool,
    max_flora_per_tile: int,
    n_min_ref: float,
    e_deduct: float,
    p_flora_max: float,
    do_fungi: bool,
    max_fungi_per_tile: int,
    e_fungus: float,
    p_fungus_max: float,
    is_night: bool,
    rng_seed: np.uint64,
    tile_size: float,
    max_fx: float,
    max_fy: float,
    out_fl_row: np.ndarray,
    out_fl_col: np.ndarray,
    out_fl_x: np.ndarray,
    out_fl_y: np.ndarray,
    out_fg_row: np.ndarray,
    out_fg_col: np.ndarray,
    out_fg_x: np.ndarray,
    out_fg_y: np.ndarray,
    climate_moisture: bool = False,
) -> Tuple[int, int, int]:
    """Single-pass flora + fungus sprouting drawing PRNG only on eligible tiles (exact 1:1 deduction)."""
    H, W = nutrients.shape
    st = rng_seed if rng_seed != np.uint64(0) else np.uint64(0x9E3779B97F4A7C15)
    n_min = 1.25 * n_min_ref
    if n_min < e_deduct:
        n_min = e_deduct
    min_det = e_fungus if e_fungus > 0.55 else 0.55
    fl_cnt = 0
    fg_cnt = 0
    foul_tiles = 0

    for y in range(H):
        y_base = float(y) * tile_size
        for x in range(W):
            tfc = int(tile_fruit_counts[y, x])
            k_val = float(K[y, x])
            inv_ks = 1.0 / (k_val if k_val > 0.1 else 0.1)
            m_val = float(moisture[y, x])
            det = float(detritus[y, x])

            if do_flora and tfc < max_flora_per_tile:
                nutr = float(nutrients[y, x])
                if nutr > n_min:
                    denom = k_val - n_min
                    if denom < 1e-4:
                        denom = 1e-4
                    sat = (nutr - n_min) / denom
                    if sat > 1.0:
                        sat = 1.0
                    hum_boost = (1.0 + 0.85 * (float(humus[y, x]) * inv_ks)) / (1.0 + 0.75 * (det * inv_ks))
                    p_sp = p_flora_max * sat * hum_boost
                    if p_flora_max < 0.99:
                        p_sp *= _flora_moisture_sprout_mult(m_val, climate_moisture)
                    if p_sp > 1.0:
                        p_sp = 1.0
                    st, u = _xorshift64_u01(st)
                    if u < p_sp:
                        nutrients[y, x] = nutr - e_deduct
                        tfc += 1
                        tile_fruit_counts[y, x] = tfc
                        st, jx = _xorshift64_u01(st)
                        st, jy = _xorshift64_u01(st)
                        fx = float(x) * tile_size + (0.15 + 0.70 * jx) * tile_size
                        fy = y_base + (0.15 + 0.70 * jy) * tile_size
                        fx = 15.0 if fx < 15.0 else (max_fx if fx > max_fx else fx)
                        fy = 15.0 if fy < 15.0 else (max_fy if fy > max_fy else fy)
                        out_fl_row[fl_cnt] = y
                        out_fl_col[fl_cnt] = x
                        out_fl_x[fl_cnt] = fx
                        out_fl_y[fl_cnt] = fy
                        fl_cnt += 1

            if do_fungi and tfc < max_fungi_per_tile:
                is_swamp = swamp_mask[y, x] > 0
                eff_min_det = (min_det * 1.22) if ((not is_swamp) and m_val < 0.40) else min_det
                if det >= eff_min_det:
                    rel = det * inv_ks * (1.0 / 0.35)
                    if rel > 1.8:
                        rel = 1.8
                    prob = p_fungus_max * rel * (0.22 + 1.45 * m_val * m_val)
                    if is_night:
                        prob *= 1.8
                    if is_swamp:
                        prob *= 2.2
                    if prob > 0.65:
                        prob = 0.65
                    st, u = _xorshift64_u01(st)
                    if u < prob:
                        det = det - e_fungus
                        detritus[y, x] = det
                        tfc += 1
                        tile_fruit_counts[y, x] = tfc
                        st, jx = _xorshift64_u01(st)
                        st, jy = _xorshift64_u01(st)
                        fx = float(x) * tile_size + (0.15 + 0.70 * jx) * tile_size
                        fy = y_base + (0.15 + 0.70 * jy) * tile_size
                        fx = 15.0 if fx < 15.0 else (max_fx if fx > max_fx else fx)
                        fy = 15.0 if fy < 15.0 else (max_fy if fy > max_fy else fy)
                        out_fg_row[fg_cnt] = y
                        out_fg_col[fg_cnt] = x
                        out_fg_x[fg_cnt] = fx
                        out_fg_y[fg_cnt] = fy
                        fg_cnt += 1

            if det >= e_fungus:
                foul_tiles += 1

    return fl_cnt, fg_cnt, foul_tiles


@njit(nogil=True, cache=True)
def count_foul_tiles_numba(detritus: np.ndarray, threshold: float) -> int:
    """Zero-allocation compiled count of tiles with ``detritus >= threshold``."""
    H, W = detritus.shape
    cnt = 0
    for y in range(H):
        for x in range(W):
            if detritus[y, x] >= threshold:
                cnt += 1
    return cnt


@njit(nogil=True, fastmath=True, cache=True)
def _apply_biome_dipole_numba(
    norm_gx: np.ndarray,
    norm_gy: np.ndarray,
    moisture_base: np.ndarray,
    swamp_mask: np.ndarray,
    f_base: np.ndarray,
    extra_mod: np.ndarray,
    has_extra: bool,
    cos_th: float,
    sin_th: float,
    out_moisture: np.ndarray,
    out_f: np.ndarray,
    out_K: np.ndarray,
    out_inv_K: np.ndarray,
) -> None:
    """Zero-allocation compiled biome dipole update for moisture, f, K, and inv_K."""
    H, W = f_base.shape
    c07 = 0.7071 * cos_th
    s07 = 0.7071 * sin_th
    for y in range(H):
        dy = s07 * float(norm_gy[y])
        for x in range(W):
            dip = c07 * float(norm_gx[x]) + dy
            sb = 0.30 if swamp_mask[y, x] > 0 else 0.0
            m = 0.48 + 0.22 * float(moisture_base[y, x]) + 0.38 * dip + sb
            if m < 0.0:
                m = 0.0
            elif m > 1.0:
                m = 1.0
            out_moisture[y, x] = np.float32(m)

            fc = float(f_base[y, x]) - 0.16 * dip
            if has_extra:
                fc += float(extra_mod[y, x])
            if fc < 0.12:
                fc = 0.12
            elif fc > 1.0:
                fc = 1.0
            kv = 10.0 * fc
            out_f[y, x] = np.float32(fc)
            out_K[y, x] = np.float32(kv)
            out_inv_K[y, x] = np.float32(1.0 / (kv if kv > 0.1 else 0.1))


@njit(nogil=True, cache=True)
def rasterize_shelter_buffer_numba(
    mx: np.ndarray,
    my: np.ndarray,
    eff_r: np.ndarray,
    n_shelters: int,
    tile_size: float,
    max_buf: float,
    out_buf: np.ndarray,
) -> None:
    """Bounding-box shelter rasterizer touching only tiles within ``eff_r`` (bit-exact vs meshgrid)."""
    H, W = out_buf.shape
    for y in range(H):
        for x in range(W):
            out_buf[y, x] = np.float32(0.0)
    if n_shelters <= 0:
        return

    inv_ts = 1.0 / tile_size
    cap32 = np.float32(max_buf)
    for s in range(n_shelters):
        sx = float(mx[s])
        sy = float(my[s])
        er = float(eff_r[s])
        if er <= 0.0:
            continue
        r2 = er * er
        inv_denom = 1.0 / (er if er > 1.0 else 1.0)

        c0 = int(math.floor((sx - er) * inv_ts - 0.5))
        c1 = int(math.ceil((sx + er) * inv_ts - 0.5))
        r0 = int(math.floor((sy - er) * inv_ts - 0.5))
        r1 = int(math.ceil((sy + er) * inv_ts - 0.5))
        if c0 < 0:
            c0 = 0
        if c1 >= W:
            c1 = W - 1
        if r0 < 0:
            r0 = 0
        if r1 >= H:
            r1 = H - 1

        for r in range(r0, r1 + 1):
            dy = (float(r) + 0.5) * tile_size - sy
            dy2 = dy * dy
            for c in range(c0, c1 + 1):
                dx = (float(c) + 0.5) * tile_size - sx
                d2 = dx * dx + dy2
                if d2 <= r2:
                    contrib = np.float32(0.22 * (1.0 - math.sqrt(d2) * inv_denom))
                    nv = out_buf[r, c] + contrib
                    out_buf[r, c] = cap32 if nv > cap32 else nv


@njit(nogil=True, cache=True)
def _compute_humus_norm_numba(
    humus: np.ndarray,
    K: np.ndarray,
    out_buf: np.ndarray,
) -> None:
    """Zero-allocation normalized humus ``clip(humus / max(0.1, 0.65 * K), 0, 1)``."""
    H, W = humus.shape
    for y in range(H):
        for x in range(W):
            ks = 0.65 * float(K[y, x])
            if ks < 0.1:
                ks = 0.1
            v = float(humus[y, x]) / ks
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            out_buf[y, x] = np.float32(v)


@njit(inline="always")
def _nutr_pair_flux_f64(na: float, ka: float, nb: float, kb: float, d_eff: float) -> float:
    """Strict IEEE-754 float64 signed nutrient diffusion flux A -> B (positive out of A)."""
    if ka <= 1e-4 or kb <= 1e-4:
        return 0.0
    k_min = ka if ka < kb else kb
    flux = (na / ka - nb / kb) * k_min * d_eff
    if flux > 0.0:
        cap = 0.22 * na
        if flux > cap:
            flux = cap
    elif flux < 0.0:
        cap = 0.22 * nb
        if -flux > cap:
            flux = -cap
    return flux


@njit(inline="always")
def _min_pair_flux_f64(ma: float, mb: float, d_eff: float) -> float:
    """Strict IEEE-754 float64 signed mineral diffusion flux A -> B (zero-loss symmetric)."""
    flux = (ma - mb) * d_eff
    if flux > 0.0:
        cap = 0.22 * ma
        if flux > cap:
            flux = cap
    elif flux < 0.0:
        cap = 0.22 * mb
        if -flux > cap:
            flux = -cap
    return flux


@njit(inline="always")
def _tox_pair_flux_f64(ea: float, eb: float, d_eff: float) -> float:
    """Strict IEEE-754 float64 signed chem-toxin diffusion flux A -> B."""
    if ea <= 0.0 and eb <= 0.0:
        return 0.0
    flux = (ea - eb) * d_eff
    if flux > 0.0:
        cap = 0.20 * ea
        if flux > cap:
            flux = cap
    elif flux < 0.0:
        cap = 0.20 * eb
        if -flux > cap:
            flux = -cap
    return flux


@njit(parallel=True, nogil=True, cache=True)
def _soil_slow_conserved_master_parallel_numba(
    detritus: np.ndarray,
    humus: np.ndarray,
    nutrients: np.ndarray,
    K: np.ndarray,
    moisture: np.ndarray,
    swamp_mask: np.ndarray,
    chem_toxin_energy: np.ndarray,
    chem_toxin_vec: np.ndarray,
    mineral_org: np.ndarray,
    mineral_inorg: np.ndarray,
    jc_fouling: np.ndarray,
    nutr_dst: np.ndarray,
    min_dst: np.ndarray,
    det_dst: np.ndarray,
    tox_dst: np.ndarray,
    tox_vec_dst: np.ndarray,
    row_stats: np.ndarray,
    row_foul: np.ndarray,
    alpha_det_to_hum: float,
    alpha_hum_to_nutr: float,
    alpha_tox_to_det: float,
    alpha_m_org_to_inorg: float,
    jc_decay_mult: float,
    d_nutr: float,
    d_min: float,
    d_tox: float,
    d_myc: float,
    do_myc: bool,
    e_fungus: float,
    n_diff_substeps: int = 1,
) -> Tuple[float, float, float, float, float, int]:
    """Single-entry row-parallel strict IEEE float64 (``fastmath=False``) conserved slow PDEs.

    Executes:
      1. 1:1 local soil reactions (``chem_toxin->detritus->humus->nutrients``, ``M_org->M_inorg``, ``jc_fouling``)
      2. Flux-symmetric race-free 2D diffusions (exact zero-loss conservation across threads)
      3. Parallel copy-back + free ``foul_tiles`` count
    """
    H, W = detritus.shape

    # Pass 1: Local reactions (strict 1:1 float64 conservation)
    for y in prange(H):
        r_d2h = 0.0
        r_h2n = 0.0
        r_tox2det = 0.0
        r_m_min = 0.0
        r_max_tox = 0.0
        for x in range(W):
            tox = float(chem_toxin_energy[y, x])
            if tox > 0.0 and alpha_tox_to_det > 0.0:
                t2d = alpha_tox_to_det * tox
                if t2d > tox:
                    t2d = tox
                det_b = float(detritus[y, x])
                detritus[y, x] = det_b + t2d
                actual_t2d = float(detritus[y, x]) - det_b
                if actual_t2d > tox:
                    actual_t2d = tox
                    detritus[y, x] = det_b + actual_t2d
                    actual_t2d = float(detritus[y, x]) - det_b
                rem_tox = tox - actual_t2d
                chem_toxin_energy[y, x] = rem_tox
                r_tox2det += actual_t2d
                if rem_tox > r_max_tox:
                    r_max_tox = rem_tox
                elif rem_tox <= 1e-12:
                    chem_toxin_vec[y, x, 0] = np.float32(0.0)
                    chem_toxin_vec[y, x, 1] = np.float32(0.0)
                    chem_toxin_vec[y, x, 2] = np.float32(0.0)
                    chem_toxin_vec[y, x, 3] = np.float32(0.0)
            elif tox > r_max_tox:
                r_max_tox = tox

            det = float(detritus[y, x])
            if det > 0.0 and alpha_det_to_hum > 0.0:
                d2h = alpha_det_to_hum * det
                if d2h > det:
                    d2h = det
                hum_b = float(humus[y, x])
                humus[y, x] = hum_b + d2h
                actual_d2h = float(humus[y, x]) - hum_b
                if actual_d2h > det:
                    actual_d2h = det
                    humus[y, x] = hum_b + actual_d2h
                    actual_d2h = float(humus[y, x]) - hum_b
                detritus[y, x] = det - actual_d2h
                r_d2h += actual_d2h

            hum = float(humus[y, x])
            if hum > 0.0 and alpha_hum_to_nutr > 0.0:
                cur_n = float(nutrients[y, x])
                room = float(K[y, x]) - cur_n
                if room > 0.0:
                    h2n = alpha_hum_to_nutr * hum
                    if h2n > room:
                        h2n = room
                    if h2n > hum:
                        h2n = hum
                    nutrients[y, x] = cur_n + h2n
                    actual_h2n = float(nutrients[y, x]) - cur_n
                    if actual_h2n > hum:
                        actual_h2n = hum
                        nutrients[y, x] = cur_n + actual_h2n
                        actual_h2n = float(nutrients[y, x]) - cur_n
                    humus[y, x] = hum - actual_h2n
                    r_h2n += actual_h2n

            mo = float(mineral_org[y, x])
            if mo > 0.0 and alpha_m_org_to_inorg > 0.0:
                dm = alpha_m_org_to_inorg * mo
                if dm > mo:
                    dm = mo
                mi_b = float(mineral_inorg[y, x])
                mineral_inorg[y, x] = mi_b + dm
                actual_dm = float(mineral_inorg[y, x]) - mi_b
                if actual_dm > mo:
                    actual_dm = mo
                    mineral_inorg[y, x] = mi_b + actual_dm
                    actual_dm = float(mineral_inorg[y, x]) - mi_b
                mineral_org[y, x] = mo - actual_dm
                r_m_min += actual_dm

            jc = float(jc_fouling[y, x])
            if jc > 0.0:
                jc_new = jc * jc_decay_mult
                jc_fouling[y, x] = np.float32(jc_new if jc_new > 1e-6 else 0.0)

        row_stats[y, 0] = r_d2h
        row_stats[y, 1] = r_h2n
        row_stats[y, 2] = r_tox2det
        row_stats[y, 3] = r_m_min
        row_stats[y, 4] = r_max_tox

    total_d2h = 0.0
    total_h2n = 0.0
    total_tox2det = 0.0
    total_m_min = 0.0
    max_tox = 0.0
    for y in range(H):
        total_d2h += row_stats[y, 0]
        total_h2n += row_stats[y, 1]
        total_tox2det += row_stats[y, 2]
        total_m_min += row_stats[y, 3]
        if row_stats[y, 4] > max_tox:
            max_tox = row_stats[y, 4]

    # Pass 2 & 3: Flux-symmetric double-buffered diffusions (substepped when D*dt > stability cap)
    dn = d_nutr if d_nutr <= 0.24 else 0.24
    dm = d_min if d_min <= 0.22 else 0.22
    dt_eff = d_tox if d_tox <= 0.20 else 0.20
    dmy = d_myc if d_myc <= 0.18 else 0.18
    run_n = dn > 0.0
    run_m = dm > 0.0
    run_t = (max_tox > 1e-12) and (dt_eff > 0.0)
    run_my = do_myc and (dmy > 0.0)
    n_sub = n_diff_substeps if n_diff_substeps > 1 else 1

    if run_n or run_m or run_t or run_my:
        for _sub in range(n_sub):
            for y in prange(H):
                for x in range(W):
                    if run_n:
                        na = float(nutrients[y, x])
                        ka = float(K[y, x])
                        net_n = 0.0
                        if x > 0:
                            net_n += _nutr_pair_flux_f64(float(nutrients[y, x - 1]), float(K[y, x - 1]), na, ka, dn)
                        if x + 1 < W:
                            net_n -= _nutr_pair_flux_f64(na, ka, float(nutrients[y, x + 1]), float(K[y, x + 1]), dn)
                        if y > 0:
                            net_n += _nutr_pair_flux_f64(float(nutrients[y - 1, x]), float(K[y - 1, x]), na, ka, dn)
                        if y + 1 < H:
                            net_n -= _nutr_pair_flux_f64(na, ka, float(nutrients[y + 1, x]), float(K[y + 1, x]), dn)
                        nv = na + net_n
                        nutr_dst[y, x] = nv if nv >= 0.0 else 0.0

                    if run_m:
                        ma = float(mineral_inorg[y, x])
                        net_m = 0.0
                        if x > 0:
                            net_m += _min_pair_flux_f64(float(mineral_inorg[y, x - 1]), ma, dm)
                        if x + 1 < W:
                            net_m -= _min_pair_flux_f64(ma, float(mineral_inorg[y, x + 1]), dm)
                        if y > 0:
                            net_m += _min_pair_flux_f64(float(mineral_inorg[y - 1, x]), ma, dm)
                        if y + 1 < H:
                            net_m -= _min_pair_flux_f64(ma, float(mineral_inorg[y + 1, x]), dm)
                        mv = ma + net_m
                        min_dst[y, x] = mv if mv >= 0.0 else 0.0

                    if run_my:
                        da = float(detritus[y, x])
                        ka = float(K[y, x])
                        aa = _mycelial_affinity_numba(float(moisture[y, x]), 1.0 if swamp_mask[y, x] > 0 else 0.0, da)
                        net_d = 0.0
                        if x > 0:
                            dl = float(detritus[y, x - 1])
                            al = _mycelial_affinity_numba(float(moisture[y, x - 1]), 1.0 if swamp_mask[y, x - 1] > 0 else 0.0, dl)
                            net_d += _mycelial_pair_flux_numba(dl, da, float(K[y, x - 1]), ka, al, aa, dmy)
                        if x + 1 < W:
                            dr = float(detritus[y, x + 1])
                            ar = _mycelial_affinity_numba(float(moisture[y, x + 1]), 1.0 if swamp_mask[y, x + 1] > 0 else 0.0, dr)
                            net_d -= _mycelial_pair_flux_numba(da, dr, ka, float(K[y, x + 1]), aa, ar, dmy)
                        if y > 0:
                            du = float(detritus[y - 1, x])
                            au = _mycelial_affinity_numba(float(moisture[y - 1, x]), 1.0 if swamp_mask[y - 1, x] > 0 else 0.0, du)
                            net_d += _mycelial_pair_flux_numba(du, da, float(K[y - 1, x]), ka, au, aa, dmy)
                        if y + 1 < H:
                            dd = float(detritus[y + 1, x])
                            ad = _mycelial_affinity_numba(float(moisture[y + 1, x]), 1.0 if swamp_mask[y + 1, x] > 0 else 0.0, dd)
                            net_d -= _mycelial_pair_flux_numba(da, dd, ka, float(K[y + 1, x]), aa, ad, dmy)
                        dv = da + net_d
                        det_dst[y, x] = dv if dv >= 0.0 else 0.0

                    if run_t:
                        ea = float(chem_toxin_energy[y, x])
                        net_t = 0.0
                        v0 = ea * float(chem_toxin_vec[y, x, 0]) if ea > 0.0 else 0.0
                        v1 = ea * float(chem_toxin_vec[y, x, 1]) if ea > 0.0 else 0.0
                        v2 = ea * float(chem_toxin_vec[y, x, 2]) if ea > 0.0 else 0.0
                        v3 = ea * float(chem_toxin_vec[y, x, 3]) if ea > 0.0 else 0.0

                        if x > 0:
                            fl = _tox_pair_flux_f64(float(chem_toxin_energy[y, x - 1]), ea, dt_eff)
                            net_t += fl
                            if fl > 0.0:
                                v0 += fl * float(chem_toxin_vec[y, x - 1, 0])
                                v1 += fl * float(chem_toxin_vec[y, x - 1, 1])
                                v2 += fl * float(chem_toxin_vec[y, x - 1, 2])
                                v3 += fl * float(chem_toxin_vec[y, x - 1, 3])
                            elif fl < 0.0:
                                v0 += fl * float(chem_toxin_vec[y, x, 0])
                                v1 += fl * float(chem_toxin_vec[y, x, 1])
                                v2 += fl * float(chem_toxin_vec[y, x, 2])
                                v3 += fl * float(chem_toxin_vec[y, x, 3])
                        if x + 1 < W:
                            fr = _tox_pair_flux_f64(ea, float(chem_toxin_energy[y, x + 1]), dt_eff)
                            net_t -= fr
                            if fr > 0.0:
                                v0 -= fr * float(chem_toxin_vec[y, x, 0])
                                v1 -= fr * float(chem_toxin_vec[y, x, 1])
                                v2 -= fr * float(chem_toxin_vec[y, x, 2])
                                v3 -= fr * float(chem_toxin_vec[y, x, 3])
                            elif fr < 0.0:
                                v0 -= fr * float(chem_toxin_vec[y, x + 1, 0])
                                v1 -= fr * float(chem_toxin_vec[y, x + 1, 1])
                                v2 -= fr * float(chem_toxin_vec[y, x + 1, 2])
                                v3 -= fr * float(chem_toxin_vec[y, x + 1, 3])
                        if y > 0:
                            fu = _tox_pair_flux_f64(float(chem_toxin_energy[y - 1, x]), ea, dt_eff)
                            net_t += fu
                            if fu > 0.0:
                                v0 += fu * float(chem_toxin_vec[y - 1, x, 0])
                                v1 += fu * float(chem_toxin_vec[y - 1, x, 1])
                                v2 += fu * float(chem_toxin_vec[y - 1, x, 2])
                                v3 += fu * float(chem_toxin_vec[y - 1, x, 3])
                            elif fu < 0.0:
                                v0 += fu * float(chem_toxin_vec[y, x, 0])
                                v1 += fu * float(chem_toxin_vec[y, x, 1])
                                v2 += fu * float(chem_toxin_vec[y, x, 2])
                                v3 += fu * float(chem_toxin_vec[y, x, 3])
                        if y + 1 < H:
                            fd = _tox_pair_flux_f64(ea, float(chem_toxin_energy[y + 1, x]), dt_eff)
                            net_t -= fd
                            if fd > 0.0:
                                v0 -= fd * float(chem_toxin_vec[y, x, 0])
                                v1 -= fd * float(chem_toxin_vec[y, x, 1])
                                v2 -= fd * float(chem_toxin_vec[y, x, 2])
                                v3 -= fd * float(chem_toxin_vec[y, x, 3])
                            elif fd < 0.0:
                                v0 -= fd * float(chem_toxin_vec[y + 1, x, 0])
                                v1 -= fd * float(chem_toxin_vec[y + 1, x, 1])
                                v2 -= fd * float(chem_toxin_vec[y + 1, x, 2])
                                v3 -= fd * float(chem_toxin_vec[y + 1, x, 3])

                        ne = ea + net_t
                        if ne <= 0.0:
                            tox_dst[y, x] = 0.0
                            tox_vec_dst[y, x, 0] = np.float32(0.0)
                            tox_vec_dst[y, x, 1] = np.float32(0.0)
                            tox_vec_dst[y, x, 2] = np.float32(0.0)
                            tox_vec_dst[y, x, 3] = np.float32(0.0)
                        else:
                            tox_dst[y, x] = ne
                            if net_t != 0.0:
                                nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
                                if nrm > 1e-9:
                                    inv = 1.0 / nrm
                                    tox_vec_dst[y, x, 0] = np.float32(v0 * inv)
                                    tox_vec_dst[y, x, 1] = np.float32(v1 * inv)
                                    tox_vec_dst[y, x, 2] = np.float32(v2 * inv)
                                    tox_vec_dst[y, x, 3] = np.float32(v3 * inv)
                                else:
                                    tox_vec_dst[y, x, 0] = chem_toxin_vec[y, x, 0]
                                    tox_vec_dst[y, x, 1] = chem_toxin_vec[y, x, 1]
                                    tox_vec_dst[y, x, 2] = chem_toxin_vec[y, x, 2]
                                    tox_vec_dst[y, x, 3] = chem_toxin_vec[y, x, 3]
                            else:
                                tox_vec_dst[y, x, 0] = chem_toxin_vec[y, x, 0]
                                tox_vec_dst[y, x, 1] = chem_toxin_vec[y, x, 1]
                                tox_vec_dst[y, x, 2] = chem_toxin_vec[y, x, 2]
                                tox_vec_dst[y, x, 3] = chem_toxin_vec[y, x, 3]

            # Parallel copy-back (and foul_tiles count on final substep)
            is_last_sub = _sub == (n_sub - 1)
            for y in prange(H):
                rf = 0
                for x in range(W):
                    if run_n:
                        nutrients[y, x] = nutr_dst[y, x]
                    if run_m:
                        mineral_inorg[y, x] = min_dst[y, x]
                    if run_my:
                        dv_out = det_dst[y, x]
                        detritus[y, x] = dv_out
                        if is_last_sub and dv_out >= e_fungus:
                            rf += 1
                    elif is_last_sub:
                        if detritus[y, x] >= e_fungus:
                            rf += 1
                    if run_t:
                        chem_toxin_energy[y, x] = tox_dst[y, x]
                        chem_toxin_vec[y, x, 0] = tox_vec_dst[y, x, 0]
                        chem_toxin_vec[y, x, 1] = tox_vec_dst[y, x, 1]
                        chem_toxin_vec[y, x, 2] = tox_vec_dst[y, x, 2]
                        chem_toxin_vec[y, x, 3] = tox_vec_dst[y, x, 3]
                if is_last_sub:
                    row_foul[y] = rf
    else:
        for y in prange(H):
            rf = 0
            for x in range(W):
                if detritus[y, x] >= e_fungus:
                    rf += 1
            row_foul[y] = rf

    foul_tiles = 0
    for y in range(H):
        foul_tiles += int(row_foul[y])

    return total_d2h, total_h2n, total_tox2det, total_m_min, max_tox, foul_tiles


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _soil_nonconserved_pher_and_perception_parallel_numba(
    nutrients: np.ndarray,
    detritus: np.ndarray,
    mineral_inorg: np.ndarray,
    tile_fruit_counts: np.ndarray,
    pheromones: np.ndarray,
    pher_scratch1: np.ndarray,
    pher_scratch2: np.ndarray,
    temp_buf_n: np.ndarray,
    temp_buf_d: np.ndarray,
    temp_buf_m: np.ndarray,
    perception_field: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    detritus_field: np.ndarray,
    det_grad_x: np.ndarray,
    det_grad_y: np.ndarray,
    mineral_field: np.ndarray,
    mineral_grad_x: np.ndarray,
    mineral_grad_y: np.ndarray,
    pheromone_grad_x: np.ndarray,
    pheromone_grad_y: np.ndarray,
    row_mx1: np.ndarray,
    row_mx2: np.ndarray,
    pher_ch0_active: bool,
    pher_ch1_active: bool,
    pher_ch2_active: bool,
    d_p1: float,
    dec_p1: float,
    d_p2: float,
    dec_p2: float,
    pher_max: float,
    recompute_perception: bool,
    fruit_energy: float,
    tile_size: float,
) -> Tuple[float, float]:
    """Row-parallel non-conserved float32 Ch1/Ch2 pheromone PDEs + fused 5x5 perception & gradients."""
    H, W = nutrients.shape
    d1 = 0.0 if d_p1 < 0.0 else (0.24 if d_p1 > 0.24 else d_p1)
    d2 = 0.0 if d_p2 < 0.0 else (0.24 if d_p2 > 0.24 else d_p2)
    c1_self = 1.0 - 4.0 * d1
    c2_self = 1.0 - 4.0 * d2
    inv_9 = 1.0 / 9.0
    inv_16 = 1.0 / 16.0

    # Pass 1: Ch1/Ch2 pheromone diffusion + horizontal 5x5 blurs (nutrients, detritus, mineral_inorg)
    for y in prange(H):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y < H - 1 else H - 1
        rm1 = 0.0
        rm2 = 0.0
        for x in range(W):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x < W - 1 else W - 1
            if pher_ch1_active:
                v1 = (
                    c1_self * float(pheromones[1, y, x])
                    + d1 * (float(pheromones[1, y, xm]) + float(pheromones[1, y, xp]) + float(pheromones[1, ym, x]) + float(pheromones[1, yp, x]))
                ) * dec_p1
                if v1 < 1e-6:
                    v1 = 0.0
                elif v1 > pher_max:
                    v1 = pher_max
                pher_scratch1[y, x] = np.float32(v1)
                if v1 > rm1:
                    rm1 = v1
            if pher_ch2_active:
                v2 = (
                    c2_self * float(pheromones[2, y, x])
                    + d2 * (float(pheromones[2, y, xm]) + float(pheromones[2, y, xp]) + float(pheromones[2, ym, x]) + float(pheromones[2, yp, x]))
                ) * dec_p2
                if v2 < 1e-6:
                    v2 = 0.0
                elif v2 > pher_max:
                    v2 = pher_max
                pher_scratch2[y, x] = np.float32(v2)
                if v2 > rm2:
                    rm2 = v2

            if recompute_perception:
                xm2 = x - 2 if x >= 2 else 0
                xp2 = x + 2 if x + 2 < W else W - 1
                # Nutrients + 0.5 * tile fruit perception (weights 1, 2, 3, 2, 1 / 9; matches serial/init)
                half_fe = 0.5 * fruit_energy
                vn = (
                    (float(nutrients[y, xm2]) + float(tile_fruit_counts[y, xm2]) * half_fe)
                    + 2.0 * (float(nutrients[y, xm]) + float(tile_fruit_counts[y, xm]) * half_fe)
                    + 3.0 * (float(nutrients[y, x]) + float(tile_fruit_counts[y, x]) * half_fe)
                    + 2.0 * (float(nutrients[y, xp]) + float(tile_fruit_counts[y, xp]) * half_fe)
                    + (float(nutrients[y, xp2]) + float(tile_fruit_counts[y, xp2]) * half_fe)
                ) * inv_9
                temp_buf_n[y, x] = np.float32(vn)

                # Detritus & mineral_inorg (binomial 1, 4, 6, 4, 1 / 16)
                vd = (
                    float(detritus[y, xm2])
                    + 4.0 * float(detritus[y, xm])
                    + 6.0 * float(detritus[y, x])
                    + 4.0 * float(detritus[y, xp])
                    + float(detritus[y, xp2])
                ) * inv_16
                temp_buf_d[y, x] = np.float32(vd)

                vm = (
                    float(mineral_inorg[y, xm2])
                    + 4.0 * float(mineral_inorg[y, xm])
                    + 6.0 * float(mineral_inorg[y, x])
                    + 4.0 * float(mineral_inorg[y, xp])
                    + float(mineral_inorg[y, xp2])
                ) * inv_16
                temp_buf_m[y, x] = np.float32(vm)

        row_mx1[y] = rm1
        row_mx2[y] = rm2

    mx1 = 0.0
    mx2 = 0.0
    for y in range(H):
        if row_mx1[y] > mx1:
            mx1 = row_mx1[y]
        if row_mx2[y] > mx2:
            mx2 = row_mx2[y]

    # Pass 2: Copy back pheromones[1..2] + vertical 5x5 blurs
    if pher_ch1_active or pher_ch2_active or recompute_perception:
        for y in prange(H):
            ym2 = y - 2 if y >= 2 else 0
            ym1 = y - 1 if y >= 1 else 0
            yp1 = y + 1 if y + 1 < H else H - 1
            yp2 = y + 2 if y + 2 < H else H - 1
            for x in range(W):
                if pher_ch1_active:
                    pheromones[1, y, x] = pher_scratch1[y, x]
                if pher_ch2_active:
                    pheromones[2, y, x] = pher_scratch2[y, x]
                if recompute_perception:
                    perception_field[y, x] = np.float32(
                        (
                            float(temp_buf_n[ym2, x])
                            + 2.0 * float(temp_buf_n[ym1, x])
                            + 3.0 * float(temp_buf_n[y, x])
                            + 2.0 * float(temp_buf_n[yp1, x])
                            + float(temp_buf_n[yp2, x])
                        ) * inv_9
                    )
                    detritus_field[y, x] = np.float32(
                        (
                            float(temp_buf_d[ym2, x])
                            + 4.0 * float(temp_buf_d[ym1, x])
                            + 6.0 * float(temp_buf_d[y, x])
                            + 4.0 * float(temp_buf_d[yp1, x])
                            + float(temp_buf_d[yp2, x])
                        ) * inv_16
                    )
                    mineral_field[y, x] = np.float32(
                        (
                            float(temp_buf_m[ym2, x])
                            + 4.0 * float(temp_buf_m[ym1, x])
                            + 6.0 * float(temp_buf_m[y, x])
                            + 4.0 * float(temp_buf_m[yp1, x])
                            + float(temp_buf_m[yp2, x])
                        ) * inv_16
                    )

    # Pass 3: Central-difference gradients for all 3 fields + priority-softmax pheromone gradients
    if recompute_perception:
        inv_2ts = 1.0 / (2.0 * tile_size)
        inv_1ts = 1.0 / tile_size
        do_pher_grad = pher_ch0_active or (mx1 > 1e-6) or (mx2 > 1e-6)
        for y in prange(H):
            ym = y - 1 if y > 0 else 0
            yp = y + 1 if y < H - 1 else H - 1
            sy = inv_2ts if (0 < y < H - 1) else inv_1ts
            for x in range(W):
                xm = x - 1 if x > 0 else 0
                xp = x + 1 if x < W - 1 else W - 1
                sx = inv_2ts if (0 < x < W - 1) else inv_1ts

                grad_x[y, x] = np.float32((float(perception_field[y, xp]) - float(perception_field[y, xm])) * sx)
                grad_y[y, x] = np.float32((float(perception_field[yp, x]) - float(perception_field[ym, x])) * sy)
                det_grad_x[y, x] = np.float32((float(detritus_field[y, xp]) - float(detritus_field[y, xm])) * sx)
                det_grad_y[y, x] = np.float32((float(detritus_field[yp, x]) - float(detritus_field[ym, x])) * sy)
                mineral_grad_x[y, x] = np.float32((float(mineral_field[y, xp]) - float(mineral_field[y, xm])) * sx)
                mineral_grad_y[y, x] = np.float32((float(mineral_field[yp, x]) - float(mineral_field[ym, x])) * sy)

                if do_pher_grad:
                    p0 = float(pheromones[0, y, x])
                    p0_l = float(pheromones[0, y, xm])
                    p0_r = float(pheromones[0, y, xp])
                    p0_u = float(pheromones[0, ym, x])
                    p0_d = float(pheromones[0, yp, x])

                    p1 = float(pheromones[1, y, x])
                    p1_l = float(pheromones[1, y, xm])
                    p1_r = float(pheromones[1, y, xp])
                    p1_u = float(pheromones[1, ym, x])
                    p1_d = float(pheromones[1, yp, x])

                    p2 = float(pheromones[2, y, x])
                    p2_l = float(pheromones[2, y, xm])
                    p2_r = float(pheromones[2, y, xp])
                    p2_u = float(pheromones[2, ym, x])
                    p2_d = float(pheromones[2, yp, x])

                    s0 = 0.5 * p0 + 0.125 * (p0_l + p0_r + p0_u + p0_d)
                    s1 = 0.5 * p1 + 0.125 * (p1_l + p1_r + p1_u + p1_d)
                    s2 = 0.5 * p2 + 0.125 * (p2_l + p2_r + p2_u + p2_d)
                    if s0 <= 1e-7 and s1 <= 1e-7 and s2 <= 1e-7:
                        pheromone_grad_x[y, x] = np.float32(0.0)
                        pheromone_grad_y[y, x] = np.float32(0.0)
                    else:
                        l0 = 3.0 * s0 + 1.0
                        l1 = 3.0 * s1 + 0.5
                        l2 = 3.0 * s2
                        lmax = l0 if l0 >= l1 else l1
                        if l2 > lmax:
                            lmax = l2
                        a0 = s0 * math.exp(l0 - lmax) if s0 > 1e-7 else 0.0
                        a1 = s1 * math.exp(l1 - lmax) if s1 > 1e-7 else 0.0
                        a2 = s2 * math.exp(l2 - lmax) if s2 > 1e-7 else 0.0
                        denom = a0 + a1 + a2
                        if denom <= 1e-12:
                            pheromone_grad_x[y, x] = np.float32(0.0)
                            pheromone_grad_y[y, x] = np.float32(0.0)
                        else:
                            inv_den = 1.0 / denom
                            w0 = a0 * inv_den
                            w1 = a1 * inv_den
                            w2 = a2 * inv_den
                            gx_p = (w0 * (p0_r - p0_l) + w1 * (p1_r - p1_l) + w2 * (p2_r - p2_l)) * sx
                            gy_p = (w0 * (p0_d - p0_u) + w1 * (p1_d - p1_u) + w2 * (p2_d - p2_u)) * sy
                            pheromone_grad_x[y, x] = np.float32(gx_p)
                            pheromone_grad_y[y, x] = np.float32(gy_p)
                else:
                    pheromone_grad_x[y, x] = np.float32(0.0)
                    pheromone_grad_y[y, x] = np.float32(0.0)

    return mx1, mx2


@njit(nogil=True, cache=True)
def soil_fast_step_master_numba(
    nutrients: np.ndarray,
    humus: np.ndarray,
    detritus: np.ndarray,
    f: np.ndarray,
    K: np.ndarray,
    moisture: np.ndarray,
    swamp_mask: np.ndarray,
    tile_fruit_counts: np.ndarray,
    I_sun: float,
    lambda_soil: float,
    det_inhib: float,
    solar_field: np.ndarray,
    has_solar_field: bool,
    pher_ch0: np.ndarray,
    pher_scratch: np.ndarray,
    pher_ch0_active: bool,
    pher_ch0_diff: float,
    pher_ch0_decay: float,
    pher_max: float,
    do_sprout_inline: bool,
    do_flora: bool,
    max_flora_per_tile: int,
    n_min_ref: float,
    e_deduct: float,
    p_flora_max: float,
    do_fungi: bool,
    max_fungi_per_tile: int,
    e_fungus: float,
    p_fungus_max: float,
    is_night: bool,
    rng_seed: np.uint64,
    tile_size: float,
    max_fx: float,
    max_fy: float,
    out_fl_row: np.ndarray,
    out_fl_col: np.ndarray,
    out_fl_x: np.ndarray,
    out_fl_y: np.ndarray,
    out_fg_row: np.ndarray,
    out_fg_col: np.ndarray,
    out_fg_x: np.ndarray,
    out_fg_y: np.ndarray,
    row_daylight: np.ndarray,
    has_row_daylight: bool,
    use_per_row_diurnal: bool,
    time_of_day: float,
    daylight_ratio: float,
    climate_moisture: bool,
) -> Tuple[float, float, float, int, int, int]:
    """Single-entry compiled fast tick: solar/loss + optional inline flora/fungus sprouting + Ch0 pheromone + free foul_tiles count."""
    H, W = nutrients.shape
    sun_tot = 0.0
    sun_comp = 0.0
    loss_tot = 0.0
    loss_comp = 0.0

    st = rng_seed if rng_seed != np.uint64(0) else np.uint64(0x9E3779B97F4A7C15)
    n_min = 1.25 * n_min_ref
    if n_min < e_deduct:
        n_min = e_deduct
    min_det = e_fungus if e_fungus > 0.55 else 0.55
    fl_cnt = 0
    fg_cnt = 0
    foul_tiles = 0

    for y in range(H):
        y_base = float(y) * tile_size
        if use_per_row_diurnal:
            rdl = float(row_daylight[y]) if has_row_daylight else daylight_ratio
            if rdl < 0.05:
                rdl = 0.05
            elif rdl > 1.0:
                rdl = 1.0
            if 0.0 <= time_of_day < rdl:
                row_i_sun = I_sun * math.sin(math.pi * time_of_day / rdl)
            else:
                row_i_sun = 0.0
        else:
            row_i_sun = I_sun
        for x in range(W):
            cur_n = float(nutrients[y, x])
            cur_h = float(humus[y, x])
            cur_d = float(detritus[y, x])
            cur_k = float(K[y, x])
            if cur_k > 1e-4:
                inv_k = 1.0 / cur_k
                inv_ks = inv_k if cur_k > 0.1 else 10.0
                occ = (cur_n + 0.45 * cur_h + 0.85 * cur_d) * inv_k
                sat_room = 1.0 - occ
                if sat_room < 0.0:
                    sat_room = 0.0
                foul_mult = 1.0 / (1.0 + det_inhib * (cur_d * inv_k))
            else:
                inv_k = 10.0
                inv_ks = 10.0
                sat_room = 0.0
                foul_mult = 1.0

            if row_i_sun > 0.0 and sat_room > 0.0:
                s_mod = float(solar_field[y, x]) if has_solar_field else 1.0
                if s_mod < 0.0:
                    s_mod = 0.0
                dn_sun = row_i_sun * s_mod * float(f[y, x]) * sat_room * foul_mult
            else:
                dn_sun = 0.0
            dn_loss = lambda_soil * cur_n

            new_n = cur_n + (dn_sun - dn_loss)
            if new_n <= 0.0:
                nutrients[y, x] = 0.0
                dn_loss = cur_n + dn_sun
                cur_n = 0.0
            else:
                nutrients[y, x] = new_n
                actual_net = float(nutrients[y, x]) - cur_n
                reconciled_loss = dn_sun - actual_net
                if reconciled_loss >= 0.0:
                    dn_loss = reconciled_loss
                else:
                    dn_sun = actual_net
                    dn_loss = 0.0
                cur_n = float(nutrients[y, x])

            ts = sun_tot + dn_sun
            sun_comp += (sun_tot - ts) + dn_sun if abs(sun_tot) >= abs(dn_sun) else (dn_sun - ts) + sun_tot
            sun_tot = ts

            tl = loss_tot + dn_loss
            loss_comp += (loss_tot - tl) + dn_loss if abs(loss_tot) >= abs(dn_loss) else (dn_loss - tl) + loss_tot
            loss_tot = tl

            # Inline flora & fungus sprouting on fast ticks (zero extra pass over 4,800 tiles!)
            if do_sprout_inline:
                tfc = int(tile_fruit_counts[y, x])
                if do_flora and tfc < max_flora_per_tile and cur_n > n_min:
                    denom = cur_k - n_min
                    if denom < 1e-4:
                        denom = 1e-4
                    sat = (cur_n - n_min) / denom
                    if sat > 1.0:
                        sat = 1.0
                    hum_boost = (1.0 + 0.85 * (cur_h * inv_ks)) / (1.0 + 0.75 * (cur_d * inv_ks))
                    p_sp = p_flora_max * sat * hum_boost
                    if p_flora_max < 0.99:
                        p_sp *= _flora_moisture_sprout_mult(float(moisture[y, x]), climate_moisture)
                    if p_sp > 1.0:
                        p_sp = 1.0
                    st, u = _xorshift64_u01(st)
                    if u < p_sp:
                        nutrients[y, x] = cur_n - e_deduct
                        tfc += 1
                        tile_fruit_counts[y, x] = tfc
                        st, jx = _xorshift64_u01(st)
                        st, jy = _xorshift64_u01(st)
                        fx = float(x) * tile_size + (0.15 + 0.70 * jx) * tile_size
                        fy = y_base + (0.15 + 0.70 * jy) * tile_size
                        fx = 15.0 if fx < 15.0 else (max_fx if fx > max_fx else fx)
                        fy = 15.0 if fy < 15.0 else (max_fy if fy > max_fy else fy)
                        out_fl_row[fl_cnt] = y
                        out_fl_col[fl_cnt] = x
                        out_fl_x[fl_cnt] = fx
                        out_fl_y[fl_cnt] = fy
                        fl_cnt += 1

                if do_fungi and tfc < max_fungi_per_tile and cur_d >= min_det:
                    m_val = float(moisture[y, x])
                    is_swamp = swamp_mask[y, x] > 0
                    eff_min_det = (min_det * 1.22) if ((not is_swamp) and m_val < 0.40) else min_det
                    if cur_d >= eff_min_det:
                        rel = cur_d * inv_ks * (1.0 / 0.35)
                        if rel > 1.8:
                            rel = 1.8
                        prob = p_fungus_max * rel * (0.22 + 1.45 * m_val * m_val)
                        if is_night:
                            prob *= 1.8
                        if is_swamp:
                            prob *= 2.2
                        if prob > 0.65:
                            prob = 0.65
                        st, u = _xorshift64_u01(st)
                        if u < prob:
                            cur_d = cur_d - e_fungus
                            detritus[y, x] = cur_d
                            tfc += 1
                            tile_fruit_counts[y, x] = tfc
                            st, jx = _xorshift64_u01(st)
                            st, jy = _xorshift64_u01(st)
                            fx = float(x) * tile_size + (0.15 + 0.70 * jx) * tile_size
                            fy = y_base + (0.15 + 0.70 * jy) * tile_size
                            fx = 15.0 if fx < 15.0 else (max_fx if fx > max_fx else fx)
                            fy = 15.0 if fy < 15.0 else (max_fy if fy > max_fy else fy)
                            out_fg_row[fg_cnt] = y
                            out_fg_col[fg_cnt] = x
                            out_fg_x[fg_cnt] = fx
                            out_fg_y[fg_cnt] = fy
                            fg_cnt += 1

            if cur_d >= e_fungus:
                foul_tiles += 1

    mx0 = 0.0
    if pher_ch0_active:
        mx0 = step_pheromone_channel_numba(pher_ch0, pher_scratch, pher_ch0_diff, pher_ch0_decay, pher_max)
    return sun_tot + sun_comp, loss_tot + loss_comp, mx0, fl_cnt, fg_cnt, foul_tiles


@njit(nogil=True, cache=True)
def soil_slow_pde_master_numba(
    detritus: np.ndarray,
    humus: np.ndarray,
    nutrients: np.ndarray,
    K: np.ndarray,
    moisture_field: np.ndarray,
    swamp_mask: np.ndarray,
    chem_toxin_energy: np.ndarray,
    chem_toxin_vec: np.ndarray,
    mineral_org: np.ndarray,
    mineral_inorg: np.ndarray,
    jc_fouling: np.ndarray,
    pheromones: np.ndarray,
    tile_fruit_counts: np.ndarray,
    delta_buf: np.ndarray,
    temp_buf: np.ndarray,
    pher_scratch: np.ndarray,
    tox_vec_scratch: np.ndarray,
    perception_field: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    detritus_field: np.ndarray,
    det_grad_x: np.ndarray,
    det_grad_y: np.ndarray,
    mineral_field: np.ndarray,
    mineral_grad_x: np.ndarray,
    mineral_grad_y: np.ndarray,
    pheromone_grad_x: np.ndarray,
    pheromone_grad_y: np.ndarray,
    a_d2h: float,
    a_h2n: float,
    a_tox: float,
    a_min: float,
    jc_mult: float,
    d_nutr: float,
    d_min: float,
    d_tox: float,
    d_myc: float,
    fungi_active: bool,
    pher_ch0_active: bool,
    pher_ch1_active: bool,
    pher_ch2_active: bool,
    d_p1: float,
    dec_p1: float,
    d_p2: float,
    dec_p2: float,
    pher_max: float,
    recompute_perception: bool,
    fruit_energy: float,
    tile_size: float,
) -> Tuple[float, float, float, float, float, float, float]:
    """Single-entry compiled strided slow PDE + perception update (zero Python<->Numba boxing overhead)."""
    d2h, h2n, tox2det, m_min, max_tox = soil_slow_local_kernel_numba(
        detritus, humus, nutrients, K,
        chem_toxin_energy, chem_toxin_vec,
        mineral_org, mineral_inorg, jc_fouling,
        a_d2h, a_h2n, a_tox, a_min, jc_mult,
    )
    step_soil_diffusion_numba(nutrients, K, delta_buf, d_nutr)
    if d_min > 0.0:
        step_mineral_diffusion_numba(mineral_inorg, delta_buf, d_min)
    if max_tox > 1e-12 and d_tox > 0.0:
        step_chem_toxin_diffusion_numba(chem_toxin_energy, chem_toxin_vec, delta_buf, tox_vec_scratch, d_tox)
    if fungi_active and d_myc > 0.0:
        step_mycelial_aggregation_numba(detritus, moisture_field, swamp_mask, K, delta_buf, d_myc)

    mx1 = 0.0
    if pher_ch1_active:
        mx1 = step_pheromone_channel_numba(pheromones[1], pher_scratch, d_p1, dec_p1, pher_max)
    mx2 = 0.0
    if pher_ch2_active:
        mx2 = step_pheromone_channel_numba(pheromones[2], pher_scratch, d_p2, dec_p2, pher_max)

    if recompute_perception:
        update_perception_field_numba(
            nutrients, tile_fruit_counts, fruit_energy, temp_buf, perception_field, grad_x, grad_y, tile_size
        )
        update_detritus_perception_numba(
            detritus, temp_buf, detritus_field, det_grad_x, det_grad_y, tile_size
        )
        update_mineral_perception_numba(
            mineral_inorg, temp_buf, mineral_field, mineral_grad_x, mineral_grad_y, tile_size
        )
        if pher_ch0_active or mx1 > 1e-6 or mx2 > 1e-6:
            update_pheromone_gradients_numba(pheromones, tile_size, pheromone_grad_x, pheromone_grad_y)
        else:
            pheromone_grad_x.fill(np.float32(0.0))
            pheromone_grad_y.fill(np.float32(0.0))

    return d2h, h2n, tox2det, m_min, max_tox, mx1, mx2


# ---------------------------------------------------------------------------
# SoilGrid (v5 Dual-Conserved + Strided PDE Ecosystem Grid)
# ---------------------------------------------------------------------------

class SoilGrid:
    """2D Dual-Conserved Soil Ecosystem Grid (Energy E + Minerals M + Chemical/Pheromone Layers)."""

    def __init__(
        self,
        world_width: float,
        world_height: float,
        tile_size: float = 100.0,
        diffusion_rate: float = 0.08,
        lambda_loss: float = 0.000065,
        detritus_decay: float = 0.02,
        p_sprout_max: float = 0.035,
        fruit_energy: float = 1.0,
        drift_speed: float = 0.0,
        seed: int = 42,
        humus_mineralization: float = 0.065,
        abiotic_detritus_decay: float = 0.0004,
        detritus_inhibition: float = 0.65,
        p_fungus_max: float = 0.028,
        fungus_energy: float = 0.70,
        # v5 optional keyword extensions (100% backward-compatible defaults)
        slow_pde_stride: int = 4,
        initial_mineral_inorg_per_tile: float = 1.2,
        initial_mineral_org_per_tile: float = 0.35,
        abiotic_mineralization_floor: float = 0.0005,
        mineral_diffusion_rate: float = 0.015,
        chem_toxin_decay: float = 0.004,
        chem_toxin_diffusion_rate: float = 0.008,
        jc_fouling_decay: float = 0.999,
        pheromone_tau_fast: float = PHEROMONE_TAU_FAST,
        pheromone_tau_med: float = PHEROMONE_TAU_MED,
        pheromone_tau_slow: float = PHEROMONE_TAU_SLOW,
    ) -> None:
        self.world_width = float(world_width)
        self.world_height = float(world_height)
        self.tile_size = float(max(20.0, tile_size))
        self.grid_w = max(4, math.ceil(self.world_width / self.tile_size))
        self.grid_h = max(4, math.ceil(self.world_height / self.tile_size))

        self.diffusion_rate = float(min(0.24, max(0.0, diffusion_rate)))
        self.lambda_loss = float(max(0.0, lambda_loss))
        self.detritus_decay = float(min(1.0, max(0.001, detritus_decay)))
        self.humus_mineralization = float(min(1.0, max(0.0, humus_mineralization)))
        self.abiotic_detritus_decay = float(min(1.0, max(0.0, abiotic_detritus_decay)))
        self.detritus_inhibition = float(max(0.0, detritus_inhibition))
        self.p_sprout_max = float(min(1.0, max(0.0, p_sprout_max)))
        self.fruit_energy = float(max(0.1, fruit_energy))
        self.p_fungus_max = float(min(1.0, max(0.0, p_fungus_max)))
        self.fungus_energy = float(max(0.1, fungus_energy))
        self.drift_speed = float(drift_speed)
        self.seed = int(seed)

        # v5 striding, stoichiometry & pheromone decay timescales
        self.slow_pde_stride: int = max(1, int(slow_pde_stride))
        self.abiotic_mineralization_floor: float = float(max(0.0, min(1.0, abiotic_mineralization_floor)))
        self.mineral_diffusion_rate: float = float(max(0.0, min(0.22, mineral_diffusion_rate)))
        self.chem_toxin_decay: float = float(max(0.0, min(1.0, chem_toxin_decay)))
        self.chem_toxin_diffusion_rate: float = float(max(0.0, min(0.20, chem_toxin_diffusion_rate)))
        self.jc_fouling_decay: float = float(max(0.0, min(1.0, jc_fouling_decay)))
        self.pheromone_tau_fast: float = float(max(1.0, pheromone_tau_fast))
        self.pheromone_tau_med: float = float(max(1.0, pheromone_tau_med))
        self.pheromone_tau_slow: float = float(max(1.0, pheromone_tau_slow))
        self._climate_moisture_active: bool = False
        self._initial_mineral_inorg_per_tile: float = float(max(0.0, initial_mineral_inorg_per_tile))
        self._initial_mineral_org_per_tile: float = float(max(0.0, initial_mineral_org_per_tile))

        self.rng = np.random.default_rng(seed)

        # Procedural baseline topography f0 and capacity K (plus precomputed 1/K)
        self.f_base = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.f = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.K = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self._inv_K = np.ones((self.grid_h, self.grid_w), dtype=np.float32)

        self._init_topography()
        self.target_mean_f: float = float(self.f_base.mean())
        self.biome_angle: float = float((self.seed % 360) * (math.pi / 180.0))
        self._last_biome_theta: float = self.biome_angle
        self._biome_externally_driven: bool = False
        self._norm_gx = np.linspace(-1.0, 1.0, self.grid_w, dtype=np.float32)
        self._norm_gy = np.linspace(-1.0, 1.0, self.grid_h, dtype=np.float32)
        self.moisture_field = np.full((self.grid_h, self.grid_w), 0.5, dtype=np.float32)
        self._apply_biome_dipole(self.biome_angle)

        # Conserved Energy substance layers (E_food units; 1.0 E_food == 44.0 E_blob)
        self.nutrients = self.K.astype(np.float64) * 0.65
        self.humus = np.zeros((self.grid_h, self.grid_w), dtype=np.float64)
        self.detritus = np.zeros((self.grid_h, self.grid_w), dtype=np.float64)
        self.chem_toxin_energy = np.zeros((self.grid_h, self.grid_w), dtype=np.float64)
        self.swamp_mask = np.zeros((self.grid_h, self.grid_w), dtype=np.uint8)

        # Conserved Zero-Loss Mineral layers (M_std units)
        f_scale = self.f_base.astype(np.float64) / max(1e-4, float(self.f_base.mean()))
        self.mineral_inorg = np.ascontiguousarray(f_scale * self._initial_mineral_inorg_per_tile, dtype=np.float64)
        self.mineral_org = np.ascontiguousarray(f_scale * self._initial_mineral_org_per_tile, dtype=np.float64)

        # Non-conserved ecological / chemical / stigmergic / niche layers (float32)
        self.chem_toxin_vec = np.zeros((self.grid_h, self.grid_w, 4), dtype=np.float32)
        self.last_flora_vec = np.zeros((self.grid_h, self.grid_w, 4), dtype=np.float32)
        self.jc_fouling = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.pheromones = np.zeros((3, self.grid_h, self.grid_w), dtype=np.float32)
        self.shelter_buffer = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.canopy_biomass = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)

        # Active flags for O(1) skip when optional fields are zero
        self._pher_active: List[bool] = [False, False, False]
        self._has_chem_toxin: bool = False
        self._slow_accum_ticks: int = 0

        # Reusable scratch buffers (zero hot-loop heap allocations)
        self._delta_buf = np.zeros((self.grid_h, self.grid_w), dtype=np.float64)
        self._temp_buf = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self._pher_scratch = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self._tox_vec_scratch = np.zeros((self.grid_h, self.grid_w, 4), dtype=np.float32)
        self._humus_norm_buf = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self._rand_buf = np.empty((self.grid_h, self.grid_w), dtype=np.float32)

        # Perception & sensory gradient fields (float32[H, W])
        self.perception_field = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.grad_x = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.grad_y = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.detritus_field = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.det_grad_x = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.det_grad_y = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.mineral_field = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.mineral_grad_x = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.mineral_grad_y = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.pheromone_grad_x = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.pheromone_grad_y = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.tile_fruit_counts = np.zeros((self.grid_h, self.grid_w), dtype=np.int32)

        # Sensory output caches
        self._sensory_dx = np.empty(0, dtype=np.float32)
        self._sensory_dy = np.empty(0, dtype=np.float32)
        self._sensory_fert = np.empty(0, dtype=np.float32)
        self._det_dx = np.empty(0, dtype=np.float32)
        self._det_dy = np.empty(0, dtype=np.float32)
        self._foul_bal = np.empty(0, dtype=np.float32)
        self._min_dx = np.empty(0, dtype=np.float32)
        self._min_dy = np.empty(0, dtype=np.float32)
        self._min_local = np.empty(0, dtype=np.float32)
        self._pher_c0 = np.empty(0, dtype=np.float32)
        self._pher_c1 = np.empty(0, dtype=np.float32)
        self._pher_c2 = np.empty(0, dtype=np.float32)
        self._pher_dx = np.empty(0, dtype=np.float32)
        self._pher_dy = np.empty(0, dtype=np.float32)
        self._eco_min = np.empty(0, dtype=np.float32)
        self._eco_tox = np.empty(0, dtype=np.float32)
        self._eco_sh = np.empty(0, dtype=np.float32)
        self._eco_jc = np.empty(0, dtype=np.float32)
        self._eco_can = np.empty(0, dtype=np.float32)

        # Preallocated sprouting & display quantization buffers
        n_tiles = self.grid_h * self.grid_w
        self._sprout_row = np.empty(n_tiles, dtype=np.int32)
        self._sprout_col = np.empty(n_tiles, dtype=np.int32)
        self._sprout_x = np.empty(n_tiles, dtype=np.float64)
        self._sprout_y = np.empty(n_tiles, dtype=np.float64)
        self._fungus_row = np.empty(n_tiles, dtype=np.int32)
        self._fungus_col = np.empty(n_tiles, dtype=np.int32)
        self._fungus_x = np.empty(n_tiles, dtype=np.float64)
        self._fungus_y = np.empty(n_tiles, dtype=np.float64)
        self._disp_n_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
        self._disp_h_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
        self._disp_d_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)

        # Compensated float64 boundary accumulators & telemetry
        self._sun_acc: NeumaierAccumulator = NeumaierAccumulator(0.0)
        self._loss_acc: NeumaierAccumulator = NeumaierAccumulator(0.0)
        self.last_tick_sun: float = 0.0
        self.last_tick_loss: float = 0.0
        self.last_tick_mineralized: float = 0.0
        self.last_tick_d2h: float = 0.0
        self.last_tick_tox_to_det: float = 0.0
        self.last_tick_m_mineralized: float = 0.0
        self.last_fungus_coords: List[Tuple[float, float, int, int]] = []
        self.last_foul_tiles: int = 0
        self.last_sprout_count: int = 0
        self.last_fungus_count: int = 0
        self.ticks_simulated: int = 0
        self._ensure_hpc_scratch_buffers()

    def _ensure_hpc_scratch_buffers(self) -> None:
        """Allocate reusable double-buffered parallel PDE & shelter scratch arrays (zero hot-loop allocs)."""
        h, w = int(self.grid_h), int(self.grid_w)
        shape = (h, w)
        if getattr(self, "_nutr_dst", None) is None or self._nutr_dst.shape != shape:
            self._nutr_dst = np.zeros(shape, dtype=np.float64)
            self._min_dst = np.zeros(shape, dtype=np.float64)
            self._det_dst = np.zeros(shape, dtype=np.float64)
            self._tox_dst = np.zeros(shape, dtype=np.float64)
            self._pher_scratch2 = np.zeros(shape, dtype=np.float32)
            self._temp_buf_d = np.zeros(shape, dtype=np.float32)
            self._temp_buf_m = np.zeros(shape, dtype=np.float32)
            self._row_stats = np.zeros((h, 5), dtype=np.float64)
            self._row_foul = np.zeros(h, dtype=np.int64)
            self._row_mx1 = np.zeros(h, dtype=np.float64)
            self._row_mx2 = np.zeros(h, dtype=np.float64)
        if getattr(self, "_sh_mx", None) is None or len(self._sh_mx) < 64:
            self._sh_mx = np.empty(64, dtype=np.float32)
            self._sh_my = np.empty(64, dtype=np.float32)
            self._sh_er = np.empty(64, dtype=np.float32)

    # --- Backward-Compatible Neumaier-Backed Cumulative Properties ---

    @property
    def cumulative_sun_absorbed(self) -> float:
        return self._sun_acc.value

    @cumulative_sun_absorbed.setter
    def cumulative_sun_absorbed(self, value: float) -> None:
        v = float(value)
        if v == 0.0:
            self._sun_acc.reset(0.0)
        else:
            delta = v - self._sun_acc.value
            self._sun_acc.add(delta)

    @property
    def cumulative_soil_loss(self) -> float:
        return self._loss_acc.value

    @cumulative_soil_loss.setter
    def cumulative_soil_loss(self, value: float) -> None:
        v = float(value)
        if v == 0.0:
            self._loss_acc.reset(0.0)
        else:
            delta = v - self._loss_acc.value
            self._loss_acc.add(delta)

    _TRANSIENT_SCRATCH_ATTRS = (
        "_delta_buf", "_temp_buf", "_temp_buf_d", "_temp_buf_m",
        "_pher_scratch", "_pher_scratch2", "_tox_vec_scratch",
        "_humus_norm_buf", "_rand_buf", "_inv_K",
        "_nutr_dst", "_min_dst", "_det_dst", "_tox_dst",
        "_row_stats", "_row_foul", "_row_mx1", "_row_mx2",
        "_sh_mx", "_sh_my", "_sh_er",
        "_sprout_row", "_sprout_col", "_sprout_x", "_sprout_y",
        "_fungus_row", "_fungus_col", "_fungus_x", "_fungus_y",
        "_disp_n_u8", "_disp_h_u8", "_disp_d_u8",
        "_sensory_dx", "_sensory_dy", "_sensory_fert",
        "_det_dx", "_det_dy", "_foul_bal",
        "_min_dx", "_min_dy", "_min_local",
        "_pher_c0", "_pher_c1", "_pher_c2", "_pher_dx", "_pher_dy",
        "_eco_min", "_eco_tox", "_eco_sh", "_eco_jc", "_eco_can",
    )

    def __getstate__(self) -> dict:
        """Strip transient scratch, display quantization, and sensory caches from checkpoints."""
        state = self.__dict__.copy()
        for attr in self._TRANSIENT_SCRATCH_ATTRS:
            state.pop(attr, None)
        return state

    def __setstate__(self, state: dict) -> None:
        # Handle legacy plain-float cumulative counters cleanly before property shadowing
        legacy_sun = state.pop("cumulative_sun_absorbed", None)
        legacy_loss = state.pop("cumulative_soil_loss", None)
        self.__dict__.update(state)

        self.nutrients = np.asarray(self.nutrients, dtype=np.float64)
        self.detritus = np.asarray(self.detritus, dtype=np.float64)
        h, w = self.nutrients.shape
        self.grid_h, self.grid_w = int(h), int(w)
        self._delta_buf = np.zeros((h, w), dtype=np.float64)

        if getattr(self, "humus", None) is None:
            self.humus = np.zeros((h, w), dtype=np.float64)
        else:
            self.humus = np.asarray(self.humus, dtype=np.float64)

        if getattr(self, "swamp_mask", None) is None:
            self.swamp_mask = np.zeros((h, w), dtype=np.uint8)
        else:
            self.swamp_mask = np.asarray(self.swamp_mask, dtype=np.uint8)

        # v5 conserved mineral & toxin fallback initialization for v2/v3/v4 checkpoints
        if getattr(self, "chem_toxin_energy", None) is None:
            self.chem_toxin_energy = np.zeros((h, w), dtype=np.float64)
        else:
            self.chem_toxin_energy = np.asarray(self.chem_toxin_energy, dtype=np.float64)

        if getattr(self, "mineral_inorg", None) is None:
            f_ref = getattr(self, "f_base", np.ones((h, w), dtype=np.float32))
            f_scale = f_ref.astype(np.float64) / max(1e-4, float(f_ref.mean()))
            self.mineral_inorg = np.ascontiguousarray(f_scale * 1.2, dtype=np.float64)
        else:
            self.mineral_inorg = np.asarray(self.mineral_inorg, dtype=np.float64)

        if getattr(self, "mineral_org", None) is None:
            f_ref = getattr(self, "f_base", np.ones((h, w), dtype=np.float32))
            f_scale = f_ref.astype(np.float64) / max(1e-4, float(f_ref.mean()))
            self.mineral_org = np.ascontiguousarray(f_scale * 0.35, dtype=np.float64)
        else:
            self.mineral_org = np.asarray(self.mineral_org, dtype=np.float64)

        if getattr(self, "chem_toxin_vec", None) is None:
            self.chem_toxin_vec = np.zeros((h, w, 4), dtype=np.float32)
        if getattr(self, "last_flora_vec", None) is None:
            self.last_flora_vec = np.zeros((h, w, 4), dtype=np.float32)
        if getattr(self, "jc_fouling", None) is None:
            self.jc_fouling = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "pheromones", None) is None:
            self.pheromones = np.zeros((3, h, w), dtype=np.float32)
        if getattr(self, "shelter_buffer", None) is None:
            self.shelter_buffer = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "canopy_biomass", None) is None:
            self.canopy_biomass = np.zeros((h, w), dtype=np.float32)

        # Perception & gradient buffers
        if getattr(self, "detritus_field", None) is None:
            self.detritus_field = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "det_grad_x", None) is None:
            self.det_grad_x = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "det_grad_y", None) is None:
            self.det_grad_y = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "mineral_field", None) is None:
            self.mineral_field = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "mineral_grad_x", None) is None:
            self.mineral_grad_x = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "mineral_grad_y", None) is None:
            self.mineral_grad_y = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "pheromone_grad_x", None) is None:
            self.pheromone_grad_x = np.zeros((h, w), dtype=np.float32)
        if getattr(self, "pheromone_grad_y", None) is None:
            self.pheromone_grad_y = np.zeros((h, w), dtype=np.float32)

        # Scratch & sensory output caches
        self._temp_buf = np.zeros((h, w), dtype=np.float32)
        self._pher_scratch = np.zeros((h, w), dtype=np.float32)
        self._tox_vec_scratch = np.zeros((h, w, 4), dtype=np.float32)
        self._humus_norm_buf = np.zeros((h, w), dtype=np.float32)
        self._rand_buf = np.empty((h, w), dtype=np.float32)
        self._inv_K = (1.0 / np.maximum(np.float32(0.1), np.asarray(self.K, dtype=np.float32))).astype(np.float32)
        n_tiles = h * w
        self._sprout_row = np.empty(n_tiles, dtype=np.int32)
        self._sprout_col = np.empty(n_tiles, dtype=np.int32)
        self._sprout_x = np.empty(n_tiles, dtype=np.float64)
        self._sprout_y = np.empty(n_tiles, dtype=np.float64)
        self._fungus_row = np.empty(n_tiles, dtype=np.int32)
        self._fungus_col = np.empty(n_tiles, dtype=np.int32)
        self._fungus_x = np.empty(n_tiles, dtype=np.float64)
        self._fungus_y = np.empty(n_tiles, dtype=np.float64)
        self._disp_n_u8 = np.empty((h, w), dtype=np.uint8)
        self._disp_h_u8 = np.empty((h, w), dtype=np.uint8)
        self._disp_d_u8 = np.empty((h, w), dtype=np.uint8)
        for attr in (
            "_sensory_dx", "_sensory_dy", "_sensory_fert",
            "_det_dx", "_det_dy", "_foul_bal",
            "_min_dx", "_min_dy", "_min_local",
            "_pher_c0", "_pher_c1", "_pher_c2", "_pher_dx", "_pher_dy",
            "_eco_min", "_eco_tox", "_eco_sh", "_eco_jc", "_eco_can",
        ):
            if getattr(self, attr, None) is None:
                setattr(self, attr, np.empty(0, dtype=np.float32))

        # Scalar parameters & accumulators
        if not hasattr(self, "_sun_acc") or self._sun_acc is None:
            self._sun_acc = NeumaierAccumulator(float(legacy_sun) if legacy_sun is not None else 0.0)
        if not hasattr(self, "_loss_acc") or self._loss_acc is None:
            self._loss_acc = NeumaierAccumulator(float(legacy_loss) if legacy_loss is not None else 0.0)
        if not hasattr(self, "humus_mineralization"):
            self.humus_mineralization = 0.065
        if not hasattr(self, "abiotic_detritus_decay"):
            self.abiotic_detritus_decay = 0.0004
        if not hasattr(self, "detritus_inhibition"):
            self.detritus_inhibition = 0.65
        if not hasattr(self, "p_fungus_max"):
            self.p_fungus_max = 0.028
        if not hasattr(self, "fungus_energy"):
            self.fungus_energy = 0.70
        if not hasattr(self, "slow_pde_stride"):
            self.slow_pde_stride = 4
        if not hasattr(self, "abiotic_mineralization_floor"):
            self.abiotic_mineralization_floor = 0.0005
        if not hasattr(self, "mineral_diffusion_rate"):
            self.mineral_diffusion_rate = 0.015
        if not hasattr(self, "chem_toxin_decay"):
            self.chem_toxin_decay = 0.004
        if not hasattr(self, "chem_toxin_diffusion_rate"):
            self.chem_toxin_diffusion_rate = 0.008
        if not hasattr(self, "jc_fouling_decay"):
            self.jc_fouling_decay = 0.999
        if not hasattr(self, "pheromone_tau_fast"):
            self.pheromone_tau_fast = PHEROMONE_TAU_FAST
        if not hasattr(self, "pheromone_tau_med"):
            self.pheromone_tau_med = PHEROMONE_TAU_MED
        if not hasattr(self, "pheromone_tau_slow"):
            self.pheromone_tau_slow = PHEROMONE_TAU_SLOW
        if not hasattr(self, "_climate_moisture_active"):
            self._climate_moisture_active = False
        if not hasattr(self, "_slow_accum_ticks"):
            self._slow_accum_ticks = 0
        if not hasattr(self, "_pher_active"):
            self._pher_active = [
                bool(np.any(self.pheromones[0] > 0.0)),
                bool(np.any(self.pheromones[1] > 0.0)),
                bool(np.any(self.pheromones[2] > 0.0)),
            ]
        if not hasattr(self, "_has_chem_toxin"):
            self._has_chem_toxin = bool(np.any(self.chem_toxin_energy > 0.0))
        if not hasattr(self, "last_tick_d2h"):
            self.last_tick_d2h = 0.0
        if not hasattr(self, "last_tick_tox_to_det"):
            self.last_tick_tox_to_det = 0.0
        if not hasattr(self, "last_tick_m_mineralized"):
            self.last_tick_m_mineralized = 0.0
        if not hasattr(self, "last_fungus_coords"):
            self.last_fungus_coords = []
        if not hasattr(self, "last_foul_tiles"):
            self.last_foul_tiles = int(count_foul_tiles_numba(self.detritus, self.fungus_energy))
        if not hasattr(self, "last_sprout_count"):
            self.last_sprout_count = 0
        if not hasattr(self, "last_fungus_count"):
            self.last_fungus_count = 0
        self._ensure_hpc_scratch_buffers()
        self._ensure_biome_coords()

    # ------------------------------------------------------------------
    # Topography & Landscape Dynamics (Preserved)
    # ------------------------------------------------------------------

    def _init_topography(self) -> None:
        """Procedural harmonic landscape synthesis with valleys, riverbeds, and highlands."""
        rng = np.random.default_rng(self.seed)
        h, w = self.grid_h, self.grid_w

        n_harmonics = 5
        amps = [0.45, 0.28, 0.18, 0.10, 0.06]
        freq_x = [1.2, 2.5, 4.8, 8.2, 14.0]
        freq_y = [1.1, 2.2, 4.5, 7.8, 13.5]
        phases_x = rng.uniform(0.0, 2.0 * math.pi, size=n_harmonics)
        phases_y = rng.uniform(0.0, 2.0 * math.pi, size=n_harmonics)

        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)

        field = np.zeros((h, w), dtype=np.float32)
        for i in range(n_harmonics):
            wx = freq_x[i] * 2.0 * math.pi
            wy = freq_y[i] * 2.0 * math.pi
            wave = np.sin(wx * grid_x + phases_x[i]) * np.cos(wy * grid_y + phases_y[i])
            field += amps[i] * wave.astype(np.float32)

        f_min = float(np.min(field))
        f_max = float(np.max(field))
        denom = max(1e-5, f_max - f_min)
        norm_field = 0.15 + 0.85 * ((field - f_min) / denom)

        self.f_base[:] = norm_field
        self.f[:] = norm_field
        self.K[:] = 10.0 * norm_field
        self._inv_K[:] = (1.0 / np.maximum(np.float32(0.1), self.K)).astype(np.float32)
        self.moisture_base = self._build_moisture_base(h, w)

    def _build_moisture_base(self, h: int, w: int) -> np.ndarray:
        rng_m = np.random.default_rng(abs(int(getattr(self, "seed", 42))) + 101)
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        p1x, p1y, p2x, p2y = rng_m.uniform(0.0, 2.0 * math.pi, size=4)
        return (
            0.60 * np.sin(2.0 * math.pi * gx + p1x) * np.cos(2.0 * math.pi * gy + p1y)
            + 0.40 * np.cos(3.5 * math.pi * gx + p2x) * np.sin(3.5 * math.pi * gy + p2y)
        ).astype(np.float32)

    def _ensure_biome_coords(self) -> None:
        if not hasattr(self, "_norm_gx") or len(self._norm_gx) != self.grid_w:
            self._norm_gx = np.linspace(-1.0, 1.0, self.grid_w, dtype=np.float32)
        if not hasattr(self, "_norm_gy") or len(self._norm_gy) != self.grid_h:
            self._norm_gy = np.linspace(-1.0, 1.0, self.grid_h, dtype=np.float32)
        if not hasattr(self, "moisture_base") or self.moisture_base.shape != (self.grid_h, self.grid_w):
            self.moisture_base = self._build_moisture_base(self.grid_h, self.grid_w)
        if not hasattr(self, "moisture_field") or self.moisture_field.shape != (self.grid_h, self.grid_w):
            self.moisture_field = np.full((self.grid_h, self.grid_w), 0.5, dtype=np.float32)
        if not hasattr(self, "biome_angle"):
            self.biome_angle = float((getattr(self, "seed", 42) % 360) * (math.pi / 180.0))
        if not hasattr(self, "_last_biome_theta"):
            self._last_biome_theta = float(self.biome_angle)
        if not hasattr(self, "target_mean_f"):
            self.target_mean_f = float(self.f_base.mean())

    def _apply_biome_dipole(self, theta: float, extra_mod: Optional[np.ndarray] = None) -> None:
        self._ensure_biome_coords()
        has_extra = extra_mod is not None
        ext = np.ascontiguousarray(extra_mod, dtype=np.float32) if has_extra else _EMPTY_MOISTURE
        sw = self.swamp_mask if (hasattr(self, "swamp_mask") and self.swamp_mask.shape == (self.grid_h, self.grid_w)) else np.zeros((self.grid_h, self.grid_w), dtype=np.uint8)
        if not hasattr(self, "_inv_K") or self._inv_K.shape != (self.grid_h, self.grid_w):
            self._inv_K = np.ones((self.grid_h, self.grid_w), dtype=np.float32)
        _apply_biome_dipole_numba(
            self._norm_gx,
            self._norm_gy,
            self.moisture_base,
            sw,
            self.f_base,
            ext,
            has_extra,
            math.cos(theta),
            math.sin(theta),
            self.moisture_field,
            self.f,
            self.K,
            self._inv_K,
        )
        self._applied_biome_theta = float(theta) if not has_extra else None

    def update_topography_drift(self, tick: int, day_number: Optional[int] = None) -> None:
        """Apply rotating spatial biome gradient and optional slow procedural landscape drift."""
        self._ensure_biome_coords()
        self._biome_externally_driven = True
        if abs(float(self.drift_speed)) <= 1e-7:
            rot_rate = 0.0012 if day_number is not None else 0.000012
        elif day_number is not None:
            rot_rate = max(0.0012, abs(float(self.drift_speed)) * 12.0)
        else:
            rot_rate = max(0.000012, abs(float(self.drift_speed)))

        if day_number is not None:
            theta = float(self.biome_angle) + float(max(0, day_number - 1)) * rot_rate
        else:
            theta = float(self.biome_angle) + float(tick) * rot_rate

        extra_mod = None
        if abs(self.drift_speed) > 1e-7:
            phase = float(tick) * self.drift_speed
            h, w = self.grid_h, self.grid_w
            xs = np.linspace(0.0, 3.0, w, dtype=np.float32)
            ys = np.linspace(0.0, 3.0, h, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            extra_mod = 0.15 * np.sin(gx * 2.0 * math.pi + gy * 1.5 * math.pi + phase)

        self._last_biome_theta = theta
        applied_th = getattr(self, "_applied_biome_theta", None)
        if extra_mod is not None or applied_th is None or abs(theta - applied_th) >= 1e-4:
            self._apply_biome_dipole(theta, extra_mod=extra_mod)

    def apply_disturbance(
        self,
        x: float,
        y: float,
        radius: float,
        severity: float = 0.9,
        shelter_mask: Optional[np.ndarray] = None,
        detritus_conversion: float = 0.0,
    ) -> float:
        """Local catastrophe removing soil nutrient energy (strictly zero-loss on mineral mass M)."""
        ts = self.tile_size
        cols = (np.arange(self.grid_w, dtype=np.float32) + 0.5) * ts
        rows = (np.arange(self.grid_h, dtype=np.float32) + 0.5) * ts
        d2 = (cols[None, :] - np.float32(x)) ** 2 + (rows[:, None] - np.float32(y)) ** 2
        mask = d2 <= np.float32(radius) ** 2
        if not mask.any():
            return 0.0
        sev = min(1.0, max(0.0, float(severity)))
        dc = min(1.0, max(0.0, float(detritus_conversion)))
        before_vals = self.nutrients[mask].copy() if dc > 0.0 else None
        before_sum = float(np.sum(self.nutrients[mask], dtype=np.float64)) if dc <= 0.0 else 0.0
        if shelter_mask is not None and shelter_mask.shape == self.nutrients.shape:
            eff_sev = np.where(shelter_mask[mask], sev * 0.35, sev)
            self.nutrients[mask] *= (1.0 - eff_sev)
        else:
            self.nutrients[mask] *= (1.0 - sev)
        if dc > 0.0 and before_vals is not None:
            after_vals = self.nutrients[mask]
            removed = before_vals - after_vals
            to_det = removed * dc
            self.detritus[mask] += to_det
            net_lost = float(np.sum(removed - to_det, dtype=np.float64))
            self._loss_acc.add(net_lost)
            return net_lost
        after_sum = float(np.sum(self.nutrients[mask], dtype=np.float64))
        lost = max(0.0, before_sum - after_sum)
        self._loss_acc.add(lost)
        return lost

    def wander_landscape(self, rng: np.random.Generator, amplitude: float) -> None:
        """Random walk of the fertility landscape (macro-coherent upsampled noise)."""
        self._ensure_biome_coords()
        h, w = self.grid_h, self.grid_w
        ch = max(2, h // 3)
        cw = max(2, w // 3)
        coarse = rng.standard_normal((ch, cw)).astype(np.float32)
        gy = np.linspace(0.0, float(ch - 1), h, dtype=np.float32)
        gx = np.linspace(0.0, float(cw - 1), w, dtype=np.float32)
        y0 = np.floor(gy).astype(np.int32)
        x0 = np.floor(gx).astype(np.int32)
        y1 = np.minimum(ch - 1, y0 + 1)
        x1 = np.minimum(cw - 1, x0 + 1)
        ty = (gy - y0)[:, None]
        tx = (gx - x0)[None, :]
        noise = (
            (np.float32(1.0) - ty) * (np.float32(1.0) - tx) * coarse[y0[:, None], x0[None, :]]
            + (np.float32(1.0) - ty) * tx * coarse[y0[:, None], x1[None, :]]
            + ty * (np.float32(1.0) - tx) * coarse[y1[:, None], x0[None, :]]
            + ty * tx * coarse[y1[:, None], x1[None, :]]
        ).astype(np.float32)
        for _ in range(3):
            noise = (
                noise
                + np.roll(noise, 1, 0) + np.roll(noise, -1, 0)
                + np.roll(noise, 1, 1) + np.roll(noise, -1, 1)
            ) / np.float32(5.0)
        noise /= max(1e-6, float(noise.std()))
        self.f_base[:] = np.clip(self.f_base + np.float32(amplitude) * noise, np.float32(0.12), np.float32(1.0))
        mean_corr = np.float32(0.02 * (float(self.target_mean_f) - float(self.f_base.mean())))
        self.f_base[:] = np.clip(self.f_base + mean_corr, np.float32(0.12), np.float32(1.0))
        if abs(self.drift_speed) <= 1e-7:
            self._apply_biome_dipole(getattr(self, "_last_biome_theta", self.biome_angle))

    # ------------------------------------------------------------------
    # Main Strided Physical Step (Fast Tick + 4-Tick Strided Slow PDEs)
    # ------------------------------------------------------------------

    def flush_slow_pdes(
        self,
        dt_steps: Optional[int] = None,
        fungi_active: bool = True,
        recompute_perception: bool = True,
        moisture_override: Optional[np.ndarray] = None,
    ) -> None:
        """Execute dt-compensated slow PDEs (parallel conserved E/M + fused perception/pheromones)."""
        dt = int(dt_steps) if dt_steps is not None else max(1, int(self._slow_accum_ticks))
        if dt <= 0:
            return
        self._slow_accum_ticks = 0
        self._ensure_hpc_scratch_buffers()

        eff_abiotic_det = self.abiotic_detritus_decay * 0.12 if fungi_active else self.abiotic_detritus_decay
        eff_humus_min = min(1.0, max(0.0, float(self.humus_mineralization) * 1.45))

        a_d2h = 1.0 - ((1.0 - eff_abiotic_det) ** dt) if eff_abiotic_det > 0.0 else 0.0
        a_h2n = 1.0 - ((1.0 - eff_humus_min) ** dt) if eff_humus_min > 0.0 else 0.0
        a_tox = 1.0 - ((1.0 - self.chem_toxin_decay) ** dt) if self.chem_toxin_decay > 0.0 else 0.0
        a_min = 1.0 - ((1.0 - self.abiotic_mineralization_floor) ** dt) if self.abiotic_mineralization_floor > 0.0 else 0.0
        jc_mult = self.jc_fouling_decay ** dt

        moist = (
            moisture_override
            if (moisture_override is not None and moisture_override.shape == self.moisture_field.shape)
            else self.moisture_field
        )

        # 1. Strict IEEE float64 (fastmath=False) row-parallel conserved reactions + substepped diffusions
        d_nutr_tot = max(0.0, float(self.diffusion_rate)) * dt
        d_min_tot = max(0.0, float(self.mineral_diffusion_rate)) * dt
        d_tox_tot = max(0.0, float(self.chem_toxin_diffusion_rate)) * dt
        d_myc_tot = (0.045 * dt) if fungi_active else 0.0
        n_sub = 1
        if d_nutr_tot > 0.24:
            n_sub = max(n_sub, math.ceil(d_nutr_tot / 0.24))
        if d_min_tot > 0.22:
            n_sub = max(n_sub, math.ceil(d_min_tot / 0.22))
        if d_tox_tot > 0.20:
            n_sub = max(n_sub, math.ceil(d_tox_tot / 0.20))
        if d_myc_tot > 0.18:
            n_sub = max(n_sub, math.ceil(d_myc_tot / 0.18))
        inv_sub = 1.0 / float(n_sub)

        d2h, h2n, tox2det, m_min, max_tox, foul_tiles = _soil_slow_conserved_master_parallel_numba(
            self.detritus,
            self.humus,
            self.nutrients,
            self.K,
            moist,
            self.swamp_mask,
            self.chem_toxin_energy,
            self.chem_toxin_vec,
            self.mineral_org,
            self.mineral_inorg,
            self.jc_fouling,
            self._nutr_dst,
            self._min_dst,
            self._det_dst,
            self._tox_dst,
            self._tox_vec_scratch,
            self._row_stats,
            self._row_foul,
            a_d2h,
            a_h2n,
            a_tox,
            a_min,
            jc_mult,
            d_nutr_tot * inv_sub,
            d_min_tot * inv_sub,
            d_tox_tot * inv_sub,
            d_myc_tot * inv_sub,
            bool(fungi_active),
            self.fungus_energy,
            n_sub,
        )

        # 2. Non-conserved float32 (fastmath=True) row-parallel Ch1/Ch2 pheromones + fused 5x5 perception/gradients
        mx1, mx2 = _soil_nonconserved_pher_and_perception_parallel_numba(
            self.nutrients,
            self.detritus,
            self.mineral_inorg,
            self.tile_fruit_counts,
            self.pheromones,
            self._pher_scratch,
            self._pher_scratch2,
            self._temp_buf,
            self._temp_buf_d,
            self._temp_buf_m,
            self.perception_field,
            self.grad_x,
            self.grad_y,
            self.detritus_field,
            self.det_grad_x,
            self.det_grad_y,
            self.mineral_field,
            self.mineral_grad_x,
            self.mineral_grad_y,
            self.pheromone_grad_x,
            self.pheromone_grad_y,
            self._row_mx1,
            self._row_mx2,
            bool(self._pher_active[0]),
            bool(self._pher_active[1]),
            bool(self._pher_active[2]),
            min(0.24, PHEROMONE_DIFF_MED * dt),
            math.exp(-float(dt) / float(getattr(self, "pheromone_tau_med", PHEROMONE_TAU_MED))),
            min(0.24, PHEROMONE_DIFF_SLOW * dt),
            math.exp(-float(dt) / float(getattr(self, "pheromone_tau_slow", PHEROMONE_TAU_SLOW))),
            PHEROMONE_MAX,
            bool(recompute_perception),
            self.fruit_energy,
            self.tile_size,
        )

        self.last_tick_d2h = d2h
        self.last_tick_mineralized = h2n
        self.last_tick_tox_to_det = tox2det
        self.last_tick_m_mineralized = m_min
        self.last_foul_tiles = int(foul_tiles)
        self._has_chem_toxin = max_tox > 1e-12
        if self._pher_active[1]:
            self._pher_active[1] = mx1 > 1e-6
        if self._pher_active[2]:
            self._pher_active[2] = mx2 > 1e-6

    def count_foul_tiles(self) -> int:
        """Return exact count of tiles with ``detritus >= fungus_energy`` (zero-alloc Numba)."""
        cnt = int(count_foul_tiles_numba(self.detritus, self.fungus_energy))
        self.last_foul_tiles = cnt
        return cnt

    def step(
        self,
        I_sun_base: float,
        time_of_day: float,
        season_mult: float,
        max_fruits_per_tile: int = 2,
        min_season_mult: float = 0.5,
        recompute_perception: bool = True,
        is_night: Optional[bool] = None,
        sprout_energy: Optional[float] = None,
        p_sprout_override: Optional[float] = None,
        p_fungus_override: Optional[float] = None,
        # v5 optional climate coupling & explicit stride override
        solar_field: Optional[np.ndarray] = None,
        moisture_override: Optional[np.ndarray] = None,
        force_slow_pde: bool = False,
        return_lists: bool = True,
        row_daylight: Optional[np.ndarray] = None,
        daylight_ratio: float = 0.68,
    ) -> List[Tuple[float, float, int, int]]:
        """Execute one physical soil tick with per-tick solar/Ch0 pheromone and 4-tick strided slow PDEs.

        Preserves exact v4 return value ``[(x, y, row, col), ...]`` and ``self.last_fungus_coords``.
        When ``return_lists=False``, callers can read ``self._sprout_x/_y/_row/_col[:self.last_sprout_count]``
        and ``self._fungus_x/_y/_row/_col[:self.last_fungus_count]`` directly with zero Python tuple creation.
        """
        self.ticks_simulated += 1
        self._slow_accum_ticks += 1

        if not getattr(self, "_biome_externally_driven", False):
            rot_rate = 0.000012 if abs(float(self.drift_speed)) <= 1e-7 else max(0.000012, abs(float(self.drift_speed)))
            theta = float(self.biome_angle) + float(self.ticks_simulated) * rot_rate
            self._last_biome_theta = theta
            applied_th = getattr(self, "_applied_biome_theta", None)
            if applied_th is None or abs(theta - applied_th) >= 1e-4:
                self._apply_biome_dipole(theta)

        has_moist_ovr = moisture_override is not None and moisture_override.shape == self.moisture_field.shape
        if has_moist_ovr:
            self.moisture_field[:] = moisture_override
            self._climate_moisture_active = True
        eff_moisture = moisture_override if has_moist_ovr else self.moisture_field
        climate_moist_mode = bool(has_moist_ovr or getattr(self, "_climate_moisture_active", False))

        # 1. Determine solar diurnal mode, stride & sprouting flags upfront
        has_sf = solar_field is not None and solar_field.shape == self.nutrients.shape
        has_row_dl = row_daylight is not None and len(row_daylight) == self.grid_h
        use_per_row_diurnal = bool(has_sf or has_row_dl)
        dl_ratio = max(0.05, min(1.0, float(daylight_ratio)))
        tod = float(time_of_day)

        if use_per_row_diurnal:
            # v5 climate mode: evaluate smooth per-row diurnal curve ONCE per tick inside fast kernel
            # (eliminates double diurnal curve, dead dawn [0, 0.18], polar truncation, and stride freeze)
            eff_i_sun = float(I_sun_base * max(min_season_mult, season_mult))
            if is_night is None:
                max_dl = float(np.max(row_daylight)) if has_row_dl else dl_ratio
                night_flag = not (0.0 <= tod < max_dl)
            else:
                night_flag = bool(is_night)
        else:
            # Legacy v4 standalone mode: preserve exact sin(2*pi*(tod - 0.18)) curve
            light = max(0.0, math.sin(2.0 * math.pi * (tod - 0.18)))
            eff_i_sun = float(I_sun_base * light * max(min_season_mult, season_mult))
            night_flag = (light <= 1e-6) if is_night is None else bool(is_night)

        eff_p_sprout = self.p_sprout_max if p_sprout_override is None else float(p_sprout_override)
        eff_p_fungus = self.p_fungus_max if p_fungus_override is None else float(p_fungus_override)
        do_flora = (not night_flag) and self.p_sprout_max > 0.0 and eff_p_sprout > 0.0
        # Separate ecosystem fungal niche activity (mycelial aggregation + 0.12x abiotic decay)
        # from temporary sprouting cap (eff_p_fungus == 0.0 when active/daily fungus cap is reached)
        fungi_enabled = self.p_sprout_max > 0.0 and self.p_fungus_max > 0.0
        do_fungi_sprout = fungi_enabled and eff_p_fungus > 0.0
        e_deduct = self.fruit_energy if sprout_energy is None else float(max(0.05, sprout_energy))

        stride = max(1, int(self.slow_pde_stride))
        run_slow = force_slow_pde or (self.ticks_simulated == 1) or (self._slow_accum_ticks >= stride)
        inline_sprout = (not run_slow) and (do_flora or do_fungi_sprout)
        rng_seed = np.uint64(self.rng.integers(1, (1 << 63) - 1)) if (do_flora or do_fungi_sprout) else np.uint64(1)
        max_fx = self.world_width - 15.0
        max_fy = self.world_height - 15.0

        ch0_act = self._pher_active[0]
        tau_fast = max(1.0, float(getattr(self, "pheromone_tau_fast", PHEROMONE_TAU_FAST)))
        pher_decay_fast = math.exp(-1.0 / tau_fast)
        sun_abs, soil_loss, mx0, fl_cnt, fg_cnt, foul_tiles = soil_fast_step_master_numba(
            self.nutrients,
            self.humus,
            self.detritus,
            self.f,
            self.K,
            eff_moisture,
            self.swamp_mask,
            self.tile_fruit_counts,
            eff_i_sun,
            self.lambda_loss,
            self.detritus_inhibition,
            solar_field if has_sf else _EMPTY_SOLAR,
            has_sf,
            self.pheromones[0],
            self._pher_scratch,
            ch0_act,
            PHEROMONE_DIFF_FAST,
            pher_decay_fast,
            PHEROMONE_MAX,
            inline_sprout,
            do_flora,
            int(max_fruits_per_tile),
            self.fruit_energy,
            e_deduct,
            eff_p_sprout,
            do_fungi_sprout,
            int(max_fruits_per_tile) + 1,
            self.fungus_energy,
            eff_p_fungus,
            night_flag,
            rng_seed,
            self.tile_size,
            max_fx,
            max_fy,
            self._sprout_row,
            self._sprout_col,
            self._sprout_x,
            self._sprout_y,
            self._fungus_row,
            self._fungus_col,
            self._fungus_x,
            self._fungus_y,
            row_daylight if has_row_dl else _EMPTY_ROW_DL,
            has_row_dl,
            use_per_row_diurnal,
            tod,
            dl_ratio,
            climate_moist_mode,
        )
        self.last_tick_sun = sun_abs
        self.last_tick_loss = soil_loss
        self.last_foul_tiles = int(foul_tiles)
        self._sun_acc.add(sun_abs)
        self._loss_acc.add(soil_loss)
        if ch0_act:
            self._pher_active[0] = mx0 > 1e-6

        # 2. Strided Slow PDEs (runs on tick 1, every `slow_pde_stride` ticks thereafter, or when forced)
        if run_slow:
            self.flush_slow_pdes(
                dt_steps=self._slow_accum_ticks,
                fungi_active=fungi_enabled,
                recompute_perception=recompute_perception,
                moisture_override=eff_moisture,
            )
            if do_flora or do_fungi_sprout:
                fl_cnt, fg_cnt, foul_tiles = _sprout_both_lazy_numba(
                    self.nutrients,
                    self.humus,
                    self.detritus,
                    self.K,
                    eff_moisture,
                    self.swamp_mask,
                    self.tile_fruit_counts,
                    do_flora,
                    int(max_fruits_per_tile),
                    self.fruit_energy,
                    e_deduct,
                    eff_p_sprout,
                    do_fungi_sprout,
                    int(max_fruits_per_tile) + 1,
                    self.fungus_energy,
                    eff_p_fungus,
                    night_flag,
                    rng_seed,
                    self.tile_size,
                    max_fx,
                    max_fy,
                    self._sprout_row,
                    self._sprout_col,
                    self._sprout_x,
                    self._sprout_y,
                    self._fungus_row,
                    self._fungus_col,
                    self._fungus_x,
                    self._fungus_y,
                    climate_moist_mode,
                )
                self.last_foul_tiles = int(foul_tiles)
        else:
            self.last_tick_d2h = 0.0
            self.last_tick_mineralized = 0.0
            self.last_tick_tox_to_det = 0.0
            self.last_tick_m_mineralized = 0.0

        self.last_sprout_count = int(fl_cnt)
        self.last_fungus_count = int(fg_cnt)

        # 3. Materialize lightweight tuple lists from pre-computed coordinates (skipped if return_lists=False)
        if not return_lists:
            self.last_fungus_coords = []
            return []

        if fl_cnt > 0:
            sprouts = list(
                zip(
                    self._sprout_x[:fl_cnt].tolist(),
                    self._sprout_y[:fl_cnt].tolist(),
                    self._sprout_row[:fl_cnt].tolist(),
                    self._sprout_col[:fl_cnt].tolist(),
                    strict=True,
                )
            )
        else:
            sprouts = []

        if fg_cnt > 0:
            self.last_fungus_coords = list(
                zip(
                    self._fungus_x[:fg_cnt].tolist(),
                    self._fungus_y[:fg_cnt].tolist(),
                    self._fungus_row[:fg_cnt].tolist(),
                    self._fungus_col[:fg_cnt].tolist(),
                    strict=True,
                )
            )
        else:
            self.last_fungus_coords = []

        return sprouts

    # ------------------------------------------------------------------
    # Sprouting Helpers (Zero-Alloc RNG Reuse)
    # ------------------------------------------------------------------

    def _scatter_coords_from_tiles(self, cnt: int) -> List[Tuple[float, float, int, int]]:
        if cnt <= 0:
            return []
        out_row = self._sprout_row
        out_col = self._sprout_col
        ts = self.tile_size
        max_fx = self.world_width - 15.0
        max_fy = self.world_height - 15.0
        jx = self.rng.uniform(0.15, 0.85, size=cnt) * ts
        jy = self.rng.uniform(0.15, 0.85, size=cnt) * ts
        coords: List[Tuple[float, float, int, int]] = []
        for i in range(cnt):
            r = int(out_row[i])
            c = int(out_col[i])
            fx = c * ts + float(jx[i])
            fy = r * ts + float(jy[i])
            fx = 15.0 if fx < 15.0 else (max_fx if fx > max_fx else fx)
            fy = 15.0 if fy < 15.0 else (max_fy if fy > max_fy else fy)
            coords.append((fx, fy, r, c))
        return coords

    def _ensure_sprout_buffers(self) -> None:
        n_tiles = self.grid_h * self.grid_w
        out_row = getattr(self, "_sprout_row", None)
        if out_row is None or len(out_row) < n_tiles:
            self._sprout_row = np.empty(n_tiles, dtype=np.int32)
            self._sprout_col = np.empty(n_tiles, dtype=np.int32)
        rb = getattr(self, "_rand_buf", None)
        if rb is None or rb.shape != (self.grid_h, self.grid_w) or rb.dtype != np.float32:
            self._rand_buf = np.empty((self.grid_h, self.grid_w), dtype=np.float32)

    def _stochastic_sprouting(
        self,
        max_fruits_per_tile: int = 2,
        sprout_energy: Optional[float] = None,
        p_max_override: Optional[float] = None,
        climate_moisture: Optional[bool] = None,
    ) -> List[Tuple[float, float, int, int]]:
        p_max = self.p_sprout_max if p_max_override is None else float(p_max_override)
        if p_max <= 0.0:
            return []
        self._ensure_sprout_buffers()
        e_deduct = self.fruit_energy if sprout_energy is None else float(max(0.05, sprout_energy))
        self.rng.random(dtype=np.float32, out=self._rand_buf)
        moist = getattr(self, "moisture_field", None)
        has_m = moist is not None and moist.shape == self.nutrients.shape
        use_clim_m = (
            bool(getattr(self, "_climate_moisture_active", False))
            if climate_moisture is None
            else bool(climate_moisture)
        )
        cnt = _sprout_flora_tiles_kernel_numba(
            self.nutrients,
            self.humus,
            self.detritus,
            self.K,
            self.tile_fruit_counts,
            int(max_fruits_per_tile),
            self.fruit_energy,
            e_deduct,
            p_max,
            self._rand_buf,
            self._sprout_row,
            self._sprout_col,
            moist if has_m else _EMPTY_MOISTURE,
            has_m,
            use_clim_m,
        )
        return self._scatter_coords_from_tiles(cnt)

    def _stochastic_fungus_sprouting(
        self,
        is_night: bool = False,
        max_fruits_per_tile: int = 3,
        p_max_override: Optional[float] = None,
    ) -> List[Tuple[float, float, int, int]]:
        p_max = self.p_fungus_max if p_max_override is None else float(p_max_override)
        if p_max <= 0.0:
            return []
        self._ensure_sprout_buffers()
        self.rng.random(dtype=np.float32, out=self._rand_buf)
        moist = getattr(self, "moisture_field", None)
        has_m = moist is not None and moist.shape == self.detritus.shape
        cnt = _sprout_fungi_tiles_kernel_numba(
            self.detritus,
            self.K,
            self.swamp_mask,
            self.tile_fruit_counts,
            int(max_fruits_per_tile),
            self.fungus_energy,
            p_max,
            bool(is_night),
            self._rand_buf,
            self._sprout_row,
            self._sprout_col,
            moist if has_m else _EMPTY_MOISTURE,
            has_m,
        )
        return self._scatter_coords_from_tiles(cnt)

    # ------------------------------------------------------------------
    # Coordinate Mapping, Deposits & Ecological Layer Updaters
    # ------------------------------------------------------------------

    def _coord_to_tile(self, x: float, y: float) -> Tuple[int, int]:
        col = int(x / self.tile_size)
        row = int(y / self.tile_size)
        if col < 0:
            col = 0
        elif col >= self.grid_w:
            col = self.grid_w - 1
        if row < 0:
            row = 0
        elif row >= self.grid_h:
            row = self.grid_h - 1
        return row, col

    def set_swamp_obstacles(self, obstacles: List[Any]) -> None:
        """Rasterize swamp capsule obstacles onto ``self.swamp_mask``."""
        self.swamp_mask.fill(0)
        swamps = [ob for ob in obstacles if getattr(ob, "kind", "") == "swamp"]
        if not swamps:
            return
        ts = self.tile_size
        cx = (np.arange(self.grid_w, dtype=np.float64) + 0.5) * ts
        cy = (np.arange(self.grid_h, dtype=np.float64) + 0.5) * ts
        gx, gy = np.meshgrid(cx, cy)
        for ob in swamps:
            dx = float(ob.x2) - float(ob.x1)
            dy = float(ob.y2) - float(ob.y1)
            l2 = dx * dx + dy * dy
            if l2 > 1e-6:
                t = np.clip(((gx - float(ob.x1)) * dx + (gy - float(ob.y1)) * dy) / l2, 0.0, 1.0)
            else:
                t = 0.0
            px = float(ob.x1) + t * dx
            py = float(ob.y1) + t * dy
            dist2 = (gx - px) ** 2 + (gy - py) ** 2
            self.swamp_mask[dist2 <= (float(ob.radius) + 0.35 * ts) ** 2] = 1
        self._apply_biome_dipole(getattr(self, "_last_biome_theta", getattr(self, "biome_angle", 0.0)))

    def update_shelter_buffer(self, obstacles: List[Any]) -> None:
        """Rasterize persistent nest/shelter rock clusters into ``self.shelter_buffer`` in ``[0, 0.40]``.

        Uses a compiled bounding-box Numba kernel (bit-exact vs full meshgrid, >400x faster).
        """
        self._ensure_hpc_scratch_buffers()
        ts = self.tile_size
        pad = 1.25 * ts
        n_sh = 0
        mx_buf = self._sh_mx
        my_buf = self._sh_my
        er_buf = self._sh_er
        cap = len(mx_buf)
        for ob in obstacles:
            if getattr(ob, "gate_kind", "") == "nest" or bool(getattr(ob, "is_shelter", False)):
                if n_sh >= cap:
                    cap = max(cap * 2, n_sh + 16)
                    new_mx = np.empty(cap, dtype=np.float32)
                    new_my = np.empty(cap, dtype=np.float32)
                    new_er = np.empty(cap, dtype=np.float32)
                    new_mx[:n_sh] = mx_buf[:n_sh]
                    new_my[:n_sh] = my_buf[:n_sh]
                    new_er[:n_sh] = er_buf[:n_sh]
                    mx_buf = self._sh_mx = new_mx
                    my_buf = self._sh_my = new_my
                    er_buf = self._sh_er = new_er
                mx_buf[n_sh] = 0.5 * (ob.x1 + ob.x2)
                my_buf[n_sh] = 0.5 * (ob.y1 + ob.y2)
                er_buf[n_sh] = getattr(ob, "radius", 48.0) + pad
                n_sh += 1
        rasterize_shelter_buffer_numba(
            mx_buf, my_buf, er_buf, n_sh, ts, SHELTER_BUFFER_MAX, self.shelter_buffer
        )

    def update_shelter_buffer_arrays(
        self,
        mx: np.ndarray,
        my: np.ndarray,
        eff_r: np.ndarray,
        n_shelters: int,
    ) -> None:
        """Zero-alloc direct-array shelter buffer rasterizer for SoA obstacle callers."""
        rasterize_shelter_buffer_numba(
            mx, my, eff_r, int(n_shelters), self.tile_size, SHELTER_BUFFER_MAX, self.shelter_buffer
        )

    def set_climate_moisture(self, moisture: np.ndarray) -> None:
        """Sync planetary climate moisture into ``self.moisture_field`` and activate Scheffer sprouting."""
        if moisture is not None and moisture.shape == self.moisture_field.shape:
            self.moisture_field[:] = moisture
            self._climate_moisture_active = True

    def update_canopy_biomass(
        self,
        food_xs: np.ndarray,
        food_ys: np.ndarray,
        food_energies: np.ndarray,
        food_kinds: np.ndarray,
        n_foods: int,
        food_canopy: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Update ``self.canopy_biomass[H, W]`` from ``FoodSoA`` arrays for climate Scheffer hysteresis."""
        if food_canopy is not None and len(food_canopy) >= int(n_foods):
            scatter_canopy_biomass_weighted_numba(
                food_xs, food_ys, food_energies, food_kinds, food_canopy,
                int(n_foods), self.tile_size, self.canopy_biomass,
            )
        else:
            scatter_canopy_biomass_numba(
                food_xs, food_ys, food_energies, food_kinds,
                int(n_foods), self.tile_size, self.canopy_biomass,
            )
        return self.canopy_biomass

    def get_humus_norm(self) -> np.ndarray:
        """Return preallocated ``float32[H, W]`` normalized humus in ``[0, 1]`` for Scheffer moisture."""
        _compute_humus_norm_numba(self.humus, self.K, self._humus_norm_buf)
        return self._humus_norm_buf

    def deposit_detritus(self, x: float, y: float, amount: float) -> None:
        if amount <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        prev = float(self.detritus[row, col])
        nv = prev + float(amount)
        self.detritus[row, col] = nv
        if prev < self.fungus_energy <= nv:
            self.last_foul_tiles = int(getattr(self, "last_foul_tiles", 0)) + 1

    def deposit_humus(self, x: float, y: float, amount: float) -> None:
        if amount <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        self.humus[row, col] += float(amount)

    def deposit_nutrients(self, x: float, y: float, amount: float) -> None:
        if amount <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        cap = float(self.K[row, col])
        cur_n = float(self.nutrients[row, col])
        free_cap = max(0.0, cap - cur_n)
        amt = float(amount)
        transfer_n = min(amt, free_cap)
        self.nutrients[row, col] = cur_n + transfer_n
        actual_transfer_n = float(self.nutrients[row, col]) - cur_n
        overflow = amt - actual_transfer_n
        if overflow > 0.0:
            self.detritus[row, col] += overflow

    def deposit_mineral_inorg(self, x: float, y: float, amount: float) -> None:
        """Deposit bioavailable inorganic mineral (``M_std``) 1:1 into underlying tile."""
        if amount <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        self.mineral_inorg[row, col] += float(amount)

    def deposit_mineral_org(self, x: float, y: float, amount: float) -> None:
        """Deposit organic mineral waste (``M_std``) 1:1 into underlying tile."""
        if amount <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        self.mineral_org[row, col] += float(amount)

    def withdraw_mineral_inorg(self, x: float, y: float, amount: float) -> float:
        """Conservatively withdraw up to ``amount`` from ``mineral_inorg[row, col]`` (non-negative)."""
        if amount <= 0.0:
            return 0.0
        row, col = self._coord_to_tile(x, y)
        avail = float(self.mineral_inorg[row, col])
        if avail <= 0.0:
            return 0.0
        draw = float(amount) if float(amount) <= avail else avail
        self.mineral_inorg[row, col] = avail - draw
        return avail - float(self.mineral_inorg[row, col])

    def deposit_chem_toxin(
        self,
        x: float,
        y: float,
        energy_food: float,
        toxin_vec4: Tuple[float, float, float, float] | np.ndarray,
    ) -> None:
        """Conservatively deposit allelopathic toxin energy (``E_food``) and blend $S^3$ chemical vector."""
        e_add = float(energy_food)
        if e_add <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        prev_e = float(self.chem_toxin_energy[row, col])
        new_e = prev_e + e_add
        self.chem_toxin_energy[row, col] = new_e
        self._has_chem_toxin = True

        t0 = float(toxin_vec4[0])
        t1 = float(toxin_vec4[1])
        t2 = float(toxin_vec4[2])
        t3 = float(toxin_vec4[3])
        v0 = prev_e * float(self.chem_toxin_vec[row, col, 0]) + e_add * t0
        v1 = prev_e * float(self.chem_toxin_vec[row, col, 1]) + e_add * t1
        v2 = prev_e * float(self.chem_toxin_vec[row, col, 2]) + e_add * t2
        v3 = prev_e * float(self.chem_toxin_vec[row, col, 3]) + e_add * t3
        nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
        if nrm > 1e-9:
            inv = 1.0 / nrm
            self.chem_toxin_vec[row, col, 0] = np.float32(v0 * inv)
            self.chem_toxin_vec[row, col, 1] = np.float32(v1 * inv)
            self.chem_toxin_vec[row, col, 2] = np.float32(v2 * inv)
            self.chem_toxin_vec[row, col, 3] = np.float32(v3 * inv)

    def record_flora_fouling(
        self,
        x: float,
        y: float,
        flora_vec4: Tuple[float, float, float, float] | np.ndarray,
        strength: float = 0.35,
    ) -> None:
        """Update Janzen-Connell conspecific soil fouling signature & intensity on tile."""
        s_add = float(strength)
        if s_add <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        prev_f = float(self.jc_fouling[row, col])
        w_old = 0.5 * prev_f
        t0, t1, t2, t3 = float(flora_vec4[0]), float(flora_vec4[1]), float(flora_vec4[2]), float(flora_vec4[3])
        v0 = w_old * float(self.last_flora_vec[row, col, 0]) + s_add * t0
        v1 = w_old * float(self.last_flora_vec[row, col, 1]) + s_add * t1
        v2 = w_old * float(self.last_flora_vec[row, col, 2]) + s_add * t2
        v3 = w_old * float(self.last_flora_vec[row, col, 3]) + s_add * t3
        nrm = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3)
        if nrm > 1e-9:
            inv = 1.0 / nrm
            self.last_flora_vec[row, col, 0] = np.float32(v0 * inv)
            self.last_flora_vec[row, col, 1] = np.float32(v1 * inv)
            self.last_flora_vec[row, col, 2] = np.float32(v2 * inv)
            self.last_flora_vec[row, col, 3] = np.float32(v3 * inv)
        nf = prev_f + s_add
        self.jc_fouling[row, col] = np.float32(nf if nf <= 3.0 else 3.0)

    def mark_pheromone_active(self, mask: int) -> None:
        """Mark pheromone channels active from a 3-bit emission bitmask (bit0=Ch0, bit1=Ch1, bit2=Ch2)."""
        m = int(mask)
        if m & 1:
            self._pher_active[0] = True
        if m & 2:
            self._pher_active[1] = True
        if m & 4:
            self._pher_active[2] = True

    def deposit_pheromone(self, x: float, y: float, channel: int, intensity: Optional[float] = None) -> None:
        """Emit stigmergic pheromone onto channel ``0|1|2`` clamped to ``[0, PHEROMONE_MAX=4.0]``.

        When ``intensity`` is omitted, uses calibrated inverse-tau deposit amplitudes
        ``PHEROMONE_DEPOSIT_AMPLITUDES = (0.12, 0.020, 0.004)`` so slow channels never saturate.
        """
        ch = int(channel)
        if ch < 0 or ch > 2:
            return
        val = float(PHEROMONE_DEPOSIT_AMPLITUDES[ch]) if intensity is None else float(intensity)
        if val <= 0.0:
            return
        row, col = self._coord_to_tile(x, y)
        nv = float(self.pheromones[ch, row, col]) + val
        self.pheromones[ch, row, col] = np.float32(nv if nv <= PHEROMONE_MAX else PHEROMONE_MAX)
        self._pher_active[ch] = True

    def on_fruit_eaten(self, row: int, col: int) -> None:
        if 0 <= row < self.grid_h and 0 <= col < self.grid_w:
            if self.tile_fruit_counts[row, col] > 0:
                self.tile_fruit_counts[row, col] -= 1

    # ------------------------------------------------------------------
    # Vectorized Cohort Sensory Helpers
    # ------------------------------------------------------------------

    def compute_blob_sensory(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        headings: np.ndarray,
        egocentric: bool = True,
        gain: float = 30.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(xs)
        if len(self._sensory_dx) < n:
            self._sensory_dx = np.empty(n, dtype=np.float32)
            self._sensory_dy = np.empty(n, dtype=np.float32)
            self._sensory_fert = np.empty(n, dtype=np.float32)
        out_dx = self._sensory_dx[:n]
        out_dy = self._sensory_dy[:n]
        out_fert = self._sensory_fert[:n]
        sample_soil_sensory_numba(
            xs, ys, headings, self.perception_field, self.K, self.grad_x, self.grad_y,
            self.tile_size, gain, egocentric, out_dx, out_dy, out_fert,
        )
        return out_dx, out_dy, out_fert

    def compute_detritus_sensory(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        headings: np.ndarray,
        egocentric: bool = True,
        gain: float = 35.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(xs)
        if len(self._det_dx) < n:
            self._det_dx = np.empty(n, dtype=np.float32)
            self._det_dy = np.empty(n, dtype=np.float32)
            self._foul_bal = np.empty(n, dtype=np.float32)
        out_dx = self._det_dx[:n]
        out_dy = self._det_dy[:n]
        out_bal = self._foul_bal[:n]
        sample_detritus_sensory_numba(
            xs, ys, headings, self.nutrients, self.humus, self.detritus, self.K,
            self.det_grad_x, self.det_grad_y, self.tile_size, gain, egocentric,
            out_dx, out_dy, out_bal,
        )
        return out_dx, out_dy, out_bal

    def compute_mineral_sensory(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        headings: np.ndarray,
        chemo_gains: Optional[np.ndarray] = None,
        egocentric: bool = True,
        gain: float = 35.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute egocentric ``grad M`` (Ch 33-34) and local ``mineral_inorg`` for a cohort."""
        n = len(xs)
        if len(self._min_dx) < n:
            self._min_dx = np.empty(n, dtype=np.float32)
            self._min_dy = np.empty(n, dtype=np.float32)
            self._min_local = np.empty(n, dtype=np.float32)
        out_dx = self._min_dx[:n]
        out_dy = self._min_dy[:n]
        out_m = self._min_local[:n]
        sample_mineral_sensory_numba(
            xs, ys, headings, self.mineral_inorg, self.mineral_grad_x, self.mineral_grad_y,
            self.tile_size, gain, egocentric, out_dx, out_dy, out_m, chemo_gains=chemo_gains,
        )
        return out_dx, out_dy, out_m

    def compute_pheromone_sensory(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        headings: np.ndarray,
        chemo_gains: Optional[np.ndarray] = None,
        egocentric: bool = True,
        gain: float = 40.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute 3-channel pheromones (Ch 40-42) and priority-softmax ``grad P`` (Ch 43-44)."""
        n = len(xs)
        if len(self._pher_c0) < n:
            self._pher_c0 = np.empty(n, dtype=np.float32)
            self._pher_c1 = np.empty(n, dtype=np.float32)
            self._pher_c2 = np.empty(n, dtype=np.float32)
            self._pher_dx = np.empty(n, dtype=np.float32)
            self._pher_dy = np.empty(n, dtype=np.float32)
        c0, c1, c2 = self._pher_c0[:n], self._pher_c1[:n], self._pher_c2[:n]
        dx, dy = self._pher_dx[:n], self._pher_dy[:n]
        sample_pheromone_sensory_numba(
            xs, ys, headings, self.pheromones, self.pheromone_grad_x, self.pheromone_grad_y,
            self.tile_size, gain, egocentric, c0, c1, c2, dx, dy, chemo_gains=chemo_gains,
        )
        return c0, c1, c2, dx, dy

    def sample_local_ecological(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(mineral_inorg, chem_toxin_energy, shelter_buffer, jc_fouling, canopy_biomass)``."""
        n = len(xs)
        if len(self._eco_min) < n:
            self._eco_min = np.empty(n, dtype=np.float32)
            self._eco_tox = np.empty(n, dtype=np.float32)
            self._eco_sh = np.empty(n, dtype=np.float32)
            self._eco_jc = np.empty(n, dtype=np.float32)
            self._eco_can = np.empty(n, dtype=np.float32)
        om, ot, os_, oj, oc = (
            self._eco_min[:n], self._eco_tox[:n], self._eco_sh[:n], self._eco_jc[:n], self._eco_can[:n]
        )
        sample_local_ecological_numba(
            xs, ys, self.mineral_inorg, self.chem_toxin_energy, self.shelter_buffer,
            self.jc_fouling, self.canopy_biomass, self.tile_size, om, ot, os_, oj, oc,
        )
        return om, ot, os_, oj, oc

    # ------------------------------------------------------------------
    # Exact Compensated Conservation Totals & Binary Map Exports
    # ------------------------------------------------------------------

    def total_energy(self) -> float:
        """Total conserved soil energy in canonical ``E_blob`` (nutrients + humus + detritus + chem_toxin)."""
        flat_n = np.ascontiguousarray(self.nutrients.ravel(), dtype=np.float64)
        flat_h = np.ascontiguousarray(self.humus.ravel(), dtype=np.float64)
        flat_d = np.ascontiguousarray(self.detritus.ravel(), dtype=np.float64)
        flat_t = np.ascontiguousarray(self.chem_toxin_energy.ravel(), dtype=np.float64)
        acc = NeumaierAccumulator(neumaier_sum_1d_numba(flat_n, flat_n.size))
        acc.add(neumaier_sum_1d_numba(flat_h, flat_h.size))
        acc.add(neumaier_sum_1d_numba(flat_d, flat_d.size))
        acc.add(neumaier_sum_1d_numba(flat_t, flat_t.size))
        return acc.value * ENERGY_PER_FOOD

    def total_mineral(self) -> float:
        """Total conserved soil mineral mass in uniform ``M_std`` (``mineral_inorg + mineral_org``)."""
        flat_i = np.ascontiguousarray(self.mineral_inorg.ravel(), dtype=np.float64)
        flat_o = np.ascontiguousarray(self.mineral_org.ravel(), dtype=np.float64)
        acc = NeumaierAccumulator(neumaier_sum_1d_numba(flat_i, flat_i.size))
        acc.add(neumaier_sum_1d_numba(flat_o, flat_o.size))
        return acc.value

    def mean_fertility(self) -> float:
        return float(mean_soil_fertility_numba(self.nutrients, self.K))

    def export_uint8_layer(self, layer_name: str) -> np.ndarray:
        """Normalize a 2D soil/ecological layer to compact ``uint8`` for WS Binary v2.

        Supported names:
        - Single-channel ``(H, W)``: ``humus``, ``detritus``, ``nutrients`` / ``inorganic_e``,
          ``mineral`` / ``mineral_inorg``, ``mineral_org``, ``toxin`` / ``chem_toxin_conc``,
          ``pheromone_ch0``, ``pheromone_ch1``, ``pheromone_ch2``, ``shelter`` / ``shelter_buffer``,
          ``jc_fouling``, ``canopy`` / ``canopy_biomass``.
        - RGB 3-channel ``(H, W, 3)``: ``soil_rgb`` (``[nutrients, humus, detritus]``),
          ``pheromones_rgb`` (``[ch0, ch1, ch2]``).
        """
        key = str(layer_name).strip().lower()
        if key in ("humus", "detritus", "nutrients", "inorganic_e", "soil_rgb"):
            n_u8 = getattr(self, "_disp_n_u8", None)
            h_u8 = getattr(self, "_disp_h_u8", None)
            d_u8 = getattr(self, "_disp_d_u8", None)
            if n_u8 is None or h_u8 is None or d_u8 is None or n_u8.shape != self.nutrients.shape:
                n_u8 = self._disp_n_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
                h_u8 = self._disp_h_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
                d_u8 = self._disp_d_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
            quantize_soil_display_3pool_numba(self.nutrients, self.humus, self.detritus, self.K, n_u8, h_u8, d_u8)
            if key == "humus":
                return h_u8.copy()
            if key == "detritus":
                return d_u8.copy()
            if key in ("nutrients", "inorganic_e"):
                return n_u8.copy()
            return np.stack((n_u8, h_u8, d_u8), axis=-1)

        if key in ("mineral", "mineral_inorg", "mineral_inorg_m"):
            return np.rint(np.clip(self.mineral_inorg / 3.0, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key in ("mineral_org", "mineral_org_m"):
            return np.rint(np.clip(self.mineral_org / 2.0, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key in ("toxin", "chem_toxin", "chem_toxin_conc"):
            return np.rint(np.clip(self.chem_toxin_energy / 0.50, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key == "pheromone_ch0":
            return np.rint(np.clip(self.pheromones[0] / PHEROMONE_MAX, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key == "pheromone_ch1":
            return np.rint(np.clip(self.pheromones[1] / PHEROMONE_MAX, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key == "pheromone_ch2":
            return np.rint(np.clip(self.pheromones[2] / PHEROMONE_MAX, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key == "pheromones_rgb":
            scaled = np.rint(np.clip(self.pheromones / PHEROMONE_MAX, 0.0, 1.0) * 255.0).astype(np.uint8)
            return np.ascontiguousarray(np.transpose(scaled, (1, 2, 0)))
        if key in ("shelter", "shelter_buffer"):
            return np.rint(np.clip(self.shelter_buffer / SHELTER_BUFFER_MAX, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key == "jc_fouling":
            return np.rint(np.clip(self.jc_fouling / 3.0, 0.0, 1.0) * 255.0).astype(np.uint8)
        if key in ("canopy", "canopy_biomass"):
            return np.rint(np.clip(self.canopy_biomass / 4.0, 0.0, 1.0) * 255.0).astype(np.uint8)
        raise ValueError(f"Unknown soil layer: {layer_name!r}")

    def export_binary_layers(self, map_mask: int, climate: Optional[Any] = None) -> bytes:
        """Pack requested WS Binary v2 Section D ``Uint8Array`` map layers (Spec §7.1 bitmask order)."""
        mask = int(map_mask)
        if mask == 0:
            return b""
        chunks: List[bytes] = []
        zeros_bytes: Optional[bytes] = None

        def _zeros() -> bytes:
            nonlocal zeros_bytes
            if zeros_bytes is None:
                zeros_bytes = bytes(self.grid_h * self.grid_w)
            return zeros_bytes

        if mask & (MAP_BIT_HUMUS | MAP_BIT_DETRITUS | MAP_BIT_NUTRIENTS):
            n_u8 = getattr(self, "_disp_n_u8", None)
            h_u8 = getattr(self, "_disp_h_u8", None)
            d_u8 = getattr(self, "_disp_d_u8", None)
            if n_u8 is None or h_u8 is None or d_u8 is None or n_u8.shape != self.nutrients.shape:
                n_u8 = self._disp_n_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
                h_u8 = self._disp_h_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
                d_u8 = self._disp_d_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
            quantize_soil_display_3pool_numba(
                self.nutrients, self.humus, self.detritus, self.K,
                n_u8, h_u8, d_u8,
            )
        if mask & MAP_BIT_HUMUS:
            chunks.append(self._disp_h_u8.tobytes())
        if mask & MAP_BIT_DETRITUS:
            chunks.append(self._disp_d_u8.tobytes())
        if mask & MAP_BIT_NUTRIENTS:
            chunks.append(self._disp_n_u8.tobytes())
        if mask & MAP_BIT_MINERAL_INORG:
            chunks.append(self.export_uint8_layer("mineral_inorg").tobytes())
        if mask & MAP_BIT_TEMPERATURE:
            chunks.append(climate.export_uint8_layer("temperature").tobytes() if climate is not None else _zeros())
        if mask & MAP_BIT_ELEVATION:
            chunks.append(climate.export_uint8_layer("elevation").tobytes() if climate is not None else _zeros())
        if mask & MAP_BIT_CHEM_TOXIN:
            chunks.append(self.export_uint8_layer("chem_toxin_conc").tobytes())
        if mask & MAP_BIT_PHEROMONE_CH0:
            chunks.append(self.export_uint8_layer("pheromone_ch0").tobytes())
        if mask & MAP_BIT_PHEROMONE_CH1:
            chunks.append(self.export_uint8_layer("pheromone_ch1").tobytes())
        if mask & MAP_BIT_PHEROMONE_CH2:
            chunks.append(self.export_uint8_layer("pheromone_ch2").tobytes())
        return b"".join(chunks)

    def to_display_payload(self) -> dict:
        """Legacy v4 hex payload preserved for WS ``proto=1`` backward compatibility."""
        n_u8 = getattr(self, "_disp_n_u8", None)
        h_u8 = getattr(self, "_disp_h_u8", None)
        d_u8 = getattr(self, "_disp_d_u8", None)
        if n_u8 is None or h_u8 is None or d_u8 is None or n_u8.shape != self.nutrients.shape:
            n_u8 = self._disp_n_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
            h_u8 = self._disp_h_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
            d_u8 = self._disp_d_u8 = np.empty((self.grid_h, self.grid_w), dtype=np.uint8)
        quantize_soil_display_3pool_numba(
            self.nutrients, self.humus, self.detritus, self.K, n_u8, h_u8, d_u8
        )
        return {
            "grid_w": self.grid_w,
            "grid_h": self.grid_h,
            "tile_size": self.tile_size,
            "nutrients_hex": n_u8.tobytes().hex(),
            "humus_hex": h_u8.tobytes().hex(),
            "detritus_hex": d_u8.tobytes().hex(),
        }
