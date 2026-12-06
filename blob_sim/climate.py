"""Pillar 2: Multi-Timescale Planetary Climate Engine, 2D Geography, Hysteresis & Asymmetric TPC.

Implements:
- 4-timescale nested planetary clock (Diurnal, Latitudinal Annual Seasons, Decadal ENSO + OU red
  noise, Centennial Milankovitch Glacial/Interglacial supercycles, Poisson volcanic winter shocks,
  and slow millennial tectonic drift), scaled cleanly to configurable ``days_per_year`` (120 default,
  configurable to 60 or 365).
- Deterministic 2D geography (default 60x80): coherent 3-octave elevation ``Z``, alpine lapse rate,
  UV field ``elev**2``, slope/ice movement drag, and mid-latitude thermostatic geothermal refugia
  that warm Glacial Maxima without overheating Greenhouse epochs.
- Scheffer (2001) vegetation-albedo-moisture hysteresis with bounded local albedo cooling
  ``-2.5 * (alpha - 0.32) degC`` and nest shelter thermal buffering.
- Huey-Stevenson asymmetric Thermal Performance Curve (TPC) with ``-0.32`` specialist-generalist
  exponent, ``t_opt in [0, 46] degC``, insulation trade-off, torpor damage reduction, and
  Numba-compiled batch evaluation with an ``n < 128`` serial guard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
from numba import njit, prange

from .config import WorldConfig


# Canonical TPC bounds and defaults (Spec §3.3)
TPC_T_OPT_MIN: float = 0.0
TPC_T_OPT_MAX: float = 46.0
TPC_SIGMA_MIN: float = 4.0
TPC_SIGMA_MAX: float = 16.0
TPC_REF_SIGMA: float = 8.0
TPC_SPECIALIST_EXP: float = -0.32
TPC_INSUL_COLD_GAIN: float = 0.75
TPC_HOT_MARGIN_MULT: float = 1.45
TPC_INSUL_HOT_PENALTY: float = 0.35
TORPOR_THERMAL_DAMAGE_MULT: float = 0.30

# Canonical albedo & hysteresis bounds (Spec §3.3)
ALBEDO_BASELINE: float = 0.32
ALBEDO_MIN: float = 0.12
ALBEDO_MAX: float = 0.78
ALBEDO_VEG_REDUCTION: float = 0.14
ALBEDO_ICE_GAIN: float = 0.43
ALBEDO_COOLING_COEFF: float = 2.5

# Canonical WS Binary v2 uint8 temperature normalization range (Spec §7.1)
TEMP_UINT8_MIN: float = -20.0
TEMP_UINT8_MAX: float = 50.0

# Season & epoch display tables
SEASON_LABELS: Dict[str, str] = {
    "spring": "Frühling",
    "summer": "Sommer",
    "autumn": "Herbst",
    "winter": "Winter",
}

EPOCH_LABELS: Dict[str, str] = {
    "volcanic_winter": "Vulkanischer Winter",
    "glacial": "Eiszeit (Glazial)",
    "cooling": "Abkühlung",
    "temperate": "Gemäßigt",
    "interglacial_warm": "Warmzeit (Interglazial)",
    "greenhouse": "Treibhaus-Epoche",
}


# ---------------------------------------------------------------------------
# Huey-Stevenson Asymmetric Thermal Performance Curve (Scalar + Numba Batch)
# ---------------------------------------------------------------------------

def tpc_performance(
    t_local: float,
    t_opt: float,
    sigma_t: float,
    g_insul: float = 0.0,
    specialist_exp: float = TPC_SPECIALIST_EXP,
    t_opt_min: float = TPC_T_OPT_MIN,
    t_opt_max: float = TPC_T_OPT_MAX,
) -> float:
    """Evaluate Huey-Stevenson asymmetric Thermal Performance Curve (scalar).

    - ``t_opt`` clamped to ``[t_opt_min, t_opt_max]`` degC (default ``[0.0, 46.0]``)
    - ``sigma_t`` clamped to ``[4.0, 16.0]`` degC
    - ``g_insul`` clamped to ``[0.0, 1.0]``
    - ``P_max = (sigma_t / 8.0) ** (-0.32)`` (narrow specialists outperform generalists at optimum)
    - Cold side (``T < t_opt``): Gaussian with ``sigma_cold = sigma_t * (1 + 0.75 * g_insul)``
    - Hot side (``T >= t_opt``): steep quadratic drop to 0 at
      ``T_CTmax = t_opt + 1.45 * sigma_t * (1 - 0.35 * g_insul)``
    """
    t_lo = float(t_opt_min)
    t_hi = float(t_opt_max)
    to = t_lo if t_opt < t_lo else (t_hi if t_opt > t_hi else float(t_opt))
    st = TPC_SIGMA_MIN if sigma_t < TPC_SIGMA_MIN else (TPC_SIGMA_MAX if sigma_t > TPC_SIGMA_MAX else float(sigma_t))
    ins = 0.0 if g_insul < 0.0 else (1.0 if g_insul > 1.0 else float(g_insul))
    tl = float(t_local)

    p_max = (st / TPC_REF_SIGMA) ** float(specialist_exp)
    if tl < to:
        sigma_cold = st * (1.0 + TPC_INSUL_COLD_GAIN * ins)
        z = (tl - to) / sigma_cold
        return float(p_max * math.exp(-0.5 * z * z))

    margin = TPC_HOT_MARGIN_MULT * st * (1.0 - TPC_INSUL_HOT_PENALTY * ins)
    if margin <= 1e-6:
        return 0.0
    frac = (tl - to) / margin
    if frac >= 1.0:
        return 0.0
    return float(p_max * (1.0 - frac * frac))


def tpc_thermal_stress(
    t_local: float,
    t_opt: float,
    sigma_t: float,
    g_insul: float = 0.0,
    in_torpor: bool = False,
    torpor_damage_mult: float = TORPOR_THERMAL_DAMAGE_MULT,
    t_opt_min: float = TPC_T_OPT_MIN,
    t_opt_max: float = TPC_T_OPT_MAX,
) -> float:
    """Compute non-negative physiological thermal stress (hot acute > CTmax, cold chronic)."""
    t_lo = float(t_opt_min)
    t_hi = float(t_opt_max)
    to = t_lo if t_opt < t_lo else (t_hi if t_opt > t_hi else float(t_opt))
    st = TPC_SIGMA_MIN if sigma_t < TPC_SIGMA_MIN else (TPC_SIGMA_MAX if sigma_t > TPC_SIGMA_MAX else float(sigma_t))
    ins = 0.0 if g_insul < 0.0 else (1.0 if g_insul > 1.0 else float(g_insul))
    tl = float(t_local)

    stress = 0.0
    t_ctmax = to + TPC_HOT_MARGIN_MULT * st * (1.0 - TPC_INSUL_HOT_PENALTY * ins)
    if tl > t_ctmax:
        over = (tl - t_ctmax) / st
        stress = over * over + 0.5 * over
    else:
        sigma_cold = st * (1.0 + TPC_INSUL_COLD_GAIN * ins)
        cold_thresh = to - 2.0 * sigma_cold
        if tl < cold_thresh:
            under = (cold_thresh - tl) / sigma_cold
            stress = 0.45 * under * under

    if in_torpor:
        stress *= float(torpor_damage_mult)
    return float(stress)


@njit(nogil=True, cache=True)
def _tpc_eval_one(
    tl: float,
    t_opt: float,
    sigma_t: float,
    g_insul: float,
    specialist_exp: float,
    torpor_flag: int,
    torpor_damage_mult: float,
    t_opt_min: float,
    t_opt_max: float,
) -> Tuple[float, float]:
    to = t_opt
    if to < t_opt_min:
        to = t_opt_min
    elif to > t_opt_max:
        to = t_opt_max

    st = sigma_t
    if st < 4.0:
        st = 4.0
    elif st > 16.0:
        st = 16.0

    ins = g_insul
    if ins < 0.0:
        ins = 0.0
    elif ins > 1.0:
        ins = 1.0

    p_max = (st / 8.0) ** specialist_exp
    sigma_cold = st * (1.0 + 0.75 * ins)
    margin = 1.45 * st * (1.0 - 0.35 * ins)

    if tl < to:
        z = (tl - to) / sigma_cold
        perf = p_max * math.exp(-0.5 * z * z)
    else:
        if margin <= 1e-6:
            perf = 0.0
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

    if torpor_flag != 0:
        stress *= torpor_damage_mult

    return perf, stress


@njit(nogil=True, cache=True)
def _evaluate_tpc_serial_numba(
    t_local: np.ndarray,
    t_opt: np.ndarray,
    sigma_t: np.ndarray,
    g_insul: np.ndarray,
    in_torpor: np.ndarray,
    out_perf: np.ndarray,
    out_stress: np.ndarray,
    n: int,
    specialist_exp: float,
    torpor_damage_mult: float,
    t_opt_min: float,
    t_opt_max: float,
) -> None:
    for i in range(n):
        p, s = _tpc_eval_one(
            float(t_local[i]),
            float(t_opt[i]),
            float(sigma_t[i]),
            float(g_insul[i]),
            specialist_exp,
            int(in_torpor[i]),
            torpor_damage_mult,
            t_opt_min,
            t_opt_max,
        )
        out_perf[i] = p
        out_stress[i] = s


@njit(nogil=True, parallel=True, cache=True)
def _evaluate_tpc_parallel_numba(
    t_local: np.ndarray,
    t_opt: np.ndarray,
    sigma_t: np.ndarray,
    g_insul: np.ndarray,
    in_torpor: np.ndarray,
    out_perf: np.ndarray,
    out_stress: np.ndarray,
    n: int,
    specialist_exp: float,
    torpor_damage_mult: float,
    t_opt_min: float,
    t_opt_max: float,
) -> None:
    for i in prange(n):
        p, s = _tpc_eval_one(
            float(t_local[i]),
            float(t_opt[i]),
            float(sigma_t[i]),
            float(g_insul[i]),
            specialist_exp,
            int(in_torpor[i]),
            torpor_damage_mult,
            t_opt_min,
            t_opt_max,
        )
        out_perf[i] = p
        out_stress[i] = s


def evaluate_tpc_batch_numba(
    t_local: np.ndarray,
    t_opt: np.ndarray,
    sigma_t: np.ndarray,
    g_insul: np.ndarray,
    in_torpor: Optional[np.ndarray] = None,
    out_perf: Optional[np.ndarray] = None,
    out_stress: Optional[np.ndarray] = None,
    n: Optional[int] = None,
    specialist_exp: float = TPC_SPECIALIST_EXP,
    torpor_damage_mult: float = TORPOR_THERMAL_DAMAGE_MULT,
    t_opt_min: float = TPC_T_OPT_MIN,
    t_opt_max: float = TPC_T_OPT_MAX,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batch-evaluate asymmetric TPC performance and thermal stress with ``n < 128`` serial guard.

    Returns ``(out_perf, out_stress)`` as contiguous ``float32`` arrays of length ``n``.
    """
    count = int(len(t_local)) if n is None else int(n)
    if out_perf is None or len(out_perf) < count:
        out_perf = np.empty(count, dtype=np.float32)
    if out_stress is None or len(out_stress) < count:
        out_stress = np.empty(count, dtype=np.float32)
    if count <= 0:
        return out_perf, out_stress

    if in_torpor is None:
        torpor_arr = np.zeros(count, dtype=np.int8)
    else:
        torpor_arr = np.asarray(in_torpor, dtype=np.int8)

    tl_arr = np.asarray(t_local, dtype=np.float32)
    to_arr = np.asarray(t_opt, dtype=np.float32)
    st_arr = np.asarray(sigma_t, dtype=np.float32)
    ins_arr = np.asarray(g_insul, dtype=np.float32)

    if count < 128:
        _evaluate_tpc_serial_numba(
            tl_arr, to_arr, st_arr, ins_arr, torpor_arr,
            out_perf, out_stress, count, float(specialist_exp),
            float(torpor_damage_mult), float(t_opt_min), float(t_opt_max),
        )
    else:
        _evaluate_tpc_parallel_numba(
            tl_arr, to_arr, st_arr, ins_arr, torpor_arr,
            out_perf, out_stress, count, float(specialist_exp),
            float(torpor_damage_mult), float(t_opt_min), float(t_opt_max),
        )
    return out_perf, out_stress


# ---------------------------------------------------------------------------
# 2D Climate, Albedo-Moisture Hysteresis & Geothermal Refugia Numba Kernel
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=True)
def compute_climate_fields_ext_numba(
    elevation: np.ndarray,
    geothermal: np.ndarray,
    latitude_offset: np.ndarray,
    clim_moisture_base: np.ndarray,
    canopy_biomass: np.ndarray,
    humus_norm: np.ndarray,
    shelter_buffer: np.ndarray,
    base_temp_c: float,
    lapse_rate_c: float,
    equator_season_amp_c: float,
    polar_season_extra_c: float,
    season_sin: float,
    global_delta_t_c: float,
    diurnal_delta_t_c: float,
    delta_w_global: float,
    geo_max_warm_c: float,
    geo_thermostat_c: float,
    albedo_cooling_coeff: float,
    solar_global_mult: float,
    daylight_ratio: float,
    time_of_day: float,
    out_temp: np.ndarray,
    out_temp_ambient: np.ndarray,
    out_albedo: np.ndarray,
    out_ice: np.ndarray,
    out_moisture: np.ndarray,
    out_uv: np.ndarray,
    out_drag: np.ndarray,
    out_solar: np.ndarray,
    out_row_daylight: np.ndarray,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Compute all 2D planetary climate, Scheffer hysteresis, geothermal & drag fields in-place.

    ``out_solar`` stores purely spatial+global solar forcing ``solar_global_mult * abs_ratio``
    (volcanic dust * OU anomaly * local albedo absorption) WITHOUT instantaneous diurnal gating,
    while ``out_row_daylight[y]`` stores the latitude- and season-modulated photoperiod ``row_dl``
    in ``[0.30, 0.92]`` so ``SoilGrid.step()`` evaluates the diurnal curve smoothly EVERY tick.

    Returns 8 scalar diagnostics in one zero-alloc pass:
    ``(mean_temp_c, min_temp_c, max_temp_c, ice_fraction, mean_albedo, mean_moisture, refugia_mean_temp_c, mean_uv)``.
    """
    ny, nx = elevation.shape
    inv_hm1 = 1.0 / float(ny - 1) if ny > 1 else 0.0
    inv_geo_t = 1.0 / geo_thermostat_c if geo_thermostat_c > 1e-6 else 0.0

    sum_t = 0.0
    min_t = 1e9
    max_t = -1e9
    ice_cells = 0
    sum_alpha = 0.0
    sum_w = 0.0
    sum_ref_t = 0.0
    ref_cells = 0
    sum_uv = 0.0
    total_cells = ny * nx

    for y in range(ny):
        # 1 - y/H: 1.0 at North Polar (y=0), 0.0 at South Tropical (y=ny-1)
        lat_north = 1.0 - float(y) * inv_hm1
        lat_off = float(latitude_offset[y])
        dt_seas = (equator_season_amp_c + polar_season_extra_c * lat_north) * season_sin

        # Diurnal photoperiod modulated +/- 0.14 by latitude and season (exported per row for SoilGrid)
        row_dl = daylight_ratio + 0.14 * lat_north * season_sin
        if row_dl < 0.30:
            row_dl = 0.30
        elif row_dl > 0.92:
            row_dl = 0.92
        out_row_daylight[y] = np.float32(row_dl)

        row_base_t = base_temp_c + lat_off + dt_seas + global_delta_t_c + diurnal_delta_t_c

        for x in range(nx):
            z = float(elevation[y, x])
            geo = float(geothermal[y, x])

            # 1. Ambient temperature before albedo & geothermal
            t_amb = row_base_t - lapse_rate_c * z
            out_temp_ambient[y, x] = t_amb

            # 2. Canopy fraction V and ambient ice cover I_ice (Scheffer hysteresis)
            v = float(canopy_biomass[y, x]) * 0.25
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0

            ice_amb = (1.0 - t_amb) * 0.2
            if ice_amb < 0.0:
                ice_amb = 0.0
            elif ice_amb > 1.0:
                ice_amb = 1.0

            # 3. Albedo & bounded local albedo cooling -2.5 * (alpha - 0.32)
            alpha = 0.32 - 0.14 * v + 0.43 * ice_amb
            if alpha < 0.12:
                alpha = 0.12
            elif alpha > 0.78:
                alpha = 0.78
            dt_albedo = -albedo_cooling_coeff * (alpha - 0.32)

            # 4. Thermostatic mid-latitude geothermal refugium heating (capped at geo_max_warm_c)
            dt_geo = 0.0
            if geo > 0.0 and t_amb < geo_thermostat_c:
                geo_frac = (geo_thermostat_c - t_amb) * inv_geo_t
                if geo_frac > 1.0:
                    geo_frac = 1.0
                elif geo_frac < 0.0:
                    geo_frac = 0.0
                dt_geo = geo_max_warm_c * geo * geo_frac

            t_raw = t_amb + dt_albedo + dt_geo

            # 5. Nest shelter thermal buffering damps |T - 20| by (1 - shelter_buffer)
            sh = float(shelter_buffer[y, x])
            if sh < 0.0:
                sh = 0.0
            elif sh > 0.40:
                sh = 0.40
            t_loc = 20.0 + (t_raw - 20.0) * (1.0 - sh)

            # 6. Realized ice mask (geothermal refugia & warm shelters remain ice-free!)
            ice_eff = (1.0 - t_loc) * 0.2
            if ice_eff < 0.0:
                ice_eff = 0.0
            elif ice_eff > 1.0:
                ice_eff = 1.0

            # Re-evaluate realized albedo consistent with realized ice cover
            alpha_eff = 0.32 - 0.14 * v + 0.43 * ice_eff
            if alpha_eff < 0.12:
                alpha_eff = 0.12
            elif alpha_eff > 0.78:
                alpha_eff = 0.78

            # 7. Effective moisture with Scheffer vegetation + humus feedback
            h_n = float(humus_norm[y, x])
            if h_n < 0.0:
                h_n = 0.0
            elif h_n > 1.0:
                h_n = 1.0
            w_clim = float(clim_moisture_base[y, x]) + delta_w_global
            if w_clim < 0.05:
                w_clim = 0.05
            elif w_clim > 0.95:
                w_clim = 0.95
            w_eff = w_clim + 0.25 * v + 0.18 * h_n
            if w_eff < 0.05:
                w_eff = 0.05
            elif w_eff > 1.0:
                w_eff = 1.0

            # 8. UV exposure (elev**2) and combined alpine slope + ice movement drag
            uv = z * z
            slope_drag = 1.0 + 0.8 * (z - 0.55) if z > 0.55 else 1.0
            ice_drag = 1.0 + 0.45 * ice_eff
            total_drag = slope_drag * ice_drag

            # 9. Local spatial+global solar field (volcanic dust * OU anomaly * albedo absorption;
            #    diurnal curve evaluated per tick in SoilGrid using out_row_daylight)
            abs_ratio = (1.0 - alpha_eff) / 0.68
            if abs_ratio < 0.32:
                abs_ratio = 0.32
            elif abs_ratio > 1.30:
                abs_ratio = 1.30
            solar_loc = solar_global_mult * abs_ratio

            out_temp[y, x] = t_loc
            out_albedo[y, x] = alpha_eff
            out_ice[y, x] = ice_eff
            out_moisture[y, x] = w_eff
            out_uv[y, x] = uv
            out_drag[y, x] = total_drag
            out_solar[y, x] = solar_loc

            sum_t += t_loc
            if t_loc < min_t:
                min_t = t_loc
            if t_loc > max_t:
                max_t = t_loc
            if ice_eff >= 0.5:
                ice_cells += 1
            sum_alpha += alpha_eff
            sum_w += w_eff
            sum_uv += uv
            if geo >= 0.45:
                sum_ref_t += t_loc
                ref_cells += 1

    inv_cells = 1.0 / float(total_cells) if total_cells > 0 else 0.0
    mean_t = sum_t * inv_cells
    ref_mean_t = (sum_ref_t / float(ref_cells)) if ref_cells > 0 else mean_t
    return (
        mean_t,
        min_t if total_cells > 0 else 20.0,
        max_t if total_cells > 0 else 20.0,
        float(ice_cells) * inv_cells,
        sum_alpha * inv_cells,
        sum_w * inv_cells,
        ref_mean_t,
        sum_uv * inv_cells,
    )


@njit(nogil=True, cache=True)
def compute_climate_fields_numba(
    elevation: np.ndarray,
    geothermal: np.ndarray,
    latitude_offset: np.ndarray,
    clim_moisture_base: np.ndarray,
    canopy_biomass: np.ndarray,
    humus_norm: np.ndarray,
    shelter_buffer: np.ndarray,
    base_temp_c: float,
    lapse_rate_c: float,
    equator_season_amp_c: float,
    polar_season_extra_c: float,
    season_sin: float,
    global_delta_t_c: float,
    diurnal_delta_t_c: float,
    delta_w_global: float,
    geo_max_warm_c: float,
    geo_thermostat_c: float,
    albedo_cooling_coeff: float,
    solar_dust_mult: float,
    daylight_ratio: float,
    time_of_day: float,
    out_temp: np.ndarray,
    out_temp_ambient: np.ndarray,
    out_albedo: np.ndarray,
    out_ice: np.ndarray,
    out_moisture: np.ndarray,
    out_uv: np.ndarray,
    out_drag: np.ndarray,
    out_solar: np.ndarray,
) -> Tuple[float, float, float, float, float, float]:
    """Backward-compatible 6-tuple wrapper over ``compute_climate_fields_ext_numba``."""
    row_dl_buf = np.empty(elevation.shape[0], dtype=np.float32)
    mean_t, min_t, max_t, ice_frac, mean_alpha, mean_w, _, _ = compute_climate_fields_ext_numba(
        elevation,
        geothermal,
        latitude_offset,
        clim_moisture_base,
        canopy_biomass,
        humus_norm,
        shelter_buffer,
        base_temp_c,
        lapse_rate_c,
        equator_season_amp_c,
        polar_season_extra_c,
        season_sin,
        global_delta_t_c,
        diurnal_delta_t_c,
        delta_w_global,
        geo_max_warm_c,
        geo_thermostat_c,
        albedo_cooling_coeff,
        solar_dust_mult,
        daylight_ratio,
        time_of_day,
        out_temp,
        out_temp_ambient,
        out_albedo,
        out_ice,
        out_moisture,
        out_uv,
        out_drag,
        out_solar,
        row_dl_buf,
    )
    return mean_t, min_t, max_t, ice_frac, mean_alpha, mean_w


# ---------------------------------------------------------------------------
# Procedural Coherent 3-Octave Topography Generator (Deterministic)
# ---------------------------------------------------------------------------

def _generate_coherent_elevation(
    ny: int,
    nx: int,
    rng: np.random.Generator,
    phase_shift: float = 0.0,
    wave_params: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Generate deterministic 3-octave coherent elevation map in [0.0, 1.0].

    Returns ``(elevation_f32, wave_params)`` so millennial tectonic drift can smoothly evolve
    ``phase_shift`` without regenerating random parameters.
    """
    if wave_params is None:
        # 3 octaves x 4 directional waves = 12 smooth coherent basis components
        freqs_y = np.array([1.0, 1.3, 1.8, 0.7, 2.4, 3.1, 2.1, 3.5, 5.2, 6.1, 4.7, 5.8], dtype=np.float64)
        freqs_x = np.array([1.2, 0.8, 1.5, 1.9, 2.8, 2.2, 3.4, 2.6, 5.6, 4.9, 6.3, 5.1], dtype=np.float64)
        amps = np.array([0.42, 0.38, 0.32, 0.30, 0.22, 0.20, 0.18, 0.16, 0.10, 0.09, 0.08, 0.07], dtype=np.float64)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=12).astype(np.float64)
        wave_params = (freqs_y, freqs_x, amps, phases)
    else:
        freqs_y, freqs_x, amps, phases = wave_params

    yy = np.linspace(0.0, 2.0 * math.pi, ny, dtype=np.float64)[:, None]
    xx = np.linspace(0.0, 2.0 * math.pi, nx, dtype=np.float64)[None, :]

    acc = np.zeros((ny, nx), dtype=np.float64)
    for k in range(len(amps)):
        acc += amps[k] * np.sin(
            freqs_y[k] * yy + freqs_x[k] * xx + phases[k] + phase_shift * (0.5 + 0.15 * k)
        )

    lo = float(np.min(acc))
    hi = float(np.max(acc))
    span = hi - lo if hi > lo + 1e-9 else 1.0
    norm = (acc - lo) / span
    # Slightly sharpen ridges while keeping rich lowland/valley fraction
    elev = np.clip(norm ** 1.15, 0.0, 1.0).astype(np.float32)
    return elev, wave_params


def _generate_geothermal_basins(
    ny: int,
    nx: int,
    n_basins: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Tuple[Tuple[float, float, float], ...]]:
    """Place ``n_basins`` (default 2-3) mid-latitude geothermal refugia in y in [0.35*H, 0.70*H]."""
    count = max(1, min(6, int(n_basins)))
    geo = np.zeros((ny, nx), dtype=np.float32)
    yy = np.arange(ny, dtype=np.float64)[:, None]
    xx = np.arange(nx, dtype=np.float64)[None, :]

    basins = []
    y_lo = 0.35 * float(ny)
    y_hi = 0.70 * float(ny)
    x_margin = 0.12 * float(nx)
    x_span = max(1.0, float(nx) - 2.0 * x_margin)

    for i in range(count):
        # Spread basins longitudinally to create distinct Hewitt (2000) allopatric refugia
        frac = (i + 0.5) / float(count)
        jitter_x = float(rng.uniform(-0.08, 0.08)) * x_span
        cx = max(x_margin, min(float(nx) - x_margin, x_margin + frac * x_span + jitter_x))
        cy = float(rng.uniform(y_lo, y_hi))
        radius = float(rng.uniform(3.8, 5.2)) * (min(ny, nx) / 60.0)
        radius = max(2.0, radius)
        inv_2r2 = 1.0 / (2.0 * radius * radius)
        hotspot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) * inv_2r2)
        geo = np.maximum(geo, hotspot.astype(np.float32))
        basins.append((cx, cy, radius))

    return np.clip(geo, 0.0, 1.0).astype(np.float32), tuple(basins)


# ---------------------------------------------------------------------------
# Planetary Climate State & Engine
# ---------------------------------------------------------------------------

@dataclass
class ClimateState:
    """Scalar planetary clock, forcing components, and global epoch telemetry."""
    tick: int = 0
    day: int = 1
    year: int = 1
    year_fraction: float = 0.0
    time_of_day: float = 0.0
    season_id: str = "spring"
    season_label: str = "Frühling"
    epoch_id: str = "temperate"
    epoch_label: str = "Gemäßigt"
    season_sin: float = 0.0
    delta_t_enso_c: float = 0.0
    delta_w_enso: float = 0.0
    delta_t_milank_c: float = 0.0
    delta_t_volcanic_c: float = 0.0
    delta_t_ou_c: float = 0.0
    ou_state: float = 0.0
    dust_optical_depth: float = 0.0
    dust_decay_rate_per_day: float = 0.02
    volcanic_shocks_total: int = 0
    tectonic_phase: float = 0.0
    solar_multiplier: float = 1.0
    global_mean_temp_c: float = 20.0
    min_temp_c: float = 10.0
    max_temp_c: float = 30.0
    refugia_mean_temp_c: float = 20.0
    ice_fraction: float = 0.0
    mean_albedo: float = ALBEDO_BASELINE
    mean_moisture: float = 0.55
    mean_uv: float = 0.25

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PlanetaryClimateEngine:
    """4-timescale planetary climate, 2D topography, Scheffer hysteresis & TPC engine.

    Maintains contiguous ``float32[ny, nx]`` spatial fields (default ``60 x 80``):
    - ``elevation`` (``Z`` in ``[0, 1]``)
    - ``geothermal`` (mid-latitude refugia intensity in ``[0, 1]``)
    - ``temperature`` (``T_local`` in degC)
    - ``temp_ambient`` (``T_amb`` before albedo/geothermal/shelter)
    - ``moisture`` (``W_eff`` in ``[0.05, 1.0]``)
    - ``albedo`` (``alpha`` in ``[0.12, 0.78]``)
    - ``ice_mask`` (``I_ice`` in ``[0, 1]``)
    - ``uv_field`` (``U = elev**2`` in ``[0, 1]``)
    - ``movement_drag`` (alpine slope * ice drag >= 1.0)
    - ``solar_field`` (spatial+global dust/OU/albedo solar multiplier; diurnal evaluated per tick in SoilGrid)
    - ``row_daylight`` (``float32[ny]`` latitude-modulated photoperiod in ``[0.30, 0.92]``)
    """

    def __init__(
        self,
        world_cfg: Optional[WorldConfig] = None,
        seed: int = 42,
        ny: Optional[int] = None,
        nx: Optional[int] = None,
        *,
        tile_size: Optional[float] = None,
    ) -> None:
        self.cfg = world_cfg if world_cfg is not None else WorldConfig()
        # Harmonize tile_size & grid dimensions with SoilGrid (tile_size >= 20, grid >= 4, ceil)
        if tile_size is not None:
            self.tile_size: float = float(max(1.0, float(tile_size)))
        else:
            self.tile_size = float(max(20.0, float(self.cfg.soil_grid_res)))
        default_ny = max(4, math.ceil(float(self.cfg.height) / self.tile_size))
        default_nx = max(4, math.ceil(float(self.cfg.width) / self.tile_size))
        self.ny: int = int(ny) if ny is not None else int(default_ny)
        self.nx: int = int(nx) if nx is not None else int(default_nx)
        self.seed: int = int(seed)
        self.rng: np.random.Generator = np.random.default_rng(self.seed ^ 0x5A17C11A)

        self.days_per_year: int = max(4, int(self.cfg.days_per_year))
        self.ticks_per_day: int = max(1, int(self.cfg.ticks_per_day))
        self.epochs_enabled: bool = bool(self.cfg.climate_epochs_enabled)

        # Static / slow-evolving geography
        self.latitude_offset: np.ndarray = np.linspace(
            float(self.cfg.climate_polar_offset_c),
            float(self.cfg.climate_tropical_offset_c),
            self.ny,
            dtype=np.float32,
        )
        self.elevation, self._wave_params = _generate_coherent_elevation(
            self.ny, self.nx, self.rng, phase_shift=0.0
        )
        self.geothermal, self.geothermal_basins = _generate_geothermal_basins(
            self.ny, self.nx, int(self.cfg.climate_geothermal_basins), self.rng
        )
        self._refugia_mask: np.ndarray = self.geothermal >= 0.45

        # Base climatic moisture belt: humid tropical/mid-latitude, slightly drier alpine peaks
        lat_t = np.linspace(0.0, 1.0, self.ny, dtype=np.float32)[:, None]
        # Slightly drier subtropical belt around lat_t=0.65, wet equator lat_t=1.0, moderate north
        lat_moist = 0.48 + 0.18 * np.sin(math.pi * lat_t) + 0.08 * lat_t
        self.clim_moisture_base: np.ndarray = np.clip(
            lat_moist - 0.14 * np.maximum(0.0, self.elevation - 0.50),
            0.18,
            0.82,
        ).astype(np.float32)

        # Dynamic 2D fields (contiguous float32)
        self.temperature: np.ndarray = np.full((self.ny, self.nx), float(self.cfg.climate_base_temp_c), dtype=np.float32)
        self.temp_ambient: np.ndarray = self.temperature.copy()
        self.albedo: np.ndarray = np.full((self.ny, self.nx), ALBEDO_BASELINE, dtype=np.float32)
        self.ice_mask: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.moisture: np.ndarray = self.clim_moisture_base.copy()
        self.uv_field: np.ndarray = (self.elevation * self.elevation).astype(np.float32)
        self.movement_drag: np.ndarray = np.ones((self.ny, self.nx), dtype=np.float32)
        self.solar_field: np.ndarray = np.ones((self.ny, self.nx), dtype=np.float32)
        self.row_daylight: np.ndarray = np.full(
            self.ny, float(self.cfg.daylight_ratio), dtype=np.float32
        )

        # Default zero feedback buffers when caller does not supply live canopy/humus/shelter
        self._zero_grid: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float32)

        self.state: ClimateState = ClimateState()
        self._last_day_stepped: int = 0
        self._last_tectonic_year: int = 0

        # Initialize fields at tick 0
        self.update_fields(tick=0)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "tile_size") or self.tile_size is None:
            self.tile_size = float(max(20.0, float(getattr(self.cfg, "soil_grid_res", 100.0))))
        if not hasattr(self, "row_daylight") or self.row_daylight is None or len(self.row_daylight) != self.ny:
            dl = float(getattr(self.cfg, "daylight_ratio", 0.68))
            self.row_daylight = np.full(self.ny, dl, dtype=np.float32)
        if not hasattr(self, "_zero_grid") or self._zero_grid is None or self._zero_grid.shape != (self.ny, self.nx):
            self._zero_grid = np.zeros((self.ny, self.nx), dtype=np.float32)

    # ------------------------------------------------------------------
    # Planetary Clock & Forcing Evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def classify_season(year_fraction: float) -> Tuple[str, str]:
        """Map ``year_fraction in [0, 1)`` to canonical season id and German display label."""
        p = year_fraction % 1.0
        if 0.125 <= p < 0.375:
            return "summer", SEASON_LABELS["summer"]
        if 0.375 <= p < 0.625:
            return "autumn", SEASON_LABELS["autumn"]
        if 0.625 <= p < 0.875:
            return "winter", SEASON_LABELS["winter"]
        return "spring", SEASON_LABELS["spring"]

    @staticmethod
    def classify_epoch(delta_t_milank: float, dust_optical_depth: float) -> Tuple[str, str]:
        """Classify planetary climate epoch for HUD and century analytics."""
        if dust_optical_depth >= 0.12:
            return "volcanic_winter", EPOCH_LABELS["volcanic_winter"]
        if delta_t_milank <= -4.5:
            return "glacial", EPOCH_LABELS["glacial"]
        if delta_t_milank <= -1.5:
            return "cooling", EPOCH_LABELS["cooling"]
        if delta_t_milank >= 4.5:
            return "greenhouse", EPOCH_LABELS["greenhouse"]
        if delta_t_milank >= 1.5:
            return "interglacial_warm", EPOCH_LABELS["interglacial_warm"]
        return "temperate", EPOCH_LABELS["temperate"]

    def _eval_milankovitch_delta_t(self, t_years: float) -> float:
        """Phase-shifted Milankovitch orbital forcing starting at 0.0 C ('temperate') at t=0."""
        maj_y = max(1.0, float(self.cfg.climate_milankovitch_major_years))
        min_y = max(1.0, float(self.cfg.climate_milankovitch_minor_years))
        maj_a = float(self.cfg.climate_milankovitch_major_amp_c)
        min_a = float(self.cfg.climate_milankovitch_minor_amp_c)
        return (
            maj_a * math.sin(2.0 * math.pi * t_years / maj_y)
            + min_a * math.sin(2.0 * math.pi * t_years / min_y)
        )

    def trigger_volcanic_shock(
        self,
        optical_depth: Optional[float] = None,
        decay_years: Optional[float] = None,
    ) -> float:
        """Inject a volcanic winter / bolide dust shock into atmospheric optical depth."""
        d_tau = float(optical_depth) if optical_depth is not None else float(self.rng.uniform(0.25, 0.55))
        d_tau = max(0.0, min(1.0, d_tau))
        d_years = float(decay_years) if decay_years is not None else float(self.rng.uniform(0.30, 0.70))
        d_years = max(0.05, d_years)
        self.days_per_year = max(4, int(self.cfg.days_per_year))
        self.state.dust_optical_depth = min(1.2, self.state.dust_optical_depth + d_tau)
        self.state.dust_decay_rate_per_day = 1.0 / max(1.0, d_years * float(self.days_per_year))
        self.state.volcanic_shocks_total += 1
        if self.epochs_enabled:
            self.state.delta_t_volcanic_c = -8.0 * float(self.state.dust_optical_depth)
            solar_dust_mult = math.exp(-float(self.state.dust_optical_depth))
            ou_solar_mod = max(0.55, min(1.45, 1.0 + 0.5 * float(self.state.ou_state)))
            self.state.solar_multiplier = solar_dust_mult * ou_solar_mod
            ep_id, ep_lbl = self.classify_epoch(self.state.delta_t_milank_c, self.state.dust_optical_depth)
            self.state.epoch_id = ep_id
            self.state.epoch_label = ep_lbl
        return d_tau

    def step_day(self, day_number: Optional[int] = None, n_days: int = 1) -> ClimateState:
        """Advance stochastic daily processes (OU red noise, volcanic Poisson shocks, dust decay, tectonics)."""
        dt_days = max(1, int(n_days))
        self.days_per_year = max(4, int(self.cfg.days_per_year))
        self.ticks_per_day = max(1, int(self.cfg.ticks_per_day))
        t_year = float(self.days_per_year)

        if self.epochs_enabled:
            # 1. Exact discrete OU AR(1) red noise (tau = 2 * T_year, sigma = 0.14)
            tau_ou = max(1.0, float(self.cfg.climate_ou_tau_years) * t_year)
            sigma_ou = max(0.0, float(self.cfg.climate_ou_sigma))
            if sigma_ou > 0.0:
                alpha = math.exp(-float(dt_days) / tau_ou)
                std = sigma_ou * math.sqrt(max(0.0, 1.0 - alpha * alpha))
                x = alpha * self.state.ou_state + std * float(self.rng.normal())
                self.state.ou_state = max(-0.65, min(0.65, x))

            # 2. Decay existing volcanic dust optical depth
            if self.state.dust_optical_depth > 0.0:
                decay = math.exp(-self.state.dust_decay_rate_per_day * float(dt_days))
                self.state.dust_optical_depth *= decay
                if self.state.dust_optical_depth < 1e-5:
                    self.state.dust_optical_depth = 0.0

            # 3. Poisson volcanic/bolide shock arrivals (lambda = 0.025 / T_year per day)
            rate = max(0.0, float(self.cfg.climate_volcanic_rate_per_year)) * (float(dt_days) / t_year)
            if rate > 0.0:
                n_shocks = int(self.rng.poisson(rate))
                for _ in range(n_shocks):
                    self.trigger_volcanic_shock()

        target_day = int(day_number) if day_number is not None else (self._last_day_stepped + dt_days)
        self._last_day_stepped = target_day

        # 4. Millennial tectonic drift updated once per simulated year
        cur_year = int(max(0, target_day) // self.days_per_year)
        if self.epochs_enabled and cur_year > self._last_tectonic_year:
            dy = cur_year - self._last_tectonic_year
            drift_rate = float(self.cfg.climate_tectonic_drift_rate)
            if drift_rate != 0.0:
                self.state.tectonic_phase += drift_rate * float(dy)
                self.elevation, _ = _generate_coherent_elevation(
                    self.ny, self.nx, self.rng,
                    phase_shift=self.state.tectonic_phase,
                    wave_params=self._wave_params,
                )
                lat_t = np.linspace(0.0, 1.0, self.ny, dtype=np.float32)[:, None]
                lat_moist = 0.48 + 0.18 * np.sin(math.pi * lat_t) + 0.08 * lat_t
                self.clim_moisture_base = np.clip(
                    lat_moist - 0.14 * np.maximum(0.0, self.elevation - 0.50),
                    0.18,
                    0.82,
                ).astype(np.float32)
            self._last_tectonic_year = cur_year

        # 5. Refresh scalar epoch & solar forcing immediately so transitions/eruptions are visible same-day
        t_years = float(max(0, target_day)) / t_year
        if self.epochs_enabled:
            delta_t_milank = self._eval_milankovitch_delta_t(t_years)
            delta_t_volc = -8.0 * float(self.state.dust_optical_depth)
            delta_t_ou = 5.0 * float(self.state.ou_state)
            solar_dust_mult = math.exp(-float(self.state.dust_optical_depth))
            ou_solar_mod = max(0.55, min(1.45, 1.0 + 0.5 * float(self.state.ou_state)))
            solar_mult = solar_dust_mult * ou_solar_mod
        else:
            delta_t_milank = 0.0
            delta_t_volc = 0.0
            delta_t_ou = 0.0
            solar_mult = 1.0

        epoch_id, epoch_label = self.classify_epoch(delta_t_milank, self.state.dust_optical_depth)
        st = self.state
        st.delta_t_milank_c = delta_t_milank
        st.delta_t_volcanic_c = delta_t_volc
        st.delta_t_ou_c = delta_t_ou
        st.epoch_id = epoch_id
        st.epoch_label = epoch_label
        st.solar_multiplier = solar_mult
        return st

    def update_fields(
        self,
        tick: int,
        canopy_biomass: Optional[np.ndarray] = None,
        humus_norm: Optional[np.ndarray] = None,
        shelter_buffer: Optional[np.ndarray] = None,
        step_stochastic: bool = False,
        day_number: Optional[int] = None,
        time_of_day: Optional[float] = None,
    ) -> ClimateState:
        """Recompute 2D climate fields at simulation ``tick`` (designed for 10-tick stride + day boundaries).

        When ``day_number`` (1-based, matching ``SimulationWorld.day_number``) and/or ``time_of_day``
        (in ``[0, 1)``) are supplied, uses them directly so live ``ticks_per_day`` edits never cause
        instantaneous planetary clock jumps.
        """
        t_int = max(0, int(tick))
        tpd = max(1, int(self.cfg.ticks_per_day))
        self.ticks_per_day = tpd
        self.days_per_year = max(4, int(self.cfg.days_per_year))

        if day_number is not None:
            day_idx = max(0, int(day_number) - 1)
        else:
            day_idx = t_int // tpd

        if time_of_day is not None:
            tod = float(time_of_day) % 1.0
        else:
            tod = float(t_int % tpd) / float(tpd)

        t_days = float(day_idx) + tod

        if step_stochastic and day_idx > self._last_day_stepped:
            self.step_day(day_number=day_idx, n_days=day_idx - self._last_day_stepped)

        t_year = float(self.days_per_year)
        t_years = t_days / t_year
        year_num = int(t_years) + 1
        year_frac = t_years - math.floor(t_years)

        season_id, season_label = self.classify_season(year_frac)
        season_sin = math.sin(2.0 * math.pi * t_days / t_year)

        if self.epochs_enabled:
            enso_period = max(1.0, float(self.cfg.climate_enso_period_years))
            enso_phase = 2.0 * math.pi * t_years / enso_period
            delta_t_enso = float(self.cfg.climate_enso_temp_amp_c) * math.sin(enso_phase)
            delta_w_enso = float(self.cfg.climate_enso_moisture_amp) * math.sin(enso_phase + 0.4)

            delta_t_milank = self._eval_milankovitch_delta_t(t_years)
            delta_t_volc = -8.0 * float(self.state.dust_optical_depth)
            delta_t_ou = 5.0 * float(self.state.ou_state)
            delta_w_ou = 0.5 * float(self.state.ou_state)
            solar_dust_mult = math.exp(-float(self.state.dust_optical_depth))
            ou_solar_mod = max(0.55, min(1.45, 1.0 + 0.5 * float(self.state.ou_state)))
            solar_mult = solar_dust_mult * ou_solar_mod
        else:
            delta_t_enso = 0.0
            delta_w_enso = 0.0
            delta_t_milank = 0.0
            delta_t_volc = 0.0
            delta_t_ou = 0.0
            delta_w_ou = 0.0
            solar_mult = 1.0

        # Gentle diurnal temperature cycle (+/- 1.0 degC, peaking mid-afternoon)
        dl = float(self.cfg.daylight_ratio)
        if tod < dl:
            diurnal_dt = 1.0 * math.sin(math.pi * tod / max(0.05, dl)) - 0.35
        else:
            diurnal_dt = -0.65

        global_dt = delta_t_enso + delta_t_milank + delta_t_volc + delta_t_ou
        delta_w_global = delta_w_enso + delta_w_ou

        canopy_arr = (
            self._zero_grid
            if canopy_biomass is None
            else (
                canopy_biomass
                if (isinstance(canopy_biomass, np.ndarray) and canopy_biomass.dtype == np.float32)
                else np.asarray(canopy_biomass, dtype=np.float32)
            )
        )
        humus_arr = (
            self._zero_grid
            if humus_norm is None
            else (
                humus_norm
                if (isinstance(humus_norm, np.ndarray) and humus_norm.dtype == np.float32)
                else np.asarray(humus_norm, dtype=np.float32)
            )
        )
        shelter_arr = (
            self._zero_grid
            if shelter_buffer is None
            else (
                shelter_buffer
                if (isinstance(shelter_buffer, np.ndarray) and shelter_buffer.dtype == np.float32)
                else np.asarray(shelter_buffer, dtype=np.float32)
            )
        )
        if not hasattr(self, "row_daylight") or self.row_daylight is None or len(self.row_daylight) != self.ny:
            self.row_daylight = np.full(self.ny, dl, dtype=np.float32)

        (
            mean_t,
            min_t,
            max_t,
            ice_frac,
            mean_alpha,
            mean_w,
            refugia_temp,
            mean_uv,
        ) = compute_climate_fields_ext_numba(
            self.elevation,
            self.geothermal,
            self.latitude_offset,
            self.clim_moisture_base,
            canopy_arr,
            humus_arr,
            shelter_arr,
            float(self.cfg.climate_base_temp_c),
            float(self.cfg.climate_lapse_rate_c),
            float(self.cfg.climate_equator_season_amp_c),
            float(self.cfg.climate_polar_season_extra_c),
            float(season_sin),
            float(global_dt),
            float(diurnal_dt),
            float(delta_w_global),
            float(self.cfg.climate_geothermal_max_warm_c),
            float(self.cfg.climate_geothermal_thermostat_c),
            float(self.cfg.climate_albedo_cooling_coeff),
            float(solar_mult),
            dl,
            float(tod),
            self.temperature,
            self.temp_ambient,
            self.albedo,
            self.ice_mask,
            self.moisture,
            self.uv_field,
            self.movement_drag,
            self.solar_field,
            self.row_daylight,
        )

        epoch_id, epoch_label = self.classify_epoch(delta_t_milank, self.state.dust_optical_depth)

        st = self.state
        st.tick = t_int
        st.day = day_idx + 1
        st.year = year_num
        st.year_fraction = year_frac
        st.time_of_day = tod
        st.season_id = season_id
        st.season_label = season_label
        st.epoch_id = epoch_id
        st.epoch_label = epoch_label
        st.season_sin = season_sin
        st.delta_t_enso_c = delta_t_enso
        st.delta_w_enso = delta_w_enso
        st.delta_t_milank_c = delta_t_milank
        st.delta_t_volcanic_c = delta_t_volc
        st.delta_t_ou_c = delta_t_ou
        st.solar_multiplier = solar_mult
        st.global_mean_temp_c = float(mean_t)
        st.min_temp_c = float(min_t)
        st.max_temp_c = float(max_t)
        st.refugia_mean_temp_c = float(refugia_temp)
        st.ice_fraction = float(ice_frac)
        st.mean_albedo = float(mean_alpha)
        st.mean_moisture = float(mean_w)
        st.mean_uv = float(mean_uv)
        return st

    # ------------------------------------------------------------------
    # Point Sampling, Compatibility & Serialization Helpers
    # ------------------------------------------------------------------

    def world_to_tile(self, x: float, y: float) -> Tuple[int, int]:
        """Map world coordinates ``(x, y)`` to clipped grid indices ``(ty, tx)``."""
        ts = float(getattr(self, "tile_size", max(20.0, float(self.cfg.soil_grid_res))))
        inv_res = 1.0 / max(1.0, ts)
        tx = int(x * inv_res)
        ty = int(y * inv_res)
        if tx < 0:
            tx = 0
        elif tx >= self.nx:
            tx = self.nx - 1
        if ty < 0:
            ty = 0
        elif ty >= self.ny:
            ty = self.ny - 1
        return ty, tx

    def sample_at(self, x: float, y: float) -> Dict[str, float]:
        """Sample local climate properties at continuous world coordinates ``(x, y)``."""
        ty, tx = self.world_to_tile(x, y)
        return {
            "temperature": float(self.temperature[ty, tx]),
            "moisture": float(self.moisture[ty, tx]),
            "elevation": float(self.elevation[ty, tx]),
            "geothermal": float(self.geothermal[ty, tx]),
            "uv": float(self.uv_field[ty, tx]),
            "albedo": float(self.albedo[ty, tx]),
            "ice": float(self.ice_mask[ty, tx]),
            "movement_drag": float(self.movement_drag[ty, tx]),
        }

    def get_season_tuple(self) -> Tuple[str, str, float, float, float]:
        """Return v4-compatible 5-tuple ``(season_id, season_label, food_mult, germ_bias, met_mult)``."""
        sid = self.state.season_id
        if sid == "spring":
            return ("spring", SEASON_LABELS["spring"], 1.15, 0.14, 0.96)
        if sid == "summer":
            return ("summer", SEASON_LABELS["summer"], 1.25, 0.20, 0.94)
        if sid == "autumn":
            return ("autumn", SEASON_LABELS["autumn"], 0.92, 0.10, 1.04)
        return ("winter", SEASON_LABELS["winter"], 0.65, 0.05, 1.14)

    def get_summary(self) -> Dict[str, Any]:
        """Return HUD and ``/api/analytics/climate`` epoch telemetry dictionary."""
        d = self.state.to_dict()
        d["days_per_year"] = self.days_per_year
        d["grid_shape"] = [self.ny, self.nx]
        ts = float(getattr(self, "tile_size", max(20.0, float(self.cfg.soil_grid_res))))
        d["geothermal_basins"] = [
            {"x": round(cx * ts, 1),
             "y": round(cy * ts, 1),
             "radius": round(r * ts, 1)}
            for (cx, cy, r) in self.geothermal_basins
        ]
        return d

    def export_uint8_layer(self, layer_name: str) -> np.ndarray:
        """Normalize a 2D climate field into a compact ``uint8[ny, nx]`` array for WS Binary v2."""
        if layer_name == "temperature":
            # Map [TEMP_UINT8_MIN (-20 degC), TEMP_UINT8_MAX (+50 degC)] -> [0, 255]
            norm = np.clip(
                (self.temperature - TEMP_UINT8_MIN) / (TEMP_UINT8_MAX - TEMP_UINT8_MIN),
                0.0,
                1.0,
            )
        elif layer_name == "elevation":
            norm = np.clip(self.elevation, 0.0, 1.0)
        elif layer_name == "moisture":
            norm = np.clip(self.moisture, 0.0, 1.0)
        elif layer_name == "albedo":
            norm = np.clip((self.albedo - ALBEDO_MIN) / (ALBEDO_MAX - ALBEDO_MIN), 0.0, 1.0)
        elif layer_name == "ice":
            norm = np.clip(self.ice_mask, 0.0, 1.0)
        elif layer_name == "uv":
            norm = np.clip(self.uv_field, 0.0, 1.0)
        elif layer_name == "geothermal":
            norm = np.clip(self.geothermal, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown climate layer: {layer_name!r}")
        return np.rint(norm * 255.0).astype(np.uint8)
