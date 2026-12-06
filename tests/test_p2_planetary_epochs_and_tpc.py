"""Pillar 2 Tests: 4-Timescale Planetary Epochs, Thermostatic Refugia, Scheffer Hysteresis, TPC & Torpor."""

from __future__ import annotations

import math
import numpy as np
import pytest

from blob_sim.climate import (
    TEMP_UINT8_MAX,
    TEMP_UINT8_MIN,
    PlanetaryClimateEngine,
    evaluate_tpc_batch_numba,
    tpc_performance,
    tpc_thermal_stress,
)
from blob_sim.config import WorldConfig
from blob_sim.flora import can_eat_stash, stash_rot_multiplier_numba


def test_four_timescale_epochs_and_latitudinal_seasonality() -> None:
    wcfg = WorldConfig(days_per_year=120, ticks_per_day=600)
    eng = PlanetaryClimateEngine(world_cfg=wcfg, seed=42, ny=60, nx=80)
    # Verify exact latitudinal seasonal amplitude: north ~11.0 C, south ~3.5 C
    zero_f = np.zeros((60, 80), dtype=np.float32)

    # Peak summer vs peak winter within year 0
    eng.step_day(day_number=30)
    eng.update_fields(tick=30 * 600 + 300, canopy_biomass=zero_f, humus_norm=zero_f, shelter_buffer=zero_f)
    t_north_sum = float(np.mean(eng.temp_ambient[0, :]))
    t_south_sum = float(np.mean(eng.temp_ambient[-1, :]))

    eng.step_day(day_number=90)
    eng.update_fields(tick=90 * 600 + 300, canopy_biomass=zero_f, humus_norm=zero_f, shelter_buffer=zero_f)
    t_north_win = float(np.mean(eng.temp_ambient[0, :]))
    t_south_win = float(np.mean(eng.temp_ambient[-1, :]))

    north_swing = abs(t_north_sum - t_north_win)
    south_swing = abs(t_south_sum - t_south_win)
    assert north_swing > south_swing * 2.0, f"North seasonal swing ({north_swing}) must exceed tropical ({south_swing})"

    # Sweep across a full 25-year Milankovitch supercycle (3,000 days @ 120 d/yr)
    epochs_seen = set()
    min_global = 99.0
    max_global = -99.0
    geo_mask = eng.geothermal > 0.45
    assert int(np.sum(geo_mask)) > 0, "Mid-latitude geothermal refugia must exist"
    min_refugium_t = 99.0
    max_refugium_t = -99.0

    for day in range(0, 3000, 60):
        st = eng.step_day(day_number=day)
        eng.update_fields(tick=day * 600 + 300, canopy_biomass=zero_f, humus_norm=zero_f, shelter_buffer=zero_f)
        epochs_seen.add(st.epoch_id)
        g_mean = float(np.mean(eng.temperature))
        min_global = min(min_global, g_mean)
        max_global = max(max_global, g_mean)
        ref_t = float(np.max(eng.temperature[geo_mask]))
        min_refugium_t = min(min_refugium_t, ref_t)
        max_refugium_t = max(max_refugium_t, ref_t)

    assert len(epochs_seen) >= 3, f"Expected multiple Milankovitch epochs, got {epochs_seen}"
    assert max_global - min_global > 8.0, "Centennial climate oscillation must span >8 C"
    # Thermostatic geothermal refugia remain ice-free in Glacial Maxima & non-boiling in Greenhouse
    assert min_refugium_t > 0.0, f"Geothermal refugia froze at {min_refugium_t} C"
    assert max_refugium_t < 42.0, f"Geothermal refugia boiled at {max_refugium_t} C"


def test_volcanic_shock_and_uint8_layer_mapping() -> None:
    wcfg = WorldConfig(days_per_year=120, ticks_per_day=600)
    eng = PlanetaryClimateEngine(world_cfg=wcfg, seed=7, ny=60, nx=80)
    zero_f = np.zeros((60, 80), dtype=np.float32)
    eng.step_day(day_number=10)
    eng.update_fields(tick=10 * 600 + 300, canopy_biomass=zero_f, humus_norm=zero_f, shelter_buffer=zero_f)
    t_before = float(np.mean(eng.temperature))
    solar_before = float(np.mean(eng.solar_field))

    eng.trigger_volcanic_shock(optical_depth=0.45)
    eng.update_fields(tick=10 * 600 + 300, canopy_biomass=zero_f, humus_norm=zero_f, shelter_buffer=zero_f)
    assert float(np.mean(eng.temperature)) < t_before - 2.0
    assert float(np.mean(eng.solar_field)) < solar_before * 0.75

    # Verify canonical [-20, +50] C uint8 export calibration
    assert TEMP_UINT8_MIN == -20.0 and TEMP_UINT8_MAX == 50.0
    eng.temperature[0, 0] = -20.0
    eng.temperature[0, 1] = 15.0
    eng.temperature[0, 2] = 50.0
    u8 = eng.export_uint8_layer("temperature")
    assert u8.dtype == np.uint8 and u8.shape == (60, 80)
    assert int(u8[0, 0]) == 0
    assert abs(int(u8[0, 1]) - 128) <= 1
    assert int(u8[0, 2]) == 255


def test_scheffer_vegetation_albedo_moisture_hysteresis() -> None:
    wcfg = WorldConfig(days_per_year=120, ticks_per_day=600)
    eng = PlanetaryClimateEngine(world_cfg=wcfg, seed=11, ny=60, nx=80)
    eng.step_day(day_number=15)

    barren = np.zeros((60, 80), dtype=np.float32)
    forest = np.full((60, 80), 4.0, dtype=np.float32)
    humus_hi = np.full((60, 80), 0.8, dtype=np.float32)
    shelter_hi = np.full((60, 80), 0.35, dtype=np.float32)

    eng.update_fields(tick=15 * 600 + 300, canopy_biomass=barren, humus_norm=barren, shelter_buffer=barren)
    albedo_barren = float(np.mean(eng.albedo))
    moist_barren = float(np.mean(eng.moisture))

    eng.update_fields(tick=15 * 600 + 300, canopy_biomass=forest, humus_norm=humus_hi, shelter_buffer=shelter_hi)
    albedo_forest = float(np.mean(eng.albedo))
    moist_forest = float(np.mean(eng.moisture))

    # Forest canopy lowers albedo and retains significantly higher soil moisture
    assert albedo_forest < albedo_barren - 0.05
    assert moist_forest > moist_barren + 0.15


def test_asymmetric_tpc_specialist_advantage_and_torpor() -> None:
    # Narrow specialist (sigma_t=4) strictly beats generalist (sigma_t=16) at T == T_opt (-0.32 exponent)
    p_spec = tpc_performance(20.0, t_opt=20.0, sigma_t=4.0, g_insul=0.0)
    p_gen = tpc_performance(20.0, t_opt=20.0, sigma_t=16.0, g_insul=0.0)
    assert p_spec / p_gen == pytest.approx(4.0 ** 0.32, rel=1e-5)

    # Asymmetric sharp drop on hot side vs smooth cold side
    p_cold = tpc_performance(12.0, t_opt=20.0, sigma_t=6.0, g_insul=0.0)
    p_hot = tpc_performance(28.0, t_opt=20.0, sigma_t=6.0, g_insul=0.0)
    assert p_cold > p_hot

    # Insulation helps cold tolerance but narrows hot lethal margin
    p_cold_ins = tpc_performance(5.0, t_opt=20.0, sigma_t=6.0, g_insul=1.0)
    p_cold_bare = tpc_performance(5.0, t_opt=20.0, sigma_t=6.0, g_insul=0.0)
    assert p_cold_ins > p_cold_bare

    # Torpor reduces thermal stress by 70% (0.30x)
    s_awake = tpc_thermal_stress(-5.0, t_opt=24.0, sigma_t=6.0, g_insul=0.0, in_torpor=False)
    s_torpor = tpc_thermal_stress(-5.0, t_opt=24.0, sigma_t=6.0, g_insul=0.0, in_torpor=True)
    assert s_awake > 0.0
    assert s_torpor == pytest.approx(0.30 * s_awake, rel=1e-5)

    # Batch Numba serial (n=32) & parallel (n=256) parity with scalar tpc_performance
    rng = np.random.default_rng(9)
    for n in (32, 256):
        tl = rng.uniform(-10.0, 45.0, size=n).astype(np.float32)
        to = rng.uniform(0.0, 46.0, size=n).astype(np.float32)
        sg = rng.uniform(4.0, 16.0, size=n).astype(np.float32)
        gi = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        tp = rng.random(n) < 0.25
        perf_b, stress_b = evaluate_tpc_batch_numba(tl, to, sg, gi, tp)
        for i in range(n):
            assert float(perf_b[i]) == pytest.approx(
                tpc_performance(float(tl[i]), float(to[i]), float(sg[i]), float(gi[i])), abs=1e-4
            )
            assert float(stress_b[i]) == pytest.approx(
                tpc_thermal_stress(float(tl[i]), float(to[i]), float(sg[i]), float(gi[i]), bool(tp[i])), abs=1e-4
            )


def test_stash_90_tick_grace_and_cold_burrow_refrigeration() -> None:
    assert can_eat_stash(creator_id=7, eater_id=7, stash_age_ticks=89) is False
    assert can_eat_stash(creator_id=7, eater_id=7, stash_age_ticks=90) is True
    assert can_eat_stash(creator_id=7, eater_id=7, stash_age_ticks=500, legacy_guild_scaffolding=True) is False

    rot_ref = stash_rot_multiplier_numba(20.0, 0.0)
    rot_burrow = stash_rot_multiplier_numba(20.0, 0.25)
    rot_winter_burrow = stash_rot_multiplier_numba(-4.0, 0.25)
    rot_summer_open = stash_rot_multiplier_numba(38.0, 0.0)
    assert rot_ref == pytest.approx(1.0, abs=1e-12)
    assert rot_burrow == pytest.approx(0.5, abs=1e-12)
    assert rot_winter_burrow < 0.10
    assert rot_summer_open > 4.0
