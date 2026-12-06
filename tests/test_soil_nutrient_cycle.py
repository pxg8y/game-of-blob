"""Unit tests for closed-loop soil nutrient cycle, capacity-weighted diffusion, and energy conservation."""

import math
import numpy as np
from blob_sim.soil import SoilGrid, ENERGY_PER_FOOD


def test_capacity_weighted_diffusion_exact_conservation():
    """Verify that 2D diffusion strictly conserves the total nutrient mass to machine precision."""
    grid = SoilGrid(world_width=1000.0, world_height=800.0, tile_size=100.0, diffusion_rate=0.08, seed=123)
    # Put an asymmetric spike of nutrients in one corner
    grid.nutrients.fill(0.0)
    grid.nutrients[2, 3] = 25.0
    grid.nutrients[5, 5] = 15.0

    init_sum = float(np.sum(grid.nutrients))

    # Run 50 diffusion steps
    for _ in range(50):
        # We call step_soil_diffusion_numba directly via internal buffer
        from blob_sim.soil import step_soil_diffusion_numba
        step_soil_diffusion_numba(grid.nutrients, grid.K, grid._delta_buf, grid.diffusion_rate)

    final_sum = float(np.sum(grid.nutrients))
    assert math.isclose(init_sum, final_sum, rel_tol=1e-5, abs_tol=1e-5)
    # Check that nutrients diffused to neighboring tiles
    assert grid.nutrients[2, 3] < 25.0
    assert grid.nutrients[2, 4] > 0.0
    assert grid.nutrients[3, 3] > 0.0


def test_two_stage_mineralization_exact_conservation():
    """Verify that detritus mineralizes into nutrients 1:1 without exceeding K or dropping mass."""
    grid = SoilGrid(world_width=500.0, world_height=500.0, tile_size=100.0, detritus_decay=0.05, seed=42)
    grid.nutrients.fill(1.0)
    grid.detritus.fill(0.0)
    grid.detritus[1, 1] = 5.0
    grid.K[1, 1] = 10.0

    total_before = float(np.sum(grid.nutrients) + np.sum(grid.detritus))

    from blob_sim.soil import step_soil_mineralization_numba
    step_soil_mineralization_numba(grid.detritus, grid.nutrients, grid.K, grid.detritus_decay)

    total_after = float(np.sum(grid.nutrients) + np.sum(grid.detritus))
    assert math.isclose(total_before, total_after, rel_tol=1e-5, abs_tol=1e-5)
    assert grid.detritus[1, 1] < 5.0
    assert grid.nutrients[1, 1] > 1.0


def test_stochastic_sprouting_1to1_deduction():
    """Verify that sprouting deducts exact fruit_energy from the soil tile."""
    grid = SoilGrid(world_width=600.0, world_height=600.0, tile_size=100.0, p_sprout_max=1.0, fruit_energy=1.0, seed=99)
    # Give tile (2, 2) fully saturated nutrients so sat = 1.0 and p_sprout = 1.0
    grid.nutrients.fill(0.0)
    grid.nutrients[2, 2] = 10.0
    grid.K[2, 2] = 10.0

    sprouts = grid._stochastic_sprouting(max_fruits_per_tile=2)
    assert len(sprouts) == 1
    fx, fy, row, col = sprouts[0]
    assert row == 2 and col == 2
    # Exactly 1.0 deducted (10.0 -> 9.0)
    assert math.isclose(grid.nutrients[2, 2], 9.0, abs_tol=1e-5)
    assert grid.tile_fruit_counts[2, 2] == 1

    # Verify sub-tile jitter
    assert 200.0 < fx < 300.0
    assert 200.0 < fy < 300.0


def test_sensory_sampling_bounds_and_egocentric():
    """Verify that sample_soil_sensory_numba outputs smooth values bounded in [-1, 1]."""
    grid = SoilGrid(world_width=800.0, world_height=600.0, tile_size=100.0, seed=42)
    grid.step(I_sun_base=0.01, time_of_day=0.5, season_mult=1.0)

    xs = np.array([50.0, 250.0, 750.0], dtype=np.float32)
    ys = np.array([50.0, 300.0, 550.0], dtype=np.float32)
    headings = np.array([0.0, math.pi * 0.5, -math.pi * 0.75], dtype=np.float32)

    dx, dy, fert = grid.compute_blob_sensory(xs, ys, headings, egocentric=True)
    assert len(dx) == 3
    for i in range(3):
        assert -1.0 <= dx[i] <= 1.0
        assert -1.0 <= dy[i] <= 1.0
        assert 0.0 <= fert[i] <= 1.0


def test_full_world_energy_ledger_closed_loop():
    """
    Verify complete ecosystem energy balance across 60 continuous ticks:
    dE_system == E_sun_absorbed - E_blob_dissipation - E_soil_loss
    """
    from blob_sim.config import WorldConfig
    from blob_sim.world import SimulationWorld

    cfg = WorldConfig(
        initial_blobs=25,
        width=2000.0,
        height=1500.0,
        ticks_per_day=200,
        soil_grid_res=100.0,
    )

    world = SimulationWorld(world_cfg=cfg, seed=12345)
    assert world.soil is not None

    # Step world and check cumulative ledger
    cumulative_dE_expected = 0.0
    E_initial = world.get_system_energy()

    for _t in range(60):
        world.step(1)
        # Ticks values
        sun_e = world.soil.last_tick_sun * ENERGY_PER_FOOD
        loss_e = world.soil.last_tick_loss * ENERGY_PER_FOOD
        diss_e = world.last_tick_dissipation
        cumulative_dE_expected += (sun_e - loss_e - diss_e)

    E_final = world.get_system_energy()
    actual_dE = E_final - E_initial

    # Exact 1st-Law closure without float32/round drift
    assert math.isclose(actual_dE, cumulative_dE_expected, rel_tol=1e-9, abs_tol=1e-4)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4


def test_soil_config_and_grid_defaults_and_kwargs_override():
    """Verify updated WorldConfig / SoilGrid defaults and explicit kwarg overrides."""
    from blob_sim.config import WorldConfig

    cfg = WorldConfig()
    assert math.isclose(cfg.soil_lambda_loss, 0.000065, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(cfg.soil_abiotic_detritus_decay, 0.0004, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(cfg.soil_p_fungus_max, 0.026, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(cfg.sprout_ripen_rate, 0.0085, rel_tol=0.0, abs_tol=1e-12)
    # Preserve untouched population & reproduction invariants
    assert cfg.reproduction_food_Multiplier == 2.0
    assert cfg.survival_food_need == 1.0
    assert cfg.repro_cooldown_ticks == 0
    assert cfg.max_births_per_tick == 0
    assert cfg.max_population_cap == 0

    default_grid = SoilGrid(world_width=400.0, world_height=400.0, tile_size=100.0, seed=7)
    assert math.isclose(default_grid.lambda_loss, 0.000065, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(default_grid.abiotic_detritus_decay, 0.0004, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(default_grid.p_fungus_max, 0.028, rel_tol=0.0, abs_tol=1e-12)

    custom_grid = SoilGrid(
        world_width=400.0,
        world_height=400.0,
        tile_size=100.0,
        lambda_loss=0.0002,
        abiotic_detritus_decay=0.001,
        p_fungus_max=0.01,
        seed=7,
    )
    assert math.isclose(custom_grid.lambda_loss, 0.0002, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(custom_grid.abiotic_detritus_decay, 0.001, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(custom_grid.p_fungus_max, 0.01, rel_tol=0.0, abs_tol=1e-12)


def test_abiotic_detritus_persistence_and_fungus_sprout_at_078():
    """
    Over 600 ticks without saprophytes (p_fungus_max=0.0), >75% of initial detritus
    persists under default abiotic_detritus_decay; with p_fungus_max > 0 at detritus=0.78,
    fungi sprout with exact 1:1 energy conservation and non-negative detritus.
    """
    # 1. 600 ticks without saprophytes under default abiotic_detritus_decay=0.0004
    grid_no_fungi = SoilGrid(
        world_width=600.0,
        world_height=600.0,
        tile_size=100.0,
        p_sprout_max=0.0,
        p_fungus_max=0.0,
        seed=123,
    )
    grid_no_fungi.detritus.fill(2.0)
    init_det = float(np.sum(grid_no_fungi.detritus))
    for _ in range(600):
        grid_no_fungi.step(I_sun_base=0.0, time_of_day=0.5, season_mult=1.0, is_night=False)
        assert len(grid_no_fungi.last_fungus_coords) == 0

    remaining_frac = float(np.sum(grid_no_fungi.detritus)) / init_det
    assert remaining_frac > 0.75

    # 2. With p_fungus_max > 0 at detritus=0.78 (above 0.72 min_det, below old 0.85),
    #    fungi sprout via step() with exact 1:1 energy conservation.
    grid_fungi = SoilGrid(
        world_width=1000.0,
        world_height=1000.0,
        tile_size=100.0,
        fungus_energy=0.70,
        seed=321,
    )
    grid_fungi.detritus.fill(0.78)
    init_energy = grid_fungi.total_energy()
    total_fungi = 0
    for _ in range(30):
        sprouts = grid_fungi.step(
            I_sun_base=0.0,
            time_of_day=0.0,
            season_mult=1.0,
            is_night=True,
            max_fruits_per_tile=2,
        )
        assert sprouts == []
        total_fungi += len(grid_fungi.last_fungus_coords)
        assert float(np.min(grid_fungi.detritus)) >= 0.0

    assert total_fungi > 0
    spawned_fungus_e = total_fungi * grid_fungi.fungus_energy * ENERGY_PER_FOOD
    loss_e = grid_fungi.cumulative_soil_loss * ENERGY_PER_FOOD
    expected_energy = init_energy - spawned_fungus_e - loss_e
    assert math.isclose(grid_fungi.total_energy(), expected_energy, rel_tol=1e-9, abs_tol=1e-5)

    # 3. Guard: when detritus < fungus_energy (0.78 < 0.80), no sprouting occurs and detritus stays intact
    grid_heavy_fungus = SoilGrid(
        world_width=600.0,
        world_height=600.0,
        tile_size=100.0,
        p_fungus_max=1.0,
        fungus_energy=0.80,
        seed=99,
    )
    grid_heavy_fungus.detritus.fill(0.78)
    det_before = float(np.sum(grid_heavy_fungus.detritus))
    coords_none = grid_heavy_fungus._stochastic_fungus_sprouting(is_night=True, max_fruits_per_tile=2)
    assert coords_none == []
    assert math.isclose(float(np.sum(grid_heavy_fungus.detritus)), det_before, rel_tol=0.0, abs_tol=1e-12)

