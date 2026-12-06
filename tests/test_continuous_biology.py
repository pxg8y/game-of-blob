"""Tests for continuous, asynchronous biology and open-ended ecosystem lifecycle."""

import numpy as np
import pytest
from blob_sim.config import WorldConfig
from blob_sim.soil import ENERGY_PER_FOOD
from blob_sim.world import SimulationWorld


def test_continuous_biology_config_defaults():
    """Verify pure Open-Ended biology defaults on WorldConfig."""
    cfg = WorldConfig()
    assert cfg.repro_cooldown_ticks == 0
    assert cfg.max_births_per_tick == 0
    assert cfg.reproduction_food_need == 2.0
    assert cfg.max_population_cap == 0


def test_blob_repro_cooldown_property_and_kinematics():
    """Verify repro_cooldown on Blob synchronizes with _kin_rcooldowns buffer."""
    cfg = WorldConfig(initial_blobs=10)
    world = SimulationWorld(world_cfg=cfg, seed=7)
    world.step(1)

    blob = world.blobs[0]
    assert blob.repro_cooldown == 0
    blob.repro_cooldown = 150
    assert blob.repro_cooldown == 150
    assert world._kin_rcooldowns[blob._kin_idx] == 150

    world.step(1)
    assert blob.repro_cooldown == 149
    assert world._kin_rcooldowns[blob._kin_idx] == 149


def test_asynchronous_birth_midday_with_exact_energy_conservation():
    """
    Verify midday asynchronous birth occurs without midnight stall,
    and system energy remains conserved under First-Law ledger bounds.
    """
    cfg = WorldConfig(
        initial_blobs=16,
        ticks_per_day=400,
        daily_food_spawn=200,
        repro_cooldown_ticks=150,
    )
    world = SimulationWorld(world_cfg=cfg, seed=42)

    for _ in range(50):
        world.step(1)

    assert 0 < world.tick_in_day < (world.world_cfg.ticks_per_day - 5)

    parent = world.blobs[0]
    parent.repro_cooldown = 0
    parent.energy = parent.max_energy * 0.95
    parent.food_today = world.world_cfg.reproduction_food_need
    world._kin_foods_today[parent._kin_idx] = parent.food_today
    parent.env_cooldown = 999
    parent.interaction_cooldown = 999

    drift_before_step = world.get_energy_ledger()["drift_error"]
    pop_before = len(world.blobs)
    world.step(1)

    assert len(world.blobs) >= pop_before + 1
    child = world.blobs[-1]
    assert child.parent_id == parent.id
    assert parent.repro_cooldown >= 149

    assert 20.0 <= child.x <= world.world_cfg.width - 20.0
    assert 20.0 <= child.y <= world.world_cfg.height - 20.0
    assert not world._point_hits_rock(child.x, child.y, pad=4.0)

    ledger = world.get_energy_ledger()
    assert abs(ledger["drift_error"] - drift_before_step) < 1.0


def test_biomass_recycling_on_death():
    """Verify dead blob biomass spawns a carcass that decays 1:1 into soil detritus with 1st-Law closure."""
    cfg = WorldConfig(initial_blobs=10, carcass_decay_rate=0.5)
    world = SimulationWorld(world_cfg=cfg, seed=11)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.initial_system_energy = world.get_system_energy()
    world.step(1)

    blob = world.blobs[0]
    e_before = blob.energy
    f_before = blob.total_food
    expected_units = (max(0.0, e_before) + ENERGY_PER_FOOD * max(0.0, f_before)) / ENERGY_PER_FOOD
    assert expected_units >= 0.12

    detritus_before = float(np.sum(world.soil.detritus))
    foods_before = len(world.foods)

    world._kill_blob(blob, reason="starved test")

    assert len(world.foods) == foods_before + 1
    carcass = world.foods[-1]
    assert carcass.kind == "carcass"
    assert carcass.nutrition == pytest.approx(expected_units, rel=1e-4, abs=1e-3)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-3

    # Decay carcass over multiple lifecycle ticks -> 1:1 into soil detritus
    for _ in range(10):
        world._step_food_lifecycle(1)
        if not any(f.id == carcass.id for f in world.foods):
            break

    assert not any(f.id == carcass.id for f in world.foods)
    detritus_after = float(np.sum(world.soil.detritus))
    assert (detritus_after - detritus_before) == pytest.approx(expected_units, rel=1e-4, abs=1e-3)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-3


def test_three_full_days_simulation_and_telemetry():
    """Verify 3 full days of continuous lifecycle execution with 3 telemetry daily logs."""
    cfg = WorldConfig(
        initial_blobs=20,
        ticks_per_day=60,
        daily_food_spawn=120,
    )
    world = SimulationWorld(world_cfg=cfg, seed=21)

    for _ in range(180):
        world.step(1)

    assert world.day_number == 4
    assert len(world.telemetry.daily_logs) == 3
    days = [d["day"] for d in world.telemetry.daily_logs]
    assert days == [1, 2, 3]

    for log in world.telemetry.daily_logs:
        assert "population" in log
        assert log["population"] > 0
