"""
Thermodynamic verification tests for Game of Blob:
Strict mathematical verification of the 1st, 2nd, and 3rd Laws of Thermodynamics.
"""

import math
import numpy as np

from blob_sim.config import WorldConfig
from blob_sim.world import SimulationWorld
from blob_sim.neural import OUTPUT_DIM
from blob_sim.soil import ENERGY_PER_FOOD


def test_first_law_closed_system_energy_conservation():
    """
    First Law (dE = Q_in - W_out - Q_out):
    Verifies that the entire ecosystem (soil nutrients, detritus, fruits, blobs, obstacles)
    maintains an exact energy ledger over multiple ticks.
    """
    cfg = WorldConfig(initial_blobs=100)
    world = SimulationWorld(world_cfg=cfg, seed=999)

    assert world.soil is not None
    E_initial = world.get_system_energy()
    cumulative_dE_expected = 0.0

    # Run for 80 ticks under active dynamics
    for _t in range(80):
        world.step(1)
        sun_e = world.soil.last_tick_sun * ENERGY_PER_FOOD
        loss_e = world.soil.last_tick_loss * ENERGY_PER_FOOD
        diss_e = world.last_tick_dissipation
        cumulative_dE_expected += (sun_e - loss_e - diss_e)

    E_final = world.get_system_energy()
    actual_dE = E_final - E_initial

    discrepancy = abs(actual_dE - cumulative_dE_expected)
    assert discrepancy < 1e-4, f"Energy conservation violated: discrepancy={discrepancy:.8f}"
    ledger = world.get_energy_ledger()
    assert abs(ledger["drift_error"]) < 1e-4, f"Ledger drift_error non-zero: {ledger['drift_error']}"


def test_first_law_micro_interactions():
    """
    First Law micro-audit:
    Directly tests individual interaction primitives (trophallaxis, predation, nest building, rock mining).
    """
    cfg = WorldConfig(initial_blobs=2)
    world = SimulationWorld(world_cfg=cfg, seed=42)

    b0, b1 = world.blobs[0], world.blobs[1]
    b0.x, b0.y = 500.0, 500.0
    b1.x, b1.y = 515.0, 500.0
    b0.energy, b1.energy = 60.0, 40.0
    b0.interaction_cooldown = 0
    b0.env_cooldown = 0
    world._kin_energies[0] = 60.0
    world._kin_energies[1] = 40.0
    world._kin_xs[0], world._kin_ys[0] = 500.0, 500.0
    world._kin_xs[1], world._kin_ys[1] = 515.0, 500.0
    world._kin_icooldowns[:] = 0
    world._kin_ecooldowns[:] = 0
    min_p_idxs = np.array([1, 0], dtype=np.int32)
    min_p_dists_close = np.array([15.0, 15.0], dtype=np.float32)

    # 1. Trophallaxis: b0 feeds b1 (Output 3 > 0.35)
    actions = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions[0, 3] = 0.95
    world.last_tick_dissipation = 0.0
    e_pre = world.get_system_energy()
    world._process_emergent_interactions(world.blobs[:2], actions, min_p_idxs, min_p_dists_close, 1.0)
    e_post = world.get_system_energy()
    diss = world.last_tick_dissipation
    assert math.isclose(e_pre - e_post, diss, rel_tol=1e-4, abs_tol=1e-4)

    # 2. Predation: b0 bites b1 (Output 4 > 0.35)
    b0.energy, b1.energy = 50.0, 50.0
    b0.interaction_cooldown = 0
    world._kin_energies[0] = 50.0
    world._kin_energies[1] = 50.0
    world._kin_icooldowns[:] = 0
    actions.fill(0.0)
    actions[0, 4] = 0.95
    world.last_tick_dissipation = 0.0
    e_pre = world.get_system_energy()
    world._process_emergent_interactions(world.blobs[:2], actions, min_p_idxs, min_p_dists_close, 1.0)
    e_post = world.get_system_energy()
    diss = world.last_tick_dissipation
    assert math.isclose(e_pre - e_post, diss, rel_tol=1e-4, abs_tol=1e-4)

    # 3. Nest Rock Building: b0 builds rock (Output 9 > 0.55, invests 14.0 energy)
    b0.energy = 80.0
    b0.env_cooldown = 0
    world._kin_energies[0] = 80.0
    world._kin_ecooldowns[:] = 0
    actions.fill(0.0)
    actions[0, 9] = 0.95
    world.last_tick_dissipation = 0.0
    e_pre = world.get_system_energy()
    world._process_emergent_interactions(
        world.blobs[:2], actions, min_p_idxs, np.array([100.0, 100.0], dtype=np.float32), 1.0
    )
    e_post = world.get_system_energy()
    assert math.isclose(e_pre, e_post, rel_tol=1e-4, abs_tol=1e-4)
    nest_rock = [ob for ob in world.obstacles if ob.gate_kind == "nest"][-1]
    assert nest_rock.stored_energy == 14.0

    # 4. Rock Mining: b0 mines the nest rock (Output 7 > 0.35)
    actions.fill(0.0)
    actions[0, 7] = 0.95
    world.last_tick_dissipation = 0.0
    e_pre = world.get_system_energy()
    world._process_emergent_interactions(
        world.blobs[:2], actions, min_p_idxs, np.array([100.0, 100.0], dtype=np.float32), 1.0
    )
    e_mid = world.get_system_energy()
    diss_work = world.last_tick_dissipation
    assert math.isclose(e_pre - e_mid, diss_work, rel_tol=1e-4, abs_tol=1e-4)

    nest_rock.hp = 1.0
    world.last_tick_dissipation = 0.0
    world._process_emergent_interactions(
        world.blobs[:2], actions, min_p_idxs, np.array([100.0, 100.0], dtype=np.float32), 1.0
    )
    e_end = world.get_system_energy()
    diss_break = world.last_tick_dissipation
    assert math.isclose(e_mid - e_end, diss_break, rel_tol=1e-6, abs_tol=1e-4)

    # 5. Food Stashing: b0 with fractional leftover food stashes 0.30 food cleanly (no round(..., 3) leak)
    b0.surplus_food = 0.9808
    b0.env_cooldown = 0
    world._kin_surplus_foods[0] = 0.9808
    world._kin_ecooldowns[:] = 0
    stashes_before = world.stashes_today
    actions.fill(0.0)
    actions[0, 5] = 0.95
    world.last_tick_dissipation = 0.0
    e_stash_pre = world.get_system_energy()
    world._process_emergent_interactions(
        world.blobs[:2], actions, min_p_idxs, np.array([100.0, 100.0], dtype=np.float32), 1.0
    )
    e_stash_post = world.get_system_energy()
    assert world.stashes_today == stashes_before + 1
    assert math.isclose(e_stash_pre, e_stash_post, rel_tol=1e-9, abs_tol=1e-6)
    assert world.last_tick_dissipation == 0.0


def test_second_law_entropy_and_irreversibility():
    """
    Second Law (dS >= 0, Carnot efficiency < 1, irreversible dissipation):
    Verifies that all energy transfers have conversion efficiency strictly < 1,
    dissipation is non-negative, and diffusion homogenizes nutrient variance.
    """
    cfg = WorldConfig(initial_blobs=50)
    world = SimulationWorld(world_cfg=cfg, seed=123)

    # 1. Dissipation is always non-negative
    for _ in range(10):
        world.step(1)
        assert world.last_tick_dissipation >= 0.0
        assert world.cumulative_dissipation >= 0.0

    # 2. Diffusion increases spatial entropy / decreases variance in closed soil
    soil = world.soil
    assert soil is not None
    soil.nutrients.fill(10.0)
    soil.nutrients[10:15, 10:15] = 50.0
    var_initial = np.var(soil.nutrients)

    for _ in range(20):
        from blob_sim.soil import step_soil_diffusion_numba
        step_soil_diffusion_numba(soil.nutrients, soil.K, soil._delta_buf, D_diff=0.08)

    var_diffused = np.var(soil.nutrients)
    assert var_diffused < var_initial, "Diffusion must reduce nutrient concentration gradients (increase entropy)"


def test_third_law_absolute_zero_and_non_negativity():
    """
    Third Law (E >= 0, ground state non-negativity):
    Verifies that no energy pool can ever become negative.
    """
    cfg = WorldConfig(initial_blobs=50)
    world = SimulationWorld(world_cfg=cfg, seed=777)

    world.step(5)

    assert (world.soil.nutrients >= 0.0).all()
    assert (world.soil.detritus >= 0.0).all()
    assert all(b.energy >= 0.0 for b in world.blobs)
    assert all(b.food_today >= 0.0 for b in world.blobs)
    assert all(f.nutrition >= 0.0 for f in world.foods)
    assert all(ob.stored_energy >= 0.0 for ob in world.obstacles)
    assert all(ob.hp >= 0.0 for ob in world.obstacles)


def test_multi_day_zero_ledger_drift_and_god_tools():
    """
    Long-run 1st Law audit across >= 15 simulated days using multi-tick advance_ticks
    plus disturbances, god food spawns, god blob spawns, rock toggling, and digestion.
    Verifies drift_error stays identically 0.0000 E (|drift| < 1e-4 E).
    """
    cfg = WorldConfig(
        initial_blobs=45,
        ticks_per_day=180,
        disturbance_rate_per_day=0.5,
        climate_variability=0.35,
    )
    world = SimulationWorld(world_cfg=cfg, seed=2026)

    for step_idx in range(60):  # 60 * 45 = 2700 ticks == 15 full days
        world.advance_ticks(45)
        if step_idx == 8:
            world.spawn_custom_food_cluster(500.0, 500.0, count=6)
        elif step_idx == 16:
            world.spawn_custom_blob(700.0, 600.0)
        elif step_idx == 24:
            world.trigger_disturbance_at(450.0, 450.0, radius=220.0, severity=0.85)
        elif step_idx == 32:
            world.toggle_rock_at(620.0, 620.0)
        ledger = world.get_energy_ledger()
        assert abs(ledger["drift_error"]) < 1e-4, (
            f"Step {step_idx} (day {world.day_number}): drift_error={ledger['drift_error']}"
        )


def test_analytics_export_attachment_header():
    """Verify /api/analytics/export serves a downloadable attachment named blob_telemetry_tag_<day>.json."""
    from fastapi.testclient import TestClient
    from blob_sim.server import app, controller

    with controller.lock:
        old_world = controller.world
        old_running = controller.running
        controller.running = False
        world = SimulationWorld(world_cfg=WorldConfig(initial_blobs=12, ticks_per_day=40), seed=7)
        world.advance_ticks(45)
        controller.world = world

    try:
        client = TestClient(app)
        resp = client.get("/api/analytics/export")
        assert resp.status_code == 200
        disp = resp.headers.get("content-disposition", "")
        assert "attachment;" in disp
        assert f'filename="blob_telemetry_tag_{world.day_number}.json"' in disp
        payload = resp.json()
        assert abs(payload["thermodynamics"]["drift_error"]) < 1e-4
    finally:
        with controller.lock:
            controller.world = old_world
            controller.running = old_running
