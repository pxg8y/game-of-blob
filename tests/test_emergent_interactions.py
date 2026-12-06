"""Unit tests for emergent physical interactions and bioluminescent communication channels."""

import math
import numpy as np

from blob_sim.config import WorldConfig
from blob_sim.entities import Blob, Genes
from blob_sim.neural import BlobBrain, OUTPUT_DIM
from blob_sim.world import ENERGY_PER_FOOD, SimulationWorld


def create_test_blob(
    world: SimulationWorld,
    blob_id: int,
    x: float,
    y: float,
    heading: float = 0.0,
    energy: float = 50.0,
    food_today: float = 0.5,
    surplus_food: float = 0.0,
    genes: Genes | None = None,
) -> Blob:
    """Helper to instantiate a Blob without legacy home/group dependencies."""
    if genes is None:
        genes = Genes()
    brain = BlobBrain(world.net_cfg)
    b = Blob(blob_id=blob_id, x=x, y=y, brain=brain, genes=genes)
    b.heading = heading
    b.energy = energy
    b.food_today = food_today
    b.surplus_food = surplus_food
    b.interaction_cooldown = 0
    b.env_cooldown = 0
    return b


def test_signal_transmission_and_kinship_perception():
    """
    Blob A transmits signal (0.85).
    Blob B perceives Blob A's signal on sensory channel 19 proportional to peer proximity (ch 5),
    own signal on channel 20, and phenotypic kinship on channel 7.
    """
    cfg = WorldConfig(initial_blobs=0)
    world = SimulationWorld(world_cfg=cfg, seed=42)

    gA = Genes(hue=100.0, speed=1.0, sense=1.0, size=1.0)
    gB = Genes(hue=105.0, speed=1.05, sense=0.98, size=1.02)

    bA = create_test_blob(world, 1, 1000.0, 1000.0, genes=gA)
    bB = create_test_blob(world, 2, 1015.0, 1000.0, genes=gB)
    bA.signal_value = 0.85
    bB.signal_value = -0.30
    world.blobs = [bA, bB]
    world._register_blob(bA)
    world._register_blob(bB)
    world._sync_static_blob_kin_arrays(world.blobs)

    (
        food_vecs,
        peer_vecs,
        min_p_idxs,
        _min_p_dists,
        soil_dx,
        soil_dy,
        soil_fert,
        feeler_vecs,
    ) = world._compute_spatial_perception(world.blobs)

    obs_batch, _ = world._prepare_step_observations(
        world.blobs,
        food_vecs,
        peer_vecs,
        min_p_idxs,
        soil_dx,
        soil_dy,
        soil_fert,
        feeler_vecs,
        tod=0.2,
        repro_target=2.0,
        dt=1,
    )

    prox_B = obs_batch[1, 5]
    assert prox_B > 0.8
    assert math.isclose(obs_batch[1, 19], np.float32(0.85 * prox_B), rel_tol=1e-3, abs_tol=1e-3)
    assert math.isclose(obs_batch[1, 20], -0.30, abs_tol=1e-3)
    kinship_B = obs_batch[1, 7]
    assert kinship_B > 0.6


def test_trophallaxis_energy_sharing():
    """
    Blob A (Output 3 = 0.8, energy = 60.0) feeds hungry neighbor Blob B (energy = 20.0).
    Blob A loses 6.0 energy, Blob B gains 5.4 energy (0.6 dissipated as heat).
    """
    cfg = WorldConfig(initial_blobs=0)
    world = SimulationWorld(world_cfg=cfg, seed=42)

    bA = create_test_blob(world, 1, 1000.0, 1000.0, energy=60.0)
    bB = create_test_blob(world, 2, 1018.0, 1000.0, energy=20.0)
    world.blobs = [bA, bB]
    world._register_blob(bA)
    world._register_blob(bB)
    world._sync_static_blob_kin_arrays(world.blobs)

    actions_batch = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions_batch[0, 3] = 0.8

    min_p_idxs = np.array([1, 0], dtype=np.int32)
    nearest_peer_dists = np.array([18.0, 18.0], dtype=np.float32)

    troph_before = world.total_trophallaxis_all_time
    world._process_emergent_interactions(world.blobs, actions_batch, min_p_idxs, nearest_peer_dists, dt_scale=1.0)

    assert math.isclose(bA.energy, 54.0, abs_tol=1e-2)
    assert math.isclose(bB.energy, 25.4, abs_tol=1e-2)
    assert bA.interaction_cooldown == 15
    assert bB.interaction_cooldown == 0
    assert world.total_trophallaxis_all_time == troph_before + 1
    assert len(world.recent_trophallaxis_lines) == 1
    assert world.recent_trophallaxis_lines[0]["x1"] == round(bA.x, 1)


def test_predation_bite_and_loot():
    """
    Blob A (Output 4 = 0.8, energy = 50.0) bites neighbor Blob B (energy = 30.0).
    Attacker pays 3.5 energy, defender loses damage, assimilation scales with enz_carrion,
    unassimilated loss spawns carcass/detritus, and 1st-Law ledger remains closed.
    """
    cfg = WorldConfig(initial_blobs=0)
    world = SimulationWorld(world_cfg=cfg, seed=42)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()

    bA = create_test_blob(world, 1, 1000.0, 1000.0, energy=50.0, genes=Genes(size=1.8, enz_flora=0.35, enz_carrion=0.50, enz_fungus=0.15))
    bB = create_test_blob(world, 2, 1020.0, 1000.0, energy=115.0, genes=Genes(size=1.2))
    world.blobs = [bA, bB]
    world._register_blob(bA)
    world._register_blob(bB)
    world._sync_static_blob_kin_arrays(world.blobs)
    world.initial_system_energy = world.get_system_energy()

    actions_batch = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions_batch[0, 4] = 0.8  # Output 4 > 0.35 triggers predation bite

    min_p_idxs = np.array([1, 0], dtype=np.int32)
    nearest_peer_dists = np.array([20.0, 20.0], dtype=np.float32)

    foods_before = len(world.foods)
    bites_before = world.total_bites_all_time
    det_before = float(np.sum(world.soil.detritus))
    world._process_emergent_interactions(world.blobs, actions_batch, min_p_idxs, nearest_peer_dists, dt_scale=1.0)

    assert bB.energy < 115.0
    dmg = 115.0 - bB.energy
    assert dmg > 10.0
    strike_cost = 3.5 * (1.0 - 0.50 * min(1.0, bA.genes.enz_carrion))
    expected_assim = min(0.92, 0.08 + 0.88 * (bA.genes.enz_carrion ** 1.15))
    meat_stored_e = (bA.total_food - 0.5) * ENERGY_PER_FOOD
    expected_atk_energy = min(bA.max_energy, (50.0 - strike_cost) + (expected_assim * dmg - meat_stored_e))
    assert math.isclose(bA.energy, expected_atk_energy, abs_tol=1e-2)
    assert bA.interaction_cooldown == 9
    assert bB.interaction_cooldown == 0
    assert world.total_bites_all_time == bites_before + 1
    assert len(world.recent_bite_lines) == 1
    assert len(world.foods) == foods_before
    assert float(np.sum(world.soil.detritus)) > det_before
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-3

    # Lethal follow-up bite spawns a floor carcass and stays 1st-Law closed
    bB.energy = 12.0
    bA.interaction_cooldown = 0
    world._sync_static_blob_kin_arrays(world.blobs)
    world.cumulative_dissipation = 0.0
    world.last_tick_dissipation = 0.0
    world.cumulative_external_energy_in = 0.0
    if world.soil is not None:
        world.soil.cumulative_sun_absorbed = 0.0
        world.soil.cumulative_soil_loss = 0.0
        world.soil.last_tick_loss = 0.0
    world.initial_system_energy = world.get_system_energy()
    world._process_emergent_interactions(world.blobs, actions_batch, min_p_idxs, nearest_peer_dists, dt_scale=1.0)
    assert bB.energy == 0.0
    assert len(world.foods) == foods_before + 1
    assert world.foods[-1].kind == "carcass"
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-3


def test_stash_food_behind_blob():
    """
    Blob stashes food reserve via Output 5 = 0.8.
    Deducts 0.30 food, places FoodItem behind blob, sets env_cooldown = 45.
    """
    cfg = WorldConfig(initial_blobs=0)
    world = SimulationWorld(world_cfg=cfg, seed=42)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()

    b = create_test_blob(world, 1, 500.0, 500.0, heading=0.0, surplus_food=0.50, energy=70.0)
    world.blobs = [b]
    world._register_blob(b)
    world._sync_static_blob_kin_arrays(world.blobs)

    initial_food_count = len(world.foods)
    initial_version = world.food_version

    actions_batch = np.zeros((1, OUTPUT_DIM), dtype=np.float32)
    actions_batch[0, 5] = 0.8
    min_p_idxs = np.array([-1], dtype=np.int32)
    nearest_peer_dists = np.array([9999.0], dtype=np.float32)

    world._process_emergent_interactions(world.blobs, actions_batch, min_p_idxs, nearest_peer_dists, dt_scale=1.0)

    assert len(world.foods) == initial_food_count + 1
    assert world.food_version == initial_version + 1
    assert math.isclose(b.surplus_food, 0.22, abs_tol=1e-3)
    assert b.env_cooldown == 45

    dropped = world.foods[-1]
    assert math.isclose(dropped.nutrition, 0.28, abs_tol=1e-5)
    assert dropped.x < 500.0
    assert math.isclose(dropped.y, 500.0, abs_tol=1e-1)


def test_build_shelter_rock():
    """
    Blob builds a nest rock via Output 9 > 0.55 (and negative Output 5 no longer builds rocks).
    Costs 14.0 energy (stored 1:1 in rock), obstacle count increases by 1, env_cooldown = 240.
    """
    cfg = WorldConfig(initial_blobs=0)
    world = SimulationWorld(world_cfg=cfg, seed=42)

    b = create_test_blob(world, 1, 800.0, 800.0, heading=0.0, energy=80.0)
    world.blobs = [b]
    world._register_blob(b)
    world._sync_static_blob_kin_arrays(world.blobs)

    initial_obs_count = len(world.obstacles)

    actions_batch = np.zeros((1, OUTPUT_DIM), dtype=np.float32)
    actions_batch[0, 5] = -0.8
    min_p_idxs = np.array([-1], dtype=np.int32)
    nearest_peer_dists = np.array([9999.0], dtype=np.float32)

    world._process_emergent_interactions(world.blobs, actions_batch, min_p_idxs, nearest_peer_dists, dt_scale=1.0)
    assert len(world.obstacles) == initial_obs_count
    assert math.isclose(b.energy, 80.0, abs_tol=1e-4)
    assert b.env_cooldown == 0

    actions_batch[0, 5] = 0.0
    actions_batch[0, 9] = 0.8
    world._process_emergent_interactions(world.blobs, actions_batch, min_p_idxs, nearest_peer_dists, dt_scale=1.0)

    assert len(world.obstacles) == initial_obs_count + 1
    new_obs = world.obstacles[-1]
    assert new_obs.kind == "rock"
    assert new_obs.gate_kind == "nest"
    assert new_obs.stored_energy == 14.0
    assert math.isclose(b.energy, 66.0, abs_tol=1e-2)
    assert b.env_cooldown == 240


def test_bioluminescence_signal_written_from_output_6():
    """Verify every step writes Output 6 (bioluminescent signal) directly into blob signal buffer."""
    cfg = WorldConfig(initial_blobs=8)
    world = SimulationWorld(world_cfg=cfg, seed=7)
    world.step(1)
    assert len(world.blobs) > 0
    for b in world.blobs:
        assert -1.0 <= b.signal_value <= 1.0
