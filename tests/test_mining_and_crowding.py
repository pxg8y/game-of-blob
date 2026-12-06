"""Tests for Rock Mining (Output 7) and Anti-Crowding Peer-Repulsion (Output 8)."""

import numpy as np

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.neural import BlobBrain, INPUT_DIM, OUTPUT_DIM, OUTPUT_LABELS
from blob_sim.spatial import apply_peer_shove_numba
from blob_sim.world import SimulationWorld


def test_output_dimension_and_labels_12():
    """Verify the v5 48x16 architecture dimensions and preserved legacy labels."""
    assert INPUT_DIM == 48
    assert OUTPUT_DIM == 16
    assert len(OUTPUT_LABELS) == 16
    assert OUTPUT_LABELS[7] == "Fels-Abbau / Mining"
    assert OUTPUT_LABELS[8] == "Anti-Crowding / Schubs"


def test_peer_shove_numba_repulsion():
    """Verify that apply_peer_shove_numba pushes nearby peers away and deducts energy."""
    n_blobs = 2
    xs = np.array([100.0, 115.0], dtype=np.float32)  # Distance = 15px (< 36px reach)
    ys = np.array([100.0, 100.0], dtype=np.float32)
    vxs = np.zeros(n_blobs, dtype=np.float32)
    vys = np.zeros(n_blobs, dtype=np.float32)
    energies = np.array([50.0, 50.0], dtype=np.float32)
    min_p_idxs = np.array([1, 0], dtype=np.int32)
    min_p_dists = np.array([15.0, 15.0], dtype=np.float32)
    shove_acts = np.array([0.8, -0.5], dtype=np.float32)
    headings = np.zeros(n_blobs, dtype=np.float32)

    shoves, shove_cost = apply_peer_shove_numba(
        n_blobs,
        xs,
        ys,
        vxs,
        vys,
        energies,
        min_p_idxs,
        min_p_dists,
        shove_acts,
        headings,
        1.0,
        max_reach=36.0,
        cost_per_shove=0.05,
        shove_strength=3.6,
    )

    assert shoves == 1
    assert shove_cost > 0.0
    assert vxs[1] > 0.5
    assert vxs[0] < -0.1
    assert energies[0] < 50.0
    assert energies[1] == 50.0


def test_rock_obstacle_durability_and_mining():
    """Verify rock obstacles take damage from Output 7 mining and recycle minerals into SoilGrid."""
    world_cfg = WorldConfig(initial_blobs=2)
    world = SimulationWorld(world_cfg=world_cfg, seed=42)

    b = world.blobs[0]
    b.x = 500.0
    b.y = 500.0
    b.energy = 80.0
    world._kin_energies[0] = 80.0

    world.obstacles.clear()
    world._add_obstacle(
        kind="rock",
        x1=520.0,
        y1=490.0,
        x2=520.0,
        y2=510.0,
        radius=12.0,
        gate_kind="natural",
        hp=20.0,
        stored_energy=25.0,
    )
    world._rebuild_obstacle_arrays()

    assert len(world.obstacles) == 1
    rock = world.obstacles[0]
    assert rock.hp == 20.0
    assert rock.max_hp == 20.0

    initial_soil_nutrients = float(world.soil.nutrients.sum()) if world.soil is not None else 0.0

    actions = np.zeros((len(world.blobs), OUTPUT_DIM), dtype=np.float32)
    actions[0, 7] = 0.95  # Mining Output 7
    min_p_idxs = np.array([1, 0], dtype=np.int32)
    min_p_dists = np.array([200.0, 200.0], dtype=np.float32)

    world._process_emergent_interactions(world.blobs, actions, min_p_idxs, min_p_dists, dt_scale=1.0)
    assert rock.hp < 20.0
    assert b.energy < 80.0

    world._process_emergent_interactions(world.blobs, actions, min_p_idxs, min_p_dists, dt_scale=1.0)
    assert len(world.obstacles) == 0
    assert b.rocks_mined >= 1
    assert world.total_rocks_mined_all_time >= 1

    if world.soil is not None:
        new_soil_nutrients = float(world.soil.nutrients.sum())
        assert new_soil_nutrients > initial_soil_nutrients


def test_brain_architecture_outputs_12_dimensions():
    """Verify BlobBrain constructs and evaluates cleanly with v5 48 inputs and 16 outputs."""
    old_cfg = NetworkConfig(depth=2, width=32, activation="tanh")
    brain = BlobBrain(config=old_cfg, rng=np.random.default_rng(123))

    assert brain.weights[-1].shape == (32, OUTPUT_DIM)
    obs = np.zeros(INPUT_DIM, dtype=np.float32)
    out = brain.forward(obs)
    assert out.shape == (OUTPUT_DIM,)
