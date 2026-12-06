"""Tests for recurrent working memory (recurrent_dim, leaky-integrator dynamics, and parity)."""

import numpy as np
import pytest

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.neural import (
    INPUT_DIM,
    INPUT_LABELS,
    OUTPUT_DIM,
    OUTPUT_LABELS,
    BatchedBrainPool,
    BlobBrain,
)
from blob_sim.world import SimulationWorld


@pytest.mark.parametrize("N,explore_noise", [
    (40, 0.0),
    (40, 0.05),
    (120, 0.0),
    (120, 0.05),
])
def test_dual_engine_parity_over_ticks(N: int, explore_noise: float):
    """Test strict numerical parity between BlobBrain and BatchedBrainPool across 15 ticks."""
    cfg = NetworkConfig(depth=2, width=32, recurrent_dim=16)
    rng_master = np.random.default_rng(12345)

    brains_single = [BlobBrain(cfg, rng=np.random.default_rng(i + 1000)) for i in range(N)]
    brains_pool = [
        BlobBrain(cfg, weights=b.weights, biases=b.biases, rng=np.random.default_rng(i + 1000))
        for i, b in enumerate(brains_single)
    ]

    pool = BatchedBrainPool()

    for tick in range(15):
        # Varying sensory inputs over time
        obs_batch = rng_master.standard_normal((N, INPUT_DIM), dtype=np.float32)

        # Synchronize RNG for explore noise if enabled
        if explore_noise > 0.0:
            seed_tick = 9999 + tick * 100
            rng_single = np.random.default_rng(seed_tick)
            rng_pool = np.random.default_rng(seed_tick)
            for b in brains_single:
                b.rng = rng_single
        else:
            rng_pool = np.random.default_rng(42)

        # Vectorized pool forward
        out_pool = pool.forward_and_trace(brains_pool, obs_batch, explore_noise=explore_noise, rng=rng_pool)

        # Single brain forward
        for i in range(N):
            out_s = brains_single[i].forward(obs_batch[i], explore_noise=explore_noise)
            out_p = out_pool[i]

            diff = np.max(np.abs(out_s - out_p))
            h_diff = np.max(np.abs(brains_single[i].hidden_state - brains_pool[i].hidden_state))
            assert diff < 1e-4, f"Tick {tick}, blob {i}: action diff {diff} exceeds tolerance"
            assert h_diff < 1e-4, f"Tick {tick}, blob {i}: hidden state diff {h_diff} exceeds tolerance"


def test_recurrent_memory_impulse_retention():
    """Test that a sensory impulse at tick 0 affects output at tick 10 even when input returns to zero."""
    cfg = NetworkConfig(depth=2, width=32, recurrent_dim=16)
    brain_stim = BlobBrain(cfg, rng=np.random.default_rng(42))
    brain_null = BlobBrain(cfg, weights=brain_stim.weights, biases=brain_stim.biases, rng=np.random.default_rng(42))

    # Tick 0: Stimulus on brain_stim, zeros on brain_null
    impulse = np.zeros(INPUT_DIM, dtype=np.float32)
    impulse[0] = 5.0  # Strong impulse on food dx
    zero_obs = np.zeros(INPUT_DIM, dtype=np.float32)

    brain_stim.forward(impulse, explore_noise=0.0)
    brain_null.forward(zero_obs, explore_noise=0.0)

    # Ticks 1 to 10: Both receive strictly zero inputs
    for _tick in range(1, 11):
        out_stim = brain_stim.forward(zero_obs, explore_noise=0.0)
        out_null = brain_null.forward(zero_obs, explore_noise=0.0)

    # At tick 10, the leaky integrator hidden state and motor output should still differ significantly
    h_diff = np.max(np.abs(brain_stim.hidden_state - brain_null.hidden_state))
    out_diff = np.max(np.abs(out_stim - out_null))

    assert h_diff > 1e-3, f"Hidden state memory decayed too quickly: h_diff={h_diff}"
    assert out_diff > 1e-4, f"Motor action output does not reflect retained memory: out_diff={out_diff}"


def test_simulation_world_swap_remove_and_telemetry_coupling_matrix():
    """Test SimulationWorld with recurrent_dim=16 under blob deaths (swap-remove) and check 21x9 coupling matrix."""
    world_cfg = WorldConfig(initial_blobs=30)
    world = SimulationWorld(
        world_cfg=world_cfg,
        net_cfg=NetworkConfig(depth=2, width=32, recurrent_dim=16),
        seed=17,
    )

    assert world.net_cfg.get_recurrent_dim() == 16
    assert len(world.blobs) == 30
    for b in world.blobs:
        assert b.brain.recurrent_dim == 16
        assert b.brain.hidden_state is not None
        assert b.brain.hidden_state.shape == (16,)

    world.advance_ticks(25)

    living = [b for b in world.blobs if b.alive]
    for b in living[:5]:
        world._kill_blob(b, "Test-Sterben")

    world.advance_ticks(10)

    living_after = [b for b in world.blobs if b.alive]
    stats = world.telemetry._compute_neural_weight_stats(living_after)
    coupling_matrix = np.asarray(stats["coupling_matrix"])
    assert coupling_matrix.shape == (len(INPUT_LABELS), len(OUTPUT_LABELS))
    assert coupling_matrix.shape == (INPUT_DIM, OUTPUT_DIM)


def test_recurrent_unbiased_node_perturbation_and_parity():
    """
    1. Under explore_noise=0.10, zero-mean/zero-advantage rewards must not cause directional
       Hebbian runaway drift on recurrent output weights or biases.
    2. BlobBrain and BatchedBrainPool (NumPy and Numba paths) keep < 1e-4 parity with
       recurrent_dim=16 and explore_noise=0.10.
    """
    cfg = NetworkConfig(
        depth=2,
        width=24,
        recurrent_dim=16,
        baldwin_plasticity=False,
        activation="tanh",
    )

    # Part 1: Zero-mean / zero-advantage rewards under explore_noise=0.10
    n_brains = 32
    rng_obs = np.random.default_rng(2025)
    brains = [BlobBrain(cfg, rng=np.random.default_rng(500 + i)) for i in range(n_brains)]
    for br in brains:
        br.biases[-1][OUTPUT_DIM:] = np.float32(0.55)
    w_rec_init = np.stack([br.weights[-1][:, OUTPUT_DIM:].copy() for br in brains], axis=0)
    b_rec_init = np.stack([br.biases[-1][OUTPUT_DIM:].copy() for br in brains], axis=0)

    pool = BatchedBrainPool()
    pool_rng = np.random.default_rng(31415)
    reward_rng = np.random.default_rng(27182)
    for step in range(200):
        obs_batch = rng_obs.standard_normal((n_brains, INPUT_DIM), dtype=np.float32) * np.float32(0.5)
        pool.forward_and_trace(brains, obs_batch, explore_noise=0.10, rng=pool_rng, update_traces=True)
        # Zero-mean random rewards uncorrelated with recurrent perturbations (and zero-adv alternating)
        if step % 2 == 0:
            r_vec = reward_rng.uniform(-0.25, 0.25, size=n_brains).astype(np.float32)
            r_vec -= r_vec.mean()
        else:
            r_vec = np.zeros(n_brains, dtype=np.float32)
        pool.apply_online_learning_batch(brains, r_vec, learning_rate=0.25)
    pool.flush_weights()

    w_rec_after = np.stack([br.weights[-1][:, OUTPUT_DIM:] for br in brains], axis=0)
    b_rec_after = np.stack([br.biases[-1][OUTPUT_DIM:] for br in brains], axis=0)
    mean_dw_rec = float(np.mean(w_rec_after - w_rec_init))
    mean_db_rec = float(np.mean(b_rec_after - b_rec_init))
    assert abs(mean_dw_rec) < 5e-3, f"Directional recurrent weight drift detected: {mean_dw_rec}"
    assert abs(mean_db_rec) < 5e-3, f"Directional recurrent bias drift detected: {mean_db_rec}"
    assert float(np.max(np.abs(b_rec_after))) < 1.2, "Recurrent output bias drifted toward saturation"
    pool.close()

    # Part 2: Strict < 1e-4 forward + recurrent state parity at explore_noise=0.10 (NumPy & Numba)
    for n_pop in (40, 100):
        rng_master = np.random.default_rng(54321 + n_pop)
        singles = [BlobBrain(cfg, rng=np.random.default_rng(2000 + i)) for i in range(n_pop)]
        pooled = [
            BlobBrain(cfg, weights=b.weights, biases=b.biases, rng=np.random.default_rng(2000 + i))
            for i, b in enumerate(singles)
        ]
        p_pool = BatchedBrainPool()
        for tick in range(12):
            obs_b = rng_master.standard_normal((n_pop, INPUT_DIM), dtype=np.float32)
            seed_tick = 8888 + tick * 77 + n_pop
            rng_s = np.random.default_rng(seed_tick)
            rng_p = np.random.default_rng(seed_tick)
            for b in singles:
                b.rng = rng_s
            out_p = p_pool.forward_and_trace(pooled, obs_b, explore_noise=0.10, rng=rng_p)
            for i in range(n_pop):
                out_s = singles[i].forward(obs_b[i], explore_noise=0.10)
                assert np.max(np.abs(out_s - out_p[i])) < 1e-4
                assert np.max(np.abs(singles[i].hidden_state - pooled[i].hidden_state)) < 1e-4
        p_pool.close()
