"""Sensor->action coupling heatmap must be a real, non-vanishing sensitivity (Jacobian)."""
import numpy as np

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.logger import brain_input_output_jacobian
from blob_sim.neural import INPUT_LABELS, OUTPUT_LABELS, apply_activation
from blob_sim.world import SimulationWorld


def _forward(brain, obs):
    a = np.concatenate([obs, np.zeros(brain.recurrent_dim)]).astype(np.float32)
    n = len(brain.weights)
    for i in range(n):
        z = a @ brain.weights[i] + brain.biases[i]
        a = apply_activation(z, brain.config.activation) if i < n - 1 else np.tanh(z)
    return a[: len(OUTPUT_LABELS)].astype(np.float64)


def _world():
    cfg = WorldConfig(initial_blobs=12)
    return SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=48, recurrent_dim=16, baldwin_plasticity=True, activation="tanh"),
        seed=7,
    )


def test_jacobian_matches_finite_differences():
    world = _world()
    brain = world.blobs[0].brain
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, len(INPUT_LABELS))
    jac = brain_input_output_jacobian(brain, obs)
    assert jac.shape == (len(INPUT_LABELS), len(OUTPUT_LABELS))
    eps = 1e-3
    num = np.zeros_like(jac)
    for i in range(len(INPUT_LABELS)):
        d = np.zeros(len(INPUT_LABELS))
        d[i] = eps
        num[i] = (_forward(brain, obs + d) - _forward(brain, obs - d)) / (2 * eps)
    assert np.abs(jac - num).max() < 5e-3


def test_coupling_matrix_is_non_vanishing_and_tracks_planted_pathway():
    world = _world()
    for _ in range(5):
        world.step(1)
    living = [b for b in world.blobs if b.alive]
    obs_ref = world._obs_batch_cache[: world._last_obs_n]

    # 1. Even under unbiased tabula-rasa weights, Jacobian sensitivities are non-vanishing
    stats_init = world.telemetry._compute_neural_weight_stats(living, obs_ref=obs_ref)
    m_abs_init = np.array(stats_init["coupling_matrix_abs"])
    assert m_abs_init.shape == (len(INPUT_LABELS), len(OUTPUT_LABELS))
    assert m_abs_init.max() > 0.02, "coupling heatmap collapsed to ~0"

    # 2. Planting an evolved pathway (ch 0 food forward -> out 0 thrust) dominates median coupling
    for b in living:
        b.brain.weights[0][0, :4] = 1.5
        b.brain.weights[-1][:4, 0] = 1.5
    stats = world.telemetry._compute_neural_weight_stats(living, obs_ref=obs_ref)
    m_abs = np.array(stats["coupling_matrix_abs"])
    assert m_abs[0, 0] > 3.0 * np.median(m_abs)
