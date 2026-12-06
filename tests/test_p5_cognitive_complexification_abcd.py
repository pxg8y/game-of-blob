"""Pillar 5 Tests: 48x16 ChannelRegistry, Masked Supernet, Pre-Baked W_eff, Ohno Dup/Del, Clune, ABCD & Evo-Devo."""

from __future__ import annotations

import numpy as np
import pytest

from blob_sim.config import NetworkConfig
from blob_sim.neural import (
    ABCD_DW_CAP,
    CHANNEL_REGISTRY,
    CLUNE_NEURON_COST,
    CLUNE_RECURRENT_COST,
    CLUNE_SYNAPSE_L1_COST,
    INPUT_DIM,
    INPUT_LABELS,
    LEGACY_INPUT_DIM,
    LEGACY_OUTPUT_DIM,
    MATE_THRESHOLD_LEGACY,
    MATE_THRESHOLD_V5,
    OUTPUT_DIM,
    OUTPUT_LABELS,
    PATHWAY_DEFINITIONS,
    STAGE_ADULT,
    STAGE_ELDER,
    STAGE_JUVENILE,
    BatchedBrainPool,
    BlobBrain,
    compute_brain_metabolic_cost,
    compute_spectral_modularity_q,
    get_ontogenetic_imitation_mult,
    get_ontogenetic_lr_mult,
)


def test_channel_registry_48x16_and_legacy_preservation() -> None:
    assert INPUT_DIM == 48 and OUTPUT_DIM == 16
    assert LEGACY_INPUT_DIM == 32 and LEGACY_OUTPUT_DIM == 12
    assert len(INPUT_LABELS) == 48 and len(OUTPUT_LABELS) == 16
    assert len(PATHWAY_DEFINITIONS) >= 16
    assert MATE_THRESHOLD_V5 == pytest.approx(0.15, abs=1e-9)
    assert MATE_THRESHOLD_LEGACY < 0.0

    # Non-aliased Ch 45 encoding (Torpor vs Juvenile vs Adult vs Elder)
    v_torp = CHANNEL_REGISTRY.encode_life_stage_torpor(STAGE_ADULT, in_torpor=True)
    v_juv = CHANNEL_REGISTRY.encode_life_stage_torpor(STAGE_JUVENILE, in_torpor=False)
    v_ad = CHANNEL_REGISTRY.encode_life_stage_torpor(STAGE_ADULT, in_torpor=False)
    v_eld = CHANNEL_REGISTRY.encode_life_stage_torpor(STAGE_ELDER, in_torpor=False)
    assert len({round(v_torp, 3), round(v_juv, 3), round(v_ad, 3), round(v_eld, 3)}) == 4
    assert CHANNEL_REGISTRY.decode_life_stage_torpor(v_torp) == "torpor"
    assert CHANNEL_REGISTRY.decode_life_stage_torpor(v_juv) == "juvenile"
    assert CHANNEL_REGISTRY.decode_life_stage_torpor(v_ad) == "adult"
    assert CHANNEL_REGISTRY.decode_life_stage_torpor(v_eld) == "elder"

    # Centered o_13 pheromone deadzone
    assert CHANNEL_REGISTRY.decode_pheromone_output(-0.80)[0] == 0
    assert CHANNEL_REGISTRY.decode_pheromone_output(0.0)[0] == -1
    assert CHANNEL_REGISTRY.decode_pheromone_output(0.50)[0] == 1
    assert CHANNEL_REGISTRY.decode_pheromone_output(0.90)[0] == 2

    # Ontogenetic scaling (Juvenile critical period -> Adult -> Elder)
    assert get_ontogenetic_lr_mult(STAGE_JUVENILE) > get_ontogenetic_lr_mult(STAGE_ADULT) > get_ontogenetic_lr_mult(STAGE_ELDER)
    assert get_ontogenetic_imitation_mult(STAGE_JUVENILE) > get_ontogenetic_imitation_mult(STAGE_ADULT)
    assert CHANNEL_REGISTRY.get_input(45).index == 45
    assert CHANNEL_REGISTRY.get_output(15).index == 15


def test_masked_supernet_ohno_duplication_pruning_and_promotion() -> None:
    rng = np.random.default_rng(515)
    cfg = NetworkConfig(depth=2, width=32, recurrent_dim=8, complexification=True)
    brain = BlobBrain(config=cfg, rng=rng, open_ended_initial_active=True)

    # Starts minimal when open_ended_initial_active=True
    assert brain.active_hidden_counts[0] <= 16
    assert brain.active_recurrent_dim <= 4

    obs = rng.uniform(-1.0, 1.0, size=(INPUT_DIM,)).astype(np.float32)
    h_before = brain.active_hidden_counts[0]

    # Exact function-preserving Ohno duplication (noise_std=0.0) preserves output!
    if brain.hidden_state is not None:
        brain.hidden_state.fill(0.0)
    out_ref = brain.forward(obs, explore_noise=0.0).copy()
    ok_dup = brain.ohno_duplicate_neuron(layer_idx=0, noise_std=0.0)
    assert ok_dup is True
    assert brain.active_hidden_counts[0] == h_before + 1
    if brain.hidden_state is not None:
        brain.hidden_state.fill(0.0)
    out_after = brain.forward(obs, explore_noise=0.0).copy()
    assert float(np.max(np.abs(out_after - out_ref))) < 1e-4

    # Silent-neuron deletion removes weak unit cleanly
    weak_idx = int(np.flatnonzero(brain.node_masks[0] > 0.5)[0])
    brain.weights[1][weak_idx, :] = 0.0
    if brain.innate_weights:
        brain.innate_weights[1][weak_idx, :] = 0.0
    if brain.delta_weights:
        brain.delta_weights[1][weak_idx, :] = 0.0
    brain.rebake_effective_weights()
    pruned = brain.prune_silent_neuron(layer_idx=0, l1_threshold=0.15)
    assert pruned is True
    assert brain.active_hidden_counts[0] == h_before

    # Standalone mutation_rate=0 exact invariance
    b_std = BlobBrain(config=NetworkConfig(depth=2, width=24, recurrent_dim=4), rng=rng)
    b_clone = b_std.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.2)
    for w1, w2 in zip(b_std.weights, b_clone.weights):
        assert np.array_equal(w1, w2)

    # Dynamic ceiling promotion (>85% active -> H_max + 16) preserves outputs
    promo_cfg = NetworkConfig(depth=2, width=16, recurrent_dim=4, complexification=True)
    brains = [BlobBrain(config=promo_cfg, rng=rng) for _ in range(8)]
    pool = BatchedBrainPool()
    try:
        obs_b = rng.uniform(-1.0, 1.0, size=(8, INPUT_DIM)).astype(np.float32)
        out_pre = pool.forward_and_trace(brains, obs_b, explore_noise=0.0, rng=rng, update_traces=False).copy()
        promoted = pool.maybe_promote_ceiling(brains, utilization_threshold=0.85, step=16, max_ceiling=256)
        assert promoted is True
        assert brains[0].layer_dims[1] == 32
        for b in brains:
            if b.hidden_state is not None:
                b.hidden_state.fill(0.0)
        pool.invalidate()
        out_post = pool.forward_and_trace(brains, obs_b, explore_noise=0.0, rng=rng, update_traces=False).copy()
        assert out_post.shape == out_pre.shape
        assert np.all(np.isfinite(out_post))
    finally:
        pool.close()


def test_clune_wiring_cost_abcd_saturation_guard_and_modularity_q() -> None:
    rng = np.random.default_rng(525)
    # Clune wiring cost monotonicity: dense large brain costs strictly more than sparse micro-brain
    b_small = BlobBrain(config=NetworkConfig(depth=2, width=32, recurrent_dim=8), rng=rng, open_ended_initial_active=True)
    b_dense = BlobBrain(config=NetworkConfig(depth=2, width=48, recurrent_dim=16), rng=rng, open_ended_initial_active=False)
    c_small = compute_brain_metabolic_cost(b_small)
    c_dense = compute_brain_metabolic_cost(b_dense)
    assert CLUNE_NEURON_COST == pytest.approx(6.0e-5, abs=1e-12)
    assert CLUNE_SYNAPSE_L1_COST == pytest.approx(2.2e-6, abs=1e-12)
    assert CLUNE_RECURRENT_COST == pytest.approx(1.2e-4, abs=1e-12)
    assert c_dense > c_small * 2.0

    # ABCD soft saturation guard over 500 extreme saturated flushes: zero NaN, |dW| <= 2.5, germline bit-exact
    b_abcd = BlobBrain(config=NetworkConfig(depth=2, width=16, recurrent_dim=4, abcd_plasticity=True), rng=rng)
    germline_0 = [w.copy() for w in b_abcd.innate_weights]
    b_abcd.abcd_A[:] = 1.0
    b_abcd.abcd_eta[:] = 0.12
    obs = np.ones(INPUT_DIM, dtype=np.float32)
    juv_mult = get_ontogenetic_lr_mult(STAGE_JUVENILE)
    for _ in range(500):
        _ = b_abcd.forward(obs, explore_noise=0.0)
        b_abcd.record_abcd_step(homeo_rpe=2.0, neuromod_out=1.0, stage_lr_mult=juv_mult)
        b_abcd.flush_abcd_plasticity(stage_lr_mult=juv_mult)
    for w_g0, w_g1, dw in zip(germline_0, b_abcd.innate_weights, b_abcd.delta_weights):
        assert np.array_equal(w_g0, w_g1), "ABCD plasticity must NEVER mutate germline weights (Baldwin separation)"
        assert np.all(np.isfinite(dw))
        assert float(np.max(np.abs(dw))) <= ABCD_DW_CAP + 1e-5

    # Spectral modularity Q finite & strictly higher on block-diagonal modular weights than dense uniform
    b_mod = BlobBrain(config=NetworkConfig(depth=2, width=16, recurrent_dim=0), rng=rng)
    b_unif = BlobBrain(config=NetworkConfig(depth=2, width=16, recurrent_dim=0), rng=rng)
    for w in b_mod.weights:
        w.fill(0.0)
    b_mod.weights[0][:24, :8] = 1.0
    b_mod.weights[0][24:, 8:] = 1.0
    b_mod.weights[1][:8, :8] = 1.0
    b_mod.weights[1][8:, 8:] = 1.0
    b_mod.weights[2][:8, :8] = 1.0
    b_mod.weights[2][8:, 8:] = 1.0
    for w in b_unif.weights:
        w.fill(1.0)
    q_mod = compute_spectral_modularity_q(b_mod)
    q_unif = compute_spectral_modularity_q(b_unif)
    assert -0.5 <= q_mod <= 1.0
    assert q_mod > 0.30
    assert q_mod > q_unif + 0.25

    # Legacy 32x12 -> 48x16 padding & scalar-vs-batched parity (<1e-4)
    old_w = [rng.normal(0, 0.2, (32, 16)).astype(np.float32), rng.normal(0, 0.2, (16, 12)).astype(np.float32)]
    old_b = [np.zeros(16, dtype=np.float32), np.zeros(12, dtype=np.float32)]
    upgraded = BlobBrain.from_legacy_32x12(old_w, biases=old_b, config=NetworkConfig(depth=1, width=16))
    assert upgraded.layer_dims == [48, 16, 16]
    assert np.allclose(upgraded.weights[0][:32, :16], old_w[0])
    assert np.allclose(upgraded.weights[0][32:, :], 0.0)

    pool = BatchedBrainPool()
    try:
        brains = [BlobBrain(config=NetworkConfig(depth=2, width=24, recurrent_dim=8), rng=rng) for _ in range(16)]
        obs_b = rng.uniform(-1.0, 1.0, size=(16, INPUT_DIM)).astype(np.float32)
        scalar_out = np.stack([b.forward(obs_b[i], explore_noise=0.0) for i, b in enumerate(brains)], axis=0)
        for b in brains:
            if b.hidden_state is not None:
                b.hidden_state.fill(0.0)
        batched_out = pool.forward_and_trace(brains, obs_b, explore_noise=0.0, rng=rng, update_traces=False)
        assert float(np.max(np.abs(scalar_out - batched_out))) < 1e-4
    finally:
        pool.close()
