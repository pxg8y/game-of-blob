"""Tests for (1) Baldwin evolution with genome/plastic weight separation & crossover alignment
and (2) body-based intrinsic homeostasis learning signal with evolvable drive genes."""

import numpy as np

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.entities import FoodItem
from blob_sim.neural import INPUT_DIM, BatchedBrainPool, BlobBrain
from blob_sim.world import SimulationWorld


def test_baldwin_weight_separation_and_inheritance():
    """
    1. Prüfe Baldwin-Trennung: Online-RL verändert brain.weights[0],
       lässt brain.innate_weights[0] jedoch bitgenau unverändert.
    2. child = brain.clone_and_mutate(0.0, 0.0) besitzt Startgewichte identisch zu parent.innate_weights.
    """
    cfg = NetworkConfig(baldwin_plasticity=True, depth=2, width=16)
    brain = BlobBrain(config=cfg)

    assert brain.config.baldwin_plasticity is True
    assert len(brain.innate_weights) == len(brain.weights)

    w0_innate_before = brain.innate_weights[0].copy()
    b0_innate_before = brain.innate_biases[0].copy()
    assert np.allclose(brain.weights[0], w0_innate_before)

    obs = np.ones((INPUT_DIM,), dtype=np.float32)
    brain.forward(obs, explore_noise=0.0)
    brain.apply_online_learning(reward=1.5, learning_rate=0.25)

    assert not np.array_equal(brain.weights[0], w0_innate_before)
    assert np.array_equal(brain.innate_weights[0], w0_innate_before)
    assert np.array_equal(brain.innate_biases[0], b0_innate_before)

    child = brain.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0)
    assert child.config.baldwin_plasticity is True
    assert np.array_equal(child.weights[0], w0_innate_before)
    assert np.array_equal(child.innate_weights[0], w0_innate_before)


def test_baldwin_crossover_neuron_alignment():
    """
    Prüfe Neuronen-Alignment: Erzeuge brain_b durch zufällige Spalten-Permutation des Hidden-Layers
    von brain_a (und korrespondierende Zeilen-Permutation der Folgeschicht).
    Prüfe, dass beide identische Outputs berechnen und ein Crossover-Kind (mutation_rate=0.0)
    funktional identisch bleibt statt zu kollabieren.
    """
    cfg = NetworkConfig(baldwin_plasticity=True, depth=2, width=16)
    brain_a = BlobBrain(config=cfg)

    H = cfg.width
    rng = np.random.default_rng(123)
    perm0 = rng.permutation(H)
    perm1 = rng.permutation(H)

    w_b0 = brain_a.innate_weights[0][:, perm0].copy()
    b_b0 = brain_a.innate_biases[0][perm0].copy()

    w_b1 = brain_a.innate_weights[1][perm0, :][:, perm1].copy()
    b_b1 = brain_a.innate_biases[1][perm1].copy()

    w_b2 = brain_a.innate_weights[2][perm1, :].copy()
    b_b2 = brain_a.innate_biases[2].copy()

    brain_b = BlobBrain(
        config=cfg,
        weights=[w_b0.copy(), w_b1.copy(), w_b2.copy()],
        biases=[b_b0.copy(), b_b1.copy(), b_b2.copy()],
        innate_weights=[w_b0, w_b1, w_b2],
        innate_biases=[b_b0, b_b1, b_b2],
    )

    for _ in range(5):
        test_obs = rng.standard_normal(INPUT_DIM, dtype=np.float32)
        out_a = brain_a.forward(test_obs, explore_noise=0.0)
        out_b = brain_b.forward(test_obs, explore_noise=0.0)
        assert np.allclose(out_a, out_b, atol=1e-5), "Permuted network must compute identical function"

    child = brain_a.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0, partner=brain_b)

    for _ in range(5):
        test_obs = rng.standard_normal(INPUT_DIM, dtype=np.float32)
        out_parent = brain_a.forward(test_obs, explore_noise=0.0)
        out_child = child.forward(test_obs, explore_noise=0.0)
        assert np.allclose(out_child, out_parent, atol=1e-5), "Crossover child must maintain functional equivalence"


def test_baldwin_crossover_signed_permutation_invariance():
    """
    Two tanh brains identical modulo hidden neuron permutation AND random {-1, +1}
    hidden sign flips must align via Git Re-Basin signed bilateral Hungarian matching
    so their crossover child (mutation_rate=0.0) remains functionally equivalent (atol=1e-5).
    """
    rng = np.random.default_rng(777)
    for baldwin in (True, False):
        for depth, width, rec_dim in ((2, 16, 0), (3, 20, 8)):
            cfg = NetworkConfig(
                baldwin_plasticity=baldwin,
                depth=depth,
                width=width,
                recurrent_dim=rec_dim,
                activation="tanh",
            )
            brain_a = BlobBrain(config=cfg, rng=np.random.default_rng(101 + depth))
            # Populate non-zero biases so bias sign-flipping is actively tested
            for idx, b_arr in enumerate(brain_a.biases):
                b_arr[:] = rng.normal(0.0, 0.35, size=b_arr.shape).astype(np.float32)
                if baldwin and brain_a.innate_biases:
                    brain_a.innate_biases[idx][:] = b_arr

            pw = [w.copy() for w in brain_a.weights]
            pb = [b.copy() for b in brain_a.biases]
            for lay in range(len(pw) - 1):
                h = pb[lay].shape[0]
                perm = rng.permutation(h)
                signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=h)
                pw[lay] = pw[lay][:, perm] * signs[None, :]
                pb[lay] = pb[lay][perm] * signs
                pw[lay + 1] = pw[lay + 1][perm, :] * signs[:, None]

            brain_b = BlobBrain(
                config=cfg,
                weights=[w.copy() for w in pw],
                biases=[b.copy() for b in pb],
                innate_weights=pw if baldwin else None,
                innate_biases=pb if baldwin else None,
            )

            obs_seq = [rng.standard_normal(INPUT_DIM, dtype=np.float32) for _ in range(5)]
            if brain_a.hidden_state is not None:
                brain_a.hidden_state.fill(0.0)
                brain_b.hidden_state.fill(0.0)
            for test_obs in obs_seq:
                out_a = brain_a.forward(test_obs, explore_noise=0.0)
                out_b = brain_b.forward(test_obs, explore_noise=0.0)
                assert np.allclose(out_a, out_b, atol=1e-5)

            child = brain_a.clone_and_mutate(
                mutation_rate=0.0, mutation_strength=0.0, partner=brain_b
            )
            if brain_a.hidden_state is not None:
                brain_a.hidden_state.fill(0.0)
                child.hidden_state.fill(0.0)
            for test_obs in obs_seq:
                out_parent = brain_a.forward(test_obs, explore_noise=0.0)
                out_child = child.forward(test_obs, explore_noise=0.0)
                assert np.allclose(out_child, out_parent, atol=1e-5), (
                    f"Signed-permuted crossover failed for baldwin={baldwin}, depth={depth}"
                )


def test_intrinsic_homeostasis_learning_signal():
    """
    Prüfe Homöostase: Bloßes Laufen ohne Nahrungsaufnahme erzeugt ein leicht negatives
    Signal (Stoffwechselverbrauch), während das tatsächliche Fressen eines Nahrungs-Items
    ein deutlich positives Signal skaliert mit genes.drive_energy erzeugt.
    """
    wcfg = WorldConfig(
        initial_blobs=2,
        daily_food_spawn=0,
    )
    world = SimulationWorld(world_cfg=wcfg, seed=999)
    world.foods.clear()
    world._sync_food_arrays()

    b0 = world.blobs[0]
    b0.genes.drive_energy = 2.0
    b0.genes.drive_pain = 1.0
    b0.genes.drive_social = 0.0
    b0.genes.plasticity_lr = 1.0
    world._sync_static_blob_kin_arrays([b0, world.blobs[1]])

    # 1. Step without food: Energy decreases due to basal metabolism
    prev_e = b0.energy
    world.step(1)
    assert b0.energy < prev_e
    assert b0.last_reward < 0.0, f"Expected negative reward from metabolism, got {b0.last_reward}"

    # 2. Place food directly at blob's position and perform a step
    food = FoodItem(id=99999, x=b0.x, y=b0.y, nutrition=1.5)
    world.foods = [food]
    world._sync_food_arrays()
    prev_energy_before_feed = b0.energy
    world.step(1)

    assert b0.energy > prev_energy_before_feed
    assert b0.last_reward > 0.05, f"Expected positive reward from foraging, got {b0.last_reward}"


def test_baldwin_daily_decay_preserves_germline_and_relaxes_plastic_drift():
    """
    Across 60 daily calls of decay_baldwin_plastic(0.996, 1.0 - 0.08 * 0.004):
    (a) plastic RL deviations ||W - W_innate|| shrink by ~0.996^60 (~21% decay),
    (b) _W_innate_cap and unperturbed innate pathways in W_batch retain > 98% magnitude,
    (c) biases follow half-rate Baldwin plastic/germline relaxation.
    """
    cfg = NetworkConfig(
        baldwin_plasticity=True,
        depth=2,
        width=16,
        recurrent_dim=4,
        activation="tanh",
    )
    rng = np.random.default_rng(2026)
    brains = [BlobBrain(cfg, rng=np.random.default_rng(50 + i)) for i in range(4)]
    for br in brains:
        for idx, b_arr in enumerate(br.biases):
            b_arr[:] = rng.normal(0.0, 0.3, size=b_arr.shape).astype(np.float32)
            br.innate_biases[idx][:] = b_arr

    pool = BatchedBrainPool()
    pool.bind(brains)
    n = len(brains)

    # Inject plastic RL deviations into upper input pathways while keeping lower pathways innate
    split_r = INPUT_DIM // 2
    pool.W_batch[0][:, :split_r, :] += np.float32(0.45)
    pool.B_batch[0][:, :8] += np.float32(0.25)

    w_innate_init = [w[:n].copy() for w in pool._W_innate_cap]
    b_innate_init = [b[:n].copy() for b in pool._B_innate_cap]

    dev_w_before = sum(
        float(np.linalg.norm(w - wi)) for w, wi in zip(pool.W_batch, w_innate_init, strict=True)
    )
    innate_w_before = sum(float(np.linalg.norm(wi)) for wi in w_innate_init)
    unperturbed_w_before = float(np.linalg.norm(pool.W_batch[0][:, split_r:, :]))

    dev_b_before = float(np.linalg.norm(pool.B_batch[0] - b_innate_init[0]))
    innate_b_before = float(np.linalg.norm(b_innate_init[0]))

    plastic_keep = 0.996
    germline_keep = 1.0 - 0.08 * 0.004
    for _ in range(60):
        pool.decay_baldwin_plastic(plastic_keep, germline_keep)

    dev_w_after = sum(
        float(np.linalg.norm(w - wi[:n]))
        for w, wi in zip(pool.W_batch, pool._W_innate_cap, strict=True)
    )
    innate_w_after = sum(float(np.linalg.norm(wi[:n])) for wi in pool._W_innate_cap)
    unperturbed_w_after = float(np.linalg.norm(pool.W_batch[0][:, split_r:, :]))

    dev_b_after = float(np.linalg.norm(pool.B_batch[0] - pool._B_innate_cap[0][:n]))
    innate_b_after = float(np.linalg.norm(pool._B_innate_cap[0][:n]))

    assert np.isclose(dev_w_after / dev_w_before, plastic_keep ** 60, rtol=1e-4)
    assert innate_w_after / innate_w_before > 0.98
    assert np.isclose(innate_w_after / innate_w_before, germline_keep ** 60, rtol=1e-4)
    assert unperturbed_w_after / unperturbed_w_before > 0.98
    assert np.allclose(
        pool.W_batch[0][:, split_r:, :],
        pool._W_innate_cap[0][:n, split_r:, :],
        atol=1e-6,
    )

    kb_p = 1.0 - 0.5 * (1.0 - plastic_keep)
    kb_g = 1.0 - 0.5 * (1.0 - germline_keep)
    assert np.isclose(dev_b_after / dev_b_before, kb_p ** 60, rtol=1e-4)
    assert np.isclose(innate_b_after / innate_b_before, kb_g ** 60, rtol=1e-4)
    assert innate_b_after / innate_b_before > 0.99
    pool.close()


def test_baldwin_decay_single_brain_parity_and_non_baldwin_fallback():
    """Verify BlobBrain.decay_baldwin_plastic matches pool parity, flushes RL, and handles fallback."""
    cfg = NetworkConfig(baldwin_plasticity=True, depth=2, width=16, activation="tanh")
    rng = np.random.default_rng(321)
    single = BlobBrain(cfg, rng=np.random.default_rng(11))
    for idx, b_arr in enumerate(single.biases):
        b_arr[:] = rng.normal(0.0, 0.25, size=b_arr.shape).astype(np.float32)
        single.innate_biases[idx][:] = b_arr

    cloned_for_pool = BlobBrain(
        cfg,
        weights=[w.copy() for w in single.weights],
        biases=[b.copy() for b in single.biases],
        rng=np.random.default_rng(11),
        innate_weights=[w.copy() for w in single.innate_weights],
        innate_biases=[b.copy() for b in single.innate_biases],
    )
    single.weights[0][:10, :] += np.float32(0.35)
    single.biases[0][:6] += np.float32(0.20)
    cloned_for_pool.weights[0][:10, :] += np.float32(0.35)
    cloned_for_pool.biases[0][:6] += np.float32(0.20)

    pool = BatchedBrainPool()
    pool.bind([cloned_for_pool])

    for _ in range(15):
        single.decay_baldwin_plastic(0.996, 1.0 - 0.08 * 0.004)
        pool.decay_baldwin_plastic(0.996, 1.0 - 0.08 * 0.004)

    for w_s, w_p, wi_s, wi_p in zip(
        single.weights, cloned_for_pool.weights, single.innate_weights, cloned_for_pool.innate_weights, strict=True
    ):
        assert np.allclose(w_s, w_p, atol=1e-6)
        assert np.allclose(wi_s, wi_p, atol=1e-6)
    for b_s, b_p, bi_s, bi_p in zip(
        single.biases, cloned_for_pool.biases, single.innate_biases, cloned_for_pool.innate_biases, strict=True
    ):
        assert np.allclose(b_s, b_p, atol=1e-6)
        assert np.allclose(bi_s, bi_p, atol=1e-6)

    # Out-of-range keep guards are safe no-ops; germline_keep=1.0 is bit-exact on innate genome
    iw_snap = [w.copy() for w in single.innate_weights]
    single.decay_baldwin_plastic(0.0, 0.999)
    single.decay_baldwin_plastic(1.05, 0.999)
    single.decay_baldwin_plastic(0.95, 1.0)
    for w_before, w_after in zip(iw_snap, single.innate_weights, strict=True):
        assert np.array_equal(w_before, w_after)

    # Flush pending RL traces automatically inside pool.decay_baldwin_plastic
    obs_batch = rng.standard_normal((1, INPUT_DIM)).astype(np.float32)
    pool.forward_and_trace([cloned_for_pool], obs_batch, 0.0, rng)
    pool.apply_online_learning_batch(
        [cloned_for_pool],
        np.array([1.2], dtype=np.float32),
        0.2,
        flush=False,
    )
    assert pool._has_pending_w_updates is True
    pool.decay_baldwin_plastic(0.996, 1.0)
    assert pool._has_pending_w_updates is False
    pool.close()

    # Non-Baldwin fallback delegates to standard weight decay toward zero
    non_b_cfg = NetworkConfig(baldwin_plasticity=False, depth=2, width=16, activation="tanh")
    nb_a = BlobBrain(non_b_cfg, rng=np.random.default_rng(7))
    nb_b = BlobBrain(
        non_b_cfg,
        weights=[w.copy() for w in nb_a.weights],
        biases=[b.copy() for b in nb_a.biases],
        rng=np.random.default_rng(7),
    )
    w_before = sum(float(np.abs(w).sum()) for w in nb_a.weights)
    nb_pool = BatchedBrainPool()
    nb_pool.bind([nb_b])
    nb_a.decay_baldwin_plastic(0.9)
    nb_pool.decay_baldwin_plastic(0.9)
    w_after_single = sum(float(np.abs(w).sum()) for w in nb_a.weights)
    w_after_pool = sum(float(np.abs(w).sum()) for w in nb_pool.W_batch)
    assert np.isclose(w_after_single, w_before * 0.9, rtol=1e-4)
    assert np.isclose(w_after_pool, w_before * 0.9, rtol=1e-4)
    nb_pool.close()


def test_clone_and_mutate_soft_norm_guard():
    """Generational soft norm guard caps layer RMS at 1.35 without eroding normal weights."""
    cfg = NetworkConfig(baldwin_plasticity=True, depth=2, width=16, activation="tanh")
    normal_brain = BlobBrain(cfg, rng=np.random.default_rng(42))
    normal_rms = [float(np.sqrt(np.mean(w * w))) for w in normal_brain.innate_weights]
    assert all(r < 1.35 for r in normal_rms)
    normal_child = normal_brain.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0)
    for w_p, w_c in zip(normal_brain.innate_weights, normal_child.innate_weights, strict=True):
        assert np.array_equal(w_p, w_c)

    # Inflate layer 0 innate weights above RMS 1.35 (while still inside [-3.5, 3.5] clip)
    inflated_brain = BlobBrain(cfg, rng=np.random.default_rng(43))
    inflated_brain.innate_weights[0][:] = np.float32(1.8)
    inflated_brain.weights[0][:] = np.float32(1.8)
    child = inflated_brain.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0)

    rms_w = float(np.sqrt(np.mean(child.weights[0] * child.weights[0])))
    rms_in = float(np.sqrt(np.mean(child.innate_weights[0] * child.innate_weights[0])))
    assert np.isclose(rms_w, 1.35, atol=1e-4)
    assert np.isclose(rms_in, 1.35, atol=1e-4)
    assert np.array_equal(child.weights[0], child.innate_weights[0])
    assert float(np.max(np.abs(child.weights[0]))) <= 3.5
