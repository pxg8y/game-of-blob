"""Unit tests for every-tick evaluation and online RL eligibility trace updates in blob_sim."""

import unittest

import numpy as np

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.neural import (
    _TRACE_RANK,
    INPUT_DIM,
    OUTPUT_DIM,
    BatchedBrainPool,
    BlobBrain,
    _get_trace_rank_for_dims,
    apply_activation,
    batch_brain_input_output_jacobian,
)
from blob_sim.world import SimulationWorld


class TestEveryTickRL(unittest.TestCase):
    def test_trace_rank_for_dims(self) -> None:
        """Verify adaptive trace rank scaling for various 21x9 network dimensions."""
        self.assertEqual(_get_trace_rank_for_dims([]), _TRACE_RANK)
        self.assertEqual(_get_trace_rank_for_dims([INPUT_DIM, 24, OUTPUT_DIM]), 13)
        self.assertEqual(_get_trace_rank_for_dims([INPUT_DIM, 512, OUTPUT_DIM]), 13)
        self.assertEqual(_get_trace_rank_for_dims([INPUT_DIM, 2048, OUTPUT_DIM]), 6)
        self.assertEqual(_get_trace_rank_for_dims([INPUT_DIM, 4096, OUTPUT_DIM]), 6)
        self.assertEqual(_get_trace_rank_for_dims([INPUT_DIM, 10000, OUTPUT_DIM]), 2)

    def test_every_tick_brain_action_updates_and_weight_flushes(self) -> None:
        """Verify every blob evaluates every single tick and online RL modifies weights across all blobs."""
        world_cfg = WorldConfig(initial_blobs=90)
        net_cfg = NetworkConfig(depth=2, width=24, activation="tanh")
        world = SimulationWorld(world_cfg=world_cfg, net_cfg=net_cfg, seed=42)
        world.prefs.learning_rate = 0.8

        pool = world._brain_pool
        living = [b for b in world.blobs if b.alive]
        self.assertGreaterEqual(len(living), 90)

        w0_initial = [b.brain.weights[0].copy() for b in living[:12]]

        tick_outputs = []
        for _tick in range(6):
            world.step(1)
            tick_outputs.append(pool._last_out_cap[: len(living)].copy())

        for rem in (0, 1, 2):
            sample_indices = [idx for idx in range(len(living)) if idx % 3 == rem][:4]
            for s_idx in sample_indices:
                for t in range(5):
                    diff = np.max(np.abs(tick_outputs[t + 1][s_idx] - tick_outputs[t][s_idx]))
                    self.assertGreater(
                        diff,
                        1e-6,
                        f"Blob {s_idx} (cohort {rem}) output did not update between tick {t} and {t+1}",
                    )

        pool.flush_weights()

        for rem in (0, 1, 2):
            cohort_indices = [idx for idx in range(12) if idx % 3 == rem]
            for idx in cohort_indices:
                w_before = w0_initial[idx]
                w_after = living[idx].brain.weights[0]
                weight_diff = np.max(np.abs(w_after - w_before))
                self.assertGreater(
                    weight_diff,
                    1e-6,
                    f"Blob {idx} (cohort {rem}) weights did not change after online homeostasis RL!",
                )

    def test_all_blobs_write_eligibility_traces_every_tick(self) -> None:
        """Verify 100% of living blobs populate active eligibility traces on tick 1."""
        world_cfg = WorldConfig(initial_blobs=120)
        net_cfg = NetworkConfig(depth=2, width=24, activation="tanh")
        world = SimulationWorld(world_cfg=world_cfg, net_cfg=net_cfg, seed=123)

        pool = world._brain_pool
        living = [b for b in world.blobs if b.alive]
        world.step(1)

        for idx in range(len(living)):
            traces = pool._trace_weights_cap[idx, : pool._ring_ptr]
            self.assertTrue(
                np.any(traces > 0.0),
                f"Blob {idx} has no active traces in ring buffer after 1 tick",
            )

    def test_lr_scales_decoupled_from_event_threshold(self) -> None:
        """Verify lr_scales multiplies weight steps without warping rewards past the 0.35 threshold."""
        cfg = NetworkConfig(depth=2, width=16, baldwin_plasticity=True, activation="tanh")
        base_brain = BlobBrain(cfg, rng=np.random.default_rng(77))
        brains = [
            BlobBrain(
                cfg,
                weights=[w.copy() for w in base_brain.weights],
                biases=[b.copy() for b in base_brain.biases],
                innate_weights=[w.copy() for w in base_brain.innate_weights],
                innate_biases=[b.copy() for b in base_brain.innate_biases],
            )
            for _ in range(3)
        ]
        pool = BatchedBrainPool()
        obs = np.full((3, INPUT_DIM), 0.5, dtype=np.float32)
        pool.forward_and_trace(brains, obs, explore_noise=0.0, rng=np.random.default_rng(1))

        w0_before = [b.weights[0].copy() for b in brains]
        rewards = np.array([0.8, 0.8, 0.8], dtype=np.float32)
        lr_scales = np.array([1.0, 0.1, 0.0], dtype=np.float32)
        pool.apply_online_learning_batch(
            brains, rewards, learning_rate=0.5, flush=True, lr_scales=lr_scales
        )

        # Event reward (0.8 > 0.35) must update event baseline (0.10 * 0.8 = 0.08) for all 3
        for idx in range(3):
            self.assertAlmostEqual(float(pool._reward_baseline_cap[idx]), 0.08, places=5)
            self.assertAlmostEqual(float(pool._reward_baseline_dense_cap[idx]), 0.0, places=5)

        dw_full = brains[0].weights[0] - w0_before[0]
        dw_tenth = brains[1].weights[0] - w0_before[1]
        dw_zero = brains[2].weights[0] - w0_before[2]
        self.assertGreater(float(np.max(np.abs(dw_full))), 1e-5)
        self.assertTrue(np.allclose(dw_tenth, 0.1 * dw_full, atol=1e-5))
        self.assertEqual(float(np.max(np.abs(dw_zero))), 0.0)
        pool.close()

    def test_decay_weights_biases_and_jacobian_hidden_state(self) -> None:
        """Verify gentle bias decay in decay_weights and opt-in live hidden_state in batch Jacobian."""
        cfg = NetworkConfig(depth=2, width=16, recurrent_dim=6, baldwin_plasticity=True, activation="tanh")
        rng = np.random.default_rng(91)
        brains = [BlobBrain(cfg, rng=np.random.default_rng(10 + i)) for i in range(4)]
        for br in brains:
            for b_arr in br.biases:
                b_arr[:] = rng.normal(0.0, 0.4, size=b_arr.shape).astype(np.float32)
            for bi, b_arr in zip(br.innate_biases, br.biases, strict=True):
                bi[:] = b_arr
            br.hidden_state[:] = rng.uniform(-0.8, 0.8, size=6).astype(np.float32)

        pool = BatchedBrainPool()
        pool.bind(brains)
        w_before = float(sum(np.abs(w).sum() for w in pool.W_batch))
        b_before = float(sum(np.abs(b).sum() for b in pool.B_batch))
        bi_before = float(sum(np.abs(b[:4]).sum() for b in pool._B_innate_cap))
        pool.decay_weights(0.9)
        w_after = float(sum(np.abs(w).sum() for w in pool.W_batch))
        b_after = float(sum(np.abs(b).sum() for b in pool.B_batch))
        bi_after = float(sum(np.abs(b[:4]).sum() for b in pool._B_innate_cap))
        self.assertAlmostEqual(w_after, w_before * 0.9, places=3)
        self.assertAlmostEqual(b_after, b_before * 0.95, places=3)
        self.assertAlmostEqual(bi_after, bi_before * 0.95, places=3)
        pool.close()
        self.assertEqual(len(brains), 4)
        self.assertIsNone(pool._last_bound_brains)

        obs_rows = rng.uniform(-1.0, 1.0, size=(4, INPUT_DIM)).astype(np.float64)
        jac_zero = batch_brain_input_output_jacobian(brains, obs_rows, use_hidden_state=False)
        jac_live = batch_brain_input_output_jacobian(brains, obs_rows, use_hidden_state=True)
        self.assertGreater(float(np.max(np.abs(jac_live - jac_zero))), 1e-4)

        # Verify jac_live matches finite differences evaluated with live hidden_state fixed
        eps = 1e-3
        br0 = brains[0]
        obs0 = obs_rows[0]

        def _fwd_fixed_h(o_vec: np.ndarray) -> np.ndarray:
            a = np.concatenate([o_vec, br0.hidden_state]).astype(np.float32)
            for lay in range(len(br0.weights)):
                z = a @ br0.weights[lay] + br0.biases[lay]
                a = apply_activation(z, cfg.activation) if lay < len(br0.weights) - 1 else np.tanh(z)
            return a[:OUTPUT_DIM].astype(np.float64)

        num = np.zeros((INPUT_DIM, OUTPUT_DIM), dtype=np.float64)
        for i in range(INPUT_DIM):
            d = np.zeros(INPUT_DIM, dtype=np.float64)
            d[i] = eps
            num[i] = (_fwd_fixed_h(obs0 + d) - _fwd_fixed_h(obs0 - d)) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(jac_live[0] - num))), 5e-3)

    def test_primordial_locomotion_gain_and_gated_priors(self) -> None:
        """Verify primordial init yields active locomotion without random nest/mining spam."""
        rng_obs = np.random.default_rng(314)
        obs_probe = rng_obs.normal(0.0, 0.32, size=(120, INPUT_DIM)).astype(np.float32)

        for cfg in (
            NetworkConfig(depth=2, width=24, activation="tanh"),
            NetworkConfig(depth=2, width=32, recurrent_dim=16, activation="tanh"),
            NetworkConfig(depth=4, width=24, activation="tanh"),
        ):
            outs = []
            for i in range(60):
                br = BlobBrain(cfg, rng=np.random.default_rng(500 + i))
                outs.append(br.forward(obs_probe[i], explore_noise=0.0))
            act_arr = np.asarray(outs, dtype=np.float32)
            self.assertGreater(float(np.mean(np.abs(act_arr[:, 0]))), 0.08)
            self.assertGreater(float(np.mean(np.abs(act_arr[:, 1]))), 0.08)
            self.assertLess(float(np.mean(act_arr[:, 9] > 0.55)), 0.02)
            self.assertLess(float(np.mean(act_arr[:, 7] > 0.35)), 0.04)
            self.assertLess(float(np.mean(act_arr[:, 4] > 0.35)), 0.05)

        # Strong sensory contrast should make predation channel reachable (> 0.35) without spam.
        strong_obs = np.clip(obs_probe[:60] * 3.0, -1.0, 1.0).astype(np.float32)
        strong_cfg = NetworkConfig(depth=2, width=32, recurrent_dim=16, activation="tanh")
        strong_outs = np.asarray(
            [
                BlobBrain(strong_cfg, rng=np.random.default_rng(700 + i)).forward(
                    strong_obs[i], explore_noise=0.0
                )
                for i in range(60)
            ],
            dtype=np.float32,
        )
        self.assertGreater(int(np.sum(strong_outs[:, 4] > 0.35)), 0)

        # Verify depth=6 and relu/gelu/silu stay finite, bounded, and non-vanishing
        for cfg in (
            NetworkConfig(depth=6, width=24, activation="tanh"),
            NetworkConfig(depth=2, width=24, activation="relu"),
            NetworkConfig(depth=2, width=24, activation="gelu"),
            NetworkConfig(depth=2, width=24, activation="silu"),
        ):
            outs = [
                BlobBrain(cfg, rng=np.random.default_rng(42 + i)).forward(obs_probe[i], explore_noise=0.0)
                for i in range(20)
            ]
            arr = np.asarray(outs, dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(arr)))
            self.assertTrue(np.all(arr >= -1.0) and np.all(arr <= 1.0))
            self.assertGreater(float(np.mean(np.abs(arr[:, :3]))), 0.05)


if __name__ == "__main__":
    unittest.main()
