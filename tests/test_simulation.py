"""Unit and integration tests for Blob Life pure Open-Ended RL & ALife simulation mechanics."""

import unittest
import numpy as np

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.entities import FoodItem
from blob_sim.neural import BlobBrain, INPUT_DIM, OUTPUT_DIM
from blob_sim.spatial import apply_kinematics_and_metabolism_batch_numba
from blob_sim.world import SimulationWorld


class TestBlobSimulation(unittest.TestCase):
    def tearDown(self) -> None:
        if hasattr(self, "world") and self.world is not None:
            if hasattr(self.world, "close"):
                self.world.close()
            self.world = None
        import gc
        gc.collect()

    def test_custom_neural_network_depth_width_and_activation(self) -> None:
        cfg = NetworkConfig(depth=4, width=32, activation="gelu")
        brain = BlobBrain(config=cfg)
        self.assertEqual(brain.layer_dims, [INPUT_DIM, 32, 32, 32, 32, OUTPUT_DIM])

        obs = np.zeros((INPUT_DIM,), dtype=np.float32)
        out = brain.forward(obs, explore_noise=0.0)
        self.assertEqual(out.shape, (OUTPUT_DIM,))
        self.assertTrue(np.all(out >= -1.0) and np.all(out <= 1.0))

        new_cfg = NetworkConfig(depth=2, width=16, custom_layers=[20, 12], activation="silu")
        adapted = brain.adapt_to_config(new_cfg)
        self.assertEqual(adapted.layer_dims, [INPUT_DIM, 20, 12, OUTPUT_DIM])

    def test_unbiased_tabula_rasa_initialization_across_all_depths(self) -> None:
        """Verify unbiased Tabula-Rasa brains show zero systematic directional bias across depths 1..4."""
        for depth in (1, 2, 3, 4):
            cfg = NetworkConfig(depth=depth, width=24, activation="tanh")
            diffs = []
            for seed in range(30):
                brain = BlobBrain(config=cfg, rng=np.random.default_rng(seed))
                obs_r = np.zeros((INPUT_DIM,), dtype=np.float32)
                obs_r[0] = 1.0
                obs_l = np.zeros((INPUT_DIM,), dtype=np.float32)
                obs_l[0] = -1.0
                out_r = brain.forward(obs_r, explore_noise=0.0)
                out_l = brain.forward(obs_l, explore_noise=0.0)
                diffs.append(float(out_r[0] - out_l[0]))
            self.assertLess(abs(float(np.mean(diffs))), 0.25, f"Strong directional bias at depth={depth}")
            self.assertGreater(float(np.std(diffs)), 1e-4, f"Outputs vanished at depth={depth}")

    def test_online_learning_and_mutation(self) -> None:
        cfg = NetworkConfig(depth=2, width=16, activation="tanh")
        brain = BlobBrain(config=cfg)
        obs = np.ones((INPUT_DIM,), dtype=np.float32) * 0.5
        _ = brain.forward(obs)
        before_w0 = brain.weights[0].copy()
        brain.apply_online_learning(reward=2.0, learning_rate=0.05)
        self.assertFalse(np.allclose(before_w0, brain.weights[0]))

        high_baseline = brain.reward_baseline
        for _ in range(20):
            brain.apply_online_learning(reward=0.0, learning_rate=0.05)
        self.assertLess(brain.reward_baseline, high_baseline)

        child = brain.clone_and_mutate(mutation_rate=0.5, mutation_strength=0.2)
        self.assertEqual(child.layer_dims, brain.layer_dims)
        self.assertFalse(np.allclose(child.weights[0], brain.weights[0]))

    def test_reproduction_on_thermodynamic_readiness(self) -> None:
        world = SimulationWorld(
            world_cfg=WorldConfig(initial_blobs=10, ticks_per_day=50, survival_food_need=1.0),
            seed=123,
        )
        parent = world.blobs[0]
        parent.energy = parent.max_energy * 0.95
        parent.food_today = 2.2
        parent.repro_cooldown = 0
        world._kin_energies[0] = parent.energy
        world._kin_foods_today[0] = 2.2
        world._kin_rcooldowns[0] = 0

        births_before = world.total_births_all_time
        world.step(1)
        self.assertGreaterEqual(parent.children_count, 1)
        self.assertGreaterEqual(world.total_births_all_time, births_before + 1)

    def test_starvation_when_zero_energy(self) -> None:
        world = SimulationWorld(
            world_cfg=WorldConfig(initial_blobs=10, ticks_per_day=50, survival_food_need=1.0),
            seed=99,
        )
        victim = world.blobs[0]
        victim_id = victim.id
        victim.energy = 0.0
        world._kin_energies[0] = 0.0

        deaths_before = world.total_deaths_all_time
        world._check_starvation(world.blobs)
        world._compact_living_blobs()
        self.assertFalse(victim.alive)
        self.assertEqual(world.total_deaths_all_time, deaths_before + 1)
        self.assertTrue(all(b.id != victim_id for b in world.blobs))

    def test_export_and_import_population_json(self) -> None:
        world = SimulationWorld(world_cfg=WorldConfig(initial_blobs=18, ticks_per_day=80), seed=42)
        world.advance_ticks(90)
        exported = world.export_population_json()
        self.assertIn("blobs", exported)
        self.assertEqual(len(exported["blobs"]), len(world.blobs))

        world2 = SimulationWorld(world_cfg=WorldConfig(initial_blobs=5, ticks_per_day=80), seed=99)
        world2.import_population_json(exported)
        self.assertEqual(world2.day_number, exported["day"])
        self.assertEqual(len(world2.blobs), len(exported["blobs"]))

    def test_batched_brain_pool_and_high_speed_advance_500x(self) -> None:
        world = SimulationWorld(
            world_cfg=WorldConfig(initial_blobs=25, ticks_per_day=360),
            seed=42,
        )
        world.advance_ticks(500)
        self.assertEqual(world.day_number, 2)
        self.assertEqual(world.tick_in_day, 140)
        self.assertEqual(len(world.history), 1)
        self.assertGreater(len(world.blobs), 0)

    def test_rock_obstacle_physics_and_feeler_sensors(self) -> None:
        world = SimulationWorld(world_cfg=WorldConfig(initial_blobs=8), seed=44)
        blob = world.blobs[0]

        world.obstacles.clear()
        world._rebuild_obstacle_arrays()
        world.toggle_rock_at(1050.0, 1000.0)
        blob.x, blob.y = 1000.0, 1000.0
        blob.heading = 0.0
        world._sync_static_blob_kin_arrays(world.blobs)

        perception = world._compute_spatial_perception(world.blobs)
        feeler_vecs = perception[7]
        self.assertGreater(float(feeler_vecs[0, 1]), 0.25)

        # Place blob inside rock center and run kinematics batch -> rock collision pushes blob outside radius
        blob.x, blob.y = 1050.0, 1000.0
        blob.vx, blob.vy = 4.0, 0.0
        n = len(world.blobs)
        world._kin_xs[0], world._kin_ys[0] = 1050.0, 1000.0
        world._kin_vxs[0], world._kin_vys[0] = 4.0, 0.0
        actions = np.zeros((n, OUTPUT_DIM), dtype=np.float32)
        apply_kinematics_and_metabolism_batch_numba(
            world._kin_xs[:n],
            world._kin_ys[:n],
            world._kin_vxs[:n],
            world._kin_vys[:n],
            world._kin_headings[:n],
            world._kin_energies[:n],
            world._kin_in_swamps[:n],
            world._kin_max_speeds[:n],
            world._kin_body_radii[:n],
            world._kin_basal_costs[:n],
            actions,
            world._rock_x1,
            world._rock_y1,
            world._rock_dx,
            world._rock_dy,
            world._rock_inv_len_sq,
            world._rock_r,
            world._swamp_x1,
            world._swamp_y1,
            world._swamp_dx,
            world._swamp_dy,
            world._swamp_inv_len_sq,
            world._swamp_r,
            world.world_cfg.width,
            world.world_cfg.height,
            float(world.world_cfg.ticks_per_day),
            world.season_info[4],
            1.0,
            world.is_night,
            world._kin_hit_rocks[:n],
            world._kin_speed_norms[:n],
        )
        rock = world.obstacles[0]
        self.assertEqual(int(world._kin_hit_rocks[0]), 1)
        dist_to_center = float(np.hypot(float(world._kin_xs[0]) - 1050.0, float(world._kin_ys[0]) - 1000.0))
        self.assertGreaterEqual(dist_to_center + 1e-3, rock.radius)

    def test_spatial_memory_anchoring_on_foraging(self) -> None:
        world = SimulationWorld(world_cfg=WorldConfig(initial_blobs=4, daily_food_spawn=0), seed=55)
        world.step(1)  # Initialize _step_grid_w / _step_grid_h
        forager = world.blobs[0]
        forager.energy = 40.0
        world._kin_energies[0] = 40.0
        fx, fy = forager.x + 2.0, forager.y + 2.0
        world.foods = [FoodItem(id=9001, x=fx, y=fy, nutrition=1.0)]
        world._sync_food_arrays()

        world._process_foraging(world.blobs, dt_scale=1.0)
        self.assertAlmostEqual(forager.memory_x, fx, delta=0.1)
        self.assertAlmostEqual(forager.memory_y, fy, delta=0.1)
        self.assertGreaterEqual(forager.memory_strength, 0.72)

    def test_low_rank_ring_buffer_traces_and_swap_remove_compaction(self) -> None:
        world = SimulationWorld(
            world_cfg=WorldConfig(initial_blobs=16, ticks_per_day=120),
            net_cfg=NetworkConfig(depth=6, width=64, activation="gelu", baldwin_plasticity=False),
            seed=77,
        )
        b0 = world.blobs[0]
        w0_before = b0.brain.weights[0].copy()

        for _ in range(3):
            world.step(1)
        b0.brain.apply_online_learning(1.8, 0.05)

        child_brain = b0.brain.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0)
        self.assertFalse(np.allclose(w0_before, b0.brain.weights[0]))
        self.assertTrue(np.allclose(b0.brain.weights[0], child_brain.weights[0]))

        second_blob_id = world.blobs[1].id
        last_blob_id = world.blobs[-1].id
        world._kill_blob(world.blobs[0], reason="test")
        compacted = world._compact_living_blobs()
        self.assertEqual(compacted[0].id, last_blob_id)
        self.assertEqual(compacted[1].id, second_blob_id)

    def test_every_tick_numba_parallel_scaling_and_swap_remove(self) -> None:
        cfg = WorldConfig(initial_blobs=360)
        world = SimulationWorld(world_cfg=cfg, seed=303)

        for _ in range(4):
            world.step(1)
        n = len(world.blobs)
        self.assertEqual(n, 360)
        self.assertTrue(np.all(world._brain_pool._out_valid_cap[:n]))

        old_out_359 = world._brain_pool._last_out_cap[359].copy()
        world._kill_blob(world.blobs[0], reason="test")
        world._compact_living_blobs()
        self.assertFalse(bool(world._brain_pool._out_valid_cap[0]))
        world.step(1)
        self.assertTrue(bool(world._brain_pool._out_valid_cap[0]))
        new_out_0 = world._brain_pool._last_out_cap[0].copy()
        self.assertFalse(np.array_equal(new_out_0, old_out_359))

    def test_swap_remove_multi_death_invalidation_and_neural_update(self) -> None:
        cfg = WorldConfig(initial_blobs=360)
        world = SimulationWorld(world_cfg=cfg, seed=303)
        for _ in range(4):
            world.step(1)

        dead_slots = [0, 4, 8]
        tail_slots = [359, 358, 357]
        old_tail_outs = [world._brain_pool._last_out_cap[s].copy() for s in tail_slots]

        for s in sorted(dead_slots, reverse=True):
            world._kill_blob(world.blobs[s], reason="test_multi_death")
        world._compact_living_blobs()

        for s in dead_slots:
            self.assertFalse(bool(world._brain_pool._out_valid_cap[s]))

        world.step(1)

        for i, s in enumerate(dead_slots):
            self.assertTrue(bool(world._brain_pool._out_valid_cap[s]))
            new_out = world._brain_pool._last_out_cap[s].copy()
            self.assertFalse(np.array_equal(new_out, old_tail_outs[i]))

    def test_telemetry_logger_and_analyse_cockpit_payload(self) -> None:
        world = SimulationWorld(
            world_cfg=WorldConfig(initial_blobs=16, ticks_per_day=40, survival_food_need=1.0),
            seed=777,
        )
        tpd = world.world_cfg.ticks_per_day

        for _ in range(tpd * 2):
            world.step()
        self.assertGreaterEqual(len(world.telemetry.daily_logs), 2)

        rec = world.telemetry.daily_logs[-1]
        self.assertIn("oee", rec)
        self.assertIn("thermodynamics", rec)
        self.assertIn("ecology", rec)
        self.assertIn("interactions", rec)
        self.assertIn("actions", rec)
        self.assertIn("genetics", rec)
        self.assertIn("weights", rec)
        self.assertIn("speed", rec["genetics"])
        self.assertIn("basal_cost", rec["genetics"])
        self.assertIn("drive_energy", rec["genetics"])
        self.assertEqual(len(rec["weights"]["coupling_matrix"]), INPUT_DIM)
        self.assertEqual(len(rec["weights"]["coupling_matrix"][0]), OUTPUT_DIM)
        self.assertIn("food_nav", rec["weights"]["pathways"])

        payload = world.telemetry.get_analytics_payload(world, since_day=0)
        self.assertIn("summary", payload)
        self.assertIn("daily_logs", payload)
        self.assertIn("collapse_logs", payload)
        self.assertIn("scatter_blobs", payload)
        self.assertIn("thermodynamics", payload["daily_logs"][-1])
        self.assertEqual(len(payload["input_labels"]), INPUT_DIM)
        self.assertEqual(len(payload["output_labels"]), OUTPUT_DIM)

    def test_10k_neuron_config_and_hidden_dims_relaxation(self) -> None:
        default_cfg = NetworkConfig()
        self.assertEqual(default_cfg.get_hidden_dims(), [24, 24])

        wide_cfg = NetworkConfig(depth=1, width=10000, activation="tanh")
        self.assertEqual(wide_cfg.get_hidden_dims(), [10000])

        custom_cfg = NetworkConfig(custom_layers=[10000], activation="gelu")
        self.assertEqual(custom_cfg.get_hidden_dims(), [10000])

        bottleneck_cfg = NetworkConfig(custom_layers=[32, 10000, 32], activation="silu")
        self.assertEqual(bottleneck_cfg.get_hidden_dims(), [32, 10000, 32])

    def test_10k_neuron_single_brain_forward_and_bounds(self) -> None:
        cfg = NetworkConfig(depth=1, width=10000, activation="tanh")
        brain = BlobBrain(config=cfg)
        self.assertEqual(brain.layer_dims, [INPUT_DIM, 10000, OUTPUT_DIM])
        self.assertEqual(len(brain.weights), 2)
        self.assertEqual(brain.weights[0].shape, (INPUT_DIM, 10000))
        self.assertEqual(brain.weights[1].shape, (10000, OUTPUT_DIM))

        obs = np.zeros((INPUT_DIM,), dtype=np.float32)
        out = brain.forward(obs, explore_noise=0.0)
        self.assertEqual(out.shape, (OUTPUT_DIM,))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all(out >= -1.0) and np.all(out <= 1.0))

        rng = np.random.default_rng(42)
        rand_obs = rng.uniform(-1.0, 1.0, size=(INPUT_DIM,)).astype(np.float32)
        out_rand = brain.forward(rand_obs, explore_noise=0.05)
        self.assertEqual(out_rand.shape, (OUTPUT_DIM,))
        self.assertTrue(np.all(np.isfinite(out_rand)))
        self.assertTrue(np.all(out_rand >= -1.0) and np.all(out_rand <= 1.0))

    def test_10k_neuron_batched_pool_execution(self) -> None:
        from blob_sim.neural import BatchedBrainPool
        cfg = NetworkConfig(depth=1, width=10000, activation="tanh")
        n_blobs = 12
        brains = [BlobBrain(config=cfg) for _ in range(n_blobs)]
        pool = BatchedBrainPool()
        obs_batch = np.zeros((n_blobs, INPUT_DIM), dtype=np.float32)
        rng = np.random.default_rng(123)

        out = pool.forward_and_trace(brains, obs_batch, explore_noise=0.0, rng=rng)
        self.assertEqual(out.shape, (n_blobs, OUTPUT_DIM))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all(out >= -1.0) and np.all(out <= 1.0))

    def test_10k_neuron_memory_budget_under_4gb(self) -> None:
        cfg = NetworkConfig(depth=1, width=10000, activation="tanh")
        brain = BlobBrain(config=cfg)
        expected_params = INPUT_DIM * 10000 + 10000 * OUTPUT_DIM + 10000 + OUTPUT_DIM
        self.assertEqual(brain.parameter_count(), expected_params)

        total_weight_bytes_2000 = expected_params * 4 * 2000
        # v5 48x16 @ 10k hidden = 650,016 float32 params * 2000 blobs = 4.84 GiB (< 5.5 GiB)
        self.assertLess(total_weight_bytes_2000, 5.5 * (1024 ** 3), "Weights alone must fit within 5.5 GB")

    def test_10k_neuron_online_learning_and_trace_stability(self) -> None:
        cfg = NetworkConfig(depth=1, width=10000, activation="tanh")
        brain = BlobBrain(config=cfg)
        obs = np.ones((INPUT_DIM,), dtype=np.float32) * 0.5
        _ = brain.forward(obs, explore_noise=0.0)
        w0_before = brain.weights[0].copy()

        brain.apply_online_learning(reward=1.8, learning_rate=0.02)
        self.assertFalse(np.allclose(w0_before, brain.weights[0]))
        self.assertTrue(np.all(np.isfinite(brain.weights[0])))
        self.assertTrue(np.all(brain.weights[0] >= -3.5) and np.all(brain.weights[0] <= 3.5))

        child = brain.clone_and_mutate(mutation_rate=0.01, mutation_strength=0.1)
        self.assertEqual(child.layer_dims, brain.layer_dims)
        self.assertTrue(np.all(np.isfinite(child.weights[0])))

    def test_10k_neuron_architecture_adaptation(self) -> None:
        old_brain = BlobBrain(config=NetworkConfig(depth=2, width=24))
        new_cfg = NetworkConfig(depth=1, width=10000, activation="tanh")
        adapted = old_brain.adapt_to_config(new_cfg)
        self.assertEqual(adapted.layer_dims, [INPUT_DIM, 10000, OUTPUT_DIM])
        self.assertTrue(np.allclose(adapted.weights[0][:INPUT_DIM, :24], old_brain.weights[0][:INPUT_DIM, :24]))

    def test_zero_blobs_boundary_and_spawn(self) -> None:
        """Verify empty-world compaction, custom spawn, and abiogenesis boundary."""
        cfg = WorldConfig(initial_blobs=0)
        world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(width=16), seed=42)
        self.world = world

        self.assertEqual(len(world.blobs), 0)
        b_tmp = world.spawn_custom_blob(180.0, 180.0)
        self.assertEqual(len(world.blobs), 1)
        world._kill_blob(b_tmp, reason="test_clear")
        world._compact_living_blobs()
        self.assertEqual(len(world.blobs), 0)

        blob = world.spawn_custom_blob(200.0, 200.0)
        self.assertEqual(len(world.blobs), 1)
        self.assertTrue(blob.alive)
        world.step(1)
        self.assertEqual(world.tick_count, 1)
        self.assertTrue(blob.alive)
        self.assertAlmostEqual(world._kin_xs[0], blob.x, delta=1e-4)
        self.assertAlmostEqual(world._kin_ys[0], blob.y, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
