"""Regression and parity tests for deep server, streaming, SoA, neural batching, and async telemetry optimizations."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from blob_sim import _json
from blob_sim.config import NetworkConfig, WorldConfig
import blob_sim.logger as logger_mod
from blob_sim.logger import brain_input_output_jacobian, flush_telemetry_disk_queue
from blob_sim.neural import BlobBrain, INPUT_DIM, batch_brain_input_output_jacobian
from blob_sim.oee import OEEMonitor, probe_policies_batch, probe_policy
from blob_sim.server import app, controller
from blob_sim.world import SimulationWorld


class TestServerAndEngineOptimizations(unittest.TestCase):
    """Verify new optimization paths preserve exact numerical, thermodynamic, and streaming invariants."""

    def setUp(self) -> None:
        with controller.lock:
            controller.running = False
            controller.steps_per_frame = 1
            controller.clients.clear()
            controller.lite_clients.clear()
            controller.client_topo_versions.clear()
            controller.client_food_versions.clear()
            controller.client_viewports.clear()
            controller.client_busy.clear()
            controller.client_send_locks.clear()
            cfg = WorldConfig(initial_blobs=80, soil_p_sprout_max=0.0, ticks_per_day=40)
            controller.world = SimulationWorld(world_cfg=cfg, seed=77)
            controller.world.spawn_custom_food_cluster(1000.0, 1000.0, count=15)

    def tearDown(self) -> None:
        with controller.lock:
            controller.running = False
            controller.clients.clear()
            controller.lite_clients.clear()
            controller.client_topo_versions.clear()
            controller.client_food_versions.clear()
            controller.client_viewports.clear()
            controller.client_busy.clear()
            controller.client_send_locks.clear()

    def test_ws_lite_stream_and_co_streaming_parity(self) -> None:
        """Verify /ws?stream=lite emits text-only metadata and co-streams cleanly alongside full /ws."""
        client = TestClient(app)

        with client.websocket_connect("/ws") as ws_full:
            meta_full_0 = json.loads(ws_full.receive_text())
            self.assertTrue(meta_full_0["data"]["binary_frame"])
            self.assertIn("obstacles", meta_full_0["data"])
            ws_full.receive_bytes()

            with client.websocket_connect("/ws?stream=lite") as ws_lite:
                meta_lite_0 = json.loads(ws_lite.receive_text())
                self.assertEqual(meta_lite_0["type"], "state")
                self.assertFalse(meta_lite_0["data"]["binary_frame"])
                self.assertNotIn("obstacles", meta_lite_0["data"])
                self.assertIsNone(meta_lite_0["data"]["soil"])

                with controller.lock:
                    self.assertEqual(len(controller.clients), 1)
                    self.assertEqual(len(controller.lite_clients), 1)
                    controller.world.recent_eaten_indices.extend([2, 5, 9])

                ws_full.send_text(json.dumps({"cmd": "step_once", "steps": 1}))

                meta_full_1 = json.loads(ws_full.receive_text())
                bin_full_1 = ws_full.receive_bytes()
                self.assertGreater(len(bin_full_1), 16)
                self.assertEqual(meta_full_1["data"]["eaten_foods"], [2, 5, 9])

                meta_lite_1 = json.loads(ws_lite.receive_text())
                self.assertFalse(meta_lite_1["data"]["binary_frame"])
                self.assertEqual(meta_lite_1["data"]["eaten_foods"], [])
                self.assertEqual(meta_lite_1["data"]["tick"], meta_full_1["data"]["tick"])

        with controller.lock:
            self.assertEqual(len(controller.clients), 0)
            self.assertEqual(len(controller.lite_clients), 0)

    def test_zero_client_step_loop_worker_skips_serialization_and_bounds_eaten_list(self) -> None:
        """Verify _step_loop_worker skips packing at 0 clients and bounds recent_eaten_indices."""
        with controller.lock:
            controller.world.recent_eaten_indices.extend(range(600))
            fv_before = controller.world.food_version
            tick_before = controller.world.tick_count

        res = controller._step_loop_worker()
        self.assertIsNone(res)

        with controller.lock:
            self.assertEqual(controller.world.tick_count, tick_before + 1)
            self.assertEqual(len(controller.world.recent_eaten_indices), 0)
            self.assertEqual(controller.world.food_version, fv_before + 1)

    def test_csr_rock_collision_mining_and_soa_descriptors(self) -> None:
        """Verify unified CSR rock collisions/mining, O(k) newborn SoA append, and lazy descriptors."""
        cfg = WorldConfig(initial_blobs=24, num_rock_formations=3, num_swamps=1, ticks_per_day=120)
        world = SimulationWorld(world_cfg=cfg, seed=11)
        world.step(1)

        rock_objs = world._rock_objs
        self.assertGreater(len(rock_objs), 0)
        self.assertGreater(len(world._rock_offsets), 1)
        self.assertGreater(len(world._rock_indices), 0)

        target_rock = rock_objs[0]
        hp_before = target_rock.hp
        miner = world.blobs[0]
        miner.x = target_rock.x1
        miner.y = target_rock.y1
        miner.energy = 80.0
        kidx = miner._kin_idx
        world._kin_xs[kidx] = target_rock.x1
        world._kin_ys[kidx] = target_rock.y1
        world._kin_energies[kidx] = 80.0
        world._kin_ecooldowns[kidx] = 0

        act_mine = np.zeros(len(world.blobs), dtype=np.float32)
        act_mine[kidx] = 1.0
        world._process_rock_mining(
            np.array([kidx], dtype=np.int32),
            world.blobs,
            act_mine,
            world._kin_energies[: len(world.blobs)],
            1.0,
        )
        self.assertLess(target_rock.hp, hp_before)

        # Verify O(k) append preserves SoA alignment and descriptors
        n_before = len(world.blobs)
        newborn = world.spawn_custom_blob(1200.0, 900.0)
        self.assertIsNotNone(newborn)
        self.assertEqual(len(world.blobs), n_before + 1)
        self.assertEqual(len(world._living_brains), n_before + 1)
        self.assertEqual(newborn._sim_idx, n_before)
        self.assertAlmostEqual(float(world._kin_xs[newborn._kin_idx]), 1200.0, places=3)

        # _ActProp writes and reads directly against _last_actions_batch when populated
        world._last_actions_batch = np.zeros((len(world.blobs), 9), dtype=np.float32)
        newborn.act_move_x = 0.42
        self.assertAlmostEqual(float(world._last_actions_batch[newborn._kin_idx, 0]), 0.42, places=5)
        self.assertAlmostEqual(newborn.act_move_x, 0.42, places=5)

        # _AliveProp flags _has_dead_blobs for O(1) fast-path guards
        world._has_dead_blobs = False
        newborn.alive = False
        self.assertFalse(newborn.alive)
        self.assertTrue(world._has_dead_blobs)

    def test_pickle_roundtrip_and_async_telemetry_disk_flush(self) -> None:
        """Verify world/logger remain pickleable and async JSONL disk queue flushes valid JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_log_dir = Path(tmpdir)
            with patch.object(logger_mod, "LOG_DIR", tmp_log_dir):
                cfg = WorldConfig(initial_blobs=24, ticks_per_day=12, soil_p_sprout_max=0.05)
                world = SimulationWorld(world_cfg=cfg, seed=55, persist_telemetry=True)
                tpd = world.world_cfg.ticks_per_day
                world.step(tpd + 2)

                blob_bytes = pickle.dumps(world)
                restored: SimulationWorld = pickle.loads(blob_bytes)
                restored.step(tpd + 2)

                flush_telemetry_disk_queue()
                jsonl_path = tmp_log_dir / "latest_telemetry.jsonl"
                self.assertTrue(jsonl_path.exists())
                lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertGreaterEqual(len(lines), 1)
                for ln in lines:
                    parsed = json.loads(ln)
                    self.assertIn("day", parsed)
                    self.assertIn("thermodynamics", parsed)

    def test_multi_day_first_law_thermodynamic_closure(self) -> None:
        """Verify strict 1st-Law energy conservation across multiple daily rollovers."""
        cfg = WorldConfig(
            initial_blobs=70,
            ticks_per_day=24,
            daily_food_spawn=45,
            num_rock_formations=2,
            num_swamps=1,
        )
        net = NetworkConfig(depth=2, width=32, recurrent_dim=8, baldwin_plasticity=True, activation="tanh")
        world = SimulationWorld(world_cfg=cfg, net_cfg=net, seed=321)

        world.step(24 * 3 + 5)
        ledger = world.get_energy_ledger()
        rel_drift = abs(ledger["drift_error"]) / max(1.0, ledger["initial_energy"])
        self.assertLess(abs(ledger["drift_error"]), 0.25, f"Thermodynamic drift too high: {ledger}")
        self.assertLess(rel_drift, 1e-5, f"Relative drift too high: {ledger}")

    def test_probe_policies_batch_and_jacobian_batch_parity(self) -> None:
        """Verify batched OEE probing and batched neural Jacobians match single-brain outputs."""
        cfg = WorldConfig(initial_blobs=16, ticks_per_day=30)
        net = NetworkConfig(depth=2, width=24, recurrent_dim=8, baldwin_plasticity=True, activation="gelu")
        world = SimulationWorld(world_cfg=cfg, net_cfg=net, seed=91)
        world.step(10)

        rng = np.random.default_rng(7)
        probes = rng.standard_normal((12, INPUT_DIM)).astype(np.float32)
        brains = [b.brain for b in world.blobs if b.alive]

        batch_pol = probe_policies_batch(brains, probes)
        ref_pol = np.stack([probe_policy(br, probes) for br in brains], axis=0)
        self.assertEqual(batch_pol.shape, ref_pol.shape)
        self.assertEqual(batch_pol.dtype, np.float32)
        self.assertTrue(np.allclose(batch_pol, ref_pol, rtol=1e-4, atol=1e-5))

        obs_rows = rng.standard_normal((len(brains), INPUT_DIM)).astype(np.float64)
        batch_jac = batch_brain_input_output_jacobian(brains, obs_rows)
        ref_jac = np.stack(
            [brain_input_output_jacobian(br, obs_rows[i]) for i, br in enumerate(brains)],
            axis=0,
        )
        self.assertEqual(batch_jac.shape, ref_jac.shape)
        self.assertTrue(np.allclose(batch_jac, ref_jac, rtol=1e-4, atol=1e-5))

        # Also test non-uniform fallback path (mixed activations / architectures)
        b_mix1 = BlobBrain(NetworkConfig(depth=2, width=16, activation="tanh"), rng=np.random.default_rng(1))
        b_mix2 = BlobBrain(NetworkConfig(depth=2, width=20, activation="silu"), rng=np.random.default_rng(2))
        mixed = [b_mix1, b_mix2]
        self.assertTrue(np.allclose(probe_policies_batch(mixed, probes), np.stack([probe_policy(b, probes) for b in mixed]), rtol=1e-4, atol=1e-5))
        self.assertTrue(np.allclose(batch_brain_input_output_jacobian(mixed), np.stack([brain_input_output_jacobian(b) for b in mixed]), rtol=1e-4, atol=1e-5))

        # Smoke test OEEMonitor.observe using _descriptors_batch & vectorized leader clustering
        world.step(25)
        oee = OEEMonitor(seed=5, sample_size=16)
        rec = oee.observe(world)
        self.assertGreater(rec["niches"], 0)
        self.assertGreaterEqual(rec["sampled"], 12)

    def test_json_fallback_without_orjson(self) -> None:
        """Verify blob_sim._json falls back cleanly to stdlib json + NumPy serialization when orjson is absent."""
        self.assertTrue(_json.HAS_ORJSON)

        mixed_payload = {
            "i32": np.int32(42),
            "f32": np.float32(3.25),
            "flag": np.bool_(True),
            "vec": np.array([1.0, 2.5], dtype=np.float32),
            "mat": np.array([[1, 2], [3, 4]], dtype=np.int32),
            "label": "Plastizität",
        }
        world = SimulationWorld(world_cfg=WorldConfig(initial_blobs=16, ticks_per_day=20), seed=55)
        world.step(22)
        state_payload = world.get_state_payload()
        analytics_payload = world.telemetry.get_analytics_payload(world, since_day=0)

        fast_mixed = _json.loads(_json.dumps_bytes(mixed_payload))
        fast_state = _json.loads(_json.dumps_bytes(state_payload))
        fast_analytics = _json.loads(_json.dumps_str(analytics_payload))

        with patch.object(_json, "_orjson", None):
            fallback_mixed_bytes = _json.dumps_bytes(mixed_payload)
            fallback_mixed_str = _json.dumps_str(mixed_payload)
            self.assertIsInstance(fallback_mixed_bytes, bytes)
            self.assertIsInstance(fallback_mixed_str, str)
            self.assertEqual(_json.loads(fallback_mixed_bytes), fast_mixed)
            self.assertEqual(_json.loads(fallback_mixed_str), fast_mixed)
            self.assertEqual(_json.loads(_json.dumps_bytes(state_payload)), fast_state)
            self.assertEqual(_json.loads(_json.dumps_str(analytics_payload)), fast_analytics)
            self.assertEqual(_json.loads(memoryview(fallback_mixed_bytes)), fast_mixed)

            with self.assertRaises(TypeError):
                _json.dumps_bytes({"bad": object()})


if __name__ == "__main__":
    unittest.main()
