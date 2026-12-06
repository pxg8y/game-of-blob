"""Tests for Web Server, WebSocket Binary Streaming, Viewport Culling & Pure Open-Ended Controls."""

import json
import struct
import threading
import time
import unittest
from typing import List

import numpy as np
from fastapi.testclient import TestClient

from blob_sim.config import WorldConfig
from blob_sim.server import app, controller
from blob_sim.spatial import pack_binary_blobs_kernel
from blob_sim.world import SimulationWorld


class TestMilestone3Streaming(unittest.TestCase):
    """Web server & binary WebSocket streaming test suite."""

    def setUp(self) -> None:
        with controller.lock:
            controller.running = False
            controller.steps_per_frame = 1
            controller.client_topo_versions.clear()
            controller.client_food_versions.clear()
            controller.client_viewports.clear()
            controller.client_busy.clear()
            cfg = WorldConfig(initial_blobs=120, soil_p_sprout_max=0.0)
            controller.world = SimulationWorld(world_cfg=cfg, seed=42)
            controller.world.spawn_custom_food_cluster(1000.0, 1000.0, count=25)

    def tearDown(self) -> None:
        with controller.lock:
            controller.running = False
            controller.client_topo_versions.clear()
            controller.client_food_versions.clear()
            controller.client_viewports.clear()
            controller.client_busy.clear()

    def test_controller_lock_is_rlock_and_protects_world_state(self) -> None:
        self.assertIsInstance(controller.lock, type(threading.RLock()))
        with controller.lock:
            with controller.lock:
                self.assertIsNotNone(controller.world)

    def test_step_worker_execution_and_precomputation(self) -> None:
        with controller.lock:
            tick_before = controller.world.tick_count

        text_payload, binary_payload, _topo_ver, _food_ver = controller._step_worker(
            steps=3,
            need_topo=True,
            need_food=True,
            running=True,
            speed=3,
        )

        with controller.lock:
            self.assertEqual(controller.world.tick_count, tick_before + 3)

        msg = json.loads(text_payload)
        self.assertIn("data", msg)
        self.assertIn("obstacles", msg["data"])
        self.assertIn("soil", msg["data"])
        self.assertGreater(len(binary_payload), 16)
        magic, n_blobs, n_foods, _tick = struct.unpack_from("<IIII", binary_payload, 0)
        self.assertEqual(magic, 0x424C4F42)
        self.assertEqual(n_blobs, len(controller.world.blobs))
        self.assertGreater(n_foods, 0)

    def test_concurrent_rest_commands_under_lock(self) -> None:
        client = TestClient(app)
        exceptions: List[Exception] = []

        def worker_commands() -> None:
            try:
                for speed in [1, 2, 5, 1, 15]:
                    res = client.post("/api/command", json={"cmd": "set_speed", "speed": speed})
                    self.assertEqual(res.status_code, 200)
                    time.sleep(0.005)
            except Exception as e:
                exceptions.append(e)

        def worker_state_polling() -> None:
            try:
                for _ in range(8):
                    res = client.get("/api/state")
                    self.assertEqual(res.status_code, 200)
                    time.sleep(0.005)
            except Exception as e:
                exceptions.append(e)

        def worker_stepping() -> None:
            try:
                for _ in range(5):
                    with controller.lock:
                        controller.world.step()
                    time.sleep(0.006)
            except Exception as e:
                exceptions.append(e)

        t1 = threading.Thread(target=worker_commands)
        t2 = threading.Thread(target=worker_state_polling)
        t3 = threading.Thread(target=worker_stepping)
        t1.start()
        t2.start()
        t3.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        t3.join(timeout=3.0)

        self.assertEqual(len(exceptions), 0, f"Concurrent exceptions occurred: {exceptions}")

    def test_two_tier_websocket_protocol_and_food_caching(self) -> None:
        """Verify Tier-1 initial frame includes obstacles/soil/foods and Tier-2 delta frame omits static payloads."""
        client = TestClient(app)

        with client.websocket_connect("/ws") as ws:
            meta_1 = json.loads(ws.receive_text())
            self.assertEqual(meta_1["type"], "state")
            self.assertIn("obstacles", meta_1["data"])
            self.assertIsNotNone(meta_1["data"]["soil"])

            raw_bin_1 = ws.receive_bytes()
            magic1, n_blobs1, n_foods1, _tick1 = struct.unpack_from("<IIII", raw_bin_1, 0)
            self.assertEqual(magic1, 0x424C4F42)
            self.assertGreater(n_blobs1, 0)
            self.assertGreater(n_foods1, 0)
            self.assertEqual(len(raw_bin_1), 16 + n_blobs1 * 32 + n_foods1 * 12)

            # Step single ticks until we observe a tick without an emergent nest topology change
            # (seed=42 can legitimately build a nest on tick 1, bumping topology_version and resending obstacles).
            prev_topo = meta_1["data"]["topology_version"]
            meta_delta = None
            raw_bin_delta = b""
            for _ in range(10):
                ws.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
                cand_meta = json.loads(ws.receive_text())
                cand_bin = ws.receive_bytes()
                self.assertEqual(cand_meta["type"], "state")
                cur_topo = cand_meta["data"]["topology_version"]
                if cur_topo != prev_topo:
                    # Topology legitimately changed (e.g. emergent nest built): obstacles must be resent.
                    self.assertIn("obstacles", cand_meta["data"])
                    prev_topo = cur_topo
                    continue
                meta_delta = cand_meta
                raw_bin_delta = cand_bin
                break

            self.assertIsNotNone(meta_delta, "Expected a tick without topology change to test Tier-2 delta omission")
            assert meta_delta is not None
            self.assertNotIn("obstacles", meta_delta["data"])

            magic2, n_blobs2, n_foods2, _tick2 = struct.unpack_from("<IIII", raw_bin_delta, 0)
            self.assertEqual(magic2, 0x424C4F42)
            self.assertEqual(n_foods2, 0)
            self.assertEqual(len(raw_bin_delta), 16 + n_blobs2 * 32)
            self.assertEqual(len(raw_bin_1) - len(raw_bin_delta), n_foods1 * 12 + (n_blobs1 - n_blobs2) * 32)

    def test_stationary_food_cache_invalidation_on_food_version_change(self) -> None:
        client = TestClient(app)

        with client.websocket_connect("/ws") as ws:
            ws.receive_text()
            ws.receive_bytes()

            ws.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
            ws.receive_text()
            raw_bin_delta = ws.receive_bytes()
            _, _, n_foods_delta, _ = struct.unpack_from("<IIII", raw_bin_delta, 0)
            self.assertEqual(n_foods_delta, 0)

            with controller.lock:
                controller.world.spawn_custom_food_cluster(1000.0, 1000.0, count=10)

            ws.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
            ws.receive_text()
            raw_bin_refresh = ws.receive_bytes()
            _, _, n_foods_refresh, _ = struct.unpack_from("<IIII", raw_bin_refresh, 0)
            self.assertGreater(n_foods_refresh, 0)
            self.assertEqual(n_foods_refresh, len(controller.world.foods))

    def test_eaten_foods_metadata_tracking(self) -> None:
        world = controller.world
        with controller.lock:
            world.recent_eaten_indices.append(17)
            world.recent_eaten_indices.append(42)

            meta, _ = world.get_ws_state_and_binary(include_topology=False, include_foods=False)
            self.assertIn("eaten_foods", meta)
            self.assertEqual(meta["eaten_foods"], [17, 42])
            self.assertEqual(len(world.recent_eaten_indices), 0)

    def test_pack_binary_blobs_kernel_parity_and_bitflags(self) -> None:
        """Verify 13-arg pack_binary_blobs_kernel packs kinematics, IDs, gene RGBs, and 5 status bitflags."""
        n = 8
        out_buffer = np.zeros((n, 8), dtype=np.float32)
        xs = np.linspace(100.0, 800.0, n, dtype=np.float64)
        ys = np.linspace(200.0, 900.0, n, dtype=np.float64)
        headings = np.full(n, 1.23, dtype=np.float32)
        radii = np.full(n, 12.5, dtype=np.float32)
        foods_today = np.full(n, 1.5, dtype=np.float32)
        ids = np.arange(1, n + 1, dtype=np.float64)
        gene_rgbs = np.full(n, 0x38BDF8, dtype=np.uint32)
        in_swamps = np.zeros(n, dtype=np.bool_)
        in_swamps[1] = True
        surplus_foods = np.zeros(n, dtype=np.float32)
        surplus_foods[2] = 0.2
        sprints = np.zeros(n, dtype=np.float32)
        sprints[3] = 0.5
        signals = np.zeros(n, dtype=np.float32)
        signals[4] = 0.7
        signals[5] = -0.6

        pack_binary_blobs_kernel(
            out_buffer, xs, ys, headings, radii, foods_today, ids,
            gene_rgbs, in_swamps, surplus_foods, sprints, signals, n,
        )

        self.assertEqual(int(out_buffer[0, 6]), 0x38BDF8)
        self.assertEqual(int(out_buffer[0, 7]), 0)
        self.assertEqual(int(out_buffer[1, 7]) & 2, 2)
        self.assertEqual(int(out_buffer[2, 7]) & 4, 4)
        self.assertEqual(int(out_buffer[3, 7]) & 8, 8)
        self.assertEqual(int(out_buffer[4, 7]) & 16, 16)
        self.assertEqual(int(out_buffer[5, 7]) & 32, 32)
        self.assertAlmostEqual(out_buffer[0, 0], 100.0, places=4)
        self.assertAlmostEqual(out_buffer[0, 1], 200.0, places=4)

    def test_viewport_culling_command_and_filtering(self) -> None:
        client = TestClient(app)

        with client.websocket_connect("/ws") as ws:
            ws.receive_text()
            raw_bin = ws.receive_bytes()
            _, initial_blobs, _, _ = struct.unpack_from("<IIII", raw_bin, 0)
            self.assertGreater(initial_blobs, 0)

            with controller.lock:
                n_off = len(controller.world._kin_xs) - 5
                idx_off = np.arange(n_off, dtype=np.float32)
                controller.world._kin_xs[:5] = np.linspace(1250.0, 1750.0, 5, dtype=np.float32)
                controller.world._kin_ys[:5] = 1500.0
                controller.world._kin_xs[5:] = 3500.0 + (idx_off % 12) * 220.0
                controller.world._kin_ys[5:] = 2800.0 + (idx_off // 12) * 220.0

            ws.send_text(json.dumps({
                "cmd": "set_viewport",
                "enabled": True,
                "bounds": [1000.0, 1000.0, 2000.0, 2000.0],
            }))
            ws.send_text(json.dumps({"cmd": "step_once", "steps": 1}))

            meta = json.loads(ws.receive_text())
            culled_bin = ws.receive_bytes()
            _, n_culled_blobs, _, _ = struct.unpack_from("<IIII", culled_bin, 0)

            self.assertEqual(n_culled_blobs, 5)
            self.assertEqual(meta["data"]["stats"]["population"], initial_blobs)

            ws.send_text(json.dumps({"cmd": "set_viewport", "enabled": False}))
            ws.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
            ws.receive_text()
            restored_bin = ws.receive_bytes()
            _, n_restored_blobs, _, _ = struct.unpack_from("<IIII", restored_bin, 0)
            self.assertEqual(n_restored_blobs, initial_blobs)

    def test_multi_client_concurrent_streaming_and_disconnect(self) -> None:
        client = TestClient(app)

        with client.websocket_connect("/ws") as ws1:
            ws1.receive_text()
            ws1.receive_bytes()

            with client.websocket_connect("/ws") as ws2:
                ws2.receive_text()
                ws2.receive_bytes()

                with controller.lock:
                    self.assertEqual(len(controller.clients), 2)

                ws1.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
                self.assertIsNotNone(ws1.receive_text())
                self.assertIsNotNone(ws1.receive_bytes())

            with controller.lock:
                self.assertEqual(len(controller.clients), 1)

            ws1.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
            self.assertIsNotNone(ws1.receive_text())
            self.assertIsNotNone(ws1.receive_bytes())

        with controller.lock:
            self.assertEqual(len(controller.clients), 0)
            self.assertEqual(len(controller.client_viewports), 0)
            self.assertEqual(len(controller.client_food_versions), 0)

    def test_update_world_and_god_tools_via_rest_and_ws(self) -> None:
        """Verify live Open-Ended parameter updates and all active God-Tools over REST and WebSocket."""
        client = TestClient(app)

        # 1. Update open-ended parameters over REST
        res = client.post(
            "/api/command",
            json={
                "cmd": "update_world",
                "world": {
                    "daily_food_spawn": 950,
                    "climate_variability": 0.40,
                    "disturbance_rate_per_day": 0.25,
                    "max_population_cap": 1500,
                },
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data.get("ok"))
        self.assertEqual(data["world_cfg"]["daily_food_spawn"], 950)
        self.assertAlmostEqual(data["world_cfg"]["climate_variability"], 0.40, places=3)
        self.assertEqual(data["world_cfg"]["max_population_cap"], 1500)

        # 2. Exercise God-Tools (spawn_food, spawn_blob, toggle_rock, trigger_disturbance)
        with controller.lock:
            blobs_before = len(controller.world.blobs)
            foods_before = len(controller.world.foods)
            dist_before = controller.world.disturbances_total

        self.assertTrue(client.post("/api/command", json={"cmd": "god_action", "tool": "spawn_food", "x": 1500.0, "y": 1500.0}).json()["ok"])
        self.assertTrue(client.post("/api/command", json={"cmd": "god_action", "tool": "spawn_blob", "x": 1600.0, "y": 1600.0}).json()["ok"])
        self.assertTrue(client.post("/api/command", json={"cmd": "god_action", "tool": "toggle_rock", "x": 1700.0, "y": 1700.0}).json()["ok"])
        self.assertTrue(client.post("/api/command", json={"cmd": "god_action", "tool": "trigger_disturbance", "x": 2000.0, "y": 2000.0, "radius": 400.0}).json()["ok"])

        with controller.lock:
            self.assertGreater(len(controller.world.foods), foods_before)
            self.assertEqual(len(controller.world.blobs), blobs_before + 1)
            self.assertGreater(controller.world.disturbances_total, dist_before)

        # 3. Verify live updates reflect in WebSocket state stream
        with client.websocket_connect("/ws") as ws:
            ws.receive_text()
            ws.receive_bytes()
            ws.send_text(json.dumps({"cmd": "update_world", "world": {"max_population_cap": 0}}))
            state_msg = json.loads(ws.receive_text())
            ws.receive_bytes()
            self.assertEqual(state_msg["data"]["world"]["max_population_cap"], 0)

    def test_ws_proto_v2_negotiation_and_map_mask(self) -> None:
        """Verify simultaneous WS proto=1 (0x424C4F42) and proto=2 (0x424C4F32) binary negotiation & map masks."""
        client = TestClient(app)
        with client.websocket_connect("/ws?proto=2") as ws2:
            meta2 = json.loads(ws2.receive_text())
            self.assertEqual(meta2["data"]["proto"], 2)
            raw2 = ws2.receive_bytes()
            magic2, _flags2, tick_u64, nb2, _nf2, _nbd2, mmask2 = struct.unpack_from("<IIQIIII", raw2, 0)
            self.assertEqual(magic2, 0x424C4F32)
            self.assertEqual(nb2, len(controller.world.blobs))
            self.assertGreaterEqual(tick_u64, 0)

            # set_map_mask immediately pushes the requested uint8 grid layers (Spec §7.1)
            ws2.send_text(json.dumps({"cmd": "set_map_mask", "mask": 0x1F}))
            _ = json.loads(ws2.receive_text())
            raw2_mask = ws2.receive_bytes()
            magic2_m, flags2_m, _tick_m, _nb2m, _nf2m, _nbd2m, mmask_m = struct.unpack_from(
                "<IIQIIII", raw2_mask, 0
            )
            self.assertEqual(magic2_m, 0x424C4F32)
            self.assertEqual(mmask_m & 0x1F, 0x1F)
            self.assertTrue(flags2_m & 0x4)

            ws2.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
            _ = json.loads(ws2.receive_text())
            raw2_next = ws2.receive_bytes()
            magic2_next, _flags2_next, tick_next, _nb2n, _nf2n, _nbd2n, _mmask_next = struct.unpack_from(
                "<IIQIIII", raw2_next, 0
            )
            self.assertEqual(magic2_next, 0x424C4F32)
            self.assertEqual(tick_next, tick_u64 + 1)


if __name__ == "__main__":
    unittest.main()
