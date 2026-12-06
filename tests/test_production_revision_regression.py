"""Comprehensive Phase 3 regression suite covering Server/WS/Security, Checkpoints, and Core/Neural/Eco/Bio invariants."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
from pathlib import Path
import pickle
import struct
import zlib

from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from blob_sim.checkpoint import (
    COMPRESSED_MAGIC_ZLIB,
    MAGIC,
    SCHEMA_VERSION,
    load_checkpoint,
    rotate_checkpoints,
    save_checkpoint,
)
from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.entities import GUILD_FLAG_SAPROPHYTE, Genes
from blob_sim.logger import CENTURY_CSV_COLUMNS, VERIFICATION_CSV_COLUMNS
from blob_sim.neural import (
    CH_PHEROMONE_GRAD_FWD,
    CH_PHEROMONE_GRAD_RIGHT,
    INPUT_DIM,
    BatchedBrainPool,
    BlobBrain,
)
from blob_sim.oee import CoalescentPhylogeny, OEEMonitor, UnboundedBedauTracker
from blob_sim.server import CHECKPOINTS_DIR, app, controller
from blob_sim.spatial import WS_V2_HEADER_BYTES, WS_V2_MAGIC, pack_binary_v2_frame
from blob_sim.world import SimulationWorld


class _MaliciousPicklePayload:
    """Test helper generating a pickle payload attempting os.system execution."""

    def __reduce__(self):
        return (os.system, ("echo should_never_execute",))


def _make_small_world(
    *,
    initial_blobs: int = 24,
    ticks_per_day: int = 40,
    seed: int = 123,
    **world_kwargs,
) -> SimulationWorld:
    cfg = WorldConfig(
        initial_blobs=initial_blobs,
        ticks_per_day=ticks_per_day,
        daily_food_spawn=world_kwargs.pop("daily_food_spawn", 120),
        num_rock_formations=world_kwargs.pop("num_rock_formations", 4),
        num_swamps=world_kwargs.pop("num_swamps", 2),
        **world_kwargs,
    )
    net = NetworkConfig(depth=2, width=24, recurrent_dim=4, baldwin_plasticity=True)
    world = SimulationWorld(world_cfg=cfg, net_cfg=net, seed=seed, persist_telemetry=False)
    return world


def _swap_controller_world(new_world: SimulationWorld):
    """Context-like helper returning previous controller state to restore cleanly."""
    with controller.lock:
        old_world = controller._world
        old_running = controller.running
        old_speed = controller.steps_per_frame
        controller.running = False
        controller.steps_per_frame = 1
        controller._world = new_world
        controller._explicit_deselect = False
    return old_world, old_running, old_speed


def _restore_controller_world(old_world, old_running: bool, old_speed: int, created_world: SimulationWorld | None = None):
    with controller.lock:
        current = controller._world
        controller.running = old_running
        controller.steps_per_frame = old_speed
        controller._world = old_world
        controller._explicit_deselect = False
    if created_world is not None and created_world is not old_world:
        created_world.close()
    if current is not None and current is not old_world and current is not created_world:
        current.close()


# ===========================================================================
# 1. Server REST, WebSocket, Security & Export/Import Regression Tests
# ===========================================================================


def test_server_pages_static_health_presets_and_security_headers() -> None:
    world = _make_small_world(initial_blobs=20, ticks_per_day=40, seed=101)
    saved = _swap_controller_world(world)
    try:
        client = TestClient(app)

        for path in ("/", "/analyse"):
            resp = client.get(path)
            assert resp.status_code == 200
            assert "text/html" in resp.headers.get("content-type", "")
            assert resp.headers.get("cache-control") == "no-cache"
            assert resp.headers.get("x-content-type-options") == "nosniff"
            assert resp.headers.get("x-frame-options") == "SAMEORIGIN"
            assert resp.headers.get("referrer-policy") == "same-origin"

        css_resp = client.get("/static/analyse.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers.get("content-type", "")
        assert css_resp.headers.get("x-content-type-options") == "nosniff"

        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["ok"] is True
        assert health["status"] == "ok"
        assert health["initialized"] is True
        assert health["population"] == 20
        assert health["day"] == 1
        assert "clients" in health

        presets_resp = client.get("/api/presets")
        assert presets_resp.status_code == 200
        presets = presets_resp.json()["presets"]
        assert isinstance(presets, list)
        assert len(presets) >= 5
        assert all("id" in p and "name" in p for p in presets)
    finally:
        _restore_controller_world(*saved, created_world=world)


def test_server_commands_validation_step_days_reset_select_and_ws_errors() -> None:
    world = _make_small_world(initial_blobs=20, ticks_per_day=30, seed=202)
    saved = _swap_controller_world(world)
    try:
        client = TestClient(app)

        # step_days advances full simulation days
        day_before = controller.world.day_number
        r_days = client.post("/api/command", json={"cmd": "step_days", "days": 2})
        assert r_days.status_code == 200
        body_days = r_days.json()
        assert body_days["ok"] is True
        assert body_days["days_stepped"] == 2
        assert body_days["day"] >= day_before + 2

        # select_blob(None) cleanly deselects
        r_desel = client.post("/api/command", json={"cmd": "select_blob", "blob_id": None})
        assert r_desel.status_code == 200
        assert r_desel.json()["selected_blob_id"] is None
        st = client.get("/api/state").json()
        assert st.get("selected") is None

        # reset with preset and seed
        presets = client.get("/api/presets").json()["presets"]
        preset_id = presets[0]["id"]
        r_reset = client.post(
            "/api/command",
            json={"cmd": "reset", "preset": preset_id, "seed": 777, "initial_blobs": 20, "ticks_per_day": 120},
        )
        assert r_reset.status_code == 200
        reset_body = r_reset.json()
        assert reset_body["ok"] is True
        assert reset_body["seed"] == 777
        assert reset_body["preset"] == preset_id

        # Strict 400 validation: NaN/Inf, invalid activation, invalid bounds, malformed JSON, unknown cmd
        bad_payloads = [
            b"{not-valid-json",
            b"[]",
            b'{"cmd": "set_speed", "speed": "not_an_int"}',
            b'{"cmd": "update_world", "world": {"climate_variability": NaN}}',
            b'{"cmd": "update_prefs", "prefs": {"learning_rate": Infinity}}',
            b'{"cmd": "update_network", "activation": "invalid_act"}',
            b'{"cmd": "unknown_cmd_xyz"}',
            b'{"cmd": "set_viewport", "enabled": true, "bounds": [0, 0, 100, 100]}',
        ]
        for raw_body in bad_payloads:
            r_bad = client.post(
                "/api/command",
                content=raw_body,
                headers={"Content-Type": "application/json"},
            )
            assert r_bad.status_code == 400, f"Expected 400 for {raw_body!r}, got {r_bad.status_code}: {r_bad.text}"
            assert r_bad.json().get("ok") is False

        # WS non-dropping error frame: malformed JSON and bad command return error without closing socket
        with client.websocket_connect("/ws?proto=2") as ws:
            _init_meta = json.loads(ws.receive_text())
            _init_bin = ws.receive_bytes()

            ws.send_text("{broken json")
            err1 = json.loads(ws.receive_text())
            assert err1["type"] == "error"
            assert err1["ok"] is False

            ws.send_text(json.dumps({"cmd": "unknown_ws_cmd"}))
            err2 = json.loads(ws.receive_text())
            assert err2["type"] == "error"
            assert err2["ok"] is False

            # Same socket remains alive and handles valid command cleanly
            ws.send_text(json.dumps({"cmd": "step_once", "steps": 1}))
            state_msg = json.loads(ws.receive_text())
            bin_msg = ws.receive_bytes()
            assert state_msg["type"] == "state"
            assert len(bin_msg) >= WS_V2_HEADER_BYTES

        # Bad Origin rejected with policy violation close (1008)
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws?proto=2", headers={"Origin": "https://evil.example.com"}) as ws_bad:
                ws_bad.receive_text()
        assert exc_info.value.code == 1008
    finally:
        _restore_controller_world(*saved, created_world=world)


def test_server_import_rejects_broken_non_destructively_and_export_is_full_and_compact() -> None:
    world = _make_small_world(initial_blobs=215, ticks_per_day=40, seed=303)
    saved = _swap_controller_world(world)
    try:
        client = TestClient(app)

        tick_before = controller.world.tick_count
        day_before = controller.world.day_number
        pop_before = len(controller.world.blobs)
        seed_before = controller.world.seed

        # Invalid import must return 400 and leave active world completely untouched
        r_bad = client.post("/api/import", json={"broken": True})
        assert r_bad.status_code == 400
        assert r_bad.json()["ok"] is False
        assert controller.world.tick_count == tick_before
        assert controller.world.day_number == day_before
        assert len(controller.world.blobs) == pop_before
        assert controller.world.seed == seed_before

        # Export must contain ALL 215 blobs (no [:200] truncation) and stay compact (< 15 MiB vs old 99 MB)
        r_exp = client.get("/api/export")
        assert r_exp.status_code == 200
        raw_bytes = r_exp.content
        assert len(raw_bytes) < 15 * 1024 * 1024
        exported = r_exp.json()
        assert len(exported["blobs"]) == 215
    finally:
        _restore_controller_world(*saved, created_world=world)


def test_server_checkpoints_crud_and_path_traversal_rejection() -> None:
    world = _make_small_world(initial_blobs=18, ticks_per_day=40, seed=404)
    world.step(5)
    saved = _swap_controller_world(world)
    ckpt_name = "pytest_reg_phase3_tmp.pkl"
    ckpt_file = CHECKPOINTS_DIR / ckpt_name
    dir_existed_before = CHECKPOINTS_DIR.exists()
    try:
        client = TestClient(app)

        # Save checkpoint
        r_save = client.post("/api/checkpoints/save", json={"name": "pytest_reg_phase3_tmp"})
        assert r_save.status_code == 200
        s_body = r_save.json()
        assert s_body["ok"] is True
        assert s_body["name"] == ckpt_name
        assert s_body["id"] == f"checkpoints/{ckpt_name}"
        assert ckpt_file.exists()

        # List checkpoints includes saved entry
        r_list = client.get("/api/checkpoints")
        assert r_list.status_code == 200
        items = r_list.json()["checkpoints"]
        assert any(it["id"] == f"checkpoints/{ckpt_name}" and it["source"] == "checkpoint" for it in items)

        # Path traversal rejection on load and delete
        for bad_id in ("../README.md", "..\\main.py", "checkpoints/../../main.py", "/etc/passwd"):
            r_trav = client.post("/api/checkpoints/load", json={"id": bad_id})
            assert r_trav.status_code == 400, f"Expected 400 for load id={bad_id!r}, got {r_trav.status_code}"

        for bad_del in ("..%2Fmain.py", "badname.txt", "a..b.pkl"):
            r_dtrav = client.delete(f"/api/checkpoints/{bad_del}")
            assert r_dtrav.status_code in (400, 404)

        # Advance ticks, then load checkpoint and verify tick restoration
        saved_tick = controller.world.tick_count
        controller.world.step(7)
        assert controller.world.tick_count == saved_tick + 7

        r_load = client.post("/api/checkpoints/load", json={"id": f"checkpoints/{ckpt_name}"})
        assert r_load.status_code == 200
        l_body = r_load.json()
        assert l_body["ok"] is True
        assert l_body["tick"] == saved_tick
        assert controller.world.tick_count == saved_tick

        # Delete checkpoint cleanly
        r_del = client.delete(f"/api/checkpoints/{ckpt_name}")
        assert r_del.status_code == 200
        assert r_del.json()["ok"] is True
        assert not ckpt_file.exists()
    finally:
        if ckpt_file.exists():
            ckpt_file.unlink()
        if not dir_existed_before and CHECKPOINTS_DIR.exists():
            try:
                CHECKPOINTS_DIR.rmdir()
            except OSError:
                pass
        _restore_controller_world(*saved, created_world=world)


def test_server_analytics_csv_climate_window_scatter_and_inspector() -> None:
    world = _make_small_world(initial_blobs=24, ticks_per_day=30, seed=505)
    world.step(30 * 5 + 3)  # 5 completed days
    if world.blobs:
        world.selected_blob_id = world.blobs[0].id
    saved = _swap_controller_world(world)
    try:
        client = TestClient(app)

        # CSV exports: verification (43 cols) and century (>= 70 cols)
        r_ver = client.get("/api/analytics/export.csv?format=verification")
        assert r_ver.status_code == 200
        assert "text/csv" in r_ver.headers.get("content-type", "")
        ver_rows = list(csv.reader(io.StringIO(r_ver.text)))
        assert ver_rows[0] == VERIFICATION_CSV_COLUMNS
        assert len(ver_rows[0]) == 43
        assert len(ver_rows) >= 6  # header + >=5 days

        r_cen = client.get("/api/analytics/export.csv?format=century")
        assert r_cen.status_code == 200
        cen_rows = list(csv.reader(io.StringIO(r_cen.text)))
        assert cen_rows[0] == CENTURY_CSV_COLUMNS
        assert len(cen_rows[0]) >= 70
        assert len(cen_rows) >= 6

        # Climate time-window filtering
        r_clm = client.get("/api/analytics/climate?from_day=2&to_day=4&resolution=daily")
        assert r_clm.status_code == 200
        clm_body = r_clm.json()
        days_returned = [int(pt["day"]) for pt in clm_body.get("timeline", [])]
        assert days_returned, "Expected climate timeline points in window [2, 4]"
        assert all(2 <= d <= 4 for d in days_returned)

        # Analytics scatter_blobs P1-P7 traits & canonical inspector_data
        r_ana = client.get("/api/analytics")
        assert r_ana.status_code == 200
        ana = r_ana.json()
        scatter = ana.get("scatter_blobs", [])
        assert len(scatter) > 0
        sample_blob = scatter[0]
        for key in ("armor", "venom", "t_opt", "insulation", "detox_cap", "imm_invest", "colony_size"):
            assert key in sample_blob, f"Missing scatter_blobs field: {key}"

        sel = ana.get("selected")
        assert isinstance(sel, dict)
        for key in (
            "gen",
            "colony_size",
            "bond_degree",
            "epigenetic_role",
            "is_torpor",
            "life_stage",
            "trophallaxis",
            "bites",
            "nests",
            "mined",
            "brain",
        ):
            assert key in sel, f"Missing inspector_data field: {key}"
        assert "layer_dims" in sel["brain"]
        assert "active_hidden_count" in sel["brain"]
    finally:
        _restore_controller_world(*saved, created_world=world)


# ===========================================================================
# 2. Checkpoints: v4->v5 Migration, RestrictedUnpickler, Parity & Rotation
# ===========================================================================


def test_checkpoint_v4_to_v5_real_migration_if_present() -> None:
    v4_path = Path("runs/iter2b_stage_a_450d_s42/ckpt_day000151.pkl")
    if not v4_path.exists():
        pytest.skip("Legacy v4 fixture runs/iter2b_stage_a_450d_s42/ckpt_day000151.pkl not present")

    world, monitor, _extra = load_checkpoint(v4_path)
    try:
        assert world is not None
        assert monitor is not None
        world.telemetry.persist_to_disk = False
        world.step(5)
        el = world.get_energy_ledger()
        ml = world.get_mineral_ledger()
        assert np.isfinite(float(el["drift_error_exact"]))
        assert abs(float(el["drift_error_exact"])) < 1e-6
        assert np.isfinite(float(ml["mineral_drift"]))
        assert abs(float(ml["mineral_drift"])) < 1e-6
    finally:
        world.close()


def test_checkpoint_security_corrupt_truncated_wrong_magic_and_restricted_unpickler(tmp_path: Path) -> None:
    # 1. Empty file
    p_empty = tmp_path / "empty.pkl"
    p_empty.write_bytes(b"")
    with pytest.raises(ValueError):
        load_checkpoint(p_empty)

    # 2. Corrupt / random garbage
    p_corrupt = tmp_path / "corrupt.pkl"
    p_corrupt.write_bytes(b"not-a-pickle-or-zstd-stream-at-all")
    with pytest.raises(ValueError):
        load_checkpoint(p_corrupt)

    # 3. Truncated compressed stream
    p_trunc = tmp_path / "trunc.pkl"
    p_trunc.write_bytes(COMPRESSED_MAGIC_ZLIB + zlib.compress(b"hello world")[:5])
    with pytest.raises(ValueError):
        load_checkpoint(p_trunc)

    # 4. Wrong magic dict
    p_magic = tmp_path / "wrong_magic.pkl"
    p_magic.write_bytes(pickle.dumps({"magic": "wrong-magic", "schema": SCHEMA_VERSION}))
    with pytest.raises(ValueError):
        load_checkpoint(p_magic)

    # 5. Future schema version
    p_future = tmp_path / "future.pkl"
    p_future.write_bytes(pickle.dumps({"magic": MAGIC, "schema": SCHEMA_VERSION + 99, "world": None}))
    with pytest.raises(ValueError):
        load_checkpoint(p_future)

    # 6. Unsafe pickle payload attempting os.system RCE must be blocked by _RestrictedUnpickler
    p_evil = tmp_path / "evil.pkl"
    p_evil.write_bytes(pickle.dumps(_MaliciousPicklePayload()))
    with pytest.raises(ValueError, match=r"Disallowed|Invalid or corrupted"):
        load_checkpoint(p_evil)


def test_checkpoint_v5_roundtrip_parity_and_numeric_rotation(tmp_path: Path) -> None:
    world = _make_small_world(initial_blobs=24, ticks_per_day=30, seed=606)
    try:
        world.step(35)  # Past Day 1 rollover so climate, ABCD plasticity, and OEE are active
        # Form an explicit multicellular bond between two living blobs
        assert len(world.blobs) >= 2
        world.multicell.add_bond(0, 1, rest_len=24.0, clonal=True)
        assert world.multicell.are_bonded(0, 1)

        # Snapshot pre-save ABCD, bond, climate, and OEE Bloom state
        b0 = world.blobs[0]
        a_before = np.asarray(b0.brain.abcd_A, dtype=np.float32).copy()
        temp_before = float(world.climate.get_summary()["global_mean_temp_c"])
        bloom_before = world.oee.bedau.real_bloom.copy()

        ckpt_path = tmp_path / "ckpt_day000002.pkl"
        save_checkpoint(world, ckpt_path, monitor=world.oee, compress=True)

        w2, m2, _ = load_checkpoint(ckpt_path)
        try:
            assert w2.tick_count == world.tick_count
            assert w2.multicell.are_bonded(0, 1)
            assert np.allclose(w2.blobs[0].brain.abcd_A, a_before, atol=1e-6)
            assert float(w2.climate.get_summary()["global_mean_temp_c"]) == pytest.approx(temp_before, abs=1e-6)
            assert m2 is not None
            assert np.array_equal(m2.bedau.real_bloom, bloom_before)
            w2.step(10)
            assert abs(float(w2.get_energy_ledger()["drift_error_exact"])) < 1e-6
            assert abs(float(w2.get_mineral_ledger()["mineral_drift"])) < 1e-6
        finally:
            w2.close()

        # Numeric day sorting in rotate_checkpoints (day 100 > day 10 > day 9, NOT lexicographical!)
        rot_dir = tmp_path / "rot"
        rot_dir.mkdir()
        for day_num in (2, 9, 10, 100, 15):
            (rot_dir / f"ckpt_day{day_num}.pkl").write_bytes(b"x")
        rotate_checkpoints(rot_dir, prefix="ckpt_day", keep=2)
        remaining = sorted(p.name for p in rot_dir.glob("ckpt_day*.pkl"))
        assert remaining == ["ckpt_day100.pkl", "ckpt_day15.pkl"]
    finally:
        world.close()


# ===========================================================================
# 3. Core / Neural / Eco / Bio Regression Invariants
# ===========================================================================


def test_core_tick0_temperate_genes_clamp_and_zero_solar() -> None:
    # 1. Tick-0 climate starts Temperate ("Gemäßigt"), NOT Glacial Maximum
    world = _make_small_world(initial_blobs=16, ticks_per_day=60, seed=707, daily_food_spawn=0)
    try:
        clim_sum = world.climate.get_summary()
        assert clim_sum["epoch_id"] == "temperate"
        assert clim_sum["epoch_label"] == "Gemäßigt"
        assert abs(float(clim_sum["delta_t_milank_c"])) < 0.05

        # 2. daily_food_spawn=0 produces strictly zero solar energy input
        world.step(5)
        assert float(world.soil.last_tick_sun) == 0.0
        assert float(world.get_energy_ledger()["solar_absorbed"]) == 0.0
    finally:
        world.close()

    # 3. Genes(size=-1.0) clamps safely without complex/NaN crash
    g = Genes(size=-1.0, speed=-5.0, sense=float("nan"))
    assert g.size > 0.0
    assert g.speed > 0.0
    assert g.sense > 0.0
    assert np.isfinite(g._basal_cost)
    assert g._basal_cost > 0.0


def test_pheromone_diffusion_and_channels_43_44_nonzero() -> None:
    world = _make_small_world(initial_blobs=12, ticks_per_day=60, seed=808)
    try:
        b = world.blobs[0]
        # Deposit pheromone slightly offset ahead/right of blob 0 and step soil so gradient is nonzero
        ox = min(world.world_cfg.width - 50.0, max(50.0, b.x + 80.0))
        oy = min(world.world_cfg.height - 50.0, max(50.0, b.y + 40.0))
        world.soil.deposit_pheromone(ox, oy, channel=0, intensity=1.5)
        world.soil.mark_pheromone_active(0x1)
        world.step(2)

        obs = world._obs_batch_cache
        assert obs is not None and obs.shape[1] >= INPUT_DIM
        max_ch43_44 = float(
            max(
                np.max(np.abs(obs[:, CH_PHEROMONE_GRAD_FWD])),
                np.max(np.abs(obs[:, CH_PHEROMONE_GRAD_RIGHT])),
            )
        )
        assert max_ch43_44 > 0.0, "Expected non-zero pheromone gradient on channels 43-44"
    finally:
        world.close()


def test_ws_readonly_packing_preserves_multicell_bonds_and_saprophyte_bitcode() -> None:
    world = _make_small_world(initial_blobs=20, ticks_per_day=60, seed=909)
    try:
        world.step(2)
        world.multicell.add_bond(1, 2, rest_len=24.0, clonal=True)
        assert world.multicell.are_bonded(1, 2)

        # Mark blob 0 dead WITHOUT compacting, then call all WS packers — they MUST stay read-only!
        n_before = len(world.blobs)
        world.blobs[0].alive = False
        assert world._has_dead_blobs is True

        bin_v1 = world.pack_ws_binary(include_foods=True)
        bin_v2 = world.pack_ws_v2_binary(include_foods=True, map_mask=0x07)
        _meta, _bin = world.get_ws_state_and_binary(include_topology=False, include_foods=False, proto=2)

        assert len(bin_v1) >= 16
        assert len(bin_v2) >= WS_V2_HEADER_BYTES
        assert len(world.blobs) == n_before
        assert world.multicell.are_bonded(1, 2)
        world.multicell.verify_invariants(world.blob_soa.count)
    finally:
        world.close()

    # WS v2 Saprophyte guild bitcode must pack to exact code 3 (bits 0..3 of blobs_u32[:, 7])
    frame = pack_binary_v2_frame(
        tick_count=10,
        n_blobs=1,
        xs=np.array([100.0], dtype=np.float64),
        ys=np.array([200.0], dtype=np.float64),
        headings=np.array([0.0], dtype=np.float32),
        radii=np.array([8.0], dtype=np.float32),
        energies=np.array([50.0], dtype=np.float64),
        max_energies=np.array([100.0], dtype=np.float64),
        blob_ids=np.array([1], dtype=np.uint32),
        gene_rgbs=np.array([0xAABBCC], dtype=np.uint32),
        in_swamps=np.array([0], dtype=np.uint8),
        is_torpor=np.array([0], dtype=np.uint8),
        inf_load=np.array([0.0], dtype=np.float32),
        symb_strength=np.array([0.0], dtype=np.float32),
        life_stage=np.array([1], dtype=np.int8),
        g_armor=np.array([0.0], dtype=np.float32),
        g_venom=np.array([0.0], dtype=np.float32),
        guild_flags=np.array([GUILD_FLAG_SAPROPHYTE], dtype=np.uint16),
        bond_degrees=np.array([0], dtype=np.int32),
        active_h_counts=np.array([16], dtype=np.int32),
        minerals=np.array([0.5], dtype=np.float64),
        max_minerals=np.array([1.0], dtype=np.float64),
        signals=np.array([0.0], dtype=np.float32),
        sprints=np.array([0.0], dtype=np.float32),
        surplus_foods=np.array([0.0], dtype=np.float64),
    )
    (magic,) = struct.unpack_from("<I", frame, 0)
    assert magic == WS_V2_MAGIC
    # Section A word 7 (offset 32 + 7*4 = 60) holds meta_packed with guild code in bits 0..3
    (meta_packed,) = struct.unpack_from("<I", frame, WS_V2_HEADER_BYTES + 28)
    assert (meta_packed & 0xF) == 3


def test_compact_pool_masks_dirty_preserves_peer_somatic_weights() -> None:
    rng = np.random.default_rng(1234)
    net_cfg = NetworkConfig(
        depth=2,
        width=64,
        recurrent_dim=8,
        initial_active_width=12,
        complexification=True,
        baldwin_plasticity=True,
    )
    brains = [BlobBrain(config=net_cfg, rng=rng, open_ended_initial_active=True) for _ in range(10)]
    pool = BatchedBrainPool()
    pool.bind(brains, pool_epoch=1)
    assert pool._use_compact is True, "Expected compact pool mode for sparse width=64 / active=12"

    # Mutate peer 1's somatic weights in compact backing over 15 ticks so ring flushes into _c_W
    # with _compact_w_dirty=True (diverging from stale logical weights on brains[1]).
    for _ in range(15):
        obs = rng.standard_normal((len(brains), INPUT_DIM)).astype(np.float32)
        pool.forward_and_trace(brains, obs, explore_noise=0.1, rng=rng, pool_epoch=1)
        rewards = np.zeros(len(brains), dtype=np.float32)
        rewards[1] = 2.0
        pool.apply_online_learning_batch(brains, rewards, learning_rate=0.15, flush=False, pool_epoch=1)

    assert pool._compact_w_dirty is True
    peer1_w0_before = pool._c_W[0][1].copy()
    r0, c0 = peer1_w0_before.shape
    assert float(np.max(np.abs(peer1_w0_before - brains[1].weights[0][:r0, :c0]))) > 1e-4

    # Mutate brain 0's topology mask while bound -> sets _masks_dirty without clobbering peer 1
    brains[0].ohno_duplicate_neuron(0)
    assert pool._masks_dirty is True
    pool.bind(brains, pool_epoch=1)
    assert pool._masks_dirty is False

    # Peer 1's somatic compact weights must remain intact (not overwritten by stale logical weights)
    r_c = min(peer1_w0_before.shape[0], pool._c_W[0][1].shape[0])
    c_c = min(peer1_w0_before.shape[1], pool._c_W[0][1].shape[1])
    assert np.allclose(pool._c_W[0][1, :r_c, :c_c], peer1_w0_before[:r_c, :c_c], atol=1e-6)


def test_oee_phylogeny_full_pop_strict_modes_persistence_and_bloom_size() -> None:
    # 1. Phylogeny tracks FULL living population > 160 (not capped at sample_size=160)
    world = _make_small_world(initial_blobs=185, ticks_per_day=40, seed=1010)
    try:
        mon = OEEMonitor(seed=11, sample_size=120)
        rec = mon.observe(world)
        assert rec is not None
        assert len(mon.phylogeny.alive_ids) == 185
        assert len(mon.phylogeny.nodes) >= 185
    finally:
        world.close()

    # 2. Strict Dolson persistence filter blocks transient high-gen mutant (no raw gen fallback)
    phylo = CoalescentPhylogeny()
    phylo.on_birth(child_id=500, parent_id=-1, day=20, generation=10, guild="herbivore")
    assert phylo.is_node_persistent(phylo.nodes[500], current_day=21) is False

    # 3. Fixed-size Bloom filter keeps serialized size tightly bounded past 220k unique motifs
    tracker = UnboundedBedauTracker(min_count=1, active_ttl_days=5)
    for step in range(220):
        base = step * 1000
        motifs = {base + k: 2 for k in range(1000)}
        tracker.observe_motifs(motifs, {k: 2 for k in range(20)}, day=step + 1)
    assert tracker.real_total_unique >= 200_000
    raw_pkl = pickle.dumps(tracker, protocol=pickle.HIGHEST_PROTOCOL)
    assert len(raw_pkl) < 3_500_000, f"Expected fixed Bloom pickle < 3.5 MB, got {len(raw_pkl)} bytes"


def test_checkpoint_load_over_128_obstacles_then_reset_no_broadcast_crash(tmp_path: Path) -> None:
    """Lock in #55: >=140 obstacles save/load -> reset_world(seed=42) -> step(10) without _ensure_rock_capacity crash."""
    world = _make_small_world(initial_blobs=20, ticks_per_day=40, seed=1111, num_rock_formations=145, num_swamps=4)
    try:
        assert len(world._rock_objs) >= 140
        world.step(2)
        ckpt_path = tmp_path / "ckpt_many_rocks.pkl"
        save_checkpoint(world, ckpt_path, monitor=world.oee, compress=True)
    finally:
        world.close()

    loaded, _mon, _extra = load_checkpoint(ckpt_path)
    try:
        assert len(loaded._rock_objs) >= 140
        # Reset down to fewer rocks (< 128 default cap) and verify zero broadcast error + closed conservation
        loaded.world_cfg.num_rock_formations = 30
        loaded.reset_world(seed=42)
        loaded.step(10)
        el = loaded.get_energy_ledger()
        ml = loaded.get_mineral_ledger()
        assert np.isfinite(float(el["drift_error_exact"]))
        assert abs(float(el["drift_error_exact"])) < 1e-6
        assert np.isfinite(float(ml["mineral_drift"]))
        assert abs(float(ml["mineral_drift"])) < 1e-6
    finally:
        loaded.close()


def test_compact_json_export_import_roundtrip_and_zlib_bomb_guard() -> None:
    """Lock in #56: compact f16z/u1z export stays < 8 MiB for 200+ blobs, roundtrips cleanly, and rejects zlib bombs."""
    world = _make_small_world(initial_blobs=210, ticks_per_day=40, seed=2222)
    try:
        world.step(3)
        exported = world.export_population_json()
        assert len(exported["blobs"]) == 210

        # Verify compact tagged encoding (f16z/f16/u1z/u1) and compact serialized byte size (< 8 MiB)
        first_brain = exported["blobs"][0]["brain"]
        w0 = first_brain["weights"][0]
        assert isinstance(w0, dict) and str(w0.get("dtype", "")).startswith("f16")
        assert "b64" in w0 and "shape" in w0
        if first_brain.get("conn_masks"):
            cm0 = first_brain["conn_masks"][0]
            assert isinstance(cm0, dict) and str(cm0.get("dtype", "")).startswith("u1")

        raw_json = json.dumps(exported).encode("utf-8")
        assert len(raw_json) < 8 * 1024 * 1024, f"Expected compact export < 8 MiB, got {len(raw_json)} bytes"

        # Clean roundtrip into a fresh world + step(5) with closed conservation
        reimported = _make_small_world(initial_blobs=16, ticks_per_day=40, seed=99)
        try:
            reimported.import_population_json(json.loads(raw_json))
            assert len(reimported.blobs) == 210
            reimported.step(5)
            assert abs(float(reimported.get_energy_ledger()["drift_error_exact"])) < 1e-6
            assert abs(float(reimported.get_mineral_ledger()["mineral_drift"])) < 1e-6
        finally:
            reimported.close()

        # Oversized zlib payload (> 16 MiB decompressed) must be rejected with ValueError
        bomb_raw = zlib.compress(b"\x00" * (17 * 1024 * 1024), level=1)
        bad_brain = json.loads(json.dumps(first_brain))
        bad_brain["weights"][0] = {
            "dtype": "f16z",
            "shape": [4, 4],
            "b64": base64.b64encode(bomb_raw).decode("ascii"),
        }
        with pytest.raises(ValueError, match=r"exceeds limit|truncated"):
            BlobBrain.from_dict(bad_brain)
    finally:
        world.close()
