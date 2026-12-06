"""Pillar 8 Tests: Coalescent Phylogeny, Persistence-Filtered MODES, Unbounded Bedau, Checkpoints v5 & WS v2."""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from blob_sim.checkpoint import (
    SCHEMA_VERSION,
    inspect_checkpoint_compression,
    load_checkpoint,
    save_checkpoint,
)
from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.logger import CENTURY_CSV_COLUMNS, VERIFICATION_CSV_COLUMNS, snapshot_to_century_row
from blob_sim.oee import CoalescentPhylogeny, OEEMonitor, UnboundedBedauTracker
from blob_sim.server import app, controller
from blob_sim.spatial import pack_binary_v2_frame
from blob_sim.world import SimulationWorld

BINARY_V2_MAGIC = 0x424C4F32


def test_coalescent_phylogeny_persistence_filter_and_unbounded_bedau() -> None:
    # 1. Strict Dolson persistence filter: (age >= 15 and gens_spanned >= 3) or gens_spanned >= 8
    phylo = CoalescentPhylogeny()
    # Sterile immortal elder (age=44d, gens_spanned=0) must NOT pass persistence filter!
    phylo.on_birth(child_id=99, parent_id=-1, day=1, generation=1, guild="herbivore")
    assert phylo.is_node_persistent(phylo.nodes[99], current_day=45) is False

    # Multi-generational lineage: root id=1 spawns gen 2 -> gen 3 -> gen 4 over 25 days
    phylo.on_birth(child_id=1, parent_id=-1, day=1, generation=1, guild="herbivore")
    phylo.on_birth(child_id=2, parent_id=1, day=10, generation=2, guild="herbivore")
    phylo.on_birth(child_id=3, parent_id=2, day=20, generation=3, guild="herbivore")
    assert phylo.is_node_persistent(phylo.nodes[1], current_day=25) is False  # only 2 gens spanned
    phylo.on_birth(child_id=4, parent_id=3, day=30, generation=4, guild="herbivore")
    assert phylo.is_node_persistent(phylo.nodes[1], current_day=30) is True   # age=29 >= 15 and gens_spanned=3 >= 3!

    # 2. Unbounded 64-bit hashed Bedau tracker surpasses legacy 16,498-cell ceiling (>20,000 components)
    tracker = UnboundedBedauTracker(min_count=1, active_ttl_days=10)
    for step in range(210):
        base = step * 100
        motifs = {base + k: 2 for k in range(100)}
        null_motifs = {k: 2 for k in range(10)}
        stats = tracker.observe_motifs(motifs, null_motifs, day=step + 1)
    assert tracker.real_total_unique >= 21_000
    assert stats["total_unique_components"] >= 21_000
    assert stats["bedau_class"] == 3


def test_oee_v2_modes_met_and_century_logger_schema(tmp_path: Path) -> None:
    cfg = WorldConfig(
        initial_blobs=28,
        ticks_per_day=80,
        daily_food_spawn=160,
        legacy_guild_scaffolding=False,
    )
    net = NetworkConfig(depth=2, width=24, recurrent_dim=4)
    world = SimulationWorld(world_cfg=cfg, net_cfg=net, seed=88)
    try:
        world.telemetry.persist_to_disk = False
        world.step(165)  # >2 full days

        assert len(VERIFICATION_CSV_COLUMNS) == 43
        assert len(CENTURY_CSV_COLUMNS) >= 70
        assert isinstance(world.oee, OEEMonitor)
        assert world.oee.converged() in (True, False)
        assert world.oee.archive is not None  # Lazy @property compatibility
        rec = world.telemetry.daily_logs[-1]
        assert "oee" in rec and "thermodynamics" in rec and "minerals" in rec
        assert "mineral_drift" in rec["minerals"]
        assert abs(float(rec["minerals"]["mineral_drift"])) < 1e-9
        assert abs(float(rec["thermodynamics"]["drift_error_exact"])) < 1e-9
        assert len(rec["weights"]["coupling_matrix"]) == 48
        assert len(rec["weights"]["coupling_matrix"][0]) == 16

        # Schema v5 compressed checkpoint save/load roundtrip with exact dual conservation
        assert SCHEMA_VERSION == 5
        ckpt_path = tmp_path / "test_v5.ckpt"
        saved = save_checkpoint(world, ckpt_path, monitor=world.oee, compress=True)
        comp_kind = inspect_checkpoint_compression(saved)
        assert comp_kind in ("zstd", "zlib")
        assert saved.stat().st_size < 5 * 1024 * 1024

        w_loaded, m_loaded, _ = load_checkpoint(saved)
        try:
            assert w_loaded.tick_count == world.tick_count
            assert len(w_loaded.blobs) == len(world.blobs)
            assert m_loaded is not None
            w_loaded.step(60)
            el = w_loaded.get_energy_ledger()
            ml = w_loaded.get_mineral_ledger()
            assert abs(float(el["drift_error_exact"])) < 1e-9
            assert abs(float(ml["mineral_drift"])) < 1e-9
        finally:
            w_loaded.close()
    finally:
        world.close()


def test_ws_v2_uint32_blob_id_and_server_analytics_endpoints() -> None:
    # 1. Exact uint32 blob_id (>16.78M) & uint64 tick_count packing in WS Binary Protocol v2
    tick_huge = (1 << 33) + 12345
    big_id = 20_000_007
    frame = pack_binary_v2_frame(
        tick_count=tick_huge,
        n_blobs=1,
        xs=np.array([1234.5], dtype=np.float64),
        ys=np.array([2345.5], dtype=np.float64),
        headings=np.array([0.5], dtype=np.float32),
        radii=np.array([8.0], dtype=np.float32),
        energies=np.array([75.0], dtype=np.float64),
        max_energies=np.array([100.0], dtype=np.float64),
        blob_ids=np.array([big_id], dtype=np.uint32),
        gene_rgbs=np.array([0x112233], dtype=np.uint32),
        in_swamps=np.array([0], dtype=np.uint8),
        is_torpor=np.array([0], dtype=np.uint8),
        inf_load=np.array([0.25], dtype=np.float32),
        symb_strength=np.array([0.0], dtype=np.float32),
        life_stage=np.array([1], dtype=np.int32),
        g_armor=np.array([0.2], dtype=np.float32),
        g_venom=np.array([0.1], dtype=np.float32),
        guild_flags=np.array([64], dtype=np.uint16),
        bond_degrees=np.array([2], dtype=np.int32),
        active_h_counts=np.array([16], dtype=np.int32),
        minerals=np.array([0.6], dtype=np.float64),
        max_minerals=np.array([1.0], dtype=np.float64),
        signals=np.array([0.1], dtype=np.float32),
        sprints=np.array([0.2], dtype=np.float32),
        surplus_foods=np.array([0.3], dtype=np.float32),
    )
    magic, flags, tick_out, nb, nf, nbonds, mmask = struct.unpack_from("<IIQIIII", frame, 0)
    assert magic == BINARY_V2_MAGIC == 0x424C4F32
    assert tick_out == tick_huge
    assert nb == 1
    # Section A offset 32: 5*f32 (20B) then uint32 blob_id
    (id_out,) = struct.unpack_from("<I", frame, 32 + 20)
    assert id_out == big_id

    # 2. FastAPI REST analytics routes & simultaneous WS proto=1 / proto=2 negotiation
    old_world = controller._world
    test_world = SimulationWorld(
        world_cfg=WorldConfig(initial_blobs=16, ticks_per_day=60, daily_food_spawn=120),
        net_cfg=NetworkConfig(depth=2, width=16, recurrent_dim=4),
        seed=808,
    )
    test_world.telemetry.persist_to_disk = False
    test_world.step(65)
    controller._world = test_world
    try:
        with TestClient(app) as client:
            r_ana = client.get("/api/analytics?resolution=auto&max_points=200")
            assert r_ana.status_code == 200
            d_ana = r_ana.json()
            assert "daily_logs" in d_ana and "summary" in d_ana

            r_cpl = client.get("/api/analytics/coupling?day=latest")
            assert r_cpl.status_code == 200
            d_cpl = r_cpl.json()
            assert len(d_cpl["coupling_matrix"]) == 48

            r_phy = client.get("/api/analytics/phylogeny?max_nodes=100")
            assert r_phy.status_code == 200
            assert "nodes" in r_phy.json()

            r_clm = client.get("/api/analytics/climate?max_points=100")
            assert r_clm.status_code == 200
            assert "current" in r_clm.json()

            with client.websocket_connect("/ws?proto=2") as ws2:
                m2 = ws2.receive_json()
                assert m2.get("data", {}).get("proto") == 2
                b2 = ws2.receive_bytes()
                (magic2,) = struct.unpack_from("<I", b2, 0)
                assert magic2 == 0x424C4F32

            with client.websocket_connect("/ws?proto=1") as ws1:
                m1 = ws1.receive_json()
                assert m1.get("type") in ("state_meta", "state")
                b1 = ws1.receive_bytes()
                (magic1,) = struct.unpack_from("<I", b1, 0)
                assert magic1 == 0x424C4F42
    finally:
        controller._world = old_world
        test_world.close()


def test_oee_v2_metric_validity_gates_and_climate_logger() -> None:
    """Verify #78/#80 metric validity gates: v_rq_path==0 without pathogens, non-spurious Day-1 SEI, live climate CSV."""
    cfg = WorldConfig(
        initial_blobs=24,
        ticks_per_day=60,
        daily_food_spawn=140,
        legacy_guild_scaffolding=False,
        pathogens_enabled=False,
        climate_epochs_enabled=True,
    )
    net = NetworkConfig(depth=2, width=24, recurrent_dim=4)
    world = SimulationWorld(world_cfg=cfg, net_cfg=net, seed=809)
    try:
        world.telemetry.persist_to_disk = False
        world.step(60 * 6 + 5)  # 6 full days

        assert len(world.telemetry.daily_logs) >= 6
        rec_first = world.telemetry.daily_logs[0]
        rec_last = world.telemetry.daily_logs[-1]

        # (a) v_rq_path must be identically 0.0 when pathogens_enabled=False (no unilateral neutral MHC drift)
        for rec in world.telemetry.daily_logs:
            oee_d = rec.get("oee", {})
            assert float(oee_d.get("v_rq_path", 0.0)) == 0.0

        # (b) SEI must NOT spuriously fire symbiosis_emergence on Day 1 with 0 symbionts / 0 chimeras
        milestones = getattr(world.oee, "met_milestones", {})
        if isinstance(milestones, dict):
            assert "symbiosis_emergence" not in milestones or int(milestones["symbiosis_emergence"]) > 1
        elif isinstance(milestones, (list, tuple)):
            assert not any(
                (m.get("kind") == "symbiosis_emergence" and int(m.get("day", 99)) <= 1)
                for m in milestones
                if isinstance(m, dict)
            )

        # (c) Century CSV row & climate analytics read live climate keys (NOT flat 20.0 C / year 0.0)
        row_last = snapshot_to_century_row(rec_last)
        idx_temp = CENTURY_CSV_COLUMNS.index("global_temp_c")
        idx_epoch = CENTURY_CSV_COLUMNS.index("epoch_name")
        idx_year = CENTURY_CSV_COLUMNS.index("year_number")
        live_temp = float(rec_last["climate"]["global_mean_temp_c"])
        assert float(row_last[idx_temp]) == pytest.approx(live_temp, abs=0.05)
        assert abs(float(row_last[idx_temp]) - 20.0) > 0.25  # Non-flat live planetary climate
        assert str(row_last[idx_epoch]) == str(rec_last["climate"]["epoch_id"])
        assert float(row_last[idx_year]) >= 1.0

        # Also check first-day temperature matches live climate summary
        row_first = snapshot_to_century_row(rec_first)
        assert float(row_first[idx_temp]) == pytest.approx(
            float(rec_first["climate"]["global_mean_temp_c"]), abs=0.05
        )
    finally:
        world.close()
