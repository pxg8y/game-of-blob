"""Focused regression tests for the Biodiversity & Open-Ended Evolution overhaul."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from blob_sim.config import NetworkConfig, TrainingPreferences, WorldConfig
from blob_sim.entities import FOOD_KIND_CODES, Blob, FoodItem, Genes
from blob_sim.logger import VERIFICATION_CSV_COLUMNS, snapshot_to_verification_row
from blob_sim.neural import BlobBrain, INPUT_DIM, OUTPUT_DIM
from blob_sim.soil import ENERGY_PER_FOOD, SoilGrid
from blob_sim.spatial import (
    _eval_food_digestibility_numba,
    apply_kinematics_and_metabolism_batch_numba,
    find_sexual_partners_batch_numba,
)
from blob_sim.world import INV_SPATIAL_CELL, SimulationWorld


def _make_blob(
    world: SimulationWorld,
    blob_id: int,
    x: float,
    y: float,
    genes: Genes,
    energy: float = 80.0,
    age_ticks: int = 200,
    parent_id: int | None = None,
) -> Blob:
    brain = BlobBrain(world.net_cfg, rng=np.random.default_rng(blob_id + 100))
    for w in brain.weights:
        w.fill(0.0)
    for b in brain.biases:
        b.fill(0.0)
    if getattr(brain, "innate_weights", None):
        for iw in brain.innate_weights:
            iw.fill(0.0)
    if getattr(brain, "innate_biases", None):
        for ib in brain.innate_biases:
            ib.fill(0.0)
    blob = Blob(
        blob_id=blob_id,
        x=x,
        y=y,
        brain=brain,
        genes=genes,
        parent_id=parent_id,
    )
    blob.age_ticks = age_ticks
    blob.energy = energy
    blob.food_today = 0.0
    blob.surplus_food = 0.0
    return blob


def _reset_ledger(world: SimulationWorld) -> None:
    world.cumulative_dissipation = 0.0
    world.last_tick_dissipation = 0.0
    world.cumulative_external_energy_in = 0.0
    if world.soil is not None:
        world.soil.cumulative_sun_absorbed = 0.0
        world.soil.cumulative_soil_loss = 0.0
        world.soil.last_tick_loss = 0.0
    world.initial_system_energy = world.get_system_energy()


def test_fasting_endurance_t_starve_monotonicity() -> None:
    """(a) T_starve = max_energy / basal_cost increases monotonically across [0.48, 1.38] and cures dwarf advantage."""
    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0, num_rock_formations=0, num_swamps=0)
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=1, width=8), seed=7)
    world.telemetry.persist_to_disk = False

    sizes = [0.48, 0.55, 0.65, 0.75, 0.85, 0.94, 1.00, 1.12, 1.25, 1.38]
    endurances: list[float] = []
    for idx, sz in enumerate(sizes, start=1):
        g = Genes(size=sz, speed=1.0, sense=1.0, metabolism=1.0)
        b = _make_blob(world, idx, 500.0, 500.0, g)
        assert b.max_energy == pytest.approx(20.0 + 80.0 * sz, abs=1e-6)
        endurances.append(b.max_energy / g.basal_energy_cost())

    for prev_t, next_t in zip(endurances, endurances[1:], strict=False):
        assert next_t > prev_t

    # Unit-scale baseline preserved at 0.060 and large adults outlast dwarfs
    assert Genes(size=1.0, speed=1.0, sense=1.0, metabolism=1.0).basal_energy_cost() == pytest.approx(0.06, abs=1e-9)
    t_dwarf = (20.0 + 80.0 * 0.55) / Genes(size=0.55).basal_energy_cost()
    t_large = (20.0 + 80.0 * 1.50) / Genes(size=1.50).basal_energy_cost()
    assert t_large > t_dwarf * 1.30


def test_simplex_zero_triple_generalists_and_numba_parity() -> None:
    """(b) 0 triple-generalists >= 0.24 on 100x100 simplex; specialists beat balanced generalists >3.5x; Numba parity."""
    checked = 0
    triple_generalists = 0
    kind_specs = [
        ("fruit", False, FOOD_KIND_CODES["fruit"]),
        ("fruit", True, 1),
        ("sprout", False, FOOD_KIND_CODES["sprout"]),
        ("carcass", False, FOOD_KIND_CODES["carcass"]),
        ("fungus", False, FOOD_KIND_CODES["fungus"]),
        ("stash", False, FOOD_KIND_CODES["stash"]),
    ]
    for i in range(101):
        for j in range(101):
            ef = 0.02 + 0.94 * (i / 100.0)
            ec = 0.02 + 0.94 * (j / 100.0)
            em = 1.0 - ef - ec
            if em < 0.02 - 1e-12:
                continue
            em = max(0.02, em)
            g = Genes(enz_flora=ef, enz_carrion=ec, enz_fungus=em)
            checked += 1
            if (
                g.digestibility("fruit") >= 0.24
                and g.digestibility("carcass") >= 0.24
                and g.digestibility("fungus") >= 0.24
            ):
                triple_generalists += 1
            if (i + j) % 13 == 0:
                for kind, golden, code in kind_specs:
                    py_v = g.digestibility(kind, golden=golden)
                    nb_v = float(_eval_food_digestibility_numba(code, g.enz_flora, g.enz_carrion, g.enz_fungus))
                    assert py_v == pytest.approx(nb_v, abs=1e-6)

    assert checked > 5000
    assert triple_generalists == 0

    balanced = Genes(enz_flora=1.0 / 3.0, enz_carrion=1.0 / 3.0, enz_fungus=1.0 / 3.0)
    assert balanced.digestibility("fruit") < 0.24
    assert balanced.digestibility("carcass") < 0.24
    assert balanced.digestibility("fungus") < 0.24
    assert Genes(enz_flora=0.92, enz_carrion=0.04, enz_fungus=0.04).digestibility("fruit") > 3.5 * balanced.digestibility("fruit")
    assert Genes(enz_flora=0.04, enz_carrion=0.04, enz_fungus=0.92).digestibility("fungus") > 3.5 * balanced.digestibility("fungus")


def test_ppmr_predation_mass_ratio_and_ambush_conservation() -> None:
    """(c) PPMR boosts large-on-small predation, suppresses small-on-large, enables >=1.35x juvenile ambush, and closes 1st Law."""
    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0, num_rock_formations=0, num_swamps=0)
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=1, width=8), seed=19)
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()

    def _measure_bite_dmg(pred_size: float, prey_size: float, ec: float = 0.44) -> float:
        ef = round((1.0 - ec) * 0.5, 4)
        em = round(1.0 - ec - ef, 4)
        pred_g = Genes(size=pred_size, speed=1.0, enz_flora=ef, enz_carrion=ec, enz_fungus=em, hue=10.0)
        prey_g = Genes(size=prey_size, speed=1.0, enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08, hue=140.0)
        pred = _make_blob(world, 1, 1000.0, 1000.0, pred_g, energy=0.80 * (20.0 + 80.0 * pred_size))
        prey = _make_blob(world, 2, 1018.0, 1000.0, prey_g, energy=120.0)
        world.blobs = [pred, prey]
        world._blobs_by_id = {1: pred, 2: prey}
        world._sync_static_blob_kin_arrays(world.blobs)
        _reset_ledger(world)
        actions = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
        actions[0, 4] = 0.95
        world._process_emergent_interactions(
            world.blobs, actions, np.array([1, 0], dtype=np.int32), np.array([18.0, 18.0], dtype=np.float32), 1.0
        )
        assert abs(world.get_energy_ledger()["drift_error"]) < 1e-8
        return 120.0 - float(prey.energy)

    # Compare at constant prey_size=1.0 so victim defense stays constant and PPMR + predator mass drive the ratio
    dmg_small_on_med = _measure_bite_dmg(0.65, 1.00, ec=0.44)
    dmg_equal = _measure_bite_dmg(1.00, 1.00, ec=0.44)
    dmg_large_on_med = _measure_bite_dmg(1.50, 1.00, ec=0.44)
    assert dmg_large_on_med > dmg_equal * 1.6
    assert dmg_small_on_med < dmg_equal * 0.45

    # Predator ambush >= 1.35x victim size pierces <90-tick juvenile shield with 0 drift
    ambush_pred = _make_blob(
        world, 10, 1500.0, 1500.0, Genes(size=1.20, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06, hue=15.0), energy=80.0
    )
    juv_prey = _make_blob(
        world,
        11,
        1516.0,
        1500.0,
        Genes(size=0.80, enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08, hue=140.0),
        energy=50.0,
        age_ticks=40,
        parent_id=99,
    )
    world.blobs = [ambush_pred, juv_prey]
    world._blobs_by_id = {10: ambush_pred, 11: juv_prey}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    actions = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions[0, 4] = 0.95
    world._process_emergent_interactions(
        world.blobs, actions, np.array([1, 0], dtype=np.int32), np.array([16.0, 16.0], dtype=np.float32), 1.0
    )
    assert juv_prey.energy < 50.0
    assert ambush_pred.bites_won == 1
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-8


def test_clonal_division_dissipation_exact_first_law_closure() -> None:
    """(d) Clonal budding deducts somatic division overhead into cumulative_dissipation with drift_error == 0.0."""
    cfg = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=1, width=8, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0, mutation_rate=0.0, mutation_strength=0.0),
        seed=31,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()
    repro_target = float(world.world_cfg.reproduction_food_need)

    # 1. Standard clonal budding (eff_share = 0.78 at N < 30 -> 22% somatic division overhead booked to dissipation)
    parent = _make_blob(world, 1, 1000.0, 1000.0, Genes(size=1.0, enz_flora=0.75, enz_carrion=0.15, enz_fungus=0.10), energy=95.0)
    parent.food_today = repro_target
    world.blobs = [parent]
    world._blobs_by_id = {1: parent}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    babies = world._process_reproduction(
        world.blobs, np.array([-1], dtype=np.int32), np.array([9999.0], dtype=np.float32), repro_target, None
    )
    assert len(babies) == 1
    child = babies[0]
    world.blobs.extend(babies)
    expected_invest = 0.36 * 95.0
    assert parent.energy == pytest.approx(95.0 - expected_invest, abs=1e-6)
    assert child.energy == pytest.approx(0.78 * expected_invest, abs=1e-6)
    assert world.last_tick_dissipation == pytest.approx(0.22 * expected_invest, abs=1e-6)
    assert world.get_energy_ledger()["drift_error"] == pytest.approx(0.0, abs=1e-9)

    # 2. Rare-pioneer clonal budding at N=25 (eff_share = 0.88 -> 12% somatic division overhead, drift_error == 0.0)
    blobs_nfds: list[Blob] = []
    scav_g = Genes(size=1.0, hue=18.0, enz_flora=0.20, enz_carrion=0.65, enz_fungus=0.15)
    herb_g = Genes(size=1.0, hue=120.0, enz_flora=0.74, enz_carrion=0.14, enz_fungus=0.12)
    for idx in range(25):
        row, col = divmod(idx, 5)
        b = _make_blob(
            world,
            100 + idx,
            800.0 + col * 600.0,
            800.0 + row * 600.0,
            scav_g if idx == 0 else herb_g,
            energy=75.0 if idx == 0 else 45.0,
        )
        b.food_today = 1.50 if idx == 0 else 0.0
        blobs_nfds.append(b)
    world.blobs = blobs_nfds
    world._blobs_by_id = {b.id: b for b in blobs_nfds}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    pioneer_babies = world._process_reproduction(
        world.blobs,
        np.full(25, -1, dtype=np.int32),
        np.full(25, 9999.0, dtype=np.float32),
        repro_target,
        None,
    )
    assert len(pioneer_babies) == 1
    world.blobs.extend(pioneer_babies)
    p_invest = 0.36 * 75.0
    assert pioneer_babies[0].energy == pytest.approx(0.88 * p_invest, abs=1e-6)
    assert world.last_tick_dissipation == pytest.approx(0.12 * p_invest, abs=1e-6)
    assert world.get_energy_ledger()["drift_error"] == pytest.approx(0.0, abs=1e-9)


def test_persistent_moisture_biomes_and_macro_coherent_wander() -> None:
    """(e) Persistent harmonic moisture basins + swamp +0.30 boost + slow dipole & macro-coherent wander_landscape."""
    soil = SoilGrid(world_width=8000.0, world_height=6000.0, tile_size=100.0, drift_speed=0.0, seed=42)
    assert soil.moisture_base.shape == (soil.grid_h, soil.grid_w)
    assert float(np.std(soil.moisture_base)) > 0.25

    soil.update_topography_drift(tick=0, day_number=1)
    m_day1 = soil.moisture_field.copy()

    # Swamp tiles receive a persistent +0.30 moisture elevation (up to 1.0 clip)
    soil.swamp_mask[10:15, 10:15] = 1
    soil._applied_biome_theta = None
    soil.update_topography_drift(tick=0, day_number=1)
    swamp_gain = soil.moisture_field[10:15, 10:15] - m_day1[10:15, 10:15]
    assert np.all(swamp_gain >= 0.0)
    assert np.allclose(
        soil.moisture_field[10:15, 10:15],
        np.minimum(1.0, m_day1[10:15, 10:15] + 0.30),
        atol=1e-5,
    )

    # Over 200 days at drift_speed=0.0 (0.0012 rad/day -> 0.24 rad), biome layout stays strongly persistent
    m_with_swamp_d1 = soil.moisture_field.copy()
    soil.update_topography_drift(tick=200 * 600, day_number=201)
    m_with_swamp_d201 = soil.moisture_field.copy()
    corr_200d = float(np.corrcoef(m_with_swamp_d1.ravel(), m_with_swamp_d201.ravel())[0, 1])
    assert corr_200d > 0.90

    # wander_landscape produces macro-coherent basin shifts (high spatial autocorrelation) while conserving global mean
    rng = np.random.default_rng(1234)
    f_before = soil.f_base.copy()
    mean_target = soil.target_mean_f
    soil.wander_landscape(rng, amplitude=0.04)
    delta_f = soil.f_base - f_before
    horiz_corr = float(np.corrcoef(delta_f[:, :-1].ravel(), delta_f[:, 1:].ravel())[0, 1])
    vert_corr = float(np.corrcoef(delta_f[:-1, :].ravel(), delta_f[1:, :].ravel())[0, 1])
    assert horiz_corr > 0.85
    assert vert_corr > 0.85

    for _ in range(40):
        soil.wander_landscape(rng, amplitude=0.02)
    assert abs(float(soil.f_base.mean()) - mean_target) < 0.06


def test_verification_telemetry_csv_43_cols_and_resume_parity(tmp_path: Path) -> None:
    """(f) 43-column verification_telemetry.csv schema, guild_entropy, day alignment, and --resume parity."""
    assert len(VERIFICATION_CSV_COLUMNS) == 43
    assert len(set(VERIFICATION_CSV_COLUMNS)) == 43

    # Unit check on _compute_genetic_stats guild_entropy & snapshot_to_verification_row fallback
    cfg = WorldConfig(initial_blobs=16, ticks_per_day=60, daily_food_spawn=60, num_rock_formations=2, num_swamps=1)
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=1, width=8), seed=5, persist_telemetry=False)
    for _ in range(60):
        world.step(1)
    snap = world.telemetry.daily_logs[-1]
    gc = snap["genetics"]["guild_counts"]
    tot = sum(gc.values())
    expected_h = round(-sum((c / tot) * math.log(c / tot) for c in gc.values() if c > 0), 4)
    assert snap["genetics"]["guild_entropy"] == pytest.approx(expected_h, abs=1e-4)

    row_skipped_oee = snapshot_to_verification_row(snap, oee_rec={"skipped": True, "guild_entropy": 9.99})
    assert len(row_skipped_oee) == 43
    ge_idx = VERIFICATION_CSV_COLUMNS.index("guild_entropy")
    assert row_skipped_oee[ge_idx] == pytest.approx(expected_h, abs=1e-4)

    # End-to-end soak_open_ended.py 2d + --resume to 4d vs continuous 4d run (with torn/stale tail recovery)
    script = Path(__file__).resolve().parent.parent / "scripts" / "soak_open_ended.py"
    out_cont = tmp_path / "cont4"
    out_res = tmp_path / "res4"
    common_args = [
        "--seed",
        "3",
        "--initial-blobs",
        "16",
        "--ckpt-every",
        "2",
        "--override",
        "ticks_per_day=60",
        "daily_food_spawn=60",
        "width=1600.0",
        "height=1200.0",
        "num_rock_formations=2",
        "num_swamps=1",
    ]

    subprocess.run(
        [sys.executable, str(script), "--days", "4", "--out", str(out_cont), *common_args],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [sys.executable, str(script), "--days", "2", "--out", str(out_res), *common_args],
        check=True,
        capture_output=True,
        text=True,
    )

    # Inject duplicate day=1, stale future day=9, and torn partial row into CSV & JSONL before --resume
    csv_res = out_res / "verification_telemetry.csv"
    with csv_res.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([1] + [0] * 42)
        w.writerow([9] + [0] * 42)
        fh.write("99,corrupt_partial_row_without_newline")
    oee_res = out_res / "oee.jsonl"
    with oee_res.open("ab") as fh:
        fh.write(b'{"day": 99, "stale": true}\n{"corrupt_json": ')

    subprocess.run(
        [sys.executable, str(script), "--days", "4", "--out", str(out_res), "--resume", *common_args],
        check=True,
        capture_output=True,
        text=True,
    )

    rows_cont = list(csv.reader((out_cont / "verification_telemetry.csv").read_text(encoding="utf-8").splitlines()))
    rows_res = list(csv.reader(csv_res.read_text(encoding="utf-8").splitlines()))
    assert rows_cont[0] == VERIFICATION_CSV_COLUMNS
    assert rows_res[0] == VERIFICATION_CSV_COLUMNS
    assert len(rows_cont) == 5  # header + days 1..4
    assert len(rows_res) == 5
    assert all(len(r) == 43 for r in rows_res)
    day_col = VERIFICATION_CSV_COLUMNS.index("day")
    drift_col = VERIFICATION_CSV_COLUMNS.index("drift_error")
    assert [int(r[day_col]) for r in rows_res[1:]] == [1, 2, 3, 4]
    assert rows_res[:3] == rows_cont[:3]  # Days 1..2 preserved verbatim across --resume
    assert all(abs(float(r[drift_col])) < 1e-4 for r in rows_res[1:])

    oee_lines_res = [json.loads(line) for line in oee_res.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Unified single world.oee aligns OEE JSONL days directly with verification_telemetry.csv [1, 2, 3, 4]
    assert [int(rec["day"]) for rec in oee_lines_res] == [1, 2, 3, 4]


def test_f1_dryland_vs_swamp_fruit_rot_partition_1to1() -> None:
    """F1: Dryland rotting fruit humifies 52%/48%, swamp ferments 15%/85%, with 0 energy drift."""
    cfg = WorldConfig(
        width=1000.0,
        height=600.0,
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        soil_p_fungus_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        fruit_rot_ticks=2,
        legacy_guild_scaffolding=True,
        flora_coevolution_enabled=False,
    )
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=1, width=8), seed=101)
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    r_d, c_d = world.soil._coord_to_tile(250.0, 250.0)
    r_s, c_s = world.soil._coord_to_tile(650.0, 250.0)
    world.soil.swamp_mask[r_d, c_d] = 0
    world.soil.swamp_mask[r_s, c_s] = 1
    f_dry = FoodItem(id=1, x=250.0, y=250.0, nutrition=1.0, kind="fruit", age_ticks=1)
    f_sw = FoodItem(id=2, x=650.0, y=250.0, nutrition=1.0, kind="fruit", age_ticks=1)
    world.foods = [f_dry, f_sw]
    world._sync_food_arrays()
    _reset_ledger(world)

    hum_d0 = float(world.soil.humus[r_d, c_d])
    det_d0 = float(world.soil.detritus[r_d, c_d])
    hum_s0 = float(world.soil.humus[r_s, c_s])
    det_s0 = float(world.soil.detritus[r_s, c_s])

    world._step_food_lifecycle(1)

    assert len(world.foods) == 0
    assert float(world.soil.humus[r_d, c_d]) - hum_d0 == pytest.approx(0.52, abs=1e-6)
    assert float(world.soil.detritus[r_d, c_d]) - det_d0 == pytest.approx(0.48, abs=1e-6)
    assert float(world.soil.humus[r_s, c_s]) - hum_s0 == pytest.approx(0.15, abs=1e-6)
    assert float(world.soil.detritus[r_s, c_s]) - det_s0 == pytest.approx(0.85, abs=1e-6)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6


def test_f2_herbivore_fruit_range_and_saprophyte_daylight_desiccation() -> None:
    """F2: Herbivores detect ripe fruit at expanded range, fungi LOS stops >150px, saprophytes pay dry daylight cost."""
    cfg = WorldConfig(
        width=1600.0,
        height=1200.0,
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        soil_p_fungus_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
        ticks_per_day=360,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=1, width=8, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=202,
    )
    world.telemetry.persist_to_disk = False
    world._add_obstacle("rock", 500.0, 150.0, 500.0, 350.0, 18.0, gate_kind="natural")
    world._rebuild_obstacle_arrays()

    herb = _make_blob(world, 1, 200.0, 900.0, Genes(sense=1.0, enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08))
    sapr_occl = _make_blob(world, 2, 385.0, 250.0, Genes(sense=1.0, enz_flora=0.08, enz_carrion=0.08, enz_fungus=0.84))
    sapr_clr = _make_blob(world, 3, 385.0, 620.0, Genes(sense=1.0, enz_flora=0.08, enz_carrion=0.08, enz_fungus=0.84))
    # Ripe fruit beyond base vision (~160px) but within expanded flora radius (~226px at daylight)
    far_fruit = FoodItem(id=1, x=415.0, y=900.0, nutrition=1.0, kind="fruit")
    # Rock at x=500 sits at midpoint (t=0.50) between sapr_occl (x=385) and fungus at x=615 (dist=230 > 210px spore LOS limit -> 0.25x prox)
    far_fungus = FoodItem(id=2, x=615.0, y=250.0, nutrition=0.85, kind="fungus")
    clr_fungus = FoodItem(id=3, x=615.0, y=620.0, nutrition=0.85, kind="fungus")
    world.blobs = [herb, sapr_occl, sapr_clr]
    world._blobs_by_id = {1: herb, 2: sapr_occl, 3: sapr_clr}
    world.foods = [far_fruit, far_fungus, clr_fungus]
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()

    world.tick_count = int(0.45 * cfg.ticks_per_day)
    world.tick_in_day = world.tick_count
    f_vecs, _, _, _, _, _, _, _ = world._compute_spatial_perception(world.blobs)
    assert f_vecs[0, 2] > 0.0  # Herbivore locks onto far ripe fruit
    assert f_vecs[2, 2] > 0.0
    assert f_vecs[1, 2] == pytest.approx(0.25 * f_vecs[2, 2], rel=1e-4)  # Rock occludes >210px fungus

    # Medium-range spore scent (dist=150px <= 210px) penetrates rock without 0.25x occlusion
    sapr_occl.x, sapr_clr.x = 425.0, 425.0
    far_fungus.x, clr_fungus.x = 575.0, 575.0
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()
    f_vecs_near, _, _, _, _, _, _, _ = world._compute_spatial_perception(world.blobs)
    assert f_vecs_near[1, 2] == pytest.approx(f_vecs_near[2, 2], rel=1e-4)

    # Deterministic daylight dryland desiccation cost in kinematics kernel + full step 1st-Law closure
    empty_f32 = np.empty(0, dtype=np.float32)
    xs_k = np.array([800.0, 1000.0], dtype=np.float64)
    ys_k = np.array([600.0, 600.0], dtype=np.float64)
    vxs_k = np.zeros(2, dtype=np.float64)
    vys_k = np.zeros(2, dtype=np.float64)
    hd_k = np.zeros(2, dtype=np.float64)
    en_day = np.array([80.0, 80.0], dtype=np.float64)
    in_sw_k = np.zeros(2, dtype=np.bool_)
    msp_k = np.array([2.2, 2.2], dtype=np.float64)
    rad_k = np.array([7.5, 7.5], dtype=np.float64)
    bas_k = np.array([0.06, 0.06], dtype=np.float64)
    act_k = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    hits_k = np.zeros(2, dtype=np.uint8)
    sn_k = np.zeros(2, dtype=np.float32)
    enz_f_arr = np.array([0.08, 0.84], dtype=np.float32)
    apply_kinematics_and_metabolism_batch_numba(
        xs_k, ys_k, vxs_k, vys_k, hd_k, en_day, in_sw_k, msp_k, rad_k, bas_k, act_k,
        empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
        empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
        1600.0, 1200.0, 360.0, 1.0, 1.0, False, hits_k, sn_k, enz_fungus=enz_f_arr,
    )
    loss_herb = 80.0 - float(en_day[0])
    loss_sapr = 80.0 - float(en_day[1])
    expected_ratio = 1.0 + 0.10 * (0.84 - 0.55)
    assert (loss_sapr / loss_herb) == pytest.approx(expected_ratio, rel=1e-5)

    en_night = np.array([80.0, 80.0], dtype=np.float64)
    apply_kinematics_and_metabolism_batch_numba(
        xs_k, ys_k, vxs_k, vys_k, hd_k, en_night, in_sw_k, msp_k, rad_k, bas_k, act_k,
        empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
        empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
        1600.0, 1200.0, 360.0, 1.0, 1.0, True, hits_k, sn_k, enz_fungus=enz_f_arr,
    )
    assert (80.0 - float(en_night[1])) == pytest.approx(80.0 - float(en_night[0]), rel=1e-6)

    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()
    world._sync_food_arrays()
    world.blobs = [herb, sapr_occl]
    world._blobs_by_id = {1: herb, 2: sapr_occl}
    herb.x, herb.y, herb.energy = 800.0, 600.0, 80.0
    sapr_occl.x, sapr_occl.y, sapr_occl.energy = 1000.0, 600.0, 80.0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6


def test_f3_dt1_refuge_sets_cooldown_and_soma_floor_carcass() -> None:
    """F3: Type-III escape applies cooldown; non-lethal bite splits 50/50 humus/detritus; soma_floor=14*size yields >=0.30u carcass."""
    cfg = WorldConfig(
        width=2000.0,
        height=1500.0,
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        soil_p_fungus_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        ticks_per_day=360,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=1, width=8), seed=303)
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()

    # Build N=52 population: 44 saprophytes, 6 carnivores, 2 rare herbivores (3.85% < 23% refuge_cap -> p_det = 0.06)
    blobs: list[Blob] = []
    actions = np.zeros((52, OUTPUT_DIM), dtype=np.float32)
    min_p_idxs = np.full(52, -1, dtype=np.int32)
    min_p_dists = np.full(52, 999999.0, dtype=np.float32)

    sapr_g = Genes(size=1.0, enz_flora=0.06, enz_carrion=0.06, enz_fungus=0.88, hue=240.0)
    carn_g = Genes(size=1.0, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06, hue=10.0)
    herb_g = Genes(size=1.2, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=120.0)

    for i in range(44):
        blobs.append(_make_blob(world, i + 1, 200.0 + (i % 9) * 100.0, 200.0 + (i // 9) * 100.0, sapr_g, energy=80.0))
    for k in range(6):
        p_idx = 44 + k
        prey_idx = 50 + (k % 2)
        px = 1400.0 + k * 80.0
        b = _make_blob(world, p_idx + 1, px, 1000.0, carn_g, energy=80.0)
        blobs.append(b)
        actions[p_idx, 4] = 0.95
        min_p_idxs[p_idx] = prey_idx
        min_p_dists[p_idx] = 16.0
    for m in range(2):
        blobs.append(_make_blob(world, 51 + m, 1400.0 + m * 160.0 + 16.0, 1000.0, herb_g, energy=115.0))

    world.blobs = blobs
    world._blobs_by_id = {b.id: b for b in blobs}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world._process_emergent_interactions(world.blobs, actions, min_p_idxs, min_p_dists, 1.0)

    expected_esc_cd = world._scaled_cooldown(8, 3)
    deflected = [blobs[44 + k] for k in range(6) if blobs[44 + k].bites_won == 0]
    assert len(deflected) >= 1
    assert all(b.interaction_cooldown == expected_esc_cd for b in deflected)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # Non-lethal bite deposits 50/50 humus & detritus (0 floor carcass farming); starvation at 14*size yields >=0.30u carcass
    pred = _make_blob(world, 200, 1000.0, 1000.0, carn_g, energy=50.0)
    sturdy_prey = _make_blob(world, 201, 1014.0, 1000.0, herb_g, energy=115.0)
    world.blobs = [pred, sturdy_prey]
    world._blobs_by_id = {200: pred, 201: sturdy_prey}
    world.foods.clear()
    world._sync_food_arrays()
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    hum0 = float(np.sum(world.soil.humus))
    det0 = float(np.sum(world.soil.detritus))
    a2 = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    a2[0, 4] = 0.95
    world._process_emergent_interactions(
        world.blobs, a2, np.array([1, 0], dtype=np.int32), np.array([14.0, 14.0], dtype=np.float32), 1.0
    )
    assert sturdy_prey.alive and sturdy_prey.energy > 0.0
    assert [f for f in world.foods if f.kind == "carcass"] == []
    d_hum = float(np.sum(world.soil.humus)) - hum0
    d_det = float(np.sum(world.soil.detritus)) - det0
    assert d_hum > 0.0 and d_hum == pytest.approx(d_det, rel=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-8

    # Starvation floor at max(8, 14*size) drops full >=0.30 food-unit carcass with 0 drift
    starv = _make_blob(world, 202, 800.0, 800.0, sapr_g, energy=13.5)
    starv.ticks_since_last_meal = 500
    world.blobs = [starv]
    world._blobs_by_id = {202: starv}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world._check_starvation(world.blobs)
    assert starv.alive is False
    carcs = [f for f in world.foods if f.kind == "carcass"]
    assert len(carcs) == 1
    assert carcs[0].nutrition == pytest.approx(13.5 / ENERGY_PER_FOOD, rel=1e-5)
    assert carcs[0].nutrition >= 0.30
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-8


def test_f4_starvation_iad_bridge_and_magic_trait_reproductive_isolation() -> None:
    """F4: Acute starvation permits emergency cross-guild digestion (eff_dig=0.18); Magic-Trait switches guild + hue."""
    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0, num_rock_formations=0, num_swamps=0)
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=1, width=8), seed=404)
    world.telemetry.persist_to_disk = False

    sapr_g = Genes(size=1.0, enz_flora=0.08, enz_carrion=0.10, enz_fungus=0.82, hue=240.0)
    # 1. Non-starving saprophyte still refuses raw fruit with disgust reflex
    fed_sapr = _make_blob(world, 1, 500.0, 500.0, sapr_g, energy=55.0)
    fruit1 = FoodItem(id=1, x=502.0, y=500.0, nutrition=1.0, kind="fruit")
    world.blobs = [fed_sapr]
    world._blobs_by_id = {1: fed_sapr}
    world.foods = [fruit1]
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()
    world._compute_spatial_perception(world.blobs)
    world._process_foraging(world.blobs, dt_scale=1.0)
    assert len(world.foods) == 1
    assert fed_sapr.disgust_cooldown == 18

    # 2. Acutely starving saprophyte (< 36% max_energy, empty gut) uses emergency starvation bridge 1:1
    starv_sapr = _make_blob(world, 2, 700.0, 500.0, sapr_g, energy=20.0)
    fruit2 = FoodItem(id=2, x=702.0, y=500.0, nutrition=1.0, kind="fruit")
    world.blobs = [starv_sapr]
    world._blobs_by_id = {2: starv_sapr}
    world.foods = [fruit2]
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()
    _reset_ledger(world)
    world._compute_spatial_perception(world.blobs)
    world._process_foraging(world.blobs, dt_scale=1.0)
    assert len(world.foods) == 0
    assert starv_sapr.disgust_cooldown == 0
    assert starv_sapr.energy > 25.0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # 3. Magic-Trait stressed mutations yield cross-guild pioneers with kinship < 0.22
    rng = np.random.default_rng(77)
    magic_isolates = 0
    for _ in range(400):
        ch = sapr_g.mutate(rng, mutation_rate=1.0, mutation_strength=0.14, parent_stressed=True)
        if ch.guild_name() != "saprophyte" and sapr_g.kinship_with(ch) < 0.22:
            magic_isolates += 1
    assert magic_isolates >= 2


def test_f5_parapatric_mate_radius_parity_and_germline_decay() -> None:
    """F5: Parapatric mate radii (260px base / 360px carnivore) match between Python & Numba; 0.18*wd germline decay."""
    cfg = WorldConfig(
        width=2000.0,
        height=1500.0,
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        weight_decay_per_day=0.05,
        climate_variability=0.0,
        disturbance_rate_per_day=0.0,
        landscape_wander=0.0,
    )
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(baldwin_plasticity=True, depth=2, width=16), seed=505)
    world.telemetry.persist_to_disk = False

    herb_g = Genes(size=1.0, enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08, hue=120.0)
    carn_g = Genes(size=1.0, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06, hue=10.0)
    sapr_g = Genes(size=1.0, enz_flora=0.08, enz_carrion=0.08, enz_fungus=0.84, hue=240.0)

    # N=48 blobs (>= 45): test distance cutoffs on [0] herbivore (200 ok, 290 rejected) and [2] carnivore (320 ok)
    blobs: list[Blob] = [
        _make_blob(world, 1, 200.0, 200.0, herb_g, energy=90.0),
        _make_blob(world, 2, 490.0, 200.0, herb_g, energy=90.0),  # 290px > 260px
        _make_blob(world, 3, 200.0, 800.0, carn_g, energy=90.0),
        _make_blob(world, 4, 520.0, 800.0, carn_g, energy=90.0),  # 320px <= 360px
    ]
    for k in range(44):
        blobs.append(_make_blob(world, 5 + k, 1500.0 + (k % 6) * 50.0, 1000.0 + (k // 6) * 50.0, sapr_g, energy=80.0))
    for b in blobs:
        b.food_today = 2.0

    world.blobs = blobs
    world._blobs_by_id = {b.id: b for b in blobs}
    world._sync_static_blob_kin_arrays(world.blobs)
    world._compute_spatial_perception(world.blobs)
    n_liv = len(world.blobs)
    min_p_idxs = np.full(n_liv, -1, dtype=np.int32)
    min_p_dists = np.full(n_liv, 999999.0, dtype=np.float32)

    py_h_far, _ = world._find_sexual_partner(blobs[0], 0, blobs, min_p_idxs, min_p_dists, 0.22, False, None)
    py_c_mid, _ = world._find_sexual_partner(blobs[2], 2, blobs, min_p_idxs, min_p_dists, 0.22, False, None)
    assert py_h_far is None
    assert py_c_mid is blobs[3]

    # Bring herbivore mate within 215px -> both Python & Numba accept
    blobs[1].x = 400.0
    world._sync_static_blob_kin_arrays(world.blobs)
    world._compute_spatial_perception(world.blobs)
    py_h_near, py_idx = world._find_sexual_partner(blobs[0], 0, blobs, min_p_idxs, min_p_dists, 0.22, False, None)
    cands = np.array([0, 2], dtype=np.int32)
    empty_act = np.empty(0, dtype=np.float32)
    nb_res = find_sexual_partners_batch_numba(
        cands,
        world._kin_xs[:n_liv],
        world._kin_ys[:n_liv],
        world._kin_energies[:n_liv],
        world._kin_gene_hues[:n_liv],
        world._kin_gene_speeds[:n_liv],
        world._kin_gene_senses[:n_liv],
        world._kin_gene_sizes[:n_liv],
        world._kin_enz_flora[:n_liv],
        world._kin_enz_carrion[:n_liv],
        world._kin_enz_fungus[:n_liv],
        min_p_idxs,
        min_p_dists,
        0.22,
        False,
        empty_act,
        empty_act,
        world._blob_grid_head,
        world._blob_grid_next,
        INV_SPATIAL_CELL,
        world._step_grid_w,
        world._step_grid_h,
    )
    assert py_h_near is blobs[1] and py_idx == 1
    assert int(nb_res[0]) == 1 and int(nb_res[1]) == 3

    # Verify germline weight decay factor 1.0 - 0.18 * wd
    world._brain_pool.bind([b.brain for b in world.blobs])
    for b in world.blobs:
        b.brain.innate_weights[0].fill(0.5)
    world._brain_pool.bind([b.brain for b in world.blobs])
    pre_norm = float(np.linalg.norm(world._brain_pool._W_innate_cap[0][:2]))
    world._step_open_ended_daily()
    post_norm = float(np.linalg.norm(world._brain_pool._W_innate_cap[0][:2]))
    assert post_norm / pre_norm == pytest.approx(1.0 - 0.18 * 0.05, rel=1e-4)


def test_f6_evo_devo_cross_guild_rewiring_and_winter_carrion() -> None:
    """F6 (v5): Retired hand-wired pioneer crutch replaced by Ohno structural duplication + winter carrion preservation."""
    cfg = WorldConfig(
        width=2000.0,
        height=1500.0,
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.25,
        disturbance_rate_per_day=0.0,
        landscape_wander=0.0,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=24, baldwin_plasticity=True, complexification=True),
        seed=606,
    )
    world.telemetry.persist_to_disk = False

    # Retired hand-wired `_wire_cross_guild_pioneer_pathways` crutch must no longer exist (Spec §5.1)
    assert not hasattr(SimulationWorld, "_wire_cross_guild_pioneer_pathways")

    # Natural v5 Ohno structural duplication preserves function cleanly on 48-ch observations
    p_brain = BlobBrain(
        config=NetworkConfig(depth=2, width=24, baldwin_plasticity=True, complexification=True),
        rng=np.random.default_rng(606),
        open_ended_initial_active=True,
    )
    child_brain = p_brain.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0)
    obs_prey = np.zeros(INPUT_DIM, dtype=np.float32)
    obs_prey[4] = 0.70   # non-kin peer on the right
    obs_prey[5] = 0.85   # peer proximity
    obs_prey[7] = -0.50  # non-kin kinship
    act_before = child_brain.forward(obs_prey, explore_noise=0.0).copy()
    h0_before = child_brain.active_hidden_counts[0]
    assert child_brain.ohno_duplicate_neuron(layer_idx=0, noise_std=0.0) is True
    assert child_brain.active_hidden_counts[0] == h0_before + 1
    act_after = child_brain.forward(obs_prey, explore_noise=0.0).copy()
    assert act_after.shape == (OUTPUT_DIM,)
    assert float(np.max(np.abs(act_after - act_before))) < 1e-4

    obs_kin = np.zeros(INPUT_DIM, dtype=np.float32)
    obs_kin[5] = 0.85    # kin peer close
    obs_kin[7] = 0.85    # strong positive kinship
    act_kin = child_brain.forward(obs_kin, explore_noise=0.0)
    assert np.all(np.isfinite(act_kin))

    # Winter cold preservation keeps more carcass nutrition while preserving 1st-Law 0 drift
    cfg_carc = WorldConfig(
        width=2000.0,
        height=1500.0,
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.25,
        climate_epochs_enabled=False,
        disturbance_rate_per_day=0.0,
        landscape_wander=0.0,
    )

    def _run_carcass(clim_mult: float) -> float:
        w = SimulationWorld(world_cfg=cfg_carc, net_cfg=NetworkConfig(depth=1, width=8), seed=607)
        w.telemetry.persist_to_disk = False
        w.foods = [FoodItem(id=1, x=600.0, y=600.0, nutrition=1.5, kind="carcass")]
        w._sync_food_arrays()
        _reset_ledger(w)
        w._climate_x = clim_mult - 1.0
        for _ in range(100):
            w._step_food_lifecycle(1)
        assert abs(w.get_energy_ledger()["drift_error"]) < 1e-8
        return float(sum(f.nutrition for f in w.foods))

    assert _run_carcass(0.40) > _run_carcass(1.00)
