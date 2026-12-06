"""Targeted verification tests for Anti-Stagnation Iteration 4 across all 6 levers + 1st-Law closure."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from blob_sim.config import NetworkConfig, TrainingPreferences, WorldConfig
from blob_sim.entities import Blob, FoodItem, Genes
from blob_sim.neural import OUTPUT_DIM, BlobBrain
from blob_sim.oee import OEEMonitor
from blob_sim.soil import ENERGY_PER_FOOD, SoilGrid, step_mycelial_aggregation_numba
from blob_sim.spatial import apply_kinematics_and_metabolism_batch_numba
from blob_sim.world import SimulationWorld


def _reset_ledger(world: SimulationWorld) -> None:
    """Re-zero cumulative thermodynamic counters after manual test fixture edits."""
    world.cumulative_dissipation = 0.0
    world.last_tick_dissipation = 0.0
    world.cumulative_external_energy_in = 0.0
    if world.soil is not None:
        world.soil.cumulative_sun_absorbed = 0.0
        world.soil.cumulative_soil_loss = 0.0
        world.soil.last_tick_loss = 0.0
    world.initial_system_energy = world.get_system_energy()


def _zero_brain(blob: Blob) -> None:
    for w in blob.brain.weights:
        w.fill(0.0)
    for bi in blob.brain.biases:
        bi.fill(0.0)
    if blob.brain.innate_weights:
        for w in blob.brain.innate_weights:
            w.fill(0.0)
    if blob.brain.innate_biases:
        for bi in blob.brain.innate_biases:
            bi.fill(0.0)


def _make_blob(
    world: SimulationWorld,
    blob_id: int,
    x: float,
    y: float,
    genes: Genes,
    heading: float = 0.0,
    energy: float = 55.0,
    age_ticks: int = 240,
    parent_id: int | None = None,
) -> Blob:
    brain = BlobBrain(world.net_cfg, rng=world.rng)
    b = Blob(blob_id=blob_id, x=x, y=y, brain=brain, genes=genes, parent_id=parent_id)
    b.heading = heading
    b.energy = energy
    b.food_today = 0.0
    b.surplus_food = 0.0
    b.age_ticks = age_ticks
    return b


def test_iter4_lever1_gut_quality_gate_blocks_unripe_sprout_exploit() -> None:
    """Lever 1: high-energy (65 E & max_energy) herbivore stores <0.10 on 0.25 sprout vs >=0.50 on 1.0 ripe fruit."""
    cfg = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
        flora_coevolution_enabled=False,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=4101,
    )
    world.telemetry.persist_to_disk = False
    herb = Genes(enz_flora=0.90, enz_carrion=0.05, enz_fungus=0.05, size=1.0)
    assert herb.digestibility("sprout") >= 0.24

    for start_energy in (65.0, 100.0):
        # 1. Eating 0.25 unripe sprout must store < 0.10 food_today and recycle unassimilated mass to soil
        b_sp = _make_blob(world, 1, 800.0, 800.0, genes=herb, energy=start_energy)
        _zero_brain(b_sp)
        sp = FoodItem(id=10, x=801.0, y=800.0, nutrition=0.25, kind="sprout")
        world.blobs = [b_sp]
        world._blobs_by_id = {1: b_sp}
        world.foods = [sp]
        world._sync_static_blob_kin_arrays(world.blobs)
        world._sync_food_arrays()
        _reset_ledger(world)

        org_pre = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))
        world._compute_spatial_perception(world.blobs)
        world._process_foraging(world.blobs, dt_scale=1.0)
        org_post = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))

        assert len(world.foods) == 0
        assert b_sp.food_today < 0.10
        assert b_sp.total_food < 0.10
        expected_waste = 0.25 - float(b_sp.total_food) - ((float(b_sp.energy) - start_energy) / ENERGY_PER_FOOD)
        assert expected_waste > 0.10
        assert (org_post - org_pre) == pytest.approx(expected_waste, abs=1e-5)
        assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

        # 2. Eating 1.0 ripe fruit at the same starting energy stores >= 0.50 into food_today
        b_fr = _make_blob(world, 2, 1200.0, 1200.0, genes=herb, energy=start_energy)
        _zero_brain(b_fr)
        fr = FoodItem(id=11, x=1201.0, y=1200.0, nutrition=1.0, kind="fruit")
        world.blobs = [b_fr]
        world._blobs_by_id = {2: b_fr}
        world.foods = [fr]
        world._sync_static_blob_kin_arrays(world.blobs)
        world._sync_food_arrays()
        _reset_ledger(world)

        org_pre_fr = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))
        world._compute_spatial_perception(world.blobs)
        world._process_foraging(world.blobs, dt_scale=1.0)
        org_post_fr = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))

        assert len(world.foods) == 0
        assert b_fr.food_today >= 0.50
        expected_waste_fr = 1.0 - float(b_fr.total_food) - ((float(b_fr.energy) - start_energy) / ENERGY_PER_FOOD)
        assert (org_post_fr - org_pre_fr) == pytest.approx(expected_waste_fr, abs=1e-5)
        assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6


def test_iter4_lever2_starvation_soma_torpor_carcass_and_sexual_embryo_floor() -> None:
    """Lever 2: soma torpor (>=0.8 E floor, 0.25x speed, 0.12x burn), carcass on eff_starve_ticks, 54E/0.62 floor."""
    # A. Direct kinematics kernel verification of starvation soma torpor
    xs = np.array([1000.0, 1000.0, 1000.0], dtype=np.float32)
    ys = np.array([1000.0, 1000.0, 1000.0], dtype=np.float32)
    vxs = np.zeros(3, dtype=np.float32)
    vys = np.zeros(3, dtype=np.float32)
    headings = np.zeros(3, dtype=np.float32)
    energies = np.array([0.85, 50.0, 8.5], dtype=np.float32)
    in_swamps = np.zeros(3, dtype=np.bool_)
    max_speeds = np.full(3, 4.2, dtype=np.float32)
    body_radii = np.full(3, 7.5, dtype=np.float32)  # soma_floor = 1.2 * 7.5 = 9.0
    basal_costs = np.full(3, 0.06, dtype=np.float32)
    actions = np.zeros((3, OUTPUT_DIM), dtype=np.float32)
    actions[:, 0] = 1.0
    actions[:, 2] = 1.0
    hit_rocks = np.zeros(3, dtype=np.int32)
    speed_norms = np.zeros(3, dtype=np.float32)
    empty_f32 = np.empty(0, dtype=np.float32)

    apply_kinematics_and_metabolism_batch_numba(
        xs, ys, vxs, vys, headings, energies, in_swamps,
        max_speeds, body_radii, basal_costs, actions,
        empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
        empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
        8000.0, 6000.0, 180.0, 1.0, 4.0, True, hit_rocks, speed_norms,
    )

    assert float(energies[0]) >= 0.8
    assert float(energies[0]) == pytest.approx(0.8, abs=1e-5)
    assert float(speed_norms[2]) < float(speed_norms[1]) * 0.35
    assert (8.5 - float(energies[2])) < (50.0 - float(energies[1])) * 0.20

    # B. World starvation after eff_starve_ticks preserves soma reserve and spawns carcass with 0 drift
    cfg = WorldConfig(
        initial_blobs=0,
        ticks_per_day=200,
        max_starvation_ticks=900,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        repro_cooldown_ticks=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
        climate_epochs_enabled=False,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=4202,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()

    eff_starve_ticks = min(900, max(50, round(0.75 * 200)))
    assert eff_starve_ticks == 150

    starver = _make_blob(world, 1, 1000.0, 1000.0, Genes(size=1.0), energy=8.5)
    anchor = _make_blob(world, 2, 3000.0, 3000.0, Genes(size=1.0), energy=90.0)
    _zero_brain(starver)
    _zero_brain(anchor)
    starver.ticks_since_last_meal = 0
    anchor.ticks_since_last_meal = 0
    world.blobs = [starver, anchor]
    world._blobs_by_id = {1: starver, 2: anchor}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    for _ in range(eff_starve_ticks - 1):
        world.step(1)
    assert starver.alive is True
    assert starver.energy >= 2.5
    assert sum(1 for f in world.foods if f.kind == "carcass") == 0

    world.step(1)
    assert starver.alive is False
    assert starver.cause_of_death == "verhungert (Energie leer)"
    carcasses = [f for f in world.foods if f.kind == "carcass"]
    assert len(carcasses) >= 1
    assert carcasses[0].nutrition >= 0.08
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # C. Channel 8 (0.65 clamp) and embryonic floor (54 E / 0.84) block size=0.48 sexual dwarf pair while size=1.0 reproduces
    repro_target = float(world.world_cfg.reproduction_food_need)
    d1 = _make_blob(world, 10, 1000.0, 1000.0, Genes(size=0.48, hue=10.0), energy=46.0)
    d2 = _make_blob(world, 11, 1040.0, 1000.0, Genes(size=0.48, hue=10.0), energy=46.0)
    _zero_brain(d1)
    _zero_brain(d2)
    d1.food_today = 0.65 * repro_target
    d2.food_today = 0.45
    world.blobs = [d1, d2]
    world._blobs_by_id = {10: d1, 11: d2}
    world._sync_static_blob_kin_arrays(world.blobs)
    sp = world._compute_spatial_perception(world.blobs)
    obs, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.5, repro_target, 1
    )
    assert float(obs[0, 8]) == pytest.approx(1.0, abs=1e-4)

    d1.food_today = 0.45
    d2.food_today = 0.45
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_sexual_births_all_time == 0
    assert world.total_clonal_births_all_time == 0

    # Even with ample food, 53 E (< 54 E) is blocked; with ample energy, 0.60 food (< 0.62*2*0.55=0.682) is blocked
    d1.energy, d2.energy = 53.0, 53.0
    d1.food_today, d2.food_today = 0.90, 0.90
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert world.total_sexual_births_all_time == 0

    d1.energy, d2.energy = 56.0, 56.0
    d1.food_today, d2.food_today = 0.60, 0.60
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert world.total_sexual_births_all_time == 0

    # size=1.0 sexual pair at 70 E / 1.30 food reproduces cleanly
    s1 = _make_blob(world, 20, 1500.0, 1500.0, Genes(size=1.0, hue=10.0), energy=70.0)
    s2 = _make_blob(world, 21, 1540.0, 1500.0, Genes(size=1.0, hue=10.0), energy=70.0)
    _zero_brain(s1)
    _zero_brain(s2)
    s1.food_today = 1.30
    s2.food_today = 1.30
    world.blobs = [s1, s2]
    world._blobs_by_id = {20: s1, 21: s2}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_sexual_births_all_time == 1
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6


def test_iter4_lever3_mycelial_aggregation_and_retention_sprouts_fungi() -> None:
    """Lever 3: mycelial aggregation concentrates sub-threshold detritus (0.38 -> >0.72), retains >90%, sprouts fungi."""
    # A. Direct conservative kernel verification
    det = np.full((6, 6), 0.38, dtype=np.float64)
    moist = np.full((6, 6), 0.40, dtype=np.float32)
    swamp = np.zeros((6, 6), dtype=np.uint8)
    k_cap = np.full((6, 6), 8.0, dtype=np.float32)
    delta_buf = np.zeros((6, 6), dtype=np.float64)

    # Flat uniform grid has identically zero flux
    step_mycelial_aggregation_numba(det, moist, swamp, k_cap, delta_buf, 0.045)
    assert float(np.max(np.abs(delta_buf))) == 0.0
    assert float(np.sum(det)) == pytest.approx(36 * 0.38, abs=1e-12)

    # Single swamp sink concentrates sub-threshold detritus with exact mass conservation
    swamp[2, 2] = 1
    init_sum = float(np.sum(det))
    for _ in range(100):
        step_mycelial_aggregation_numba(det, moist, swamp, k_cap, delta_buf, 0.045)
        assert float(np.sum(delta_buf)) == pytest.approx(0.0, abs=1e-12)
        assert float(np.min(det)) >= 0.0
    assert float(np.sum(det)) == pytest.approx(init_sum, abs=1e-9)
    assert float(det[2, 2]) > 0.72

    # B. SoilGrid integration: p_fungus_max=0.032 retains >90%, concentrates & sprouts fungi with 0.0 drift,
    #    while p_fungus_max=0.0 preserves legacy 0.0004 abiotic decay.
    g_active = SoilGrid(
        world_width=1000.0,
        world_height=1000.0,
        tile_size=100.0,
        p_sprout_max=0.035,
        p_fungus_max=0.032,
        fungus_energy=0.70,
        humus_mineralization=0.0,
        lambda_loss=0.0,
        seed=4303,
    )
    g_legacy = SoilGrid(
        world_width=1000.0,
        world_height=1000.0,
        tile_size=100.0,
        p_sprout_max=0.035,
        p_fungus_max=0.0,
        fungus_energy=0.70,
        humus_mineralization=0.0,
        lambda_loss=0.0,
        seed=4303,
    )
    for g in (g_active, g_legacy):
        g.nutrients.fill(0.0)
        g.humus.fill(0.0)
        g.detritus.fill(0.38)
        g.swamp_mask[5, 5] = 1

    init_det = float(np.sum(g_active.detritus))
    init_e = g_active.total_energy()
    fungi_active_total = 0
    for _ in range(200):
        sp_a = g_active.step(I_sun_base=0.0, time_of_day=0.0, season_mult=1.0, is_night=True, max_fruits_per_tile=2)
        sp_l = g_legacy.step(I_sun_base=0.0, time_of_day=0.0, season_mult=1.0, is_night=True, max_fruits_per_tile=2)
        assert sp_a == []
        assert sp_l == []
        fungi_active_total += len(g_active.last_fungus_coords)
        assert len(g_legacy.last_fungus_coords) == 0

    assert fungi_active_total > 0
    det_active = float(np.sum(g_active.detritus))
    hum_active = float(np.sum(g_active.humus))
    retained_against_leak = 1.0 - (hum_active / init_det)
    assert retained_against_leak > 0.98
    assert (det_active + fungi_active_total * g_active.fungus_energy) / init_det > 0.98

    expected_e = init_e - fungi_active_total * g_active.fungus_energy * ENERGY_PER_FOOD - g_active.cumulative_soil_loss * ENERGY_PER_FOOD
    assert g_active.total_energy() == pytest.approx(expected_e, abs=1e-6)

    g_legacy.flush_slow_pdes(fungi_active=False)
    hum_legacy = float(np.sum(g_legacy.humus))
    expected_legacy_hum = init_det * (1.0 - (1.0 - 0.0004) ** 200)
    assert hum_legacy == pytest.approx(expected_legacy_hum, rel=1e-4)
    assert hum_legacy > hum_active * 5.0
    assert float(np.max(g_legacy.detritus)) < 0.40

    # Pure aggregation + retention check with negligible sprout override keeps >99% raw detritus intact
    g_retain = SoilGrid(
        world_width=1000.0,
        world_height=1000.0,
        tile_size=100.0,
        p_sprout_max=0.035,
        p_fungus_max=0.032,
        fungus_energy=0.70,
        humus_mineralization=0.0,
        lambda_loss=0.0,
        seed=4303,
    )
    g_retain.nutrients.fill(0.0)
    g_retain.humus.fill(0.0)
    g_retain.detritus.fill(0.38)
    g_retain.swamp_mask[5, 5] = 1
    for _ in range(200):
        g_retain.step(
            I_sun_base=0.0,
            time_of_day=0.0,
            season_mult=1.0,
            is_night=True,
            p_fungus_override=1e-12,
        )
    assert float(np.sum(g_retain.detritus)) / init_det > 0.99
    assert float(np.max(g_retain.detritus)) > 0.72


def test_iter4_lever4_nfds_pioneer_budding_carnivore_bridge_and_bias_unfreeze() -> None:
    """Lever 4: NFDS pioneer budding (<12%), carnivore 0.42/53E/kin=0.25 bridge & Step-9 shaping, bias unfreeze."""
    cfg = WorldConfig(
        width=8000.0,
        height=6000.0,
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        repro_cooldown_ticks=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=True),
        prefs=TrainingPreferences(learning_rate=0.0, mutation_rate=0.0, mutation_strength=0.0),
        seed=4404,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()

    # A. NFDS pioneer clonal budding: 1 rare scavenger among 24 majority herbivores (1/25 = 4% < 12%)
    scav_genes = Genes(size=1.0, hue=18.0, enz_flora=0.25, enz_carrion=0.50, enz_fungus=0.25)
    herb_genes = Genes(size=1.0, hue=120.0, enz_flora=0.70, enz_carrion=0.15, enz_fungus=0.15)
    assert scav_genes.guild_name() == "scavenger"
    assert herb_genes.guild_name() == "herbivore"

    blobs_nfds: list[Blob] = []
    for idx in range(25):
        row, col = divmod(idx, 5)
        bx = 1000.0 + col * 300.0
        by = 1000.0 + row * 300.0
        g = scav_genes if idx == 0 else herb_genes
        b = _make_blob(world, idx + 1, bx, by, g, energy=70.0)
        _zero_brain(b)
        b.food_today = 1.35
        blobs_nfds.append(b)
    rare_scav = blobs_nfds[0]

    world.blobs = blobs_nfds
    world._blobs_by_id = {b.id: b for b in blobs_nfds}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)

    assert world.total_clonal_births_all_time == 1
    assert world.total_sexual_births_all_time == 0
    children = [b for b in world.blobs if b.generation == 2]
    assert len(children) == 1
    assert children[0].parent_id == rare_scav.id
    assert rare_scav.repro_cooldown == world._scaled_cooldown(50, 25)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # B. Carnivore cold-start bridge: enz_carrion=0.42, energy=53 E (e_after_strike=49.5>48), kinship~0.25
    carn_g = Genes(size=1.0, hue=0.0, enz_flora=0.38, enz_carrion=0.42, enz_fungus=0.20, drive_energy=1.0, drive_social=0.0)
    prey_g = Genes(size=1.0, hue=15.0, enz_flora=0.60, enz_carrion=0.20, enz_fungus=0.20, drive_energy=1.0, drive_social=0.0)
    kin_val = carn_g.kinship_with(prey_g)
    assert 0.20 <= kin_val <= 0.30

    pred = _make_blob(world, 100, 1000.0, 1000.0, carn_g, energy=53.0)
    prey = _make_blob(world, 101, 1014.0, 1000.0, prey_g, energy=50.0)
    _zero_brain(pred)
    _zero_brain(prey)
    world.blobs = [pred, prey]
    world._blobs_by_id = {100: pred, 101: prey}
    world._sync_static_blob_kin_arrays(world.blobs)
    world._step_voluntary_e[:2].fill(0.0)
    world._kin_disgust_pain[:2].fill(0.0)
    _reset_ledger(world)

    actions = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions[0, 4] = 0.95
    world._process_emergent_interactions(
        world.blobs,
        actions,
        np.array([1, 0], dtype=np.int32),
        np.array([14.0, 14.0], dtype=np.float32),
        1.0,
    )
    assert pred.food_today > 0.0
    assert float(world._kin_disgust_pain[0]) == 0.0
    assert float(world._step_voluntary_e[0]) > 0.0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # Step-9 pursuit shaping: enz_carrion=0.42, peer within vision (45 px), kinship~0.25 < 0.30
    def _pursuit_reward(heading: float, target_genes: Genes) -> float:
        world.rng = np.random.default_rng(44040)
        p = _make_blob(world, 200, 2000.0, 2000.0, carn_g, heading=heading, energy=60.0)
        q = _make_blob(world, 201, 2045.0, 2000.0, target_genes, heading=0.0, energy=60.0)
        _zero_brain(p)
        _zero_brain(q)
        p.brain.biases[-1][0] = 3.0
        p.brain.biases[-1][2] = -5.0
        p.brain.biases[-1][11] = -3.0
        world.blobs = [p, q]
        world._blobs_by_id = {200: p, 201: q}
        world._sync_static_blob_kin_arrays(world.blobs)
        _reset_ledger(world)
        world.step(1)
        return float(p.last_reward)

    r_toward = _pursuit_reward(0.0, prey_g)
    r_away = _pursuit_reward(math.pi, prey_g)
    r_kin_toward = _pursuit_reward(0.0, carn_g)
    r_kin_away = _pursuit_reward(math.pi, carn_g)
    assert (r_toward - r_away) > 0.04
    assert abs(r_kin_toward - r_kin_away) < 1e-4

    # C. Trophic guild jump unfreezes negative parental motor biases when mutation_rate & strength > 0
    world.prefs.mutation_rate = 1.0
    world.prefs.mutation_strength = 0.14
    boundary_herb = Genes(size=1.0, enz_flora=0.51, enz_carrion=0.47, enz_fungus=0.02)
    assert boundary_herb.guild_name() == "herbivore"
    p_mut = _make_blob(world, 300, 2500.0, 2500.0, boundary_herb, energy=95.0)
    _zero_brain(p_mut)
    for ch in (4, 5, 7, 10, 11):
        p_mut.brain.biases[-1][ch] = -2.4
        p_mut.brain.innate_biases[-1][ch] = -2.4

    repro_target = float(world.world_cfg.reproduction_food_need)
    same_guild_children: list[Blob] = []
    shifted_guild_children: list[Blob] = []
    for _ in range(80):
        p_mut.energy = 95.0
        p_mut.food_today = repro_target
        p_mut.repro_cooldown = 0
        world.blobs = [p_mut]
        world._blobs_by_id = {300: p_mut}
        world._sync_static_blob_kin_arrays(world.blobs)
        babies = world._process_reproduction(
            world.blobs,
            np.array([-1], dtype=np.int32),
            np.array([9999.0], dtype=np.float32),
            repro_target,
            None,
        )
        if babies:
            c = babies[0]
            if c.genes.guild_name() == "herbivore":
                same_guild_children.append(c)
            else:
                shifted_guild_children.append(c)
        if len(same_guild_children) >= 3 and len(shifted_guild_children) >= 3:
            break

    assert len(same_guild_children) >= 1
    assert len(shifted_guild_children) >= 1
    for c_same in same_guild_children:
        assert float(c_same.brain.biases[-1][10]) < -1.8
    for c_shift in shifted_guild_children:
        assert float(c_shift.brain.biases[-1][10]) > -1.4
        assert float(c_shift.brain.biases[-1][4]) > -1.6
        assert float(c_shift.brain.innate_biases[-1][10]) > -1.4


def test_iter4_lever5_lethal_unsheltered_disturbance_and_detritus_succession() -> None:
    """Lever 5: severity=0.90 kills weak unsheltered 22E blob (carcass + deaths_disturbance), spares sheltered twin, deposits detritus."""
    cfg = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=4505,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world.obstacles.clear()
    world._add_obstacle(
        "rock",
        1000.0,
        1000.0,
        1020.0,
        1000.0,
        radius=16.0,
        gate_kind="nest",
        hp=100.0,
        stored_energy=14.0,
    )
    world._rebuild_obstacle_arrays()

    sheltered = _make_blob(world, 1, 1055.0, 1000.0, Genes(size=1.0), energy=22.0)
    unsheltered = _make_blob(world, 2, 1250.0, 1000.0, Genes(size=1.0), energy=22.0)
    world.blobs = [sheltered, unsheltered]
    world._blobs_by_id = {1: sheltered, 2: unsheltered}
    world._sync_static_blob_kin_arrays(world.blobs)

    world.soil.nutrients.fill(2.0)
    world.soil.detritus.fill(0.0)
    world.foods = [
        FoodItem(id=1, x=1260.0, y=1000.0, nutrition=1.0, kind="fruit"),
        FoodItem(id=2, x=1270.0, y=1000.0, nutrition=0.5, kind="sprout"),
    ]
    world._sync_food_arrays()
    world.telemetry.reset(world)
    _reset_ledger(world)

    nutr_pre = float(np.sum(world.soil.nutrients))
    det_pre = float(np.sum(world.soil.detritus))

    world._apply_ecosystem_disturbance(cx=1000.0, cy=1000.0, radius=400.0, severity=0.90)

    assert unsheltered.alive is False
    assert sheltered.alive is True
    assert sheltered.energy > 14.0
    assert world.telemetry.daily_counters["deaths_disturbance"] >= 1
    carcasses = [f for f in world.foods if f.kind == "carcass"]
    assert len(carcasses) >= 1
    assert float(np.sum(world.soil.nutrients)) < nutr_pre
    assert float(np.sum(world.soil.detritus)) > det_pre
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_iter4_lever6_sigma_mut_floor_and_oee_lag_novelty_unmasked() -> None:
    """Lever 6: sigma_mut stays >=0.022 over 250 steps and OEEMonitor detects >0.03 novelty despite Day 1-5 milestones."""
    # A. Preserved Genes defaults + sigma_mut floor across 250 mutation steps
    assert Genes(sigma_mut=0.015).sigma_mut == pytest.approx(0.015, abs=1e-9)
    assert Genes().basal_energy_cost() == pytest.approx(0.06, abs=1e-9)

    rng = np.random.default_rng(4606)
    for bs in (1.0, 1.35):
        g = Genes(sigma_mut=0.015)
        for _ in range(250):
            g = g.mutate(rng, mutation_rate=1.0, mutation_strength=0.14, bounds_scale=bs)
            assert g.sigma_mut >= 0.022

    # B. OEEMonitor seeded with broad Day 1-5 milestones detects novelty_rel > 0.03 during late-epoch shift
    net_cfg = NetworkConfig(depth=2, width=16, recurrent_dim=4)
    mon = OEEMonitor(seed=17, sample_size=40, alarm_window_days=8, alarm_novelty_eps=0.02)
    b_rng = np.random.default_rng(4607)
    base_brain = BlobBrain(net_cfg, rng=b_rng)
    base_w = [w.copy() for w in base_brain.weights]
    base_b = [b.copy() for b in base_brain.biases]

    broad_specs = [
        {"enz_flora": 0.88, "enz_carrion": 0.06, "enz_fungus": 0.06, "speed": 1.6, "size": 1.5, "sense": 1.6},
        {"enz_flora": 0.06, "enz_carrion": 0.88, "enz_fungus": 0.06, "speed": 0.6, "size": 0.7, "sense": 0.6},
        {"enz_flora": 0.06, "enz_carrion": 0.06, "enz_fungus": 0.88, "speed": 1.2, "size": 1.1, "drive_social": 1.8},
        {"enz_flora": 0.42, "enz_carrion": 0.29, "enz_fungus": 0.29, "drive_energy": 2.4, "plasticity_lr": 2.3},
    ]

    def _make_pop_blob(idx: int, weights: list[np.ndarray], biases: list[np.ndarray], genes: Genes) -> Blob:
        br = BlobBrain(
            net_cfg,
            weights=[w.copy() for w in weights],
            biases=[bi.copy() for bi in biases],
            _copy_arrays=False,
        )
        b = Blob(idx, 100.0, 100.0, br, genes)
        b.age_days = 5
        return b

    # Days 1..5: broad multi-guild population stored permanently in _milestones
    for day in range(1, 6):
        pop = []
        for i in range(40):
            spec = broad_specs[i % 4]
            w_arr = [w + 0.35 * b_rng.standard_normal(w.shape).astype(np.float32) for w in base_w]
            b_arr = [bi + 0.25 * b_rng.standard_normal(bi.shape).astype(np.float32) for bi in base_b]
            pop.append(_make_pop_blob(i, w_arr, b_arr, Genes(**spec)))
        mon.observe(SimpleNamespace(day_number=day, blobs=pop))

    # Days 6..52: stationary tight unimodal cluster so Day 1-5 entries roll out of _lag_archive
    tight_w = [w.copy() for w in base_w]
    tight_b = [bi.copy() for bi in base_b]
    for day in range(6, 53):
        pop = []
        for i in range(40):
            w_arr = [w + 0.005 * b_rng.standard_normal(w.shape).astype(np.float32) for w in tight_w]
            g = Genes(speed=0.80, sense=0.85, size=0.80, enz_flora=0.82, enz_carrion=0.09, enz_fungus=0.09)
            pop.append(_make_pop_blob(i, w_arr, tight_b, g))
        rec_stat = mon.observe(SimpleNamespace(day_number=day, blobs=pop))

    assert mon._milestone_days is not None and int(mon._milestone_days.min()) <= 5
    assert rec_stat["novelty_rel"] < 0.03

    # Days 53..62 (10 days): tight unimodal cluster shifts steadily in trait & policy space
    shift_recs = []
    for step_d in range(1, 11):
        day = 52 + step_d
        alpha = step_d / 10.0
        pop = []
        for i in range(40):
            w_arr = [
                w + np.float32(0.45 * alpha) + 0.005 * b_rng.standard_normal(w.shape).astype(np.float32)
                for w in tight_w
            ]
            b_arr = [bi + np.float32(0.35 * alpha) for bi in tight_b]
            g = Genes(
                speed=round(0.80 + 0.70 * alpha, 3),
                sense=round(0.85 + 0.55 * alpha, 3),
                size=round(0.80 + 0.55 * alpha, 3),
                enz_flora=0.82,
                enz_carrion=0.09,
                enz_fungus=0.09,
            )
            pop.append(_make_pop_blob(i, w_arr, b_arr, g))
        shift_recs.append(mon.observe(SimpleNamespace(day_number=day, blobs=pop)))

    assert shift_recs[-1]["novelty_rel"] > 0.03


def test_iter4_multiday_closed_coexistence_soak() -> None:
    """10-day closed simulation (ticks_per_day=120): |drift_error|<1e-4, non-negative pools, carcasses/fungi, multi-guild."""
    cfg = WorldConfig(
        initial_blobs=80,
        ticks_per_day=120,
        daily_food_spawn=280,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=24, recurrent_dim=4, baldwin_plasticity=True),
        seed=4707,
    )
    world.telemetry.persist_to_disk = False

    max_carcasses = 0
    max_fungi = 0
    for _day in range(10):
        world.advance_ticks(120)
        n_carc = sum(1 for f in world.foods if f.kind == "carcass")
        n_fung = sum(1 for f in world.foods if f.kind == "fungus")
        if n_carc > max_carcasses:
            max_carcasses = n_carc
        if n_fung > max_fungi:
            max_fungi = n_fung

    assert world.day_number == 11
    ledger = world.get_energy_ledger()
    assert abs(ledger["drift_error"]) < 1e-4

    assert (world.soil.nutrients >= 0.0).all()
    assert (world.soil.detritus >= 0.0).all()
    assert (world.soil.humus >= 0.0).all()
    assert all(b.energy >= 0.0 for b in world.blobs)
    assert all(f.nutrition >= 0.0 for f in world.foods)

    assert max_carcasses >= 1
    assert max_fungi >= 1
    assert sum(1 for f in world.foods if f.kind == "carcass") >= 1
    assert sum(1 for f in world.foods if f.kind == "fungus") >= 1

    living_guilds = {b.genes.guild_name() for b in world.blobs if b.alive}
    assert len(living_guilds) >= 3
