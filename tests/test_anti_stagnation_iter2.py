"""Targeted verification tests for Anti-Stagnation Iteration 2 across all 6 ecological, genetic, spatial, and RL levers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from blob_sim.config import NetworkConfig, TrainingPreferences, WorldConfig
from blob_sim.entities import Blob, FoodItem, Genes
from blob_sim.neural import OUTPUT_DIM, BatchedBrainPool, BlobBrain
from blob_sim.soil import ENERGY_PER_FOOD, SoilGrid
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
) -> Blob:
    brain = BlobBrain(world.net_cfg, rng=world.rng)
    b = Blob(blob_id=blob_id, x=x, y=y, brain=brain, genes=genes)
    b.heading = heading
    b.energy = energy
    b.food_today = 0.0
    b.surplus_food = 0.0
    return b


def test_lever1_config_defaults_humus_mineralization_fungus_600_and_sprout_gradient() -> None:
    """Lever 1: config defaults, active humus->nutrient acceleration (1:1), fungus@600 ticks, and unripe sprout gradient."""
    cfg_default = WorldConfig()
    assert cfg_default.num_rock_formations == 32
    assert cfg_default.num_swamps == 14
    assert cfg_default.speciation_kinship_min == pytest.approx(0.22)
    assert cfg_default.soil_abiotic_detritus_decay == pytest.approx(0.0004)
    assert cfg_default.repro_cooldown_ticks == 0

    # SoilGrid defaults & legacy __setstate__ fallbacks
    grid_def = SoilGrid(world_width=400.0, world_height=400.0, tile_size=100.0, seed=7)
    assert grid_def.abiotic_detritus_decay == pytest.approx(0.0004)
    assert grid_def.humus_mineralization == pytest.approx(0.065)

    legacy_state = dict(grid_def.__dict__)
    legacy_state.pop("abiotic_detritus_decay", None)
    legacy_state.pop("humus_mineralization", None)
    restored = SoilGrid.__new__(SoilGrid)
    restored.__setstate__(legacy_state)
    assert restored.abiotic_detritus_decay == pytest.approx(0.0004)
    assert restored.humus_mineralization == pytest.approx(0.065)

    # Active humus mineralization (1.45x inside step) vs 0.0 guard under exact 1:1 conservation
    g_active = SoilGrid(
        world_width=400.0,
        world_height=400.0,
        tile_size=100.0,
        p_sprout_max=0.0,
        p_fungus_max=0.0,
        lambda_loss=0.0,
        diffusion_rate=0.0,
        abiotic_detritus_decay=0.0,
        humus_mineralization=0.065,
        seed=11,
    )
    g_zero = SoilGrid(
        world_width=400.0,
        world_height=400.0,
        tile_size=100.0,
        p_sprout_max=0.0,
        p_fungus_max=0.0,
        lambda_loss=0.0,
        diffusion_rate=0.0,
        abiotic_detritus_decay=0.0,
        humus_mineralization=0.0,
        seed=11,
    )
    for g in (g_active, g_zero):
        g.K.fill(10.0)
        g.nutrients.fill(1.0)
        g.humus.fill(2.0)
        g.detritus.fill(0.0)

    e_init = g_active.total_energy()
    hum_init = float(np.sum(g_active.humus))
    g_active.step(I_sun_base=0.0, season_mult=1.0, time_of_day=0.5, is_night=False)
    g_zero.step(I_sun_base=0.0, season_mult=1.0, time_of_day=0.5, is_night=False)

    assert g_zero.last_tick_mineralized == 0.0
    assert float(np.sum(g_zero.nutrients)) == pytest.approx(16.0, abs=1e-9)
    assert g_active.last_tick_mineralized == pytest.approx(hum_init * (0.065 * 1.45), rel=1e-6)
    assert float(np.sum(g_active.humus)) == pytest.approx(hum_init - g_active.last_tick_mineralized, abs=1e-6)
    assert g_active.total_energy() == pytest.approx(e_init, abs=1e-6)

    # Explicit faster abiotic detritus decay (0.0012 vs 0.0004) accelerates detritus->humus 1:1
    g_fast_det = SoilGrid(
        world_width=400.0,
        world_height=400.0,
        tile_size=100.0,
        p_sprout_max=0.0,
        p_fungus_max=0.0,
        lambda_loss=0.0,
        diffusion_rate=0.0,
        abiotic_detritus_decay=0.0012,
        humus_mineralization=0.0,
        seed=11,
    )
    g_slow_det = SoilGrid(
        world_width=400.0,
        world_height=400.0,
        tile_size=100.0,
        p_sprout_max=0.0,
        p_fungus_max=0.0,
        lambda_loss=0.0,
        diffusion_rate=0.0,
        abiotic_detritus_decay=0.0004,
        humus_mineralization=0.0,
        seed=11,
    )
    g_fast_det.detritus.fill(2.0)
    g_slow_det.detritus.fill(2.0)
    for _ in range(100):
        g_fast_det.step(I_sun_base=0.0, season_mult=1.0, time_of_day=0.5, is_night=False)
        g_slow_det.step(I_sun_base=0.0, season_mult=1.0, time_of_day=0.5, is_night=False)
    assert float(np.sum(g_fast_det.humus)) > float(np.sum(g_slow_det.humus)) * 2.5

    # Fungus -> humus turnover at age 600 ticks and unripe sprout gradient (0.25 -> 0.60 -> 0.75)
    cfg = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
    )
    world = SimulationWorld(world_cfg=cfg, seed=21)
    world.telemetry.persist_to_disk = False
    world.foods.clear()

    fung = FoodItem(id=1, x=250.0, y=250.0, nutrition=0.70, kind="fungus", age_ticks=598)
    world.foods = [fung]
    world._sync_food_arrays()
    _reset_ledger(world)
    hum_pre = float(np.sum(world.soil.humus))
    world._step_food_lifecycle(1)
    assert fung in world.foods
    assert fung.age_ticks == 599
    world._step_food_lifecycle(1)
    assert fung not in world.foods
    assert float(np.sum(world.soil.humus)) - hum_pre == pytest.approx(0.70, abs=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    herb = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, size=1.0)
    base_dig = herb.digestibility("sprout")
    assert base_dig >= 0.24
    expected_factors = {0.25: 0.28, 0.60: 0.784, 0.75: 1.0}
    for idx, (nutr_val, exp_fac) in enumerate(expected_factors.items(), start=1):
        b = _make_blob(world, idx, 800.0, 800.0, genes=herb, energy=35.0)
        sp = FoodItem(id=10 + idx, x=801.0, y=800.0, nutrition=nutr_val, kind="sprout")
        world.blobs = [b]
        world._register_blob(b)
        world.foods = [sp]
        world._sync_static_blob_kin_arrays(world.blobs)
        world._sync_food_arrays()
        _reset_ledger(world)

        org_pre = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))
        world._compute_spatial_perception(world.blobs)
        world._process_foraging(world.blobs, dt_scale=1.0)
        assert len(world.foods) == 0, f"Unripe/ripe sprout nutr={nutr_val} must be grazed without false disgust"
        exp_gain = nutr_val * ENERGY_PER_FOOD * base_dig * exp_fac
        assert (b.energy - 35.0) == pytest.approx(exp_gain, abs=1e-4)
        exp_waste = nutr_val - (exp_gain / ENERGY_PER_FOOD)
        org_post = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))
        assert (org_post - org_pre) == pytest.approx(exp_waste, abs=1e-5)
        assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6


def test_lever2_near_field_jaw_contact_warning_and_25px_disgust_preservation() -> None:
    """Lever 2: <=22 px (d2<=484) blocks masking by distant food with negative out_dig; >22 px preserves 25 px suppression."""
    cfg = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
    )
    world = SimulationWorld(world_cfg=cfg, seed=33)
    world.telemetry.persist_to_disk = False
    herb_genes = Genes(enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08, sense=1.2)
    herb = _make_blob(world, 1, 1000.0, 1000.0, genes=herb_genes, heading=0.0)
    world.blobs = [herb]
    world._register_blob(herb)
    world._sync_static_blob_kin_arrays(world.blobs)

    def _sense(foods: list[FoodItem]) -> tuple[np.ndarray, np.ndarray]:
        world.foods = foods
        world._sync_food_arrays()
        f_vecs, p_vecs, min_idxs, _min_ds, soil_dx, soil_dy, soil_sat, feelers = world._compute_spatial_perception(
            world.blobs
        )
        obs, _ = world._prepare_step_observations(
            world.blobs,
            f_vecs,
            p_vecs,
            min_idxs,
            soil_dx,
            soil_dy,
            soil_sat,
            feelers,
            world.time_of_day,
            world.world_cfg.reproduction_food_need,
            1,
        )
        return f_vecs, obs

    # 1. At 22 px boundary (d2 == 484.0), indigestible fungus is NOT masked by far fruit (-x) and warns on ch 21
    far_fruit = FoodItem(id=1, x=910.0, y=1000.0, nutrition=1.0, kind="fruit")
    jaw_fungus = FoodItem(id=2, x=1022.0, y=1000.0, nutrition=1.0, kind="fungus")
    f_jaw, obs_jaw = _sense([jaw_fungus, far_fruit])
    assert float(f_jaw[0, 0]) > 0.5
    assert float(obs_jaw[0, 21]) < -0.39

    # 2. At 25 px (d2 == 625.0 > 484.0), disgust suppression lets far fruit win
    far_fungus = FoodItem(id=3, x=1025.0, y=1000.0, nutrition=1.0, kind="fungus")
    f_supp, obs_supp = _sense([far_fungus, far_fruit])
    assert float(f_supp[0, 0]) < -0.5
    assert float(obs_supp[0, 21]) > 0.5

    # 3. Near-field unripe sprout (10 px <= 22 px) triggers negative ch 21 warning even with distant ripe fruit
    jaw_unripe = FoodItem(id=4, x=1010.0, y=1000.0, nutrition=0.25, kind="sprout")
    f_unripe, obs_unripe = _sense([jaw_unripe, far_fruit])
    assert float(f_unripe[0, 0]) > 0.5
    assert float(obs_unripe[0, 21]) < -0.39

    # 4. Exact 0 px overlap still sets prox == 1.0 and outputs negative ch 21 warning
    overlap_unripe = FoodItem(id=5, x=1000.0, y=1000.0, nutrition=0.25, kind="sprout")
    f_ov, obs_ov = _sense([overlap_unripe])
    assert float(f_ov[0, 2]) == pytest.approx(1.0, abs=1e-5)
    assert float(obs_ov[0, 21]) < -0.39

    # 5. Sprout nutrition=0.60 keeps full salience at mid-range (60 px)
    ripe_60 = FoodItem(id=6, x=1060.0, y=1000.0, nutrition=0.60, kind="sprout")
    f_sp60, obs_sp60 = _sense([ripe_60])
    assert float(f_sp60[0, 0]) > 0.5
    assert float(obs_sp60[0, 21]) > 0.5


def test_lever3_thermoregulation_clr_repro_restraint_and_senescence() -> None:
    """Lever 3: Kleiber basal + thermo_pen for size<0.94, CLR trophic escape, clonal restraint + cooldown, and senescence basal/logging."""
    # A. Small-body thermoregulation penalty (0 for size in [0.94, 1.25], > 0 for size < 0.94)
    g1 = Genes(size=1.0, speed=1.0, sense=1.0, metabolism=1.0)
    assert g1.basal_energy_cost() == pytest.approx(0.06, abs=1e-9)

    g_thresh = Genes(size=0.94, speed=1.0, sense=1.0, metabolism=1.0)
    expected_thresh = 0.048 * (0.94 ** 0.75) + 0.012
    assert g_thresh.basal_energy_cost() == pytest.approx(expected_thresh, abs=1e-9)

    g_small = Genes(size=0.50, speed=1.0, sense=1.0, metabolism=0.75)
    eff_small = 0.85 + 0.15 * 0.75
    base_small = (0.048 * (0.50 ** 0.75) + 0.012) * eff_small
    thermo_pen = 0.050 * (((0.94 - 0.50) / 0.94) ** 2) * eff_small
    assert g_small.basal_energy_cost() == pytest.approx(base_small + thermo_pen, abs=1e-9)
    assert g_small.basal_energy_cost() > base_small

    # B. Rare CLR trophic shift jump (0.12*rate, N(0, 1.05)) enables specialist escape while preserving simplex invariants
    spec = Genes(enz_flora=0.92, enz_carrion=0.04, enz_fungus=0.04)
    rng = np.random.default_rng(2029)
    escaped = 0
    for _ in range(3000):
        child = spec.mutate(rng, mutation_rate=1.0, mutation_strength=0.14)
        assert child.enz_flora + child.enz_carrion + child.enz_fungus == pytest.approx(1.0, abs=1e-3)
        assert min(child.enz_flora, child.enz_carrion, child.enz_fungus) >= 0.02
        if max(child.enz_carrion, child.enz_fungus) > 0.20:
            escaped += 1
    assert escaped >= 3

    # C. Explicit repro_cooldown_ticks=120 & clonal restraint (max(58, 0.82*max_E), 0.86*repro_target)
    cfg_cd = WorldConfig(
        initial_blobs=2,
        ticks_per_day=600,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        repro_cooldown_ticks=120,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(
        world_cfg=cfg_cd,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=44,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()
    repro_target = world.world_cfg.reproduction_food_need

    p0, p1 = world.blobs[0], world.blobs[1]
    for p in (p0, p1):
        _zero_brain(p)
        p.genes = Genes(size=0.40)  # max_E = 20 + 80*0.40 = 52.0; 0.892*max_E < 72.0 floor
    p0.x, p0.y = 1000.0, 1000.0
    p1.x, p1.y = 3000.0, 3000.0

    # Isolated dwarf at 57.8 E (< 72.0 clonal floor) must NOT bud clonally
    p0.energy = 57.8
    p0.food_today = repro_target * 0.999
    p1.energy = 50.0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_clonal_births_all_time == 0

    # Isolated standard blob at 0.78*max_E & 0.82*repro_target (< 0.892 / 0.995) also blocked
    p0.genes = Genes(size=1.0)
    p0.energy = 78.0
    p0.food_today = repro_target * 0.82
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert world.total_clonal_births_all_time == 0

    # Sexual reproduction with diverging partner (0.22 <= kinship < 0.48) succeeds under speciation_kinship_min=0.22
    p0.genes = Genes(size=1.0, hue=0.0)
    p1.genes = Genes(size=1.0, hue=60.0)
    kin_pair = p0.genes.kinship_with(p1.genes)
    assert 0.22 <= kin_pair < 0.48
    p0.x, p0.y = 1000.0, 1000.0
    p1.x, p1.y = 1040.0, 1000.0
    p0.energy = 70.0
    p1.energy = 70.0
    p0.food_today = repro_target * 0.70
    p1.food_today = repro_target * 0.70
    p0.repro_cooldown = 0
    p1.repro_cooldown = 0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_sexual_births_all_time >= 1
    assert p0.repro_cooldown == 120 or p1.repro_cooldown == 120

    # Isolated clonal reproduction at >= 0.892*max_E & >= 0.995*repro_target is blocked by cooldown until 0
    world.blobs = [p0]
    world._blobs_by_id = {p0.id: p0}
    p0.repro_cooldown = 120
    p0.energy = 95.0
    p0.food_today = repro_target
    world._sync_static_blob_kin_arrays(world.blobs)
    births_before = world.total_clonal_births_all_time
    world.step(1)
    assert world.total_clonal_births_all_time == births_before
    p0.repro_cooldown = 0
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert world.total_clonal_births_all_time == births_before + 1
    assert p0.repro_cooldown == max(120, world._scaled_cooldown(140, 70))

    # D. Senescence basal cost scaling (age_days > 60 -> up to 2.5x) & deaths_senescence vs deaths_starvation
    b_prime = _make_blob(world, 9001, 1200.0, 1200.0, Genes(size=1.0), energy=60.0)
    b_sen61 = _make_blob(world, 9002, 1300.0, 1300.0, Genes(size=1.0), energy=60.0)
    b_sen80 = _make_blob(world, 9003, 1400.0, 1400.0, Genes(size=1.0), energy=60.0)
    b_sen200 = _make_blob(world, 9004, 1500.0, 1500.0, Genes(size=1.0), energy=60.0)
    b_prime.age_days = 60
    b_sen61.age_days = 61
    b_sen80.age_days = 80
    b_sen200.age_days = 200
    assert SimulationWorld._effective_basal_cost(b_prime) == pytest.approx(b_prime.basal_cost, abs=1e-9)
    assert SimulationWorld._effective_basal_cost(b_sen61) == pytest.approx(b_sen61.basal_cost * 1.025, abs=1e-9)
    assert SimulationWorld._effective_basal_cost(b_sen80) == pytest.approx(b_sen80.basal_cost * 1.5, abs=1e-9)
    assert SimulationWorld._effective_basal_cost(b_sen200) == pytest.approx(b_sen200.basal_cost * 2.5, abs=1e-9)

    # Crossing day rollover updates _kin_basal_costs from 1.0x (age 60) -> 1.025x (age 61)
    _zero_brain(b_prime)
    world.blobs = [b_prime]
    world._register_blob(b_prime)
    world._sync_static_blob_kin_arrays(world.blobs)
    assert float(world._kin_basal_costs[0]) == pytest.approx(b_prime.basal_cost, abs=1e-6)
    world.tick_in_day = world.world_cfg.ticks_per_day - 1
    _reset_ledger(world)
    world.step(1)
    assert b_prime.age_days == 61
    assert float(world._kin_basal_costs[0]) == pytest.approx(b_prime.basal_cost * 1.025, abs=1e-6)

    # Starvation logging: young -> deaths_starvation, old -> deaths_senescence, predation -> deaths_predation
    b_young_die = _make_blob(world, 9010, 1600.0, 1600.0, Genes(size=1.0), energy=0.0)
    b_old_die = _make_blob(world, 9011, 1700.0, 1700.0, Genes(size=1.0), energy=0.0)
    b_old_pred = _make_blob(world, 9012, 1800.0, 1800.0, Genes(size=1.0), energy=0.0)
    b_young_die.age_days = 25
    b_old_die.age_days = 65
    b_old_pred.age_days = 65
    b_old_pred._killed_by_predation = True
    world.blobs = [b_young_die, b_old_die, b_old_pred]
    world._blobs_by_id = {b.id: b for b in world.blobs}
    for b in world.blobs:
        world._register_blob(b)
    world._sync_static_blob_kin_arrays(world.blobs)
    world.telemetry.reset(world)
    _reset_ledger(world)

    world._check_starvation(world.blobs)
    assert b_young_die.cause_of_death == "verhungert (Energie leer)"
    assert b_old_die.cause_of_death == "senescence (Altersschwäche)"
    assert b_old_pred.cause_of_death == "prädation (Biss)"

    snap = world.telemetry.record_daily_snapshot(world)
    inter = snap["interactions"]
    assert inter["deaths_starvation"] == 1
    assert inter["deaths_senescence"] == 1
    assert inter["deaths_predation"] == 1


def test_lever4_predation_bite_ergonomics_and_exact_first_law_conservation() -> None:
    """Lever 4: tuned predation bite (20.0 dmg scale) yields positive net gain for carnivores with exact 1st-Law closure."""
    cfg = WorldConfig(
        initial_blobs=2,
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
        seed=55,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()

    pred, prey = world.blobs[0], world.blobs[1]
    pred.genes = Genes(size=1.1, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06)
    prey.genes = Genes(size=1.0, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06)
    pred.x, pred.y, pred.energy = 1000.0, 1000.0, 60.0
    prey.x, prey.y, prey.energy = 1015.0, 1000.0, 50.0
    pred.interaction_cooldown = 0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    actions = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions[0, 4] = 0.95  # Bite
    min_p_idxs = np.array([1, 0], dtype=np.int32)
    min_p_dists = np.array([15.0, 15.0], dtype=np.float32)

    e_pre = world.get_system_energy()
    world._process_emergent_interactions(world.blobs, actions, min_p_idxs, min_p_dists, 1.0)
    e_post = world.get_system_energy()

    actual_dmg = 50.0 - float(prey.energy)
    assert actual_dmg > 18.0
    assert pred.energy > 60.0  # Net energy positive after 3.5 strike cost
    assert pred.interaction_cooldown > 0
    assert abs((e_pre - e_post) - world.last_tick_dissipation) < 1e-9
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-9


def test_lever5_large_world_topography_fragmentation_vs_small_arena() -> None:
    """Lever 5: >=3000x2500 spawns long ridges & wide swamps for allopatric niches; smaller arenas keep compact geometry."""
    w_large = SimulationWorld(
        world_cfg=WorldConfig(width=8000.0, height=6000.0, initial_blobs=0, daily_food_spawn=0),
        net_cfg=NetworkConfig(depth=1, width=8),
        seed=66,
    )
    w_large.telemetry.persist_to_disk = False
    large_rocks = [ob for ob in w_large.obstacles if ob.kind == "rock"]
    large_swamps = [ob for ob in w_large.obstacles if ob.kind == "swamp"]
    assert len(large_rocks) == 32
    assert len(large_swamps) == 14
    large_rock_lens = [math.hypot(ob.x2 - ob.x1, ob.y2 - ob.y1) for ob in large_rocks]
    assert sum(1 for L in large_rock_lens if L >= 400.0) >= 6
    assert min(ob.radius for ob in large_swamps) >= 60.0

    # Exact threshold check: 3000x2500 -> large ridges; 2999x2500 -> small arena
    w_thresh = SimulationWorld(
        world_cfg=WorldConfig(
            width=3000.0, height=2500.0, initial_blobs=0, daily_food_spawn=0, num_rock_formations=9, num_swamps=3
        ),
        net_cfg=NetworkConfig(depth=1, width=8),
        seed=66,
    )
    w_thresh.telemetry.persist_to_disk = False
    thresh_lens = [math.hypot(ob.x2 - ob.x1, ob.y2 - ob.y1) for ob in w_thresh.obstacles if ob.kind == "rock"]
    assert any(L >= 400.0 for L in thresh_lens)

    w_small = SimulationWorld(
        world_cfg=WorldConfig(
            width=1600.0, height=1200.0, initial_blobs=0, daily_food_spawn=0, num_rock_formations=12, num_swamps=4
        ),
        net_cfg=NetworkConfig(depth=1, width=8),
        seed=66,
    )
    w_small.telemetry.persist_to_disk = False
    small_rocks = [ob for ob in w_small.obstacles if ob.kind == "rock"]
    small_swamps = [ob for ob in w_small.obstacles if ob.kind == "swamp"]
    assert len(small_rocks) == 12
    assert len(small_swamps) == 4
    assert max(math.hypot(ob.x2 - ob.x1, ob.y2 - ob.y1) for ob in small_rocks) < 70.0
    assert max(ob.radius for ob in small_swamps) < 40.0


def test_lever6_rl_approach_shaping_annealing_and_baldwin_germline_decay() -> None:
    """Lever 6: approach_shaping==1.0 on Day 1..15 and anneals to 0.25 floor; germline_keep=1.0 default & 0.02*wd daily."""
    def _measure_approach_shaping(day: int) -> float:
        rewards = []
        for jaw_bias in (2.0, -2.0):
            w = SimulationWorld(
                world_cfg=WorldConfig(
                    width=1200.0,
                    height=800.0,
                    initial_blobs=1,
                    daily_food_spawn=0,
                    soil_p_sprout_max=0.0,
                    num_rock_formations=0,
                    num_swamps=0,
                    climate_variability=0.0,
                    legacy_guild_scaffolding=True,
                ),
                net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
                prefs=TrainingPreferences(learning_rate=0.0),
                seed=77,
            )
            w.telemetry.persist_to_disk = False
            w.day_number = day
            b = w.blobs[0]
            _zero_brain(b)
            b.genes = Genes(
                hue=120.0,
                enz_flora=0.90,
                enz_carrion=0.05,
                enz_fungus=0.05,
                drive_energy=1.0,
                drive_pain=1.0,
                drive_social=0.0,
            )
            b.x, b.y, b.heading, b.energy = 200.0, 400.0, 0.0, 80.0
            b.brain.biases[-1][0] = 2.0
            b.brain.biases[-1][10] = jaw_bias
            w.foods = [FoodItem(id=1, x=260.0, y=400.0, nutrition=1.0, kind="fruit")]
            w._sync_food_arrays()
            w._sync_static_blob_kin_arrays(w.blobs)
            _reset_ledger(w)
            w.step(1)
            rewards.append(float(w._kin_last_rewards[0]))
        return rewards[0] - rewards[1]

    s_d1 = _measure_approach_shaping(1)
    s_d15 = _measure_approach_shaping(15)
    s_d45 = _measure_approach_shaping(45)
    s_d90 = _measure_approach_shaping(90)
    s_d120 = _measure_approach_shaping(120)

    assert s_d1 > 0.08
    assert s_d15 == pytest.approx(s_d1, abs=1e-6)
    assert s_d45 / s_d15 == pytest.approx(0.70, rel=1e-4)
    assert s_d90 / s_d15 == pytest.approx(0.25, rel=1e-4)
    assert s_d120 == pytest.approx(s_d90, abs=1e-6)

    # Baldwin 1-arg decay_baldwin_plastic(plastic_keep) preserves germline bit-exact (default germline_keep=1.0)
    net_cfg = NetworkConfig(baldwin_plasticity=True, depth=2, width=16, recurrent_dim=4)
    single = BlobBrain(net_cfg, rng=np.random.default_rng(101))
    single.weights[0][:8, :] += np.float32(0.35)
    single.biases[0][:4] += np.float32(0.20)
    iw_single_before = [w.copy() for w in single.innate_weights]
    ib_single_before = [b.copy() for b in single.innate_biases]
    for _ in range(10):
        single.decay_baldwin_plastic(0.996)
    for w0, w1 in zip(iw_single_before, single.innate_weights, strict=True):
        assert np.array_equal(w0, w1)
    for b0, b1 in zip(ib_single_before, single.innate_biases, strict=True):
        assert np.array_equal(b0, b1)

    br_pool = BlobBrain(net_cfg, rng=np.random.default_rng(202))
    pool = BatchedBrainPool()
    pool.bind([br_pool])
    pool.W_batch[0][:, :8, :] += np.float32(0.35)
    iw_pool_before = [w[:1].copy() for w in pool._W_innate_cap]
    ib_pool_before = [b[:1].copy() for b in pool._B_innate_cap]
    dev_before = float(np.linalg.norm(pool.W_batch[0] - iw_pool_before[0]))
    for _ in range(10):
        pool.decay_baldwin_plastic(0.996)
    dev_after = float(np.linalg.norm(pool.W_batch[0] - pool._W_innate_cap[0][:1]))
    assert dev_after / dev_before == pytest.approx(0.996 ** 10, rel=1e-4)
    for w0, w1 in zip(iw_pool_before, pool._W_innate_cap, strict=True):
        assert np.array_equal(w0, w1[:1])
    for b0, b1 in zip(ib_pool_before, pool._B_innate_cap, strict=True):
        assert np.array_equal(b0, b1[:1])
    pool.close()

    # World daily Baldwin decay uses 1.0 - 0.18 * wd anti-shielding germline decay
    wd = 0.05
    w_bald = SimulationWorld(
        world_cfg=WorldConfig(
            initial_blobs=2,
            daily_food_spawn=0,
            soil_p_sprout_max=0.0,
            num_rock_formations=0,
            num_swamps=0,
            weight_decay_per_day=wd,
            climate_variability=0.0,
            disturbance_rate_per_day=0.0,
            landscape_wander=0.0,
        ),
        net_cfg=NetworkConfig(baldwin_plasticity=True, depth=2, width=16),
        seed=88,
    )
    w_bald.telemetry.persist_to_disk = False
    w_bald._brain_pool.bind([b.brain for b in w_bald.blobs])
    innate_norm_pre = float(np.linalg.norm(w_bald._brain_pool._W_innate_cap[0][:2]))
    w_bald._step_open_ended_daily()
    innate_norm_post = float(np.linalg.norm(w_bald._brain_pool._W_innate_cap[0][:2]))
    assert innate_norm_post / innate_norm_pre == pytest.approx(1.0 - 0.18 * wd, rel=1e-4)


def test_multiday_anti_stagnation_minisoak_conservation_and_non_negativity() -> None:
    """Run a deterministic 5-day mini-soak verifying <1e-4 drift_error, 3rd-Law non-negativity, and telemetry schema."""
    cfg = WorldConfig(
        initial_blobs=40,
        ticks_per_day=120,
        daily_food_spawn=200,
    )
    world = SimulationWorld(world_cfg=cfg, seed=101)
    world.telemetry.persist_to_disk = False

    world.advance_ticks(5 * 120)

    assert world.day_number == 6
    ledger = world.get_energy_ledger()
    assert abs(ledger["drift_error"]) < 1e-4

    assert (world.soil.nutrients >= 0.0).all()
    assert (world.soil.detritus >= 0.0).all()
    assert (world.soil.humus >= 0.0).all()
    assert all(b.energy >= 0.0 for b in world.blobs)
    assert all(f.nutrition >= 0.0 for f in world.foods)
    assert len(world.telemetry.daily_logs) == 5
    assert "deaths_senescence" in world.telemetry.daily_logs[-1]["interactions"]
