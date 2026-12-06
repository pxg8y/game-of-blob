"""Targeted verification tests for Anti-Stagnation Iteration 3 across all 6 levers + 1st-Law closure."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from blob_sim.config import NetworkConfig, TrainingPreferences, WorldConfig
from blob_sim.entities import (
    Blob,
    FOOD_KIND_CODES,
    FoodItem,
    GUILD_FLAG_GENERALIST,
    GUILD_FLAG_HERBIVORE,
    GUILD_FLAG_SAPROPHYTE,
    GUILD_FLAG_SCAVENGER,
    Genes,
)
from blob_sim.neural import OUTPUT_DIM, BlobBrain
from blob_sim.oee import _infer_guild_name
from blob_sim.soil import ENERGY_PER_FOOD
from blob_sim.spatial import _eval_food_digestibility_numba, mutate_neural_layer_numba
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


def test_iter3_lever1_simplex_no_triple_generalist_and_specialist_guilds() -> None:
    """Lever 1: 100x100 simplex scan has 0 triple-generalists >= 0.24, Numba parity < 1e-6, and 0.50/0.48/0.50 guild cutoffs."""
    checked = 0
    triple_generalists = 0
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

    assert checked > 4500
    assert triple_generalists == 0

    tag_1135 = Genes(enz_flora=0.32, enz_carrion=0.25, enz_fungus=0.43)
    assert tag_1135.digestibility("fruit") < 0.24
    assert tag_1135.digestibility("carcass") < 0.24
    assert tag_1135.digestibility("fungus") < 0.24

    samples = [
        (0.84, 0.08, 0.08),
        (0.42, 0.40, 0.18),
        (0.32, 0.25, 0.43),
        (0.06, 0.88, 0.06),
        (0.08, 0.12, 0.80),
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (0.96, 0.02, 0.02),
    ]
    kind_specs = [
        ("fruit", False, FOOD_KIND_CODES["fruit"]),
        ("fruit", True, 1),
        ("sprout", False, FOOD_KIND_CODES["sprout"]),
        ("carcass", False, FOOD_KIND_CODES["carcass"]),
        ("fungus", False, FOOD_KIND_CODES["fungus"]),
        ("stash", False, FOOD_KIND_CODES["stash"]),
    ]
    for ef, ec, em in samples:
        g = Genes(enz_flora=ef, enz_carrion=ec, enz_fungus=em)
        for kind, golden, code in kind_specs:
            py_val = g.digestibility(kind, golden=golden)
            nb_val = float(_eval_food_digestibility_numba(code, g.enz_flora, g.enz_carrion, g.enz_fungus))
            assert py_val == pytest.approx(nb_val, abs=1e-6)

    # Specialist guild cutoffs (0.50 / 0.48 / 0.50) in Genes and oee._infer_guild_name
    guild_cases = [
        ((0.50, 0.25, 0.25), "herbivore", GUILD_FLAG_HERBIVORE),
        ((0.49, 0.255, 0.255), "generalist", GUILD_FLAG_GENERALIST),
        ((0.26, 0.48, 0.26), "scavenger", GUILD_FLAG_SCAVENGER),
        ((0.265, 0.47, 0.265), "generalist", GUILD_FLAG_GENERALIST),
        ((0.25, 0.25, 0.50), "saprophyte", GUILD_FLAG_SAPROPHYTE),
        ((0.255, 0.255, 0.49), "generalist", GUILD_FLAG_GENERALIST),
    ]
    for (ef, ec, em), exp_name, exp_flag in guild_cases:
        g = Genes(enz_flora=ef, enz_carrion=ec, enz_fungus=em)
        assert g.guild_name() == exp_name
        assert g._guild_flag == exp_flag
        assert _infer_guild_name(g) == exp_name
        ns = SimpleNamespace(enz_flora=g.enz_flora, enz_carrion=g.enz_carrion, enz_fungus=g.enz_fungus)
        assert _infer_guild_name(ns) == exp_name

    # Softened speed basal penalty: 1.0 remains 0.06, 1.5 uses speed ** 1.15
    assert Genes(speed=1.0).basal_energy_cost() == pytest.approx(0.06, abs=1e-9)
    assert Genes(speed=1.5).basal_energy_cost() == pytest.approx(0.048 * (1.5 ** 1.15) + 0.012, abs=1e-9)


def test_iter3_lever2_rk_size_scaled_reproduction_and_speed_evasion() -> None:
    """Lever 2: size**1.25 r/K reproductive food scaling + stomach sensor + speed evasion/pursuit scaling."""
    cfg = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        repro_cooldown_ticks=0,
        climate_variability=0.0,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=203,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()
    repro_target = float(world.world_cfg.reproduction_food_need)

    # A. r-strategist (size=0.70) vs K-strategist (size=1.40) under linear size-scaled repro need
    r_obs_need = repro_target * 0.70
    r_need = repro_target * max(0.84, 0.70)
    k_need = repro_target * max(0.84, 1.40)
    test_food = 1.70
    assert test_food >= r_need * 0.995
    assert test_food < k_need * 0.65

    r_blob = _make_blob(world, 1, 1000.0, 1000.0, Genes(size=0.70), energy=75.0)
    k_blob = _make_blob(world, 2, 3000.0, 3000.0, Genes(size=1.40), energy=122.0)
    _zero_brain(r_blob)
    _zero_brain(k_blob)
    r_blob.food_today = r_obs_need
    k_blob.food_today = r_obs_need

    world.blobs = [r_blob, k_blob]
    world._blobs_by_id = {1: r_blob, 2: k_blob}
    world._sync_static_blob_kin_arrays(world.blobs)
    sp = world._compute_spatial_perception(world.blobs)
    obs, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.5, repro_target, 1
    )
    assert float(obs[0, 8]) == pytest.approx(1.0, abs=1e-4)
    assert float(obs[1, 8]) == pytest.approx(0.70 / 1.40, abs=1e-4)

    # Test isolated r_blob at test_food -> reproduces
    r_blob.food_today = test_food
    world.blobs = [r_blob]
    world._blobs_by_id = {1: r_blob}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_clonal_births_all_time == 1
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # Test isolated k_blob at same test_food -> blocked
    k_blob.energy = 122.0
    k_blob.food_today = test_food
    k_blob.repro_cooldown = 0
    world.blobs = [k_blob]
    world._blobs_by_id = {2: k_blob}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_clonal_births_all_time == 1

    # Give k_blob its size-scaled K-repro ration -> reproduces with 0 drift
    k_blob.energy = 122.0
    k_blob.food_today = k_need
    k_blob.repro_cooldown = 0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_clonal_births_all_time == 2
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # B. Speed evasion/pursuit: speed=1.35 predator deals more bite damage than speed=0.45 turtle vs speed=1.20 prey
    def _bite_dmg(pred_speed: float) -> float:
        pred = _make_blob(
            world,
            10,
            1000.0,
            1000.0,
            Genes(size=1.0, speed=pred_speed, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06),
            energy=70.0,
        )
        prey = _make_blob(
            world,
            11,
            1014.0,
            1000.0,
            Genes(size=1.0, speed=1.20, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06),
            energy=70.0,
        )
        world.blobs = [pred, prey]
        world._blobs_by_id = {10: pred, 11: prey}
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
        assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6
        return 70.0 - float(prey.energy)

    fast_dmg = _bite_dmg(1.35)
    turtle_dmg = _bite_dmg(0.45)
    assert fast_dmg > turtle_dmg * 1.8


def test_iter3_lever3_no_nonlethal_carcass_farming_kin_bite_pain_and_juvenile_shield() -> None:
    """Lever 3: non-lethal bites deposit soil detritus (0 carcasses), lethal kills spawn carcasses, kin pain & juvenile shield."""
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
        seed=303,
    )
    world.telemetry.persist_to_disk = False

    # 1. Non-lethal bite deposits detritus into soil (0 floor carcasses) + carnivore meat-to-stomach storage
    world.foods.clear()
    world._sync_food_arrays()
    pred_nl = _make_blob(
        world,
        1,
        1000.0,
        1000.0,
        Genes(size=1.0, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06, hue=18.0),
        energy=60.0,
    )
    prey_nl = _make_blob(
        world,
        2,
        1014.0,
        1000.0,
        Genes(size=1.0, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=140.0),
        energy=60.0,
    )
    world.blobs = [pred_nl, prey_nl]
    world._blobs_by_id = {1: pred_nl, 2: prey_nl}
    world._sync_static_blob_kin_arrays(world.blobs)
    world._step_voluntary_e[:2].fill(0.0)
    world._kin_disgust_pain[:2].fill(0.0)
    _reset_ledger(world)
    det_before = float(np.sum(world.soil.detritus))

    actions = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions[0, 4] = 0.95
    min_idxs = np.array([1, 0], dtype=np.int32)
    min_dists = np.array([14.0, 14.0], dtype=np.float32)
    world._process_emergent_interactions(world.blobs, actions, min_idxs, min_dists, 1.0)

    assert prey_nl.energy > 0.0
    assert sum(1 for f in world.foods if f.kind == "carcass") == 0
    assert float(np.sum(world.soil.detritus)) > det_before
    assert pred_nl.food_today > 0.0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # 2. Lethal kill spawns a floor carcass
    world.foods.clear()
    world._sync_food_arrays()
    pred_k = _make_blob(
        world,
        3,
        1200.0,
        1200.0,
        Genes(size=1.2, enz_flora=0.15, enz_carrion=0.70, enz_fungus=0.15, hue=18.0),
        energy=58.0,
    )
    prey_k = _make_blob(
        world,
        4,
        1214.0,
        1200.0,
        Genes(size=0.9, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=140.0),
        energy=22.0,
    )
    world.blobs = [pred_k, prey_k]
    world._blobs_by_id = {3: pred_k, 4: prey_k}
    world._sync_static_blob_kin_arrays(world.blobs)
    world._step_voluntary_e[:2].fill(0.0)
    world._kin_disgust_pain[:2].fill(0.0)
    _reset_ledger(world)

    world._process_emergent_interactions(world.blobs, actions, min_idxs, min_dists, 1.0)
    assert prey_k.energy <= 0.0
    assert prey_k._killed_by_predation is True
    assert sum(1 for f in world.foods if f.kind == "carcass") == 1
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # 3. Kin-biting (kinship > 0.5) incurs _kin_disgust_pain > 0 and reduced assimilation vs non-kin
    def _run_assim_pair(kin: bool) -> tuple[float, float, float]:
        world.foods.clear()
        world._sync_food_arrays()
        p_g = Genes(size=1.0, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06, hue=18.0)
        v_g = p_g if kin else Genes(size=1.0, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=140.0)
        attacker = _make_blob(world, 20, 1400.0, 1400.0, p_g, energy=60.0)
        victim = _make_blob(world, 21, 1414.0, 1400.0, v_g, energy=60.0)
        world.blobs = [attacker, victim]
        world._blobs_by_id = {20: attacker, 21: victim}
        world._sync_static_blob_kin_arrays(world.blobs)
        world._step_voluntary_e[:2].fill(0.0)
        world._kin_disgust_pain[:2].fill(0.0)
        _reset_ledger(world)
        world._process_emergent_interactions(world.blobs, actions, min_idxs, min_dists, 1.0)
        assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6
        total_assim = (float(attacker.energy) - (60.0 - 3.5)) + float(attacker.total_food) * ENERGY_PER_FOOD
        return float(world._kin_disgust_pain[0]), float(world._step_voluntary_e[0]), total_assim

    kin_pain, kin_vol, kin_assim = _run_assim_pair(kin=True)
    nonkin_pain, nonkin_vol, nonkin_assim = _run_assim_pair(kin=False)
    assert kin_pain > 0.0
    assert nonkin_pain == 0.0
    assert kin_vol == 0.0
    assert nonkin_vol > 0.0
    assert kin_assim < nonkin_assim * 0.5

    # 4. Juvenile grace shield: parent_id=1, age_ticks=50 < 90 is shielded when predator size < 1.35 * victim size
    world.foods.clear()
    world._sync_food_arrays()
    adult_pred = _make_blob(
        world,
        30,
        1600.0,
        1600.0,
        Genes(size=1.0, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06, hue=18.0),
        energy=60.0,
        age_ticks=300,
    )
    juvenile = _make_blob(
        world,
        31,
        1614.0,
        1600.0,
        Genes(size=0.8, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=140.0),
        energy=50.0,
        age_ticks=50,
        parent_id=1,
    )
    world.blobs = [adult_pred, juvenile]
    world._blobs_by_id = {30: adult_pred, 31: juvenile}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world._process_emergent_interactions(world.blobs, actions, min_idxs, min_dists, 1.0)

    assert juvenile.energy == pytest.approx(50.0, abs=1e-9)
    assert adult_pred.energy == pytest.approx(60.0, abs=1e-9)
    assert adult_pred.bites_won == 0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6


def test_iter3_lever4_assortative_speciation_and_discrete_column_crossover() -> None:
    """Lever 4: speciation_kinship_min==0.22 blocks cross-guild mating; mutate_neural_layer_numba keeps >=70% discrete cols."""
    assert WorldConfig().speciation_kinship_min == pytest.approx(0.22)

    cfg = WorldConfig(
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
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=404,
    )
    world.telemetry.persist_to_disk = False
    world.foods.clear()
    world._sync_food_arrays()
    repro_target = float(world.world_cfg.reproduction_food_need)

    # Cross-guild pair (kinship < 0.22) is blocked from mating under 0.22 speciation gate
    g_herb = Genes(size=1.0, hue=0.0, enz_flora=0.55, enz_carrion=0.25, enz_fungus=0.20)
    g_scav = Genes(size=1.0, hue=25.0, enz_flora=0.26, enz_carrion=0.54, enz_fungus=0.20)
    cross_kin = g_herb.kinship_with(g_scav)
    assert 0.0 < cross_kin < 0.22

    b_a = _make_blob(world, 1, 1000.0, 1000.0, g_herb, energy=70.0)
    b_b = _make_blob(world, 2, 1040.0, 1000.0, g_scav, energy=70.0)
    _zero_brain(b_a)
    _zero_brain(b_b)
    b_a.food_today = repro_target * 0.70
    b_b.food_today = repro_target * 0.70
    world.blobs = [b_a, b_b]
    world._blobs_by_id = {1: b_a, 2: b_b}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_sexual_births_all_time == 0
    assert world.total_clonal_births_all_time == 0

    # Conspecific pair outside 185px mate radius (195px) does NOT mate; inside (150px) DOES mate (sense=1.5 ensures vision > 195px)
    g_rad = Genes(size=1.0, sense=1.5, hue=0.0, enz_flora=0.55, enz_carrion=0.25, enz_fungus=0.20)
    b_c1 = _make_blob(world, 3, 1000.0, 1000.0, g_rad, energy=70.0)
    b_c2 = _make_blob(world, 4, 1195.0, 1000.0, g_rad, energy=70.0)
    _zero_brain(b_c1)
    _zero_brain(b_c2)
    b_c1.food_today = repro_target * 0.70
    b_c2.food_today = repro_target * 0.70
    world.blobs = [b_c1, b_c2]
    world._blobs_by_id = {3: b_c1, 4: b_c2}
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_sexual_births_all_time == 0

    b_c2.x = 1150.0
    b_c1.energy = 70.0
    b_c2.energy = 70.0
    b_c1.food_today = repro_target * 0.70
    b_c2.food_today = repro_target * 0.70
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world.step(1)
    assert world.total_sexual_births_all_time == 1
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-6

    # Discrete column inheritance (>=70% discrete columns) + ~20% recombinant columns in mutate_neural_layer_numba
    cols = 400
    w = np.full((8, cols), 0.5, dtype=np.float32)
    b = np.full((cols,), 0.25, dtype=np.float32)
    pw = np.full((8, cols), -0.5, dtype=np.float32)
    pb = np.full((cols,), -0.25, dtype=np.float32)
    out_w, out_b = mutate_neural_layer_numba(w, b, pw, pb, True, 0.0, 0.0, seed=42)

    n_self = 0
    n_partner = 0
    n_blend = 0
    for j in range(cols):
        col_w = out_w[:, j]
        if np.all(col_w == 0.5) and float(out_b[j]) == 0.25:
            n_self += 1
        elif np.all(col_w == -0.5) and float(out_b[j]) == -0.25:
            n_partner += 1
        elif np.all((col_w > -0.5) & (col_w < 0.5)) and (-0.25 < float(out_b[j]) < 0.25):
            n_blend += 1

    assert n_self + n_partner + n_blend == cols
    assert (n_self + n_partner) / cols >= 0.70
    assert 0.12 <= (n_blend / cols) <= 0.28


def test_iter3_lever5_sigma_mut_brain_scaling_and_baldwin_assimilation() -> None:
    """Lever 5: Baldwin assimilation_rate (0.0 vs 0.06) and sigma_mut scaling of neural germline perturbations."""
    net_cfg = NetworkConfig(depth=2, width=16, baldwin_plasticity=True)

    # A. Clean zero-innate test verifying exact 0.0 preservation vs 0.06 fractional shift
    parent_brain = BlobBrain(net_cfg, rng=np.random.default_rng(701))
    for iw in parent_brain.innate_weights:
        iw.fill(0.0)
    for ib in parent_brain.innate_biases:
        ib.fill(0.0)
    for w in parent_brain.weights:
        w.fill(0.5)
    for bi in parent_brain.biases:
        bi.fill(0.25)

    child_zero = parent_brain.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0, assimilation_rate=0.0)
    for cw, piw in zip(child_zero.innate_weights, parent_brain.innate_weights, strict=True):
        assert np.array_equal(cw, piw)
    for cb, pib in zip(child_zero.innate_biases, parent_brain.innate_biases, strict=True):
        assert np.array_equal(cb, pib)

    child_assim = parent_brain.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0, assimilation_rate=0.06)
    for cw in child_assim.innate_weights:
        assert np.allclose(cw, 0.03, atol=1e-6)
    for cb in child_assim.innate_biases:
        assert np.allclose(cb, 0.015, atol=1e-6)

    # Also verify non-zero random innate weights with sexual crossover keep live arrays untouched and assimilate
    rng_b = np.random.default_rng(702)
    p1_b = BlobBrain(net_cfg, rng=rng_b)
    p2_b = BlobBrain(net_cfg, rng=rng_b)
    for w, iw in zip(p1_b.weights, p1_b.innate_weights, strict=True):
        w[:] = np.clip(iw + 0.35, -3.5, 3.5)
    for w, iw in zip(p2_b.weights, p2_b.innate_weights, strict=True):
        w[:] = np.clip(iw - 0.35, -3.5, 3.5)
    p1_iw_snap = [iw.copy() for iw in p1_b.innate_weights]
    p2_iw_snap = [iw.copy() for iw in p2_b.innate_weights]
    c_zero = p1_b.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0, assimilation_rate=0.0)
    c_six = p1_b.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0, assimilation_rate=0.06)
    assert np.linalg.norm(c_six.innate_weights[0] - p1_b.weights[0]) < np.linalg.norm(
        c_zero.innate_weights[0] - p1_b.weights[0]
    )
    _ = p1_b.clone_and_mutate(mutation_rate=0.0, mutation_strength=0.0, partner=p2_b, assimilation_rate=0.06)
    for a, b in zip(p1_iw_snap, p1_b.innate_weights, strict=True):
        assert np.array_equal(a, b)
    for a, b in zip(p2_iw_snap, p2_b.innate_weights, strict=True):
        assert np.array_equal(a, b)

    # B. Lower genes.sigma_mut produces smaller neural germline perturbations in _process_reproduction
    def _mean_germline_delta(sigma_mut: float) -> float:
        cfg = WorldConfig(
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
            net_cfg=NetworkConfig(depth=2, width=24, baldwin_plasticity=True),
            prefs=TrainingPreferences(learning_rate=0.0, mutation_rate=0.80, mutation_strength=0.14),
            seed=703,
        )
        world.telemetry.persist_to_disk = False
        parent = _make_blob(world, 1, 1000.0, 1000.0, Genes(size=1.0, sigma_mut=sigma_mut), energy=92.0)
        parent.age_days = 0  # Ensure assimilation_rate=0.0 so only germline mutation varies
        repro_target = float(world.world_cfg.reproduction_food_need)
        deltas = []
        for _ in range(12):
            parent.energy = 92.0
            parent.food_today = repro_target
            parent.repro_cooldown = 0
            world.blobs = [parent]
            world._blobs_by_id = {1: parent}
            world._sync_static_blob_kin_arrays(world.blobs)
            babies = world._process_reproduction(
                world.blobs,
                np.array([-1], dtype=np.int32),
                np.array([9999.0], dtype=np.float32),
                repro_target,
                None,
            )
            assert len(babies) == 1
            deltas.append(float(np.linalg.norm(babies[0].brain.innate_weights[0] - parent.brain.innate_weights[0])))
        return float(np.mean(deltas))

    delta_low = _mean_germline_delta(0.015)
    delta_high = _mean_germline_delta(0.11)
    assert delta_low > 0.0
    assert delta_high > delta_low * 2.5

    # C. _process_reproduction enables 0.06 Baldwin assimilation when age_days >= 3 and cumulative_reward > 0
    cfg_a = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        repro_cooldown_ticks=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    w_a = SimulationWorld(
        world_cfg=cfg_a,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=True),
        prefs=TrainingPreferences(learning_rate=0.0, mutation_rate=0.18, mutation_strength=0.0),
        seed=704,
    )
    w_a.telemetry.persist_to_disk = False
    p_a = _make_blob(w_a, 1, 1000.0, 1000.0, Genes(size=1.0), energy=92.0)
    for iw in p_a.brain.innate_weights:
        iw.fill(0.0)
    for ib in p_a.brain.innate_biases:
        ib.fill(0.0)
    for w in p_a.brain.weights:
        w.fill(0.5)
    for bi in p_a.brain.biases:
        bi.fill(0.25)
    p_a.age_days = 4
    p_a.cumulative_reward = 5.0
    p_a.food_today = float(w_a.world_cfg.reproduction_food_need)
    w_a.blobs = [p_a]
    w_a._blobs_by_id = {1: p_a}
    w_a._sync_static_blob_kin_arrays(w_a.blobs)
    babies_a = w_a._process_reproduction(
        w_a.blobs,
        np.array([-1], dtype=np.int32),
        np.array([9999.0], dtype=np.float32),
        float(w_a.world_cfg.reproduction_food_need),
        None,
    )
    assert len(babies_a) == 1
    assert np.allclose(babies_a[0].brain.innate_weights[0], 0.03, atol=1e-6)


def test_iter3_lever6_nest_weathering_deficit_lithification_stash_kin_lock_and_soak() -> None:
    """Lever 6: nest weathering (-6 hp/day, 85%/15% recycle), deficit>=15 -> 3 rocks, kin stash lock, and 8-day soak."""
    # 1. Nest rock weathering (-6.0 hp/day) and 85% soil / 15% dissipation recycling at hp <= 0
    cfg_nest = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        weight_decay_per_day=0.0,
        climate_variability=0.0,
        disturbance_rate_per_day=0.0,
        landscape_wander=0.0,
        legacy_guild_scaffolding=True,
    )
    w_nest = SimulationWorld(world_cfg=cfg_nest, seed=601)
    w_nest.telemetry.persist_to_disk = False
    w_nest.soil.nutrients.fill(1.0)
    nest_ob = w_nest._add_obstacle(
        "rock",
        500.0,
        500.0,
        520.0,
        500.0,
        radius=18.0,
        gate_kind="nest",
        hp=10.0,
        stored_energy=44.0,
    )
    w_nest._rebuild_obstacle_arrays()
    _reset_ledger(w_nest)

    w_nest._step_open_ended_daily()
    assert nest_ob in w_nest.obstacles
    assert nest_ob.hp == pytest.approx(4.0, abs=1e-6)
    assert w_nest.get_energy_ledger()["drift_error"] == pytest.approx(0.0, abs=1e-6)

    nutr_pre = float(np.sum(w_nest.soil.nutrients))
    diss_pre = float(w_nest.cumulative_dissipation)
    w_nest._step_open_ended_daily()
    assert nest_ob not in w_nest.obstacles
    assert (float(np.sum(w_nest.soil.nutrients)) - nutr_pre) == pytest.approx((0.85 * 44.0) / ENERGY_PER_FOOD, abs=1e-5)
    assert (float(w_nest.cumulative_dissipation) - diss_pre) == pytest.approx(0.15 * 44.0, abs=1e-5)
    assert w_nest.get_energy_ledger()["drift_error"] == pytest.approx(0.0, abs=1e-6)

    # 2. Deficit >= 15 regenerates 3 natural rocks/day
    cfg_lith = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=20,
        num_swamps=0,
        climate_variability=0.0,
        disturbance_rate_per_day=0.0,
        landscape_wander=0.0,
    )
    w_lith = SimulationWorld(world_cfg=cfg_lith, seed=602)
    w_lith.telemetry.persist_to_disk = False
    w_lith.obstacles.clear()
    w_lith._rebuild_obstacle_arrays()
    w_lith.soil.nutrients.fill(4.0)
    _reset_ledger(w_lith)

    w_lith._lithify_tectonic_rock()
    nat_count = sum(1 for ob in w_lith.obstacles if ob.kind == "rock" and ob.gate_kind in ("natural", "natural_ridge"))
    assert nat_count == 3
    assert w_lith.get_energy_ledger()["drift_error"] == pytest.approx(0.0, abs=1e-6)

    # 3. Kin (kinship >= 0.30) do not raid creator's fresh <120-tick stash, while non-kin can eat it
    cfg_stash = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    w_stash = SimulationWorld(world_cfg=cfg_stash, seed=603)
    w_stash.telemetry.persist_to_disk = False
    g_creator = Genes(hue=0.0, enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08)
    g_kin = Genes(hue=30.0, enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08)
    g_nonkin = Genes(hue=180.0, enz_flora=0.08, enz_carrion=0.08, enz_fungus=0.84)
    assert g_creator.kinship_with(g_kin) >= 0.30
    assert g_creator.kinship_with(g_nonkin) < 0.30
    assert g_nonkin.digestibility("stash") >= 0.24

    creator = _make_blob(w_stash, 1, 1500.0, 1500.0, g_creator, energy=60.0)
    kin_peer = _make_blob(w_stash, 2, 500.0, 500.0, g_kin, energy=60.0)
    fresh_stash = FoodItem(id=99, x=501.0, y=500.0, nutrition=0.30, kind="stash", age_ticks=50, creator_id=creator.id)
    w_stash.blobs = [creator, kin_peer]
    w_stash._blobs_by_id = {1: creator, 2: kin_peer}
    w_stash.foods = [fresh_stash]
    w_stash._sync_static_blob_kin_arrays(w_stash.blobs)
    w_stash._sync_food_arrays()
    _reset_ledger(w_stash)
    w_stash._compute_spatial_perception(w_stash.blobs)
    w_stash._process_foraging(w_stash.blobs, dt_scale=1.0)
    assert len(w_stash.foods) == 1
    assert w_stash.get_energy_ledger()["drift_error"] == pytest.approx(0.0, abs=1e-6)

    nonkin_raider = _make_blob(w_stash, 3, 500.0, 500.0, g_nonkin, energy=60.0)
    w_stash.blobs = [creator, nonkin_raider]
    w_stash._blobs_by_id = {1: creator, 3: nonkin_raider}
    w_stash._sync_static_blob_kin_arrays(w_stash.blobs)
    _reset_ledger(w_stash)
    w_stash._compute_spatial_perception(w_stash.blobs)
    w_stash._process_foraging(w_stash.blobs, dt_scale=1.0)
    assert len(w_stash.foods) == 0
    assert w_stash.get_energy_ledger()["drift_error"] == pytest.approx(0.0, abs=1e-6)

    # 4. 8-day closed-world mini-soak: <1e-4 drift_error, active Baldwin divergence, 0 triple-generalists
    soak_world = SimulationWorld(
        world_cfg=WorldConfig(initial_blobs=50, ticks_per_day=150, daily_food_spawn=220),
        net_cfg=NetworkConfig(depth=2, width=24, recurrent_dim=4, baldwin_plasticity=True),
        seed=103,
    )
    soak_world.telemetry.persist_to_disk = False
    soak_world.advance_ticks(8 * 150)

    ledger = soak_world.get_energy_ledger()
    assert abs(ledger["drift_error"]) < 1e-4
    assert len(soak_world.telemetry.daily_logs) == 8
    baldwin_div = float(soak_world.telemetry.daily_logs[-1]["weights"]["baldwin_divergence_l2"])
    assert baldwin_div > 0.05

    triple_alive = sum(
        1
        for b in soak_world.blobs
        if b.alive
        and b.genes.digestibility("fruit") >= 0.24
        and b.genes.digestibility("carcass") >= 0.24
        and b.genes.digestibility("fungus") >= 0.24
    )
    assert triple_alive == 0
    assert (soak_world.soil.nutrients >= 0.0).all()
    assert (soak_world.soil.detritus >= 0.0).all()
    assert (soak_world.soil.humus >= 0.0).all()
