"""Tests for the 5-stage closed nutrient cycle, simplex enzymes, disgust reflex, 32x12 cortex & v2->v3->v4 migration."""

from __future__ import annotations

import numpy as np
import pytest

from blob_sim.checkpoint import MIGRATIONS, SCHEMA_VERSION
from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.entities import (
    Blob,
    FOOD_KIND_CODES,
    FoodItem,
    GUILD_FLAG_GENERALIST,
    GUILD_FLAG_HERBIVORE,
    GUILD_FLAG_SAPROPHYTE,
    GUILD_FLAG_SCAVENGER,
    Genes,
    TerrainObstacle,
    normalize_enzymes,
)
from blob_sim.neural import BlobBrain, INPUT_DIM, INPUT_LABELS, OUTPUT_DIM
from blob_sim.soil import ENERGY_PER_FOOD, SoilGrid
from blob_sim.spatial import (
    _eval_food_digestibility_numba,
    apply_kinematics_and_metabolism_batch_numba,
    apply_peer_shove_numba,
    digest_stomachs_batch_numba,
    flush_layer_weights_baldwin_numba,
    mutate_neural_layer_numba,
)
from blob_sim.world import SimulationWorld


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


def test_soil_three_pool_fouling_humus_boost_and_fungus_sprouting():
    """Verify detritus fouling inhibits solar/sprouting, humus boosts sprouting, and fungi sprout 1:1 from detritus."""
    grid_clean = SoilGrid(world_width=400.0, world_height=400.0, tile_size=100.0, p_sprout_max=0.0, seed=10)
    grid_foul = SoilGrid(world_width=400.0, world_height=400.0, tile_size=100.0, p_sprout_max=0.0, seed=10)
    grid_foul.detritus.fill(grid_clean.K.mean() * 0.9)

    sun_before = grid_clean.cumulative_sun_absorbed
    foul_before = grid_foul.cumulative_sun_absorbed
    grid_clean.step(I_sun_base=0.04, season_mult=1.0, time_of_day=0.43, is_night=False)
    grid_foul.step(I_sun_base=0.04, season_mult=1.0, time_of_day=0.43, is_night=False)
    assert (grid_clean.cumulative_sun_absorbed - sun_before) > (grid_foul.cumulative_sun_absorbed - foul_before)

    # Humus-rich soil sprouts more reliably than raw detritus soil at moderate nutrients
    grid_hum = SoilGrid(
        world_width=1200.0,
        world_height=1200.0,
        tile_size=100.0,
        p_sprout_max=0.25,
        p_fungus_max=0.0,
        humus_mineralization=0.0,
        abiotic_detritus_decay=0.0,
        seed=77,
    )
    grid_det = SoilGrid(
        world_width=1200.0,
        world_height=1200.0,
        tile_size=100.0,
        p_sprout_max=0.25,
        p_fungus_max=0.0,
        humus_mineralization=0.0,
        abiotic_detritus_decay=0.0,
        seed=77,
    )
    grid_hum.nutrients.fill(4.0)
    grid_det.nutrients.fill(4.0)
    grid_hum.humus.fill(3.0)
    grid_det.detritus.fill(3.0)

    hum_sp = sum(len(grid_hum.step(0.0, 1.0, 0.43, is_night=False)) for _ in range(20))
    det_sp = sum(len(grid_det.step(0.0, 1.0, 0.43, is_night=False)) for _ in range(20))
    assert hum_sp > det_sp

    # Fungi sprout from detritus with exact 1:1 deduction
    fung_grid = SoilGrid(
        world_width=400.0,
        world_height=400.0,
        tile_size=100.0,
        p_sprout_max=0.05,
        p_fungus_max=1.0,
        fungus_energy=0.70,
        seed=5,
    )
    fung_grid.detritus.fill(2.0)
    det_pre = float(np.sum(fung_grid.detritus))
    coords = fung_grid._stochastic_fungus_sprouting(is_night=True, max_fruits_per_tile=2)
    assert len(coords) > 0
    det_post = float(np.sum(fung_grid.detritus))
    assert (det_pre - det_post) == pytest.approx(len(coords) * 0.70, abs=1e-6)


def test_five_stage_food_lifecycle_1to1_conservation():
    """Verify sprout ripening, fruit rotting, fungus senescence, carcass decay, and stash fermentation conserve energy 1:1."""
    cfg = WorldConfig(
        initial_blobs=0,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        sprout_ripen_rate=0.60,
        fruit_rot_ticks=3,
        carcass_decay_rate=0.50,
        legacy_guild_scaffolding=True,
        climate_epochs_enabled=False,
        flora_coevolution_enabled=False,
    )
    world = SimulationWorld(world_cfg=cfg, seed=19)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()

    # 1. Sprout -> Fruit -> Detritus
    sprout = FoodItem(id=101, x=150.0, y=150.0, nutrition=0.45, kind="sprout", target_nutrition=1.0)
    world.foods.append(sprout)
    world.initial_system_energy = world.get_system_energy()

    world.tick_in_day = int(0.43 * world.world_cfg.ticks_per_day)  # Daylight
    world._step_food_lifecycle(1)
    assert world.foods[0].kind == "fruit"
    assert world.foods[0].nutrition == pytest.approx(1.0, abs=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4

    # Let fruit rot after fruit_rot_ticks=3 on dryland -> 52% humus + 48% detritus (exact 1:1)
    r_dry, c_dry = world.soil._coord_to_tile(150.0, 150.0)
    world.soil.swamp_mask[r_dry, c_dry] = 0
    hum_before_rot = float(np.sum(world.soil.humus))
    det_before_rot = float(np.sum(world.soil.detritus))
    for _ in range(3):
        world._step_food_lifecycle(1)
    assert len(world.foods) == 0
    d_hum = float(np.sum(world.soil.humus)) - hum_before_rot
    d_det = float(np.sum(world.soil.detritus)) - det_before_rot
    assert d_hum == pytest.approx(0.52, abs=1e-5)
    assert d_det == pytest.approx(0.48, abs=1e-5)
    assert (d_hum + d_det) == pytest.approx(1.0, abs=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4

    # 2. Fungus -> Humus at age 600 (stays alive at 599, humifies at 600)
    hum_before = float(np.sum(world.soil.humus))
    fungus = FoodItem(id=102, x=250.0, y=250.0, nutrition=0.70, kind="fungus", age_ticks=598)
    world.foods.append(fungus)
    world.initial_system_energy += 0.70 * ENERGY_PER_FOOD
    world._step_food_lifecycle(1)
    assert len(world.foods) == 1
    assert world.foods[0].age_ticks == 599
    world._step_food_lifecycle(1)
    assert len(world.foods) == 0
    assert float(np.sum(world.soil.humus)) - hum_before == pytest.approx(0.70, abs=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4

    # 3. Stash on foul detritus tile -> ferments into fungus at 120 ticks drawing up to +0.40 detritus
    world.soil.deposit_detritus(350.0, 350.0, 0.80)
    world.initial_system_energy += 0.80 * ENERGY_PER_FOOD
    stash_foul = FoodItem(id=103, x=350.0, y=350.0, nutrition=0.30, kind="stash", age_ticks=119)
    world.foods.append(stash_foul)
    world.initial_system_energy += 0.30 * ENERGY_PER_FOOD
    world._step_food_lifecycle(1)
    assert world.foods[0].kind == "fungus"
    assert world.foods[0].nutrition == pytest.approx(0.70, abs=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4

    # 4. Stash on clean tile -> composts into humus at 600 ticks
    world.foods.clear()
    hum_before_compost = float(np.sum(world.soil.humus))
    stash_clean = FoodItem(id=104, x=450.0, y=450.0, nutrition=0.30, kind="stash", age_ticks=599)
    r, c = world.soil._coord_to_tile(450.0, 450.0)
    world.soil.detritus[r, c] = 0.0
    world.soil.swamp_mask[r, c] = 0
    world.foods.append(stash_clean)
    world.initial_system_energy = world.get_system_energy()
    world._step_food_lifecycle(1)
    assert len(world.foods) == 0
    assert float(np.sum(world.soil.humus)) - hum_before_compost == pytest.approx(0.30, abs=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4


def test_simplex_enzymes_guilds_and_disgust_reflex():
    """Verify enzyme normalization/mutation invariance, trophic guild classification, and disgust reflex."""
    ef, ec, em = normalize_enzymes(0.0, 0.0, 0.0)
    assert ef + ec + em == pytest.approx(1.0, abs=1e-6)
    assert min(ef, ec, em) >= 0.02

    herb = Genes(enz_flora=0.82, enz_carrion=0.10, enz_fungus=0.08)
    scav = Genes(enz_flora=0.10, enz_carrion=0.80, enz_fungus=0.10)
    sapr = Genes(enz_flora=0.08, enz_carrion=0.12, enz_fungus=0.80)
    gen = Genes(enz_flora=0.36, enz_carrion=0.32, enz_fungus=0.32)

    assert herb.guild_name() == "herbivore" and herb._guild_flag == GUILD_FLAG_HERBIVORE
    assert scav.guild_name() == "scavenger" and scav._guild_flag == GUILD_FLAG_SCAVENGER
    assert sapr.guild_name() == "saprophyte" and sapr._guild_flag == GUILD_FLAG_SAPROPHYTE
    assert gen.guild_name() == "generalist" and gen._guild_flag == GUILD_FLAG_GENERALIST

    rng = np.random.default_rng(123)
    child = herb.mutate(rng, mutation_rate=1.0, mutation_strength=0.18)
    assert child.enz_flora + child.enz_carrion + child.enz_fungus == pytest.approx(1.0, abs=1e-3)
    assert min(child.enz_flora, child.enz_carrion, child.enz_fungus) >= 0.02

    # Disgust reflex: strong herbivore avoids consuming raw carcass on contact
    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0)
    world = SimulationWorld(world_cfg=cfg, seed=9)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()

    b = _make_blob(world, 1, 500.0, 500.0, genes=herb, energy=40.0)
    carcass = FoodItem(id=200, x=502.0, y=500.0, nutrition=1.0, kind="carcass")
    world.blobs = [b]
    world.foods = [carcass]
    world._register_blob(b)
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()

    world._compute_spatial_perception(world.blobs)
    world._process_foraging(world.blobs, dt_scale=1.0)
    assert len(world.foods) == 1
    assert b.food_today == 0.0
    assert b.disgust_cooldown == 18
    assert float(world._kin_disgust_pain[0]) > 0.05
    assert world.telemetry.daily_counters["disgust_contacts"] == 1

    # Matching saprophyte consumes fungus and excretes humus + detritus 1:1
    b_sap = _make_blob(world, 2, 600.0, 600.0, genes=sapr, energy=40.0)
    fungus = FoodItem(id=201, x=602.0, y=600.0, nutrition=1.0, kind="fungus")
    world.blobs = [b_sap]
    world.foods = [fungus]
    world._blobs_by_id = {2: b_sap}
    b_sap._sim_idx = 0
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()
    world.initial_system_energy = world.get_system_energy()

    hum_pre = float(np.sum(world.soil.humus))
    world._compute_spatial_perception(world.blobs)
    world._process_foraging(world.blobs, dt_scale=1.0)
    assert len(world.foods) == 0
    assert b_sap.energy > 65.0
    assert b_sap.food_eaten_lifetime == pytest.approx(1.0)
    assert float(np.sum(world.soil.humus)) > hum_pre
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4


def test_salience_food_sensing_and_32_input_channels():
    """Verify salience-weighted food targeting and preserved channels 21..24 in 48-dim v5 observations."""
    assert INPUT_DIM == 48
    assert len(INPUT_LABELS) == 48

    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0)
    world = SimulationWorld(world_cfg=cfg, seed=31)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()

    herb = _make_blob(
        world,
        1,
        1000.0,
        1000.0,
        genes=Genes(enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08),
        heading=0.0,
    )
    scav = _make_blob(
        world,
        2,
        1000.0,
        1000.0,
        genes=Genes(enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06),
        heading=0.0,
    )
    f_sprout = FoodItem(id=301, x=1060.0, y=1000.0, nutrition=0.60, kind="sprout")
    f_carcass = FoodItem(id=302, x=940.0, y=1000.0, nutrition=0.60, kind="carcass")
    world.foods = [f_sprout, f_carcass]
    world.blobs = [herb, scav]
    world._blobs_by_id = {1: herb, 2: scav}
    herb._sim_idx, scav._sim_idx = 0, 1
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()

    # Place rich detritus ahead (+x) to populate ch 22..24
    world.soil.deposit_detritus(1150.0, 1000.0, 3.0)
    world.soil.deposit_humus(1000.0, 1000.0, 1.5)
    world.soil.step(0.0, 1.0, 0.43, is_night=False, recompute_perception=True)

    f_vecs, p_vecs, min_idxs, _min_ds, soil_dx, soil_dy, soil_sat, feelers = (
        world._compute_spatial_perception(world.blobs)
    )
    assert f_vecs[0, 0] > 0.0  # Herbivore targets sprout ahead (+x)
    assert f_vecs[1, 0] < 0.0  # Scavenger targets carcass behind (-x)

    obs, _inspect_idx = world._prepare_step_observations(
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
    assert obs.shape == (2, 48)
    assert obs[0, 21] > 0.5  # Herbivore high digestibility on sprout
    assert obs[1, 21] > 0.5  # Scavenger high digestibility on carcass
    assert abs(float(obs[0, 22])) > 0.0  # Non-zero detritus gradient forward
    assert -1.0 <= float(obs[0, 24]) <= 1.0  # Humus/foulness balance in [-1, 1]


def test_checkpoint_v2_to_v4_migration():
    """Verify SCHEMA_VERSION == 5 migrates legacy v2 (21x9) -> v3 -> v4 -> v5 (48x16) without errors."""
    assert SCHEMA_VERSION == 5
    cfg = WorldConfig(initial_blobs=4, daily_food_spawn=0, ticks_per_day=50)
    world = SimulationWorld(world_cfg=cfg, seed=15)

    # Simulate legacy v2 brain (21 inputs x 9 outputs) and missing v3/v4 attrs
    old_brain = BlobBrain(NetworkConfig(depth=2, width=16, baldwin_plasticity=False), rng=np.random.default_rng(1))
    old_brain.layer_dims = [21, 16, 16, 9]
    old_brain.weights[0] = np.zeros((21, 16), dtype=np.float32)
    old_brain.weights[-1] = np.zeros((16, 9), dtype=np.float32)
    old_brain.biases[-1] = np.zeros(9, dtype=np.float32)
    old_brain.last_activations = [np.zeros(d, dtype=np.float32) for d in old_brain.layer_dims]
    world.blobs[0].brain = old_brain
    delattr(world.blobs[0], "_disgust_cooldown")
    for attr in ("_nest_action", "_jaw_gate", "_mate_ready"):
        if hasattr(world.blobs[0], attr):
            delattr(world.blobs[0], attr)
    if hasattr(world.world_cfg, "speciation_kinship_min"):
        delattr(world.world_cfg, "speciation_kinship_min")
    world.soil.humus = np.zeros_like(world.soil.nutrients)

    payload = {"schema": 2, "world": world}
    migrated = MIGRATIONS[2](payload)
    migrated["schema"] = 3
    migrated = MIGRATIONS[3](migrated)
    migrated["schema"] = 4
    migrated = MIGRATIONS[4](migrated)
    migrated["schema"] = 5

    w_mig = migrated["world"]
    hid_w = world.net_cfg.width
    assert w_mig.blobs[0].brain.layer_dims[0] == 48
    assert w_mig.blobs[0].brain.layer_dims[-1] == 16
    assert w_mig.blobs[0].brain.weights[0].shape == (48, hid_w)
    assert w_mig.blobs[0].brain.weights[-1].shape == (hid_w, 16)
    assert hasattr(w_mig.blobs[0], "_disgust_cooldown")
    assert hasattr(w_mig.blobs[0], "_nest_action")
    assert hasattr(w_mig.world_cfg, "speciation_kinship_min")
    w_mig.step(1)
    assert abs(w_mig.get_energy_ledger()["drift_error"]) < 1e-4
    assert abs(w_mig.get_mineral_ledger()["mineral_drift"]) < 1e-9


def test_multiday_closed_1st_law_with_multistage_cycle():
    """Run 3 full days with multi-stage nutrient cycle and verify exact 1st-Law closure & telemetry."""
    cfg = WorldConfig(initial_blobs=35, ticks_per_day=120, daily_food_spawn=180)
    world = SimulationWorld(world_cfg=cfg, seed=77)
    for _ in range(360):
        world.step(1)

    ledger = world.get_energy_ledger()
    assert abs(ledger["drift_error"]) < 1e-4
    assert "soil_humus_energy" in ledger
    assert "sprouts_energy" in ledger
    assert "carcasses_energy" in ledger
    assert "fungi_energy" in ledger

    assert len(world.telemetry.daily_logs) == 3
    latest = world.telemetry.daily_logs[-1]
    assert "mean_soil_humus" in latest["ecology"]
    assert "enz_flora" in latest["genetics"]
    assert "guild_counts" in latest["genetics"]
    assert "trophic_chemotaxis" in latest["weights"]["pathways"]


def test_convex_digestibility_ontogenetic_defense_and_numba_parity():
    """Verify convex trade-offs, seedling defense (<0.24 generalist), scavenging bridge, and Numba parity."""
    allrounder = Genes(enz_flora=1.0 / 3.0, enz_carrion=1.0 / 3.0, enz_fungus=1.0 / 3.0)
    dual_gen = Genes(enz_flora=0.49, enz_carrion=0.255, enz_fungus=0.255)
    pure_herb = Genes(enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08)
    fac_scav = Genes(enz_flora=0.42, enz_carrion=0.40, enz_fungus=0.18)
    pure_scav = Genes(enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06)
    pure_sapr = Genes(enz_flora=0.08, enz_carrion=0.12, enz_fungus=0.80)

    # Ontogenetic seedling defense: generalists experience disgust (<0.24), herbivores >= 0.55
    assert allrounder.digestibility("sprout") < 0.24
    assert dual_gen.digestibility("sprout") < 0.24
    assert pure_herb.digestibility("sprout") >= 0.55

    # Fruit no longer gives a 0.60 free lunch to strict carnivores/saprophytes
    assert pure_scav.digestibility("fruit") < 0.24
    assert pure_herb.digestibility("fruit") > 0.65

    # Facultative scavenging bridge opens at ec >= 0.38, while pure herbivore stays disgusted
    assert pure_herb.digestibility("carcass") < 0.24
    assert fac_scav.digestibility("carcass") >= 0.24
    assert fac_scav.digestibility("fruit") >= 0.24
    assert fac_scav.digestibility("fungus") < 0.24
    assert pure_scav.digestibility("carcass") > 0.75

    # Tag-1135 triple-generalist (0.32, 0.25, 0.43) fails < 0.24 on all 3 substrates
    tag_1135 = Genes(enz_flora=0.32, enz_carrion=0.25, enz_fungus=0.43)
    assert tag_1135.digestibility("fruit") < 0.24
    assert tag_1135.digestibility("carcass") < 0.24
    assert tag_1135.digestibility("fungus") < 0.24

    # Saprophyte strongly outperforms generalist on fungi
    assert pure_sapr.digestibility("fungus") > 0.60
    assert allrounder.digestibility("fungus") < 0.20

    # Exact parity between Genes.digestibility and _eval_food_digestibility_numba across all 6 kind_codes
    samples = [
        (0.84, 0.08, 0.08),
        (0.49, 0.255, 0.255),
        (0.42, 0.40, 0.18),
        (0.32, 0.25, 0.43),
        (0.06, 0.88, 0.06),
        (0.08, 0.12, 0.80),
        (0.34, 0.33, 0.33),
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

    # Extreme floor normalization preserves sum == 1.0 and >= 0.02
    nf, nc, nm = normalize_enzymes(0.99, 0.005, 0.005)
    assert nf + nc + nm == pytest.approx(1.0, abs=1e-9)
    assert min(nf, nc, nm) >= 0.02


def test_aitchison_simplex_mutation_zero_drift_and_crossover():
    """Verify CLR/softmax enzyme mutation eliminates boundary clamp drift and preserves invariants."""
    spec = Genes(enz_flora=0.85, enz_carrion=0.08, enz_fungus=0.07, sigma_mut=0.05)
    rng = np.random.default_rng(2026)

    clr0 = np.log([spec.enz_flora, spec.enz_carrion, spec.enz_fungus])
    clr0 -= np.mean(clr0)

    n_trials = 3000
    clr_deltas = np.zeros((n_trials, 3), dtype=np.float64)
    ef_deltas = np.zeros(n_trials, dtype=np.float64)
    for i in range(n_trials):
        child = spec.mutate(rng, mutation_rate=0.18, mutation_strength=0.14, partner=spec)
        assert child.enz_flora + child.enz_carrion + child.enz_fungus == pytest.approx(1.0, abs=1e-5)
        assert min(child.enz_flora, child.enz_carrion, child.enz_fungus) >= 0.02
        clr_c = np.log([child.enz_flora, child.enz_carrion, child.enz_fungus])
        clr_c -= np.mean(clr_c)
        clr_deltas[i] = clr_c - clr0
        ef_deltas[i] = child.enz_flora - spec.enz_flora

    mean_clr_drift = np.mean(clr_deltas, axis=0)
    assert np.max(np.abs(mean_clr_drift)) < 0.02
    assert abs(float(np.mean(ef_deltas))) < 0.003

    # Verify extreme corner mutation invariants under mutation_rate=1.0
    corner = Genes(enz_flora=0.96, enz_carrion=0.02, enz_fungus=0.02)
    for _ in range(150):
        c = corner.mutate(rng, mutation_rate=1.0, mutation_strength=0.25)
        assert c.enz_flora + c.enz_carrion + c.enz_fungus == pytest.approx(1.0, abs=1e-4)
        assert min(c.enz_flora, c.enz_carrion, c.enz_fungus) >= 0.02

    # Sexual partner crossover smoothly blends simplex enzymes when mutation_rate == 0.0
    p_scav = Genes(enz_flora=0.10, enz_carrion=0.80, enz_fungus=0.10)
    child_mix = spec.mutate(rng, mutation_rate=0.0, mutation_strength=0.0, partner=p_scav)
    assert min(spec.enz_flora, p_scav.enz_flora) - 1e-3 <= child_mix.enz_flora <= max(spec.enz_flora, p_scav.enz_flora) + 1e-3
    assert min(spec.enz_carrion, p_scav.enz_carrion) - 1e-3 <= child_mix.enz_carrion <= max(spec.enz_carrion, p_scav.enz_carrion) + 1e-3

    # Clonal Muller's Ratchet increases mutational variance relative to sexual selfing at rate < 0.5
    clonal_devs = [abs(spec.mutate(rng, mutation_rate=0.25, mutation_strength=0.14, partner=None).speed - spec.speed) for _ in range(1000)]
    sexual_devs = [abs(spec.mutate(rng, mutation_rate=0.25, mutation_strength=0.14, partner=spec).speed - spec.speed) for _ in range(1000)]
    assert float(np.mean(clonal_devs)) > float(np.mean(sexual_devs))


def test_predator_coadaptation_obstacle_creator_kernels_and_defaults():
    """Verify TerrainObstacle.creator_id, predator combat/sprint bonuses, smooth NN blend, Baldwin 0.0003, and config defaults."""
    cfg = WorldConfig()
    assert cfg.carcass_decay_rate == pytest.approx(0.00025)
    assert cfg.fruit_rot_ticks == 580
    assert cfg.sprout_ripen_rate == pytest.approx(0.0085)
    assert cfg.max_population_cap == 0
    assert cfg.max_births_per_tick == 0
    assert cfg.repro_cooldown_ticks == 0
    assert cfg.survival_food_need == 1.0
    assert cfg.reproduction_food_Multiplier == 2.0

    ob = TerrainObstacle(id=7, kind="rock", x1=10.0, y1=10.0, x2=10.0, y2=10.0, gate_kind="nest", creator_id=42)
    assert ob.creator_id == 42
    assert ob.to_dict()["creator_id"] == 42
    assert TerrainObstacle(id=8, kind="rock", x1=0.0, y1=0.0, x2=0.0, y2=0.0).creator_id == 0

    brain = BlobBrain(NetworkConfig(depth=1, width=8), rng=np.random.default_rng(1))
    b_low = Blob(blob_id=1, x=100.0, y=100.0, brain=brain, genes=Genes(size=1.0, enz_flora=0.70, enz_carrion=0.20, enz_fungus=0.10))
    b_pred = Blob(blob_id=2, x=100.0, y=100.0, brain=brain, genes=Genes(size=1.0, enz_flora=0.10, enz_carrion=0.80, enz_fungus=0.10))
    b_low.energy = 80.0
    b_pred.energy = 80.0
    assert b_pred.combat_power == pytest.approx(b_low.combat_power * (1.0 + 0.45 * 0.50), rel=1e-5)

    # Cursorial predator sprint adaptation in kinematics batch kernel
    n = 2
    xs = np.array([1000.0, 1000.0], dtype=np.float64)
    ys = np.array([1000.0, 1000.0], dtype=np.float64)
    vxs = np.zeros(n, dtype=np.float64)
    vys = np.zeros(n, dtype=np.float64)
    headings = np.zeros(n, dtype=np.float64)
    energies = np.array([80.0, 80.0], dtype=np.float64)
    in_swamps = np.zeros(n, dtype=np.bool_)
    max_speeds = np.array([4.2, 4.2], dtype=np.float64)
    body_radii = np.array([7.5, 7.5], dtype=np.float64)
    basal_costs = np.array([0.06, 0.06], dtype=np.float64)
    actions = np.zeros((n, OUTPUT_DIM), dtype=np.float32)
    actions[:, 0] = 1.0
    actions[:, 2] = 1.0  # Full sprint (sp = 1.0)
    empty_f = np.empty(0, dtype=np.float32)
    hit_rocks = np.zeros(n, dtype=np.int8)
    speed_norms = np.zeros(n, dtype=np.float32)
    enz_c = np.array([0.05, 0.90], dtype=np.float32)
    apply_kinematics_and_metabolism_batch_numba(
        xs, ys, vxs, vys, headings, energies, in_swamps, max_speeds, body_radii, basal_costs,
        actions, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f,
        empty_f, empty_f, empty_f, empty_f, empty_f, empty_f,
        8000.0, 6000.0, 600.0, 1.0, 1.0, False, hit_rocks, speed_norms,
        enz_carrion=enz_c, has_enz_carrion=True,
    )
    assert energies[1] > energies[0]

    # Smooth Git-Re-Basin layer interpolation: bit-identical if w == partner_w, smooth blend otherwise
    w = np.ones((4, 6), dtype=np.float32) * 0.5
    b = np.ones((6,), dtype=np.float32) * 0.25
    out_same_w, out_same_b = mutate_neural_layer_numba(w, b, w.copy(), b.copy(), True, 0.0, 0.0, seed=42)
    assert np.array_equal(out_same_w, w)
    assert np.array_equal(out_same_b, b)

    pw = np.ones((4, 6), dtype=np.float32) * -0.5
    pb = np.ones((6,), dtype=np.float32) * -0.25
    out_blend_w, _out_blend_b = mutate_neural_layer_numba(w, b, pw, pb, True, 0.0, 0.0, seed=42)
    assert np.any((out_blend_w < 0.5) & (out_blend_w > -0.5))

    # Baldwin 0.0003 somatic pullback per flush
    w_lay = np.array([[[1.0]]], dtype=np.float32)
    dw_sub = np.zeros((1, 1, 1), dtype=np.float32)
    w_in_lay = np.array([[[0.0]]], dtype=np.float32)
    flush_layer_weights_baldwin_numba(w_lay, dw_sub, w_in_lay, True, 0, np.empty(0, dtype=np.int32), False)
    assert float(w_lay[0, 0, 0]) == pytest.approx(0.9997, abs=1e-6)


def test_disgust_salience_suppression_and_kinematics_day_parity():
    """Verify indigestible food salience suppression (ch 0..2, 21) and 180tpd vs 360tpd motion/energy parity."""
    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0)
    world = SimulationWorld(world_cfg=cfg, seed=77)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()

    herb = _make_blob(
        world,
        1,
        1000.0,
        1000.0,
        genes=Genes(enz_flora=0.84, enz_carrion=0.08, enz_fungus=0.08, sense=1.2),
        heading=0.0,
    )
    close_fungus = FoodItem(id=601, x=1025.0, y=1000.0, nutrition=1.0, kind="fungus")
    close_carcass = FoodItem(id=602, x=1000.0, y=1025.0, nutrition=1.0, kind="carcass")
    far_fruit = FoodItem(id=603, x=890.0, y=1000.0, nutrition=0.90, kind="fruit")
    world.blobs = [herb]
    world._blobs_by_id = {1: herb}
    herb._sim_idx = 0
    world._sync_static_blob_kin_arrays(world.blobs)

    # Herbivore ignores closer indigestible fungus & carcass (eff_assim < 0.24) and targets farther fruit (-x)
    world.foods = [close_fungus, close_carcass, far_fruit]
    world._sync_food_arrays()
    f_vecs, p_vecs, min_idxs, _min_ds, soil_dx, soil_dy, soil_sat, feelers = (
        world._compute_spatial_perception(world.blobs)
    )
    assert float(f_vecs[0, 0]) < -0.5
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
    assert float(obs[0, 21]) > 0.5

    # Without any edible food nearby, Channel 21 retains negative disgust warning on closest indigestible food
    world.foods = [close_fungus, close_carcass]
    world._sync_food_arrays()
    f_vecs2, p_vecs2, min_idxs2, _min_ds2, soil_dx2, soil_dy2, soil_sat2, feelers2 = (
        world._compute_spatial_perception(world.blobs)
    )
    obs2, _ = world._prepare_step_observations(
        world.blobs,
        f_vecs2,
        p_vecs2,
        min_idxs2,
        soil_dx2,
        soil_dy2,
        soil_sat2,
        feelers2,
        world.time_of_day,
        world.world_cfg.reproduction_food_need,
        1,
    )
    assert float(obs2[0, 21]) < -0.3

    # Displacement-per-calorie parity: 180tpd advances both kinematics and energy burn at 2.0x vs 360tpd
    results = {}
    empty_f = np.empty(0, dtype=np.float32)
    actions = np.zeros((1, OUTPUT_DIM), dtype=np.float32)
    actions[0, 0] = 1.0
    actions[0, 2] = -1.0  # Cruise speed (sp = 0.0)
    for tpd in (180.0, 360.0):
        xs = np.array([1000.0], dtype=np.float64)
        ys = np.array([1000.0], dtype=np.float64)
        vxs = np.array([4.2], dtype=np.float64)
        vys = np.array([0.0], dtype=np.float64)
        headings = np.array([0.0], dtype=np.float64)
        energies = np.array([80.0], dtype=np.float64)
        in_swamps = np.array([False], dtype=np.bool_)
        max_speeds = np.array([4.2], dtype=np.float64)
        body_radii = np.array([7.5], dtype=np.float64)
        basal_costs = np.array([0.06], dtype=np.float64)
        hit_rocks = np.zeros(1, dtype=np.int8)
        speed_norms = np.zeros(1, dtype=np.float32)
        apply_kinematics_and_metabolism_batch_numba(
            xs, ys, vxs, vys, headings, energies, in_swamps, max_speeds, body_radii, basal_costs,
            actions, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f,
            empty_f, empty_f, empty_f, empty_f, empty_f, empty_f,
            8000.0, 6000.0, tpd, 1.0, 1.0, False, hit_rocks, speed_norms,
        )
        results[tpd] = (float(xs[0]) - 1000.0, 80.0 - float(energies[0]))

    dx_180, burn_180 = results[180.0]
    dx_360, burn_360 = results[360.0]
    assert dx_180 == pytest.approx(2.0 * dx_360, abs=1e-4)
    assert burn_180 == pytest.approx(2.0 * burn_360, abs=1e-5)
    assert (dx_180 / burn_180) == pytest.approx(dx_360 / burn_360, rel=1e-5)


def test_convex_sense_cost_size_max_energy_and_mass_weighted_shove():
    """Verify convex sense^2.15 basal cost, size-coupled vision, 45+55*size max_energy, and mass-weighted shove."""
    g_lo = Genes(size=1.0, speed=1.0, sense=0.5, metabolism=1.0)
    g_mid = Genes(size=1.0, speed=1.0, sense=1.0, metabolism=1.0)
    g_hi = Genes(size=1.0, speed=1.0, sense=2.0, metabolism=1.0)
    assert g_mid.basal_energy_cost() == pytest.approx(0.048 + 0.012, rel=1e-6)
    assert g_hi.basal_energy_cost() == pytest.approx(0.048 + 0.012 * (2.0 ** 2.15), rel=1e-6)
    assert (g_hi.basal_energy_cost() - g_mid.basal_energy_cost()) > 2.5 * (
        g_mid.basal_energy_cost() - g_lo.basal_energy_cost()
    )

    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0)
    world = SimulationWorld(world_cfg=cfg, seed=11)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()

    b_small = _make_blob(world, 1, 1000.0, 1000.0, genes=Genes(size=0.65, sense=1.0), energy=60.0)
    b_large = _make_blob(world, 2, 1040.0, 1000.0, genes=Genes(size=1.50, sense=1.0), energy=110.0)
    assert b_small.max_energy == pytest.approx(20.0 + 80.0 * 0.65, abs=1e-5)
    assert b_large.max_energy == pytest.approx(20.0 + 80.0 * 1.50, abs=1e-5)
    assert b_small.vision_radius == pytest.approx(215.0 * (0.78 + 0.22 * 0.65), abs=1e-4)
    assert b_large.vision_radius == pytest.approx(215.0 * (0.78 + 0.22 * 1.35), abs=1e-4)

    world.blobs = [b_small, b_large]
    world._register_blob(b_small)
    world._register_blob(b_large)
    world._sync_static_blob_kin_arrays(world.blobs)
    assert float(world._kin_vision_radii[0]) == pytest.approx(b_small.vision_radius, abs=1e-4)
    assert float(world._kin_vision_radii[1]) == pytest.approx(b_large.vision_radius, abs=1e-4)

    # Check 20+80*size parity in spatial peer query, obs ch 9, and stomach digestion cap
    sp = world._compute_spatial_perception(world.blobs)
    peer_vecs = sp[1]
    assert float(peer_vecs[0, 3]) == pytest.approx(110.0 / (20.0 + 80.0 * 1.50), abs=1e-4)
    obs, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.5, 2.0, 1
    )
    assert float(obs[1, 9]) == pytest.approx((110.0 / (20.0 + 80.0 * 1.50)) * 2.0 - 1.0, abs=1e-4)

    b_small.energy = 58.0
    b_large.energy = 110.0
    b_small.food_today = 1.0
    b_large.food_today = 1.0
    world._kin_energies[0] = 58.0
    world._kin_energies[1] = 110.0
    world._kin_foods_today[0] = 1.0
    world._kin_foods_today[1] = 1.0
    digest_stomachs_batch_numba(
        2,
        world._kin_xs,
        world._kin_ys,
        world._kin_energies,
        world._kin_gene_sizes,
        world._kin_foods_today,
        world._kin_surplus_foods,
        0.5,
        2.0,
        ENERGY_PER_FOOD,
        True,
        world.soil.detritus,
        float(world.soil.tile_size),
        int(world.soil.grid_w),
        int(world.soil.grid_h),
        soil_humus=world.soil.humus,
        enz_fungus=world._kin_enz_fungus,
    )
    assert b_small.energy == pytest.approx(b_small.max_energy, abs=1e-4)
    assert b_large.energy > 110.0
    assert b_large.energy <= b_large.max_energy + 1e-6

    # Mass-weighted peer shove: heavy shoves light harder with less recoil than light shoving heavy
    xs = np.array([100.0, 118.0], dtype=np.float32)
    ys = np.array([100.0, 100.0], dtype=np.float32)
    min_p_idxs = np.array([1, 0], dtype=np.int32)
    min_p_dists = np.array([18.0, 18.0], dtype=np.float32)
    headings = np.zeros(2, dtype=np.float32)
    sizes = np.array([1.4, 0.7], dtype=np.float32)

    vxs_hl = np.zeros(2, dtype=np.float32)
    vys_hl = np.zeros(2, dtype=np.float32)
    e_hl = np.array([60.0, 60.0], dtype=np.float32)
    s1, _ = apply_peer_shove_numba(
        2, xs, ys, vxs_hl, vys_hl, e_hl, min_p_idxs, min_p_dists,
        np.array([0.8, 0.0], dtype=np.float32), headings, 1.0, gene_sizes=sizes,
    )
    assert s1 == 1

    vxs_lh = np.zeros(2, dtype=np.float32)
    vys_lh = np.zeros(2, dtype=np.float32)
    e_lh = np.array([60.0, 60.0], dtype=np.float32)
    s2, _ = apply_peer_shove_numba(
        2, xs, ys, vxs_lh, vys_lh, e_lh, min_p_idxs, min_p_dists,
        np.array([0.0, 0.8], dtype=np.float32), headings, 1.0, gene_sizes=sizes,
    )
    assert s2 == 1
    assert float(vxs_hl[1]) > abs(float(vxs_lh[0])) * 3.0
    assert abs(float(vxs_hl[0])) < abs(float(vxs_lh[1])) * 0.35


def test_allelic_dominance_enzyme_inheritance():
    """Verify 70/30 allelic dominance crossover preserves specialist alleles & hue linkage."""
    herb = Genes(hue=30.0, enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06)
    scav = Genes(hue=210.0, enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06)
    rng = np.random.default_rng(2027)

    polarized = 0
    recombinant = 0
    hue_linked_ok = 0
    n_trials = 400
    for _ in range(n_trials):
        child = herb.mutate(rng, mutation_rate=0.0, mutation_strength=0.0, partner=scav)
        if max(child.enz_flora, child.enz_carrion) > 0.75:
            polarized += 1
            if child.enz_flora > 0.75 and abs(child.hue - 30.0) < 1e-3:
                hue_linked_ok += 1
            elif child.enz_carrion > 0.75 and abs(child.hue - 210.0) < 1e-3:
                hue_linked_ok += 1
        else:
            recombinant += 1

    assert polarized / n_trials > 0.58
    assert recombinant / n_trials > 0.18
    assert hue_linked_ok == polarized


def test_unripe_sprout_grazing_reduced_assimilation_and_1to1_soil_return():
    """Verify unripe 0.25 sprout yields 0.28x assimilation, reduced salience, and 1:1 soil nutrient return."""
    cfg = WorldConfig(initial_blobs=0, daily_food_spawn=0, soil_p_sprout_max=0.0, num_rock_formations=0, num_swamps=0)
    world = SimulationWorld(world_cfg=cfg, seed=19)
    world.foods.clear()

    herb_genes = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, size=1.0)
    # 1. Salience suppression prefers farther 0.75 sprout over closer unripe 0.25 sprout
    b_nav = _make_blob(world, 1, 1000.0, 1000.0, genes=herb_genes, heading=0.0, energy=40.0)
    sp_unripe_close = FoodItem(id=801, x=1045.0, y=1000.0, nutrition=0.25, kind="sprout")
    sp_riper_far = FoodItem(id=802, x=920.0, y=1000.0, nutrition=0.75, kind="sprout")
    world.blobs = [b_nav]
    world._register_blob(b_nav)
    world.foods = [sp_unripe_close, sp_riper_far]
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()
    f_vecs, *_ = world._compute_spatial_perception(world.blobs)
    assert float(f_vecs[0, 0]) < -0.5

    # 2. Grazing unripe 0.25 sprout gives 0.28x assimilation and exact 1:1 soil excretion
    b_graze = _make_blob(world, 2, 1200.0, 1200.0, genes=herb_genes, heading=0.0, energy=35.0)
    sp_eat = FoodItem(id=803, x=1201.0, y=1200.0, nutrition=0.25, kind="sprout")
    world.blobs = [b_graze]
    world._blobs_by_id = {2: b_graze}
    b_graze._sim_idx = 0
    world.foods = [sp_eat]
    world._sync_static_blob_kin_arrays(world.blobs)
    world._sync_food_arrays()
    world.initial_system_energy = world.get_system_energy()

    soil_org_pre = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))
    world._compute_spatial_perception(world.blobs)
    world._process_foraging(world.blobs, dt_scale=1.0)
    assert len(world.foods) == 0

    expected_gain = 0.25 * ENERGY_PER_FOOD * herb_genes.digestibility("sprout") * 0.28
    assert (b_graze.energy - 35.0) == pytest.approx(expected_gain, abs=1e-4)
    soil_org_post = float(np.sum(world.soil.humus) + np.sum(world.soil.detritus))
    expected_waste_units = 0.25 - (expected_gain / ENERGY_PER_FOOD)
    assert (soil_org_post - soil_org_pre) == pytest.approx(expected_waste_units, abs=1e-5)
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4
