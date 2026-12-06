"""SotA ecological, behavioral & 1st-Law thermodynamic verification tests."""

from __future__ import annotations

import numpy as np

from blob_sim.config import NetworkConfig, TrainingPreferences, WorldConfig
from blob_sim.entities import Blob, FoodItem, Genes
from blob_sim.neural import OUTPUT_DIM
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


def test_nest_self_mining_no_same_tick_and_zero_wireheading_rl() -> None:
    """
    Simultaneous Output 9 (nest build) + Output 7 (mining) must NOT mine the
    just-built nest on the same tick. Subsequent self-mining must conserve 1st-Law
    physics while yielding <= 0 net RL reward on break (killing wireheading).
    """
    cfg = WorldConfig(
        initial_blobs=1,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    prefs = TrainingPreferences(learning_rate=0.0)
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=prefs,
        seed=42,
    )
    world.foods.clear()
    world._sync_food_arrays()

    b = world.blobs[0]
    b.genes = Genes(
        drive_energy=1.0,
        drive_pain=1.0,
        drive_social=0.0,
        plasticity_lr=1.0,
        enz_flora=0.5,
        enz_carrion=0.2,
        enz_fungus=0.95,
    )
    _zero_brain(b)
    b.x, b.y, b.heading = 1200.0, 1200.0, 0.0
    b.energy = 75.0
    b.food_today = 1.0
    b.env_cooldown = 0
    # Same tick: build nest (Out 9) AND try to mine immediately (Out 7)
    b.brain.biases[-1][9] = 5.0
    b.brain.biases[-1][7] = 5.0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world.step(1)

    assert b.nests_built == 1
    assert b.rocks_mined == 0
    assert len(world.obstacles) == 1
    nest = world.obstacles[0]
    assert nest.gate_kind == "nest"
    assert nest.hp == 85.0
    assert nest.max_hp == 85.0
    assert nest.stored_energy == 14.0
    assert getattr(nest, "creator_id", 0) == b.id
    assert b.last_reward > -0.25
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5

    # Now mine own nest across separate ticks until destruction
    b.brain.biases[-1].fill(0.0)
    b.brain.biases[-1][7] = 5.0
    world._sync_static_blob_kin_arrays(world.blobs)

    broke_reward = None
    for _ in range(15):
        world.step(1)
        assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5
        if b.rocks_mined == 1:
            broke_reward = float(b.last_reward)
            break

    assert b.rocks_mined == 1
    assert len(world.obstacles) == 0
    assert broke_reward is not None
    assert broke_reward <= 0.0, f"Self-mining own nest must not give positive RL reward, got {broke_reward}"


def test_tectonic_rock_regeneration_exact_energy_conservation() -> None:
    """Natural rocks mined below num_rock_formations regenerate once per day with exact 0 drift."""
    cfg = WorldConfig(
        width=1600.0,
        height=1200.0,
        initial_blobs=2,
        ticks_per_day=20,
        daily_food_spawn=20,
        num_rock_formations=4,
        num_swamps=0,
        natural_rock_energy=28.0,
        soil_p_sprout_max=0.0,
        climate_variability=0.0,
        disturbance_rate_per_day=0.0,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=7,
    )
    for b in world.blobs:
        _zero_brain(b)
        b.x, b.y = 100.0, 100.0
        b.energy = 80.0
        b.food_today = 1.0
    world._sync_static_blob_kin_arrays(world.blobs)

    # Remove 2 natural rocks and adjust baseline energy cleanly
    removed = 0
    kept = []
    for ob in world.obstacles:
        if ob.kind == "rock" and removed < 2:
            removed += 1
            continue
        kept.append(ob)
    world.obstacles = kept
    world._rebuild_obstacle_arrays()
    assert world.soil is not None
    world.soil.nutrients[:, :] = np.float32(3.0)
    world.initial_system_energy = world.get_system_energy()

    initial_nat = sum(1 for ob in world.obstacles if ob.kind == "rock" and ob.gate_kind in ("natural", "natural_ridge"))
    assert initial_nat == 2

    world.advance_ticks(22)  # Crosses daily rollover at tick 20

    after_nat = sum(1 for ob in world.obstacles if ob.kind == "rock" and ob.gate_kind in ("natural", "natural_ridge"))
    assert after_nat == 3
    new_nat = [ob for ob in world.obstacles if ob.kind == "rock" and ob.gate_kind == "natural"]
    assert len(new_nat) == 1
    assert new_nat[0].hp == 160.0
    assert new_nat[0].stored_energy > 0.0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_sexual_vs_clonal_thresholds_and_courtship_rl() -> None:
    """
    - Clonal budding must NOT trigger at 0.72 * max_E / 0.68 * repro_target (waits for >= 0.86 / 0.98).
    - Sexual reproduction succeeds at 0.70 * max_E + 0.65 * repro_target with willing partner & grants courtship RL bonus.
    - Isolated clonal budding succeeds at 0.90 * max_E + 1.0 * repro_target and enforces cooldown >= 75.
    """
    cfg = WorldConfig(
        initial_blobs=2,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        repro_cooldown_ticks=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    prefs = TrainingPreferences(learning_rate=0.0)
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=prefs,
        seed=11,
    )
    world.foods.clear()
    world._sync_food_arrays()

    b0, b1 = world.blobs[0], world.blobs[1]
    b0.genes = Genes(drive_energy=1.0, drive_pain=1.0, drive_social=0.0, plasticity_lr=1.0)
    b1.genes = Genes(drive_energy=1.0, drive_pain=1.0, drive_social=0.0, plasticity_lr=1.0)
    _zero_brain(b0)
    _zero_brain(b1)

    repro_target = world.world_cfg.survival_food_need * world.world_cfg.reproduction_food_Multiplier

    # A) Sub-clonal isolated threshold -> no birth
    b0.x, b0.y = 1000.0, 1000.0
    b1.x, b1.y = 3000.0, 3000.0
    b0.energy = 0.72 * b0.max_energy
    b0.food_today = 0.68 * repro_target
    b1.energy = 0.72 * b1.max_energy
    b1.food_today = 0.68 * repro_target
    b0.brain.biases[-1][11] = 2.0
    b1.brain.biases[-1][11] = 2.0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world.step(1)
    assert world.total_births_all_time == 0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5

    # B) Bring consenting conspecific within 115px at 0.70 * max_E + 0.65 * repro_target -> sexual birth + courtship RL!
    b0.x, b0.y = 1000.0, 1000.0
    b1.x, b1.y = 1045.0, 1000.0
    b0.energy = 0.70 * b0.max_energy
    b1.energy = 0.70 * b1.max_energy
    b0.food_today = 0.65 * repro_target
    b1.food_today = 0.65 * repro_target
    b0.brain.biases[-1].fill(0.0)
    b1.brain.biases[-1].fill(0.0)
    b0.brain.biases[-1][11] = 2.0
    b1.brain.biases[-1][11] = 2.0
    b0.brain.biases[-1][4] = -2.0
    b1.brain.biases[-1][4] = -2.0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world.step(1)
    assert world.total_sexual_births_all_time >= 1
    assert world.total_clonal_births_all_time == 0
    assert float(world._step_kin_bonus[0]) > 0.004
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5

    # C) Isolated blob at >= 0.86 * max_E + >= 0.98 * repro_target -> clonal birth with cooldown >= 75
    b1.repro_cooldown = 999  # prevent other partner/blobs interference
    for b in world.blobs[2:]:
        b.x, b.y = 4000.0, 4000.0
        b.energy = 40.0
    b0.x, b0.y = 1000.0, 1000.0
    b1.x, b1.y = 3500.0, 3500.0
    b0.repro_cooldown = 0
    b0.energy = 0.90 * b0.max_energy
    b0.food_today = repro_target
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world.step(1)
    assert world.total_clonal_births_all_time == 1
    assert b0.repro_cooldown >= 75
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_predation_kill_reason_and_carcass_recycling() -> None:
    """Fatal predation bite logs 'prädation (Biss)', avoids strike pain, and drops scavengable carcass."""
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
        seed=19,
    )
    world.foods.clear()
    world._sync_food_arrays()

    pred, prey = world.blobs[0], world.blobs[1]
    pred.genes = Genes(size=1.6, enz_carrion=0.1, enz_flora=0.2, enz_fungus=0.1, drive_energy=1.0, drive_pain=1.0, hue=0.0)
    prey.genes = Genes(size=0.6, enz_flora=0.8, enz_carrion=0.05, enz_fungus=0.05, drive_energy=1.0, drive_pain=1.0, hue=180.0)
    _zero_brain(pred)
    _zero_brain(prey)

    pred.x, pred.y, pred.energy = 1200.0, 1200.0, 75.0
    prey.x, prey.y, prey.energy = 1218.0, 1200.0, 12.0
    pred.food_today = 1.0
    prey.food_today = 0.0
    pred.interaction_cooldown = 0
    pred.brain.biases[-1][4] = 5.0
    prey.brain.biases[-1][4] = -5.0
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world.step(1)

    assert not prey.alive
    assert prey.cause_of_death == "prädation (Biss)"
    assert pred.bites_won == 1
    assert pred.last_reward >= -0.05
    carcasses = [f for f in world.foods if f.kind == "carcass"]
    assert len(carcasses) >= 1
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_landscape_wander_migrates_without_snapback_and_dipole_asymmetry() -> None:
    """
    wander_landscape migrates fertile peaks genuinely (no pixelwise f_ref snapback),
    and rotating biome dipole produces spatial flora vs fungi asymmetry with exact 0 drift.
    """
    soil = SoilGrid(world_width=800.0, world_height=600.0, tile_size=100.0, p_sprout_max=0.6, drift_speed=0.08)
    soil.f_base[:, :] = np.float32(0.50)
    soil.f_base[:, :2] = np.float32(0.85)
    soil.f_ref = soil.f_base.copy()
    soil.target_mean_f = float(soil.f_base.mean())
    soil._apply_biome_dipole(0.0)

    init_left = float(soil.f_base[:, :2].mean())
    init_right = float(soil.f_base[:, -2:].mean())
    rng = np.random.default_rng(123)
    for _ in range(80):
        soil.wander_landscape(rng, 0.05)

    assert float(soil.f_base.min()) >= 0.12
    assert float(soil.f_base.max()) <= 1.0
    diff_from_ref = float(np.mean(np.abs(soil.f_base - soil.f_ref)))
    assert diff_from_ref > 0.08, f"Landscape snapped back toward f_ref: mean diff={diff_from_ref:.4f}"
    # Verify left/right dominance did not stay rigidly locked to day-1 pattern
    assert abs(float(soil.f_base[:, :2].mean()) - float(soil.f_base[:, -2:].mean()) - (init_left - init_right)) > 0.05

    # Spatial moisture dipole: opposite ends yield asymmetric flora vs fungi sprouting
    soil = SoilGrid(world_width=800.0, world_height=600.0, tile_size=100.0, p_sprout_max=0.25, p_fungus_max=0.25, drift_speed=0.0)
    soil.f_base[:, :] = np.float32(0.75)
    soil.K[:, :] = np.float32(6.0)
    soil.nutrients[:, :] = np.float64(5.0)
    soil.detritus[:, :] = np.float64(5.0)
    soil.humus[:, :] = np.float64(1.0)
    soil.moisture_field[:, :4] = np.float32(0.05)
    soil.moisture_field[:, 4:] = np.float32(0.95)
    initial_e = soil.total_energy()
    flora_left = flora_right = fungi_left = fungi_right = 0
    sp_e = 0.25
    for _ in range(5):
        flora = soil.step(1.0, 0.3, 1.0, min_season_mult=0.5, max_fruits_per_tile=50, sprout_energy=sp_e)
        fungi = soil.last_fungus_coords
        flora_left += sum(1 for _, _, _, c in flora if c < 4)
        flora_right += sum(1 for _, _, _, c in flora if c >= 4)
        fungi_left += sum(1 for _, _, _, c in fungi if c < 4)
        fungi_right += sum(1 for _, _, _, c in fungi if c >= 4)
    assert flora_left > flora_right
    assert fungi_right > fungi_left

    total_flora = flora_left + flora_right
    total_fungi = fungi_left + fungi_right
    spawned_e = (total_flora * sp_e + total_fungi * soil.fungus_energy) * ENERGY_PER_FOOD
    expected_soil_e = initial_e + (soil.cumulative_sun_absorbed - soil.cumulative_soil_loss) * ENERGY_PER_FOOD - spawned_e
    assert abs(soil.total_energy() - expected_soil_e) < 1e-4


def test_disturbance_shelter_and_night_thermoregulation() -> None:
    """Rocks shelter soil/foods/blobs within 90px by 65%, grant +0.002 night bonus within 60px, and conserve energy."""
    cfg = WorldConfig(
        width=1200.0,
        height=800.0,
        initial_blobs=2,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=5,
    )
    assert world.soil is not None
    world.soil.nutrients[:, :] = np.float32(2.0)

    b_sh, b_open = world.blobs[0], world.blobs[1]
    for b in (b_sh, b_open):
        b.genes = Genes(drive_energy=1.0, drive_pain=1.0, drive_social=0.0)
        _zero_brain(b)
        b.energy = 80.0
    b_sh.x, b_sh.y = 220.0, 300.0
    b_open.x, b_open.y = 800.0, 300.0

    world._add_obstacle("rock", 200.0, 290.0, 200.0, 310.0, 16.0, gate_kind="nest", hp=85.0, stored_energy=14.0)
    world._rebuild_obstacle_arrays()

    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    # Check night thermoregulation bonus (+0.002) for blob within 60px of rock
    world.tick_count = round(world.world_cfg.ticks_per_day * 0.85)  # Night phase
    world.tick_in_day = world.tick_count
    world.step(1)
    assert float(world._step_kin_bonus[0]) > float(world._step_kin_bonus[1]) + 0.0015
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5

    # Reset energies cleanly and place fresh food right before disturbance comparison
    b_sh.x, b_sh.y, b_sh.energy = 220.0, 300.0, 80.0
    b_open.x, b_open.y, b_open.energy = 800.0, 300.0, 80.0
    f_sh = FoodItem(id=1, x=230.0, y=300.0, nutrition=1.0, kind="fruit")
    f_op = FoodItem(id=2, x=810.0, y=300.0, nutrition=1.0, kind="fruit")
    world.foods = [f_sh, f_op]
    world._sync_food_arrays()
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world.trigger_disturbance_at(220.0, 300.0, radius=100.0, severity=0.8)
    world.trigger_disturbance_at(800.0, 300.0, radius=100.0, severity=0.8)

    f_sh_nutr = float(world.foods[0].nutrition)
    f_op_nutr = float(world.foods[1].nutrition)
    assert f_sh_nutr > f_op_nutr
    assert b_sh.energy > b_open.energy
    # 65% blow reduction -> loss ratio ~ 0.35
    loss_ratio_f = (1.0 - f_sh_nutr) / (1.0 - f_op_nutr)
    loss_ratio_b = (80.0 - b_sh.energy) / (80.0 - b_open.energy)
    assert 0.30 < loss_ratio_f < 0.40
    assert 0.30 < loss_ratio_b < 0.40
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_starvation_timeout_never_kills_high_energy_blobs() -> None:
    """Timeout max_starvation_ticks only triggers starvation when energy <= 5.0, protecting healthy blobs."""
    cfg = WorldConfig(
        width=800.0,
        height=600.0,
        initial_blobs=2,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        max_starvation_ticks=50,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=13,
    )
    healthy, low_e = world.blobs[0], world.blobs[1]
    healthy.energy = 60.0
    healthy.ticks_since_last_meal = 200
    low_e.energy = 4.0
    low_e.ticks_since_last_meal = 200

    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    world._check_starvation(world.blobs)

    assert healthy.alive is True
    assert low_e.alive is False
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_soil_daily_sprout_and_fungus_budget_bounded_large_arena() -> None:
    """Soil sprouts & fungi stay bounded to daily_food_spawn on a full 8000x6000 fertile map with 0 drift."""
    cfg = WorldConfig(
        width=8000.0,
        height=6000.0,
        initial_blobs=0,
        daily_food_spawn=100,
        ticks_per_day=180,
        num_rock_formations=0,
        num_swamps=0,
        soil_p_sprout_max=0.035,
        soil_p_fungus_max=0.022,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=17,
    )
    assert world.soil is not None
    world.soil.nutrients[:, :] = np.float32(3.0)
    world.soil.detritus_field[:, :] = np.float32(1.5)
    world.foods.clear()
    world._sync_food_arrays()
    _reset_ledger(world)

    world.step(180)
    assert len(world.foods) <= 350
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-4


def test_multi_peer_sexual_mate_scan_and_balanced_primordial_demes() -> None:
    """Nearest non-kin is skipped in favor of 2nd-nearest conspecific within 190px, and primordial spawns 4 guilds."""
    cfg = WorldConfig(
        width=1200.0,
        height=800.0,
        initial_blobs=16,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=21,
    )
    guilds = {b.genes.guild_name() for b in world.blobs}
    assert guilds == {"herbivore", "scavenger", "saprophyte", "generalist"}

    # Isolate 3 blobs: focal (0), non-kin closer peer (1 at 25px), conspecific partner (2 at 160px)
    world.blobs = world.blobs[:3]
    for b in world.blobs:
        _zero_brain(b)
    focal, alien, kin_mate = world.blobs[0], world.blobs[1], world.blobs[2]
    focal.genes = Genes(hue=120.0, enz_flora=0.85, enz_carrion=0.10, enz_fungus=0.05)
    alien.genes = Genes(hue=300.0, enz_flora=0.05, enz_carrion=0.85, enz_fungus=0.10)
    kin_mate.genes = Genes(hue=122.0, enz_flora=0.85, enz_carrion=0.10, enz_fungus=0.05)

    focal.x, focal.y = 300.0, 300.0
    alien.x, alien.y = 325.0, 300.0
    kin_mate.x, kin_mate.y = 460.0, 300.0

    # Above sexual threshold (0.62*100, 0.55*repro_target), below clonal threshold (0.88*100)
    repro_target = max(1.0, float(world.world_cfg.survival_food_need) * 1.45)
    focal.energy = 70.0
    focal.food_today = repro_target * 0.65
    alien.energy = 80.0
    kin_mate.energy = 50.0

    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)
    actions = np.zeros((3, OUTPUT_DIM), dtype=np.float32)
    min_p_idxs = np.array([1, 0, 0], dtype=np.int32)
    min_p_dists = np.array([25.0, 25.0, 160.0], dtype=np.float32)

    babies = world._process_reproduction(
        world.blobs,
        min_p_idxs=min_p_idxs,
        min_p_dists=min_p_dists,
        repro_target=repro_target,
        actions_batch=actions,
    )
    world.blobs.extend(babies)
    assert len(babies) == 1
    assert world.sexual_births_today == 1
    assert world.clonal_births_today == 0
    assert kin_mate.energy < 50.0  # Partner shared energy
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_step9_dense_food_approach_shaping_gates() -> None:
    """Step-9 food-approach shaping rewards approaching edible food when jaw is open, and ignores closed jaws or disgust items."""
    cfg = WorldConfig(
        width=1200.0,
        height=800.0,
        initial_blobs=3,
        daily_food_spawn=0,
        soil_p_sprout_max=0.0,
        num_rock_formations=0,
        num_swamps=0,
        climate_variability=0.0,
        legacy_guild_scaffolding=True,
    )
    world = SimulationWorld(
        world_cfg=cfg,
        net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False),
        prefs=TrainingPreferences(learning_rate=0.0),
        seed=31,
    )
    b_approach, b_closed, b_disgust = world.blobs[0], world.blobs[1], world.blobs[2]
    for idx, b in enumerate((b_approach, b_closed, b_disgust)):
        _zero_brain(b)
        b.genes = Genes(hue=120.0, enz_flora=0.90, enz_carrion=0.05, enz_fungus=0.05, drive_energy=1.0, drive_pain=1.0, drive_social=0.0)
        b.x, b.y = 200.0 + idx * 350.0, 400.0
        b.heading = 0.0
        b.energy = 80.0
        b.brain.biases[-1][0] = 2.0
    b_approach.brain.biases[-1][10] = 2.0
    b_closed.brain.biases[-1][10] = -2.0
    b_disgust.brain.biases[-1][10] = 2.0

    world.foods = [
        FoodItem(id=1, x=260.0, y=400.0, nutrition=1.0, kind="fruit"),
        FoodItem(id=2, x=610.0, y=400.0, nutrition=1.0, kind="fruit"),
        FoodItem(id=3, x=960.0, y=400.0, nutrition=0.65, kind="fungus"),
    ]
    world._sync_food_arrays()
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world.step(1)
    assert float(world._kin_last_rewards[0]) > 0.04
    assert float(world._kin_last_rewards[1]) < 0.0
    assert float(world._kin_last_rewards[2]) < 0.0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5


def test_foraging_gut_reserve_partition_preserves_first_law() -> None:
    """Healthy blobs (>48 E) deposit a meal share into food_today for reproduction; hungry blobs (<=48 E) replenish direct ATP."""
    cfg = WorldConfig(
        width=1200.0,
        height=800.0,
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
        seed=37,
    )
    b_healthy, b_hungry = world.blobs[0], world.blobs[1]
    for b in (b_healthy, b_hungry):
        _zero_brain(b)
        b.genes = Genes(hue=120.0, enz_flora=0.90, enz_carrion=0.05, enz_fungus=0.05)
        b.food_today = 0.0
        b.surplus_food = 0.0
    b_healthy.x, b_healthy.y, b_healthy.energy = 300.0, 400.0, 65.0
    b_hungry.x, b_hungry.y, b_hungry.energy = 700.0, 400.0, 40.0

    world.foods = [
        FoodItem(id=1, x=301.0, y=400.0, nutrition=1.0, kind="fruit"),
        FoodItem(id=2, x=701.0, y=400.0, nutrition=1.0, kind="fruit"),
    ]
    world._sync_food_arrays()
    world._sync_static_blob_kin_arrays(world.blobs)
    _reset_ledger(world)

    world._compute_spatial_perception(world.blobs)
    world._process_foraging(world.blobs, dt_scale=1.0)
    assert len(world.foods) == 0
    assert b_healthy.food_today >= 0.50
    assert b_healthy.energy > 65.0
    assert b_hungry.food_today == 0.0
    assert b_hungry.energy > 65.0
    assert abs(world.get_energy_ledger()["drift_error"]) < 1e-5



