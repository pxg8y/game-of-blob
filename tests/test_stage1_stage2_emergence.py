"""Stage 1 & Stage 2 emergence verification suite (32x12 architecture, Node-Perturbation RL, Homeostasis, Physics, Speciation, 1st-Law)."""

from __future__ import annotations

import math
import numpy as np

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.entities import Blob, FoodItem, Genes, TerrainObstacle
from blob_sim.neural import BlobBrain, BatchedBrainPool, INPUT_DIM, OUTPUT_DIM
from blob_sim.world import SimulationWorld


def _zero_blob_brain(blob: Blob) -> None:
    """Zero all weights, biases, and innate arrays on a blob's brain for deterministic motor actuation."""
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


def test_1_node_perturbation_bandit_sign_flip_and_anti_superstition() -> None:
    """
    Test 1 (Node-Perturbation Bandit Sign-Flip & Anti-Superstition):
    Brain with biases[-1][0] = -0.35 and biases[-1][6] = 0.40 trained with explore_noise = 0.12
    (+1.0 if act[0] > 0 else -0.05) flips act[0] > +0.15 within 350 steps without superstitiously
    pushing unrelated act[6] above 0.85.
    """
    cfg = NetworkConfig(depth=2, width=24, activation="tanh")
    obs = np.full(INPUT_DIM, 0.5, dtype=np.float32)

    # Seed 104 gives initial act[0] ~ -0.22 at v5 48x16 dims (reachable by explore_noise=0.12)
    brain = BlobBrain(config=cfg, rng=np.random.default_rng(104))
    brain.biases[-1][0] = -0.35
    brain.biases[-1][6] = 0.40
    if brain.innate_biases:
        brain.innate_biases[-1][:] = brain.biases[-1]

    init_act = brain.forward(obs, explore_noise=0.0).copy()
    assert init_act[0] < -0.15

    for _step in range(1, 351):
        act = brain.forward(obs, explore_noise=0.12)
        reward = 1.0 if float(act[0]) > 0.0 else -0.05
        brain.apply_online_learning(reward, learning_rate=0.45)

    final_act = brain.forward(obs, explore_noise=0.0)
    assert float(final_act[0]) > 0.15, f"Expected act[0] > +0.15, got {final_act[0]}"
    assert float(final_act[6]) <= 0.85, f"Unrelated act[6] pushed too high: {final_act[6]}"


def test_2_carryover_eligibility_horizon_parity() -> None:
    """
    Test 2 (Carryover Eligibility Horizon Parity):
    Across 30 steps (>2 ring wrap-arounds past tick 13 and tick 26), BatchedBrainPool
    effective weight update matches BlobBrain closely (ratio > 0.90 at tick 14 & 28).
    """
    cfg = NetworkConfig(depth=2, width=24, activation="tanh", baldwin_plasticity=True)
    obs_seq = [
        np.random.default_rng(1000 + t).standard_normal(INPUT_DIM).astype(np.float32)
        for t in range(30)
    ]

    for n_pool in (1, 96):
        ref = BlobBrain(config=cfg, rng=np.random.default_rng(7))
        w_init = [w.copy() for w in ref.weights]
        b_init = [b.copy() for b in ref.biases]
        iw_init = [w.copy() for w in ref.innate_weights]
        ib_init = [b.copy() for b in ref.innate_biases]

        pool_brains = [
            BlobBrain(
                config=cfg,
                weights=[w.copy() for w in w_init],
                biases=[b.copy() for b in b_init],
                innate_weights=[w.copy() for w in iw_init],
                innate_biases=[b.copy() for b in ib_init],
                rng=np.random.default_rng(7),
            )
            for _ in range(n_pool)
        ]
        pool = BatchedBrainPool()
        pool_rng = np.random.default_rng(9)
        ratios = {}

        for t in range(1, 31):
            obs = obs_seq[t - 1]
            ref.forward(obs, explore_noise=0.0)
            pool.forward_and_trace(
                pool_brains, np.tile(obs, (n_pool, 1)), 0.0, pool_rng, update_traces=True
            )
            if t in (14, 28):
                w_ref_before = [w.copy() for w in ref.weights]
                pool.flush_weights()
                pool_brains[0]._sync_from_pool()
                w_pool_before = [w.copy() for w in pool_brains[0].weights]

                ref.apply_online_learning(1.0, 0.1)
                pool.apply_online_learning_batch(
                    pool_brains, np.full(n_pool, 1.0, dtype=np.float32), 0.1, flush=True
                )
                pool_brains[0]._sync_from_pool()

                dw_ref = sum(float(np.linalg.norm(ref.weights[k] - w_ref_before[k])) for k in range(len(ref.weights)))
                dw_pool = sum(
                    float(np.linalg.norm(pool_brains[0].weights[k] - w_pool_before[k]))
                    for k in range(len(ref.weights))
                )
                assert dw_ref > 1e-6
                ratio = dw_pool / dw_ref
                ratios[t] = ratio
                assert 0.90 < ratio < 1.10, f"Pool/BlobBrain parity drift at tick {t} (n={n_pool}): ratio={ratio:.4f}"


def test_3_homeostasis_decoupling_stomach_reward_and_no_wireheading() -> None:
    """
    Test 3 (Homeostasis Decoupling, Stomach Reward & No Social Wireheading):
    - Trophallaxis (Output 3), Nest building (Output 9), Mining (Output 7) incur no false acute_pain (last_reward > -0.25).
    - Eating into food_today/surplus_food when energy == max_energy gives last_reward > 0.05.
    - Motionless proximity to an unrelated peer (kinship < 0) yields negative net last_reward < 0.
    """
    cfg = WorldConfig(initial_blobs=2, daily_food_spawn=0, soil_p_sprout_max=0.0)
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False), seed=1)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()
    world._sync_food_arrays()

    b0, b1 = world.blobs[0], world.blobs[1]
    b0.genes = Genes(drive_energy=1.0, drive_pain=1.0, drive_social=0.0, plasticity_lr=1.0, enz_flora=0.90, enz_carrion=0.05, enz_fungus=0.05)
    b1.genes = Genes(drive_energy=1.0, drive_pain=1.0, drive_social=0.0, plasticity_lr=1.0, enz_flora=0.90, enz_carrion=0.05, enz_fungus=0.05)
    _zero_blob_brain(b0)
    _zero_blob_brain(b1)

    # 1. Trophallaxis (Output 3)
    b0.x, b0.y, b0.energy = 800.0, 800.0, 80.0
    b1.x, b1.y, b1.energy = 815.0, 800.0, 30.0
    b0.interaction_cooldown = 0
    b0.brain.biases[-1][3] = 5.0
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert b0.trophallaxis_count == 1
    assert b0.last_reward > -0.25, f"False acute pain on trophallaxis: {b0.last_reward}"

    # 2. Nest building (Output 9)
    b0.brain.biases[-1].fill(0.0)
    b0.brain.biases[-1][9] = 5.0
    b0.x, b0.y, b0.energy, b0.env_cooldown = 1500.0, 1500.0, 80.0, 0
    b1.x, b1.y = 3000.0, 3000.0
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert b0.nests_built == 1
    assert b0.last_reward > -0.25, f"False acute pain on nest building: {b0.last_reward}"

    # 3. Rock mining (Output 7)
    rock = TerrainObstacle(id=99, kind="rock", x1=2000.0, y1=2000.0, x2=2000.0, y2=2000.0, radius=16.0, gate_kind="natural", hp=40.0, stored_energy=20.0)
    world.obstacles = [rock]
    world._rebuild_obstacle_arrays()
    b0.brain.biases[-1].fill(0.0)
    b0.brain.biases[-1][7] = 5.0
    b0.x, b0.y, b0.energy = 2000.0 - (b0.body_radius + 16.0 + 5.0), 2000.0, 60.0
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert rock.hp < 40.0
    assert b0.last_reward > -0.25, f"False acute pain on mining: {b0.last_reward}"

    # 4. Eating into stomach/surplus at energy == max_energy
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    b0.brain.biases[-1].fill(0.0)
    b0.x, b0.y = 1200.0, 1200.0
    b0.energy = b0.max_energy
    b0.food_today = 0.0
    b0.surplus_food = 0.0
    world.foods = [FoodItem(id=888, x=1200.0, y=1200.0, nutrition=1.2, kind="fruit")]
    world._sync_food_arrays()
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert b0.total_food > 0.5
    assert b0.last_reward > 0.05, f"Expected positive stomach reward at max_energy, got {b0.last_reward}"

    # 5. No social wireheading when motionless near unrelated peer (kinship < 0)
    world.foods.clear()
    world._sync_food_arrays()
    b0.x, b0.y, b0.energy = 1000.0, 1000.0, 60.0
    b1.x, b1.y, b1.energy = 1018.0, 1000.0, 60.0
    b0.vx = b0.vy = 0.0
    b0.genes = Genes(hue=0.0, enz_flora=0.96, enz_carrion=0.02, enz_fungus=0.02, drive_social=3.0, drive_energy=1.0)
    b1.genes = Genes(hue=180.0, enz_flora=0.02, enz_carrion=0.96, enz_fungus=0.02)
    assert b0.genes.kinship_with(b1.genes) < 0.0
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    assert b0.last_reward < 0.0, f"Unrelated peer social proximity must not wirehead positive reward: {b0.last_reward}"


def test_4_three_point_raycast_walls_cyclic_time_and_channels_25_to_31() -> None:
    """
    Test 4 (3-Point Raycast, Walls, Cyclic Time & Channels 25..31):
    - Center feeler (ch 17) increases monotonically approaching a compact r=16 nest rock (68px -> 46px -> 24px).
    - Arena wall detected at x = 12.0.
    - Cyclic tod continuity across midnight (abs(obs_999[10] - obs_001[10]) < 0.05).
    - Channels 25..31 reflect surplus_food, nutrition, crowd, threat, enzymes, and in_swamp/cooldown.
    """
    cfg = WorldConfig(initial_blobs=5, daily_food_spawn=0, soil_p_sprout_max=0.0, ticks_per_day=1000)
    world = SimulationWorld(world_cfg=cfg, net_cfg=NetworkConfig(depth=2, width=16, baldwin_plasticity=False), seed=42)
    world.foods.clear()
    world._sync_food_arrays()

    b0 = world.blobs[0]
    _zero_blob_brain(b0)
    # Park others far away initially
    for other in world.blobs[1:]:
        _zero_blob_brain(other)
        other.x, other.y = 6500.0, 5000.0

    # 1. Compact r=16 nest rock raycast monotonicity (68 -> 46 -> 24px)
    world.obstacles = [
        TerrainObstacle(id=1, kind="rock", x1=800.0, y1=800.0, x2=800.0, y2=800.0, radius=16.0, gate_kind="nest", stored_energy=14.0)
    ]
    world._rebuild_obstacle_arrays()
    b0.y, b0.heading = 800.0, 0.0
    ch17_vals = []
    for d in (68.0, 46.0, 24.0):
        b0.x = 800.0 - d
        world._sync_static_blob_kin_arrays(world.blobs)
        sp = world._compute_spatial_perception(world.blobs)
        obs, _ = world._prepare_step_observations(
            world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.5, 1.0, 1
        )
        ch17_vals.append(float(obs[0, 17]))
    assert 0.0 < ch17_vals[0] < ch17_vals[1] < ch17_vals[2] <= 1.0, f"Non-monotonic feeler 68->46->24: {ch17_vals}"

    # 2. Arena wall detection at x = 12.0 facing left wall (heading = pi)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    b0.x, b0.y, b0.heading = 12.0, 800.0, math.pi
    world._sync_static_blob_kin_arrays(world.blobs)
    sp = world._compute_spatial_perception(world.blobs)
    obs_wall, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.5, 1.0, 1
    )
    assert float(obs_wall[0, 17]) >= 0.50

    # 3. Channel 10 cyclic continuity across midnight (0.999 vs 0.001)
    obs_999, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.999, 1.0, 1
    )
    obs_001, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.001, 1.0, 1
    )
    assert abs(float(obs_999[0, 10]) - float(obs_001[0, 10])) < 0.05
    assert float(obs_999[0, 10]) < -0.95

    # 4. Channels 25..31
    b0.x, b0.y, b0.heading = 1000.0, 1000.0, 0.0
    b0.energy = 50.0
    b0.surplus_food = 0.90
    b0.genes = Genes(size=1.0, sense=2.0, enz_flora=0.85, enz_carrion=0.10, enz_fungus=0.05)
    world.foods = [FoodItem(id=701, x=1040.0, y=1000.0, nutrition=1.60, kind="fruit")]
    world._sync_food_arrays()

    # Crowd of 3 peers in vision; nearest peer (blobs[1]) is larger & high-energy (threat > 0)
    world.blobs[1].x, world.blobs[1].y, world.blobs[1].energy = 1030.0, 1000.0, 95.0
    world.blobs[1].genes = Genes(size=1.30, enz_flora=0.10, enz_carrion=0.85, enz_fungus=0.05)
    world.blobs[2].x, world.blobs[2].y = 1060.0, 1020.0
    world.blobs[3].x, world.blobs[3].y = 1050.0, 970.0
    b0.interaction_cooldown = 15
    world._sync_static_blob_kin_arrays(world.blobs)
    sp = world._compute_spatial_perception(world.blobs)
    obs_rich, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.5, 1.0, 1
    )
    assert math.isclose(float(obs_rich[0, 25]), 0.90 / 1.5, abs_tol=1e-4)  # surplus_food
    assert math.isclose(float(obs_rich[0, 26]), 1.60 / 2.0, abs_tol=1e-4)  # target food nutrition
    assert math.isclose(float(obs_rich[0, 27]), 3.0 / 5.0, abs_tol=1e-4)   # crowd (3 in vision)
    assert float(obs_rich[0, 28]) > 0.10                                    # stronger nearest peer threat
    assert float(obs_rich[0, 29]) > 0.60                                    # enz_flora = 0.85 -> +0.70
    assert float(obs_rich[1, 30]) > 0.60                                    # carnivore enz_carrion - enz_fungus = +0.80
    assert math.isclose(float(obs_rich[0, 31]), -0.60, abs_tol=1e-4)       # cooldown active outside swamp

    # Swamp immersion + no cooldown -> ch31 == +1.0; weak peer -> ch28 < -0.10; saprophyte -> ch30 < -0.60
    b0.interaction_cooldown = 0
    b0.env_cooldown = 0
    b0.genes = Genes(size=1.25, sense=2.0, enz_flora=0.05, enz_carrion=0.05, enz_fungus=0.90)
    b0.energy = 90.0
    world.blobs[1].genes = Genes(size=0.65)
    world.blobs[1].energy = 12.0
    world.obstacles = [TerrainObstacle(id=2, kind="swamp", x1=1000.0, y1=1000.0, x2=1000.0, y2=1000.0, radius=80.0)]
    world._rebuild_obstacle_arrays()
    world._sync_static_blob_kin_arrays(world.blobs)
    world.step(1)
    sp = world._compute_spatial_perception(world.blobs)
    obs_swamp, _ = world._prepare_step_observations(
        world.blobs, sp[0], sp[1], sp[2], sp[4], sp[5], sp[6], sp[7], 0.5, 1.0, 1
    )
    assert float(obs_swamp[0, 28]) < -0.10
    assert float(obs_swamp[0, 30]) < -0.70
    assert math.isclose(float(obs_swamp[0, 31]), 1.0, abs_tol=1e-4)


def test_5_jaw_gate_stash_creator_lock_and_speciation_isolation() -> None:
    """
    Test 5 (Jaw Gate, Stash Creator-Lock & Speciation Isolation):
    - Output 10 = -0.8 suppresses eating a sprout while Output 10 = 0.0 eats it.
    - Creator does NOT re-eat its own fresh 'stash' even at dt_scale = 8.0 until kind == 'fungus'.
    - Predator (enz_carrion=0.88) within 20px of herbivore (enz_flora=0.88) produces clonal_births >= 1, sexual_births == 0.
    - Conspecific herbivores (kinship > 0.5) with consent mate sexually (sexual_births >= 1).
    """
    cfg = WorldConfig(initial_blobs=2, daily_food_spawn=0, soil_p_sprout_max=0.0, ticks_per_day=500, speciation_kinship_min=0.15)
    world = SimulationWorld(world_cfg=cfg, seed=5)
    world.obstacles.clear()
    world._rebuild_obstacle_arrays()
    world.foods.clear()
    world._sync_food_arrays()

    b0, b1 = world.blobs[0], world.blobs[1]
    b0.genes = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06)
    b0.x, b0.y, b0.energy, b0.food_today, b0.surplus_food = 800.0, 800.0, 40.0, 0.0, 0.0
    b1.x, b1.y = 5000.0, 5000.0
    world.foods = [FoodItem(id=1, x=800.0, y=800.0, nutrition=0.80, target_nutrition=1.0, kind="sprout")]
    world._sync_food_arrays()
    world._sync_static_blob_kin_arrays(world.blobs)
    world._compute_spatial_perception(world.blobs)

    actions = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    actions[0, 10] = -0.8
    world._process_foraging(world.blobs, dt_scale=1.0, actions_batch=actions)
    assert len(world.foods) == 1
    assert b0.energy == 40.0

    actions[0, 10] = 0.0
    world._process_foraging(world.blobs, dt_scale=1.0, actions_batch=actions)
    assert len(world.foods) == 0
    assert b0.energy > 40.0

    # Stash creator-lock through dt_scale = 8.0 until kind == "fungus"
    b0.genes = Genes(enz_flora=0.06, enz_carrion=0.06, enz_fungus=0.88)
    b0.energy, b0.food_today, b0.surplus_food, b0.env_cooldown = 80.0, 1.5, 0.60, 0
    b0.x, b0.y, b0.heading = 800.0, 800.0, 0.0
    world._sync_static_blob_kin_arrays(world.blobs)

    actions.fill(0.0)
    actions[0, 5] = 0.90
    world._process_emergent_interactions(
        world.blobs, actions, np.array([1, 0], dtype=np.int32), np.array([9999.0, 9999.0], dtype=np.float32), 1.0
    )
    assert len(world.foods) == 1
    stash = world.foods[0]
    assert stash.kind == "stash"
    assert stash.creator_id == b0.id

    b0.x, b0.y, b0.energy, b0.food_today, b0.surplus_food = stash.x, stash.y, 30.0, 0.0, 0.0
    world._sync_static_blob_kin_arrays(world.blobs)
    world._compute_spatial_perception(world.blobs)
    actions.fill(0.0)
    world._process_foraging(world.blobs, dt_scale=8.0, actions_batch=actions)
    assert len(world.foods) == 1
    assert world.foods[0].kind == "stash"
    assert b0.energy == 30.0

    world.soil.deposit_detritus(stash.x, stash.y, 1.5)
    world._step_food_lifecycle(120)
    assert stash.kind == "fungus"
    world._process_foraging(world.blobs, dt_scale=1.0, actions_batch=actions)
    assert b0.energy > 30.0

    # Speciation isolation: predator + herbivore within 20px -> clonal only
    w_iso = SimulationWorld(world_cfg=cfg, seed=9)
    w_iso.obstacles.clear()
    w_iso._rebuild_obstacle_arrays()
    w_iso.foods.clear()
    w_iso._sync_food_arrays()
    pred, herb = w_iso.blobs[0], w_iso.blobs[1]
    pred.genes = Genes(enz_flora=0.06, enz_carrion=0.88, enz_fungus=0.06, hue=0.0)
    herb.genes = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=180.0)
    pred.x, pred.y = 800.0, 800.0
    herb.x, herb.y = 815.0, 800.0
    pred.energy = herb.energy = 90.0
    pred.food_today = herb.food_today = 3.0
    pred.repro_cooldown = herb.repro_cooldown = 0
    w_iso._sync_static_blob_kin_arrays(w_iso.blobs)
    act_mate = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    act_mate[:, 11] = 0.5
    babies_iso = w_iso._process_reproduction(
        w_iso.blobs, np.array([1, 0], dtype=np.int32), np.array([15.0, 15.0], dtype=np.float32),
        w_iso.world_cfg.reproduction_food_need, act_mate,
    )
    assert len(babies_iso) >= 1
    assert w_iso.clonal_births_today >= 1
    assert w_iso.sexual_births_today == 0

    # Conspecific herbivores (kinship > 0.5) with consent -> sexual reproduction
    w_sex = SimulationWorld(world_cfg=cfg, seed=9)
    w_sex.obstacles.clear()
    w_sex._rebuild_obstacle_arrays()
    w_sex.foods.clear()
    w_sex._sync_food_arrays()
    h0, h1 = w_sex.blobs[0], w_sex.blobs[1]
    h0.genes = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=120.0)
    h1.genes = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=125.0)
    assert h0.genes.kinship_with(h1.genes) > 0.5
    h0.x, h0.y = 800.0, 800.0
    h1.x, h1.y = 815.0, 800.0
    h0.energy = h1.energy = 90.0
    h0.food_today = h1.food_today = 3.0
    h0.repro_cooldown = h1.repro_cooldown = 0
    w_sex._sync_static_blob_kin_arrays(w_sex.blobs)
    babies_sex = w_sex._process_reproduction(
        w_sex.blobs, np.array([1, 0], dtype=np.int32), np.array([15.0, 15.0], dtype=np.float32),
        w_sex.world_cfg.reproduction_food_need, act_mate,
    )
    assert len(babies_sex) >= 1
    assert w_sex.sexual_births_today >= 1

    # Conspecific refusal (Output 11 = -0.8) falls back to clonal budding
    w_refuse = SimulationWorld(world_cfg=cfg, seed=9)
    w_refuse.obstacles.clear()
    w_refuse._rebuild_obstacle_arrays()
    w_refuse.foods.clear()
    w_refuse._sync_food_arrays()
    r0, r1 = w_refuse.blobs[0], w_refuse.blobs[1]
    r0.genes = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=120.0)
    r1.genes = Genes(enz_flora=0.88, enz_carrion=0.06, enz_fungus=0.06, hue=125.0)
    r0.x, r0.y = 800.0, 800.0
    r1.x, r1.y = 815.0, 800.0
    r0.energy = r1.energy = 90.0
    r0.food_today = r1.food_today = 3.0
    r0.repro_cooldown = r1.repro_cooldown = 0
    w_refuse._sync_static_blob_kin_arrays(w_refuse.blobs)
    act_refuse = np.zeros((2, OUTPUT_DIM), dtype=np.float32)
    act_refuse[:, 11] = -0.8
    babies_ref = w_refuse._process_reproduction(
        w_refuse.blobs, np.array([1, 0], dtype=np.int32), np.array([15.0, 15.0], dtype=np.float32),
        w_refuse.world_cfg.reproduction_food_need, act_refuse,
    )
    assert len(babies_ref) >= 1
    assert w_refuse.clonal_births_today >= 1
    assert w_refuse.sexual_births_today == 0


def test_6_multiday_first_law_closure_with_zahavi_and_mining() -> None:
    """
    Test 6 (Multi-Day 1st-Law Closure with Zahavi Signal & Mining):
    Run 4 simulated days with active signals, rock mining, and emergent interactions,
    asserting exact energy conservation (abs(drift_error) < 1e-3).
    """
    cfg = WorldConfig(
        width=1600.0,
        height=1200.0,
        initial_blobs=30,
        daily_food_spawn=180,
        ticks_per_day=120,
        num_rock_formations=16,
        num_swamps=4,
    )
    world = SimulationWorld(world_cfg=cfg, seed=77)
    start_day = world.day_number
    for idx, b in enumerate(world.blobs):
        b.brain.biases[-1][6] = 1.2
        b.brain.biases[-1][7] = 1.4
        if idx % 3 == 0:
            b.brain.biases[-1][9] = 1.0
        if b.brain.innate_biases:
            b.brain.innate_biases[-1][:] = b.brain.biases[-1]

    world.advance_ticks(4 * cfg.ticks_per_day)

    assert world.day_number == start_day + 4
    ledger = world.get_energy_ledger()
    assert abs(float(ledger["drift_error"])) < 1e-3, f"1st-Law drift exceeded: {ledger['drift_error']}"
    assert float(world.cumulative_dissipation) > 0.0
    assert world.total_rocks_mined_all_time >= 1
    assert world.total_nests_all_time >= 1
