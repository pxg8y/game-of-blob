"""Pillar 6 Tests: Evolvable Body Plans, Neutral Sensory Simplex, 3-Ch Pheromones, Shelters & Culture."""

from __future__ import annotations

import numpy as np
import pytest

from blob_sim.entities import (
    FEELER_BASE_LENGTH,
    SHELTER_DECAY_PER_DAY_LEGACY,
    SHELTER_DECAY_PER_DAY_OPEN_ENDED,
    SHELTER_HP_LEGACY,
    SHELTER_HP_OPEN_ENDED,
    Genes,
    Obstacle,
    normalize_sensory_simplex,
    sensory_modality_gain,
)
from blob_sim.flora import detox_match_4d_numba, normalize_s3
from blob_sim.neural import BlobBrain, NetworkConfig, STAGE_ADULT, STAGE_JUVENILE
from blob_sim.soil import SoilGrid
from blob_sim.spatial import fused_interactions_multicell_pathogen_numba


def test_neutral_sensory_simplex_and_body_plan_tradeoffs() -> None:
    g = Genes()
    assert g.vision_gain == pytest.approx(1.0, abs=1e-12)
    assert g.chemo_gain == pytest.approx(1.0, abs=1e-12)
    assert g.mechano_gain == pytest.approx(1.0, abs=1e-12)
    assert g.mechano_range == pytest.approx(FEELER_BASE_LENGTH, abs=1e-12)

    # Specialized olfactory nocturnal morph boosts chemo gain while reducing vision
    w_v, w_c, w_m = normalize_sensory_simplex(0.10, 0.70, 0.20)
    assert sensory_modality_gain(w_c) > 1.50
    assert sensory_modality_gain(w_v) < 0.70

    # Armor, venom & detox organ costs and Liebig birth mineral demands scale strictly upward
    g_bare = Genes(size=1.0, armor=0.0, venom=0.0, detox_cap=0.0)
    g_tank = Genes(size=1.0, armor=0.9, venom=0.7, detox_cap=0.8)
    assert g_tank.organ_energy_cost() > g_bare.organ_energy_cost()
    assert g_tank.birth_mineral_requirement() > g_bare.birth_mineral_requirement() * 2.5


def test_armor_damage_reduction_and_venom_self_toxicity_guard() -> None:
    """Verify armor reduces predation damage *(1 - 0.65*armor) and unmatched venom inflicts self-toxicity."""
    def _run_bite(victim_armor: float, atk_venom: float, atk_detox_vec: np.ndarray, atk_detox_cap: float):
        n = 2
        x = np.array([1000.0, 1015.0], dtype=np.float64)
        y = np.array([1000.0, 1000.0], dtype=np.float64)
        vx = np.zeros(n, dtype=np.float64)
        vy = np.zeros(n, dtype=np.float64)
        heading = np.zeros(n, dtype=np.float32)
        energy = np.array([90.0, 100.0], dtype=np.float64)
        max_e = np.array([100.0, 100.0], dtype=np.float64)
        mineral = np.array([1.0, 1.0], dtype=np.float64)
        max_m = np.array([2.0, 2.0], dtype=np.float64)
        radius = np.array([7.5, 7.5], dtype=np.float32)
        size = np.array([1.0, 1.0], dtype=np.float32)
        speed = np.array([1.0, 1.0], dtype=np.float32)
        sense = np.array([1.0, 1.0], dtype=np.float32)
        hue = np.array([10.0, 180.0], dtype=np.float32)
        ef = np.array([0.06, 0.88], dtype=np.float32)
        ec = np.array([0.88, 0.06], dtype=np.float32)
        em = np.array([0.06, 0.06], dtype=np.float32)
        armor = np.array([0.0, victim_armor], dtype=np.float32)
        venom = np.array([atk_venom, 0.0], dtype=np.float32)
        vvec = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        dcap = np.array([atk_detox_cap, 0.0], dtype=np.float32)
        dvec = np.array([atk_detox_vec, [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
        col_sz = np.ones(n, dtype=np.int32)
        bdeg = np.zeros(n, dtype=np.int32)
        bpeer = np.full((n, 4), -1, dtype=np.int32)
        inf_s = np.full(n, -1, dtype=np.int32)
        inf_l = np.zeros(n, dtype=np.float32)
        torp = np.zeros(n, dtype=np.bool_)
        icd = np.zeros(n, dtype=np.int32)
        ecd = np.zeros(n, dtype=np.int32)
        min_p = np.array([1, 0], dtype=np.int32)
        min_d = np.array([15.0, 15.0], dtype=np.float32)
        acts = np.zeros((n, 16), dtype=np.float32)
        acts[0, 4] = 0.90
        vol_e = np.zeros(n, dtype=np.float32)
        dpain = np.zeros(n, dtype=np.float32)
        kbon = np.zeros(n, dtype=np.float32)
        mut_s = np.zeros(n, dtype=np.float32)
        empty_f32 = np.empty(0, dtype=np.float32)
        empty_f64 = np.empty(0, dtype=np.float64)
        empty_i32 = np.empty(0, dtype=np.int32)
        s_grid = np.zeros((20, 20), dtype=np.float64)
        s_hum = np.zeros((20, 20), dtype=np.float64)
        s_det = np.zeros((20, 20), dtype=np.float64)
        s_mi = np.zeros((20, 20), dtype=np.float64)
        s_mo = np.zeros((20, 20), dtype=np.float64)
        s_ph = np.zeros((3, 20, 20), dtype=np.float32)
        out_adh = np.zeros(n, dtype=np.int8)
        out_nb = np.zeros(4, dtype=np.int32)
        out_nc = np.zeros((4, 4), dtype=np.float32)
        out_ne = np.zeros(4, dtype=np.float64)
        out_nm = np.zeros(4, dtype=np.float64)
        out_cs = np.zeros(4, dtype=np.int32)
        out_cd = np.zeros(4, dtype=np.int32)
        out_cb = np.zeros(4, dtype=np.bool_)
        out_hs = np.zeros(4, dtype=np.int32)
        out_hd = np.zeros(4, dtype=np.int32)

        fused_interactions_multicell_pathogen_numba(
            n, x, y, vx, vy, heading, energy, max_e, mineral, max_m,
            radius, size, speed, sense, hue, ef, ec, em,
            armor, venom, vvec, dcap, dvec, col_sz, bdeg, bpeer,
            inf_s, inf_l, torp, icd, ecd, min_p, min_d, acts,
            vol_e, dpain, kbon, mut_s,
            empty_f32, empty_f32, empty_f32, empty_f32, empty_f32, empty_f32,
            empty_f64, empty_f64, empty_f64, empty_i32, empty_i32, 0.01, 0, 0,
            s_grid, s_hum, s_det, s_mi, s_mo, s_ph,
            100.0, 2000.0, 2000.0, 1.0, 14.0, 0.15, 0,
            out_adh, out_nb, out_nc, out_ne, out_nm, out_cs, out_cd, out_cb, out_hs, out_hd,
        )
        return 100.0 - float(energy[1]), float(dpain[0]), float(energy[0])

    d_vec_match = normalize_s3([1.0, 0.0, 0.0, 0.0])
    d_vec_opp = normalize_s3([-1.0, 0.0, 0.0, 0.0])

    dmg_unarmored, _, _ = _run_bite(0.0, 0.0, d_vec_match, 1.0)
    dmg_armored, _, _ = _run_bite(1.0, 0.0, d_vec_match, 1.0)
    assert dmg_armored / dmg_unarmored == pytest.approx(0.35, rel=1e-3)

    # Unmatched attacker venom (match < 0.70) triggers self-toxicity pain & higher energy loss
    _, pain_safe, e_safe = _run_bite(0.0, 0.8, d_vec_match, 1.0)
    _, pain_self, e_self = _run_bite(0.0, 0.8, d_vec_opp, 0.0)
    assert detox_match_4d_numba(*d_vec_opp, 1, 0, 0, 0, 0.0) < 0.70
    assert pain_self > pain_safe
    assert e_self < e_safe


def test_three_channel_pheromones_half_lives_and_persistent_shelters() -> None:
    soil = SoilGrid(world_width=8000.0, world_height=6000.0, tile_size=100.0, seed=66)
    # Deposit equal pheromone intensity across Ch0 (fast), Ch1 (med), Ch2 (slow) via public API
    for ch in (0, 1, 2):
        soil.deposit_pheromone(4050.0, 3050.0, ch, 2.0)
    for t in range(80):
        soil.step(
            I_sun_base=0.0,
            time_of_day=0.5,
            season_mult=1.0,
            p_sprout_override=0.0,
            p_fungus_override=0.0,
        )
    soil.flush_slow_pdes(dt_steps=0, fungi_active=False, recompute_perception=True)

    # Fast Ch0 decays much faster than Med Ch1, which decays faster than Slow Ch2
    tot0 = float(np.sum(soil.pheromones[0]))
    tot1 = float(np.sum(soil.pheromones[1]))
    tot2 = float(np.sum(soil.pheromones[2]))
    assert tot0 < tot1 < tot2
    assert float(np.max(soil.pheromones)) <= 4.0

    # Persistent 1-year microclimate shelters vs legacy 85 HP
    sh = Obstacle.create_shelter(1, 500.0, 500.0, 520.0, 500.0, creator_id=10, mineral_store=0.15)
    assert sh.hp == SHELTER_HP_OPEN_ENDED == 240.0
    assert Obstacle.shelter_decay_per_day(False) == SHELTER_DECAY_PER_DAY_OPEN_ENDED == 2.0
    assert sh.hp / Obstacle.shelter_decay_per_day(False) == pytest.approx(120.0, abs=1e-9)  # 1 full year @ 120 d/yr
    sh_leg = Obstacle.create_shelter(2, 500.0, 500.0, 520.0, 500.0, legacy_guild_scaffolding=True)
    assert sh_leg.hp == SHELTER_HP_LEGACY == 85.0
    assert Obstacle.shelter_decay_per_day(True) == SHELTER_DECAY_PER_DAY_LEGACY == 6.0


def test_non_lamarckian_observational_social_imitation() -> None:
    rng = np.random.default_rng(606)
    cfg = NetworkConfig(depth=2, width=16, recurrent_dim=0, baldwin_plasticity=True)
    student = BlobBrain(config=cfg, rng=rng)
    demo_actions = np.zeros(16, dtype=np.float32)
    demo_actions[0] = 0.9
    demo_actions[9] = 0.85

    germline_before = [w.copy() for w in student.innate_weights]
    obs = rng.uniform(-1.0, 1.0, size=(48,)).astype(np.float32)
    out_before = student.forward(obs, explore_noise=0.0).copy()
    err_before = float(abs(out_before[0] - demo_actions[0]) + abs(out_before[9] - demo_actions[9]))

    for _ in range(15):
        _ = student.forward(obs, explore_noise=0.0)
        student.apply_social_imitation_step(
            demo_actions=demo_actions,
            imitation_lr=0.12,
            stage=STAGE_JUVENILE,
        )

    out_after = student.forward(obs, explore_noise=0.0).copy()
    err_after = float(abs(out_after[0] - demo_actions[0]) + abs(out_after[9] - demo_actions[9]))
    assert err_after < err_before, "Observational imitation must pull student output toward demonstrator"
    # Strictly non-Lamarckian: germline innate_weights must remain bit-exact!
    for g0, g1 in zip(germline_before, student.innate_weights):
        assert np.array_equal(g0, g1)
    assert STAGE_JUVENILE != STAGE_ADULT
