"""Pillar 3 Tests: Co-Evolving Flora, FoodSoA O(1) Swap-Remove, 4D Chemical Warfare, JC & Seed Banks."""

from __future__ import annotations

import math
import pickle
import numpy as np
import pytest

from blob_sim.entities import FOOD_KIND_CODES, FoodItem
from blob_sim.flora import (
    FoodListProxy,
    FoodSoA,
    GutSeedBuffer,
    SeedBankSoA,
    compute_toxin_energy_split_numba,
    detox_match_batch_numba,
    effective_toxicity_numba,
    evaluate_forage_toxin_intake,
    flora_growth_multiplier_numba,
    janzen_connell_germination_mult_numba,
    normalize_s3,
    step_flora_and_seeds_numba,
)


def test_food_soa_swap_remove_and_kind_codes() -> None:
    assert FOOD_KIND_CODES == {"fruit": 0, "sprout": 2, "carcass": 3, "fungus": 4, "stash": 5}
    soa = FoodSoA(initial_cap=64)
    rng = np.random.default_rng(101)

    soa.add_food(10, 10, energy=1.0, mineral=0.25, kind="fruit", golden=False)
    soa.add_food(20, 20, energy=1.2, mineral=0.30, kind="fruit", golden=True)
    soa.add_food(30, 30, energy=0.5, mineral=0.12, kind="sprout")
    soa.add_food(40, 40, energy=1.4, mineral=0.55, kind="carcass", infectious_strain=3, infectious_ttl=200)
    soa.add_food(50, 50, energy=0.85, mineral=0.38, kind="fungus")
    soa.add_food(60, 60, energy=0.6, mineral=0.15, kind="stash", creator_id=9)
    assert list(soa.kind[:6]) == [0, 1, 2, 3, 4, 5]

    # Stress randomized O(1) swap-remove with geometric resizing
    expected = {}
    soa.clear()
    for step in range(260):
        fid = 1000 + step
        e = float(rng.uniform(0.15, 1.5))
        m = float(rng.uniform(0.03, 0.5))
        kc = int(rng.integers(0, 6))
        soa.add_food(
            x=float(rng.uniform(0, 8000)),
            y=float(rng.uniform(0, 6000)),
            energy=e,
            mineral=m,
            kind=kc,
            food_id=fid,
            toxin_vec=rng.normal(size=4).astype(np.float32),
            toxin_conc=float(rng.uniform(0, 1)),
            palatability=float(rng.uniform(0, 1)),
        )
        expected[fid] = (e, m, kc)
        if step % 3 == 0 and len(expected) > 4:
            ridx = int(rng.integers(0, soa.count))
            rem_id = soa.remove_at(ridx)
            del expected[rem_id]

    assert soa.count == len(expected) == len(soa._id_to_idx)
    assert float(np.sum(soa.energy[soa.count:])) == 0.0
    assert float(np.sum(soa.mineral[soa.count:])) == 0.0

    # FoodListProxy compatibility with legacy FoodItem objects
    proxy = FoodListProxy(soa)
    item = FoodItem(id=9999, x=400.0, y=500.0, nutrition=0.75, kind="fungus", age_ticks=12)
    proxy.replace_from([item])
    assert len(proxy) == 1 and item in proxy
    soa.age[0] = 13
    soa.sync_bound_items()
    assert item.age_ticks == 13
    proxy.remove(item)
    assert item not in proxy and len(proxy) == 0


def test_convex_toxin_tradeoff_palatability_and_jc_feedback() -> None:
    # Convex toxin growth penalty (1 - 0.55 * c^1.6) eliminates bang-bang 0/1 corners
    g0 = flora_growth_multiplier_numba(0.0)
    g_mid = flora_growth_multiplier_numba(0.5)
    g1 = flora_growth_multiplier_numba(1.0)
    assert g0 == pytest.approx(1.0, abs=1e-12)
    assert g1 == pytest.approx(0.45, abs=1e-12)
    assert g_mid > 0.5 * (g0 + g1)

    # Exact 1st-Law toxin split & palatability coat discount
    e_ed, e_tox = compute_toxin_energy_split_numba(1.2, 0.7)
    assert e_tox == pytest.approx(0.35 * 0.7 * 1.2, abs=1e-15)
    assert e_ed + e_tox == pytest.approx(1.2, abs=1e-15)
    assert effective_toxicity_numba(0.8, 0.0) == pytest.approx(0.8, abs=1e-12)
    assert effective_toxicity_numba(0.8, 1.0) == pytest.approx(0.8 * 0.15, abs=1e-12)

    # Forage intake helper & batch detox kernel parity
    tv = normalize_s3([1.0, 1.0, 0.0, 0.0])
    ed, tx, m_av, m_sc, res = evaluate_forage_toxin_intake(1.0, 0.25, 0.8, 0.0, tv, tv, 1.0)
    assert ed + tx == pytest.approx(1.0, abs=1e-15)
    assert m_sc == pytest.approx(1.0, abs=1e-6)
    assert res == pytest.approx(0.0, abs=1e-6)

    rng = np.random.default_rng(5)
    dv = normalize_s3(rng.normal(size=(160, 4)).astype(np.float32))
    tvs = normalize_s3(rng.normal(size=(160, 4)).astype(np.float32))
    gd = rng.uniform(0.0, 1.0, size=160).astype(np.float32)
    ce = rng.uniform(0.0, 1.0, size=160).astype(np.float32)
    mb, rb = detox_match_batch_numba(dv, gd, tvs, ce)
    assert mb.shape == (160,) and np.all((mb >= 0.0) & (mb <= 1.0))
    assert np.all(rb >= 0.0)

    # Janzen-Connell conspecific penalty strictly dominates heterospecific allelopathy (-25% cap)
    va = normalize_s3([1, 0, 0, 0])
    vb = normalize_s3([0, 1, 0, 0])
    jc_con = janzen_connell_germination_mult_numba(*va, *va, 1.5, 0.8)
    jc_het = janzen_connell_germination_mult_numba(*vb, *va, 1.5, 0.8)
    assert jc_con == pytest.approx(math.exp(-1.5 * 1.5), abs=1e-12)
    assert jc_het == pytest.approx(0.75, abs=1e-12)
    assert jc_con < jc_het


def test_seed_bank_and_endozoochory_exact_dual_conservation() -> None:
    rng = np.random.default_rng(77)
    ny, nx = 60, 80
    soil_n = np.full((ny, nx), 2.0, dtype=np.float64)
    soil_h = np.full((ny, nx), 1.0, dtype=np.float64)
    soil_d = np.full((ny, nx), 0.4, dtype=np.float64)
    soil_mi = np.full((ny, nx), 1.0, dtype=np.float64)
    soil_mo = np.full((ny, nx), 0.3, dtype=np.float64)
    soil_ce = np.zeros((ny, nx), dtype=np.float64)
    soil_cv = np.zeros((ny, nx, 4), dtype=np.float32)
    soil_lf = np.zeros((ny, nx, 4), dtype=np.float32)
    soil_jc = np.zeros((ny, nx), dtype=np.float32)
    soil_sw = np.zeros((ny, nx), dtype=np.int8)
    tile_fc = np.zeros((ny, nx), dtype=np.int32)
    temp_f = np.full((ny, nx), 22.0, dtype=np.float32)
    moist_f = np.full((ny, nx), 0.7, dtype=np.float32)
    shelt_f = np.zeros((ny, nx), dtype=np.float32)

    fsoa = FoodSoA(initial_cap=256)
    sbank = SeedBankSoA(ny=ny, nx=nx, k_seed=4, cap=512)
    gut = GutSeedBuffer(initial_cap=64)

    for k in range(120):
        r, c = int(rng.integers(0, ny)), int(rng.integers(0, nx))
        e = float(rng.uniform(0.3, 1.0))
        fsoa.add_food(
            x=(c + 0.5) * 100.0, y=(r + 0.5) * 100.0, energy=e, mineral=e * 0.25,
            kind=int(k % 6), age=int(rng.integers(0, 560)), tile_row=r, tile_col=c,
            on_soil_tile=True, toxin_conc=float(rng.uniform(0.0, 0.9)),
            palatability=1.0 if k == 0 else float(rng.uniform(0.1, 1.0)),
            dormancy_temp=10.0, toxin_vec=rng.normal(size=4).astype(np.float32),
        )
        tile_fc[r, c] += 1

    # Force per-tile ring eviction on tile (2, 2)
    for _ in range(9):
        sbank.add_seed(
            x=250.0, y=250.0, tile_row=2, tile_col=2, energy=0.06, mineral=0.015,
            dormancy_temp=12.0, soil_detritus=soil_d, soil_mineral_org=soil_mo,
        )

    def tot_e() -> float:
        return float(
            np.sum(soil_n) + np.sum(soil_h) + np.sum(soil_d) + np.sum(soil_ce)
            + fsoa.total_energy() + sbank.total_energy() + gut.total_energy()
        )

    def tot_m() -> float:
        return float(
            np.sum(soil_mi) + np.sum(soil_mo)
            + fsoa.total_mineral() + sbank.total_mineral() + gut.total_mineral()
        )

    e0, m0 = tot_e(), tot_m()

    # Palatability=1.0 fruit guarantees gut seed ingestion
    ok, se, sm = gut.try_ingest_from_food(55, fsoa, 0, float(fsoa.energy[0]), float(fsoa.mineral[0]), rng)
    assert ok is True
    fsoa.energy[0] -= se
    fsoa.mineral[0] -= sm

    for t in range(240):
        step_flora_and_seeds_numba(
            fsoa, sbank, dt=1, is_day=(t % 2 == 0), run_germination=(t % 10 == 0),
            base_ripen_rate=0.01, fruit_rot_ticks=580, carcass_rate=0.003,
            fungus_rot_ticks=600, stash_rot_ticks=600, tile_size=100.0,
            world_width=8000.0, world_height=6000.0,
            soil_nutrients=soil_n, soil_humus=soil_h, soil_detritus=soil_d,
            soil_mineral_inorg=soil_mi, soil_mineral_org=soil_mo,
            soil_chem_toxin_energy=soil_ce, soil_chem_toxin_vec=soil_cv,
            soil_last_flora_vec=soil_lf, soil_jc_fouling=soil_jc, soil_swamp=soil_sw,
            tile_fruit_counts=tile_fc, temp_field=temp_f, moisture_field=moist_f,
            shelter_buffer=shelt_f, rng=rng, base_germ_prob=0.18,
        )
        gut.step_and_defecate(1, {55: (3500.0, 2200.0)}, sbank, 100.0, soil_d, soil_mo)

    assert abs(tot_e() - e0) < 1e-9
    assert abs(tot_m() - m0) < 1e-9
    assert gut.count == 0
    # Pickle roundtrip preserves energy & mineral exactly
    sb2 = pickle.loads(pickle.dumps(sbank))
    assert sb2.count == sbank.count and sb2.total_energy() == pytest.approx(sbank.total_energy(), abs=1e-12)


def test_chesson_storage_effect_seed_bank_rescues_post_winter_flora() -> None:
    """Scientific Ablation (Chesson 2000): Dormant seed bank survives freezing winter & germinates in spring."""
    rng = np.random.default_rng(3030)
    ny, nx = 10, 10
    soil_n = np.full((ny, nx), 1.5, dtype=np.float64)
    soil_h = np.full((ny, nx), 0.8, dtype=np.float64)
    soil_d = np.full((ny, nx), 0.2, dtype=np.float64)
    soil_mi = np.full((ny, nx), 1.0, dtype=np.float64)
    soil_mo = np.full((ny, nx), 0.2, dtype=np.float64)
    soil_ce = np.zeros((ny, nx), dtype=np.float64)
    soil_cv = np.zeros((ny, nx, 4), dtype=np.float32)
    soil_lf = np.zeros((ny, nx, 4), dtype=np.float32)
    soil_jc = np.zeros((ny, nx), dtype=np.float32)
    soil_sw = np.zeros((ny, nx), dtype=np.int8)
    tile_fc = np.zeros((ny, nx), dtype=np.int32)
    moist_f = np.full((ny, nx), 0.75, dtype=np.float32)
    shelt_f = np.zeros((ny, nx), dtype=np.float32)

    fsoa = FoodSoA(initial_cap=64)
    sbank = SeedBankSoA(ny=ny, nx=nx, k_seed=4, cap=128)
    for r in range(ny):
        for c in range(nx):
            sbank.add_seed(
                x=(c + 0.5) * 100.0, y=(r + 0.5) * 100.0, tile_row=r, tile_col=c,
                energy=0.06, mineral=0.015, dormancy_temp=10.0,
                soil_detritus=soil_d, soil_mineral_org=soil_mo,
            )

    e0 = float(np.sum(soil_n) + np.sum(soil_h) + np.sum(soil_d) + np.sum(soil_ce) + fsoa.total_energy() + sbank.total_energy())
    m0 = float(np.sum(soil_mi) + np.sum(soil_mo) + fsoa.total_mineral() + sbank.total_mineral())

    # Phase 1: Deep winter (-8 C < dormancy_temp=10 C): zero premature germination (seeds stay safely banked!)
    temp_winter = np.full((ny, nx), -8.0, dtype=np.float32)
    for _ in range(30):
        step_flora_and_seeds_numba(
            fsoa, sbank, dt=1, is_day=True, run_germination=True,
            base_ripen_rate=0.01, fruit_rot_ticks=580, carcass_rate=0.002,
            fungus_rot_ticks=600, stash_rot_ticks=600, tile_size=100.0,
            world_width=1000.0, world_height=1000.0,
            soil_nutrients=soil_n, soil_humus=soil_h, soil_detritus=soil_d,
            soil_mineral_inorg=soil_mi, soil_mineral_org=soil_mo,
            soil_chem_toxin_energy=soil_ce, soil_chem_toxin_vec=soil_cv,
            soil_last_flora_vec=soil_lf, soil_jc_fouling=soil_jc, soil_swamp=soil_sw,
            tile_fruit_counts=tile_fc, temp_field=temp_winter, moisture_field=moist_f,
            shelter_buffer=shelt_f, rng=rng, base_germ_prob=0.25,
        )
    assert fsoa.count == 0, "Dormant seeds must NOT germinate during deep winter"
    assert sbank.count == ny * nx

    # Phase 2: Spring thaw (+20 C > dormancy_temp): stored seed bank rescues surface flora!
    temp_spring = np.full((ny, nx), 20.0, dtype=np.float32)
    for _ in range(25):
        step_flora_and_seeds_numba(
            fsoa, sbank, dt=1, is_day=True, run_germination=True,
            base_ripen_rate=0.01, fruit_rot_ticks=580, carcass_rate=0.002,
            fungus_rot_ticks=600, stash_rot_ticks=600, tile_size=100.0,
            world_width=1000.0, world_height=1000.0,
            soil_nutrients=soil_n, soil_humus=soil_h, soil_detritus=soil_d,
            soil_mineral_inorg=soil_mi, soil_mineral_org=soil_mo,
            soil_chem_toxin_energy=soil_ce, soil_chem_toxin_vec=soil_cv,
            soil_last_flora_vec=soil_lf, soil_jc_fouling=soil_jc, soil_swamp=soil_sw,
            tile_fruit_counts=tile_fc, temp_field=temp_spring, moisture_field=moist_f,
            shelter_buffer=shelt_f, rng=rng, base_germ_prob=0.25,
        )
    assert fsoa.count >= 40, f"Spring thaw should trigger Chesson storage germination, got {fsoa.count}"
    e1 = float(np.sum(soil_n) + np.sum(soil_h) + np.sum(soil_d) + np.sum(soil_ce) + fsoa.total_energy() + sbank.total_energy())
    m1 = float(np.sum(soil_mi) + np.sum(soil_mo) + fsoa.total_mineral() + sbank.total_mineral())
    assert abs(e1 - e0) < 1e-9
    assert abs(m1 - m0) < 1e-9
