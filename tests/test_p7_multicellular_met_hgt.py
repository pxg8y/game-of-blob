"""Pillar 7 Tests: Multicellular Adhesion, Positivity-Capped Vascular E/M, Epigenetics, Autotomy & HGT."""

from __future__ import annotations

import math
import numpy as np
import pytest

from blob_sim.multicellular import (
    MAX_BONDS,
    MAX_HGT_PROB,
    MulticellularGraph,
    apply_hgt_module,
    colony_drag_multiplier_numba,
    colony_pathogen_transmission_mult_numba,
    colony_predation_refuge_numba,
    compute_clonal_dol_metrics,
    dirty_work_mutation_mult_numba,
)
from blob_sim.pathogens import HYPERSPHERE_RADIUS


def test_adhesion_graph_swap_remove_and_anti_leviathan_tradeoffs() -> None:
    g = MulticellularGraph(capacity=32)
    assert MAX_BONDS == 4

    # Clonal hub (cell 0) with 4 bonds automatically releases 5th daughter as single-cell propagule
    for j in range(1, 5):
        assert g.try_clonal_bond(0, j, rest_len=15.0, stay_attached_prob=1.0, rng_u=0.0) is True
    assert int(g.bond_deg[0]) == 4
    assert g.try_clonal_bond(0, 5, rest_len=15.0, stay_attached_prob=1.0, rng_u=0.0) is False

    # Aggregative bonding requires mutual o_14 > 0.40
    assert g.try_aggregative_bond(6, 7, dist=14.0, r_i=7.5, r_j=7.5, o14_i=0.6, o14_j=0.1) is False
    assert g.try_aggregative_bond(6, 7, dist=14.0, r_i=7.5, r_j=7.5, o14_i=0.6, o14_j=0.6) is True
    assert g.are_bonded(6, 7) is True

    # O(1) swap-remove preserves undirected symmetry across entire graph
    g.swap_remove_blob(2, last_idx=7)
    g.verify_invariants(7)
    assert g.are_bonded(6, 2) is True  # old cell 7 moved into slot 2

    # Anti-Leviathan capped drag min(N,12)^-0.30, log predation refuge, 2x intra-colony pathogen spread
    assert colony_drag_multiplier_numba(1) == pytest.approx(1.0, abs=1e-9)
    assert colony_drag_multiplier_numba(12) == pytest.approx(12.0 ** -0.30, abs=1e-6)
    assert colony_drag_multiplier_numba(50) == pytest.approx(12.0 ** -0.30, abs=1e-6)
    assert colony_predation_refuge_numba(6) == pytest.approx(1.0 / (1.0 + 0.35 * math.log1p(5.0)), abs=1e-6)
    assert colony_pathogen_transmission_mult_numba(0, 1, g.bond_peer, g.bond_deg, g.colony_id, g.colony_size) == pytest.approx(2.0, abs=1e-9)
    assert colony_pathogen_transmission_mult_numba(0, 6, g.bond_peer, g.bond_deg, g.colony_id, g.colony_size) == pytest.approx(1.0, abs=1e-9)


def test_positivity_capped_vascular_conservation_and_autotomy() -> None:
    n = 5
    g = MulticellularGraph(capacity=16)
    # Hub cell 0 bonded to 4 starving neighbors (simultaneous 4-bond drain positivity test!)
    for j in range(1, 5):
        g.add_bond(0, j, rest_len=15.0, clonal=True)

    x = np.array([500.0, 515.0, 485.0, 500.0, 500.0], dtype=np.float64)
    y = np.array([500.0, 500.0, 500.0, 515.0, 485.0], dtype=np.float64)
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    mass = np.ones(n, dtype=np.float32)
    energy = np.array([100.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    max_e = np.full(n, 100.0, dtype=np.float64)
    mineral = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    max_m = np.full(n, 1.0, dtype=np.float64)
    g_vasc = np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)  # Cell 4 is a cheater (g_vasc=0)

    hue = np.full(n, 120.0, dtype=np.float32)
    speed = np.ones(n, dtype=np.float32)
    sense = np.ones(n, dtype=np.float32)
    size = np.ones(n, dtype=np.float32)
    ef = np.full(n, 0.80, dtype=np.float32)
    ec = np.full(n, 0.10, dtype=np.float32)
    em = np.full(n, 0.10, dtype=np.float32)

    e0 = float(np.sum(energy))
    m0 = float(np.sum(mineral))
    cum_heat = 0.0

    # First tick: 4 simultaneous drains CANNOT drive hub negative (capped <= 0.15/bond -> >= 0.40 left)
    st0 = g.step_bonds_and_vascular(
        n, x, y, vx, vy, mass, energy, max_e, mineral, max_m, g_vasc,
        hue=hue, speed=speed, sense=sense, size=size, enz_flora=ef, enz_carrion=ec, enz_fungus=em,
    )
    cum_heat += st0.heat_blob_e
    assert energy[0] >= 40.0 and np.all(energy >= 0.0) and np.all(mineral >= 0.0)

    # Run 200 ticks: keep hub supplied via conserved internal reset or cheater drain so autotomy triggers on cell 4
    autotomy_total = st0.broken_autotomy
    for _ in range(200):
        # Keep cell 4 empty by transferring its energy back to cell 1 (conserved) so cell 4 keeps draining cell 0
        if energy[4] > 0.1:
            d = energy[4] - 0.1
            energy[4] -= d
            energy[0] += d
        st = g.step_bonds_and_vascular(
            n, x, y, vx, vy, mass, energy, max_e, mineral, max_m, g_vasc,
            hue=hue, speed=speed, sense=sense, size=size, enz_flora=ef, enz_carrion=ec, enz_fungus=em,
        )
        cum_heat += st.heat_blob_e
        autotomy_total += st.broken_autotomy

    assert abs((float(np.sum(energy)) + cum_heat) - e0) < 1e-9
    assert abs(float(np.sum(mineral)) - m0) < 1e-12
    assert autotomy_total >= 1 and g.are_bonded(0, 4) is False, "Cheater cell 4 (g_vasc=0) must be severed by autotomy"
    assert g.are_bonded(0, 1) is True, "Cooperative kin cell 1 must remain bonded"


def test_epigenetic_dol_dirty_work_shielding_and_hgt() -> None:
    n = 5
    g = MulticellularGraph(capacity=16)
    for j in range(1, 5):
        g.add_bond(0, j, rest_len=15.0, clonal=True)

    # Epigenetic matrix: tip cells (row 0) upregulate armor; core cell (row 1) upregulates repro/germ
    epi = np.zeros((n, 3, 5), dtype=np.float32)
    epi[:, 0, 0] = 2.5   # tip -> guard armor
    epi[:, 1, 3] = 2.5   # core -> germ repro
    g.update_colonies_and_epigenetics(n, epi)

    assert int(g.colony_size[0]) == 5
    assert float(g.trait_mult[1, 0]) > 1.3  # tip armor up
    assert float(g.trait_mult[0, 3]) > 1.3  # core germ up
    assert np.all((g.trait_mult[:n] >= 0.35 - 1e-5) & (g.trait_mult[:n] <= 1.80 + 1e-5))

    dol = compute_clonal_dol_metrics(n, g.bond_deg[:n], g.colony_id[:n], g.colony_size[:n], g.is_clonal_colony[:n], g.trait_mult[:n])
    assert dol["dol_r2"] > 0.85

    # Goldsby Dirty-Work exact 0.5x core germ shielding (deg >= 3)
    m_tip = dirty_work_mutation_mult_numba(bond_deg_i=1, uv_exposure=0.8, residual_toxin=0.6)
    m_core = dirty_work_mutation_mult_numba(bond_deg_i=4, uv_exposure=0.8, residual_toxin=0.6)
    assert m_core == pytest.approx(0.5 * m_tip, rel=1e-5)

    # HGT module splicing respects MAX_HGT_PROB = 0.005 & S^3/S^5/3-simplex geometry
    rng = np.random.default_rng(717)
    det_r = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    det_d = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    mhc_r = np.array([[HYPERSPHERE_RADIUS, 0, 0, 0, 0, 0]], dtype=np.float32)
    mhc_d = np.array([0, HYPERSPHERE_RADIUS, 0, 0, 0, 0], dtype=np.float32)
    ef_r = np.array([0.8], dtype=np.float32)
    ec_r = np.array([0.1], dtype=np.float32)
    em_r = np.array([0.1], dtype=np.float32)
    # p_hgt > MAX_HGT_PROB is internally capped; test with u_roll < MAX_HGT_PROB to verify clean splice
    mod_code = apply_hgt_module(
        dst_idx=0,
        p_hgt=1.0,
        detox_vec=det_r,
        donor_detox=det_d,
        mhc_a=mhc_r,
        donor_mhc=mhc_d,
        enz_flora=ef_r,
        enz_carrion=ec_r,
        enz_fungus=em_r,
        donor_enz=(0.1, 0.8, 0.1),
        rng=rng,
        u_roll=0.001,
    )
    assert mod_code in (1, 2, 3)
    assert np.linalg.norm(det_r[0]) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(mhc_r[0]) == pytest.approx(HYPERSPHERE_RADIUS, abs=1e-5)
    assert float(ef_r[0] + ec_r[0] + em_r[0]) == pytest.approx(1.0, abs=1e-5)
    assert MAX_HGT_PROB == 0.005
