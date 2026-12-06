"""Pillar 1 Tests: Multi-Element Ecological Stoichiometry, Dual E+M Conservation & 4D Toxin Biogeochemistry."""

from __future__ import annotations

import numpy as np
import pytest

from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.flora import (
    compute_toxin_energy_split_numba,
    detox_match_4d_numba,
    detox_residual_4d_numba,
    normalize_s3,
)
from blob_sim.soil import SoilGrid
from blob_sim.thermodynamics import (
    CONSERVATION_TOL,
    ENERGY_PER_FOOD,
    MINERAL_LEDGER_KEYS,
    V4_ENERGY_LEDGER_KEYS,
    V5_EXTRA_ENERGY_LEDGER_KEYS,
    DualConservationLedger,
    NeumaierAccumulator,
    autotroph_mineral_ratio,
    blob_birth_mineral_requirement,
    blob_e_to_food_e,
    blob_e_to_mineral,
    food_e_to_blob_e,
    liebig_allocation,
    neumaier_sum,
    transfer_conserved,
    transfer_with_dissipation,
)
from blob_sim.world import SimulationWorld


def test_neumaier_accumulator_eliminates_catastrophic_cancellation() -> None:
    acc = NeumaierAccumulator(1.0)
    for _ in range(1000):
        acc.add(1e-12)
    acc.add(-1.0)
    assert acc.value == pytest.approx(1e-9, abs=1e-15)

    # Large array compensated sum matches exact high-precision expectation
    vals = np.full(100_000, 1e-6, dtype=np.float64)
    assert neumaier_sum(vals) == pytest.approx(0.1, abs=1e-14)


def test_canonical_unit_bridge_eliminates_44x_mismatch() -> None:
    assert ENERGY_PER_FOOD == 44.0
    assert food_e_to_blob_e(1.0) == pytest.approx(44.0, abs=1e-15)
    assert blob_e_to_food_e(44.0) == pytest.approx(1.0, abs=1e-15)
    # 44.0 E_blob == 1.0 E_food -> r_m * 1.0 M_std
    assert blob_e_to_mineral(44.0, 0.25) == pytest.approx(0.25, abs=1e-15)
    assert blob_e_to_mineral(22.0, 0.20) == pytest.approx(0.10, abs=1e-15)


def test_flexible_autotroph_stoichiometry_and_liebig_minimum() -> None:
    # Mineral-depleted soil still produces low-M junk fruit floored at r_M = 0.12
    assert autotroph_mineral_ratio(0.0, toxin_conc=0.0) == pytest.approx(0.12, abs=1e-12)
    # Rich soil & high-toxin flora approaches upper stoichiometric envelope <= 0.55
    r_low = autotroph_mineral_ratio(0.1, toxin_conc=0.0)
    r_mid = autotroph_mineral_ratio(1.0, toxin_conc=0.0)
    r_tox = autotroph_mineral_ratio(2.0, toxin_conc=1.0)
    assert 0.12 <= r_low <= r_mid < r_tox <= 0.55

    # Liebig minimum bottleneck: mineral-limited vs energy-limited
    phi_m, e_u, m_u = liebig_allocation(e_avail=100.0, m_avail=0.5, e_req=50.0, m_req=1.0)
    assert phi_m == pytest.approx(0.5, abs=1e-12)
    assert e_u == pytest.approx(25.0, abs=1e-12)
    assert m_u == pytest.approx(0.5, abs=1e-12)

    phi_e, e_u2, m_u2 = liebig_allocation(e_avail=10.0, m_avail=2.0, e_req=40.0, m_req=1.0)
    assert phi_e == pytest.approx(0.25, abs=1e-12)
    assert e_u2 == pytest.approx(10.0, abs=1e-12)
    assert m_u2 == pytest.approx(0.25, abs=1e-12)

    # Armor, venom, immunity, and larger neural nets raise birth mineral demand
    m_base = blob_birth_mineral_requirement(size=1.0)
    m_armored = blob_birth_mineral_requirement(size=1.0, g_armor=0.8, n_act_neurons=32, n_act_syn=500)
    assert m_armored > m_base * 2.5


def test_zero_loss_transfers_and_4d_toxin_bioremediation() -> None:
    ns, nd, act = transfer_conserved(10.0, 3.0, 4.25)
    assert ns + nd == pytest.approx(13.0, abs=1e-15)
    assert act == pytest.approx(4.25, abs=1e-15)

    ns2, nd2, dg, hl = transfer_with_dissipation(10.0, 2.0, 5.0, 0.35)
    assert (ns2 + nd2 + hl) == pytest.approx(12.0, abs=1e-15)
    assert (dg + hl) == pytest.approx(5.0, abs=1e-15)

    # 4D toxin lock-and-key bioremediation match
    k = normalize_s3([1.0, 0.0, 0.0, 0.0])
    c_match = normalize_s3([1.0, 0.0, 0.0, 0.0])
    c_anti = normalize_s3([-1.0, 0.0, 0.0, 0.0])
    assert detox_match_4d_numba(*k, *c_match, 1.0) == pytest.approx(1.0, abs=1e-6)
    assert detox_match_4d_numba(*k, *c_anti, 1.0) == pytest.approx(0.0, abs=1e-6)
    assert detox_residual_4d_numba(*k, *c_match, 1.0, 0.6) == pytest.approx(0.0, abs=1e-6)
    assert detox_residual_4d_numba(*k, *c_anti, 1.0, 0.6) == pytest.approx(0.6, abs=1e-6)
    e_ed, e_tox = compute_toxin_energy_split_numba(1.5, 0.8)
    assert e_ed + e_tox == pytest.approx(1.5, abs=1e-15)


def test_soil_grid_dual_conservation_across_strided_pdes() -> None:
    soil = SoilGrid(world_width=8000.0, world_height=6000.0, tile_size=100.0, seed=19)
    # Inject some chemical toxin energy & organic mineral into several tiles
    soil.chem_toxin_energy[10:20, 10:20] += 0.25
    soil.chem_toxin_vec[10:20, 10:20, 0] = 1.0
    soil.mineral_org[10:20, 10:20] += 0.30

    def soil_e_food() -> float:
        return (
            neumaier_sum(soil.nutrients)
            + neumaier_sum(soil.humus)
            + neumaier_sum(soil.detritus)
            + neumaier_sum(soil.chem_toxin_energy)
        )

    def soil_m() -> float:
        return neumaier_sum(soil.mineral_inorg) + neumaier_sum(soil.mineral_org)

    e0 = soil_e_food()
    m0 = soil_m()
    sun0 = soil.cumulative_sun_absorbed
    loss0 = soil.cumulative_soil_loss

    for t in range(120):
        soil.step(
            I_sun_base=0.015,
            time_of_day=(t % 60) / 60.0,
            season_mult=1.0,
            p_sprout_override=0.0,
            p_fungus_override=0.0,
        )

    e1 = soil_e_food()
    m1 = soil_m()
    expected_e = e0 + (soil.cumulative_sun_absorbed - sun0) - (soil.cumulative_soil_loss - loss0)
    assert abs(e1 - expected_e) < CONSERVATION_TOL
    assert abs(m1 - m0) < CONSERVATION_TOL
    # Toxin energy must have decayed conservatively into detritus
    assert neumaier_sum(soil.chem_toxin_energy) < 0.25 * 100.0


def test_world_dual_conservation_e_and_m_under_1e9() -> None:
    cfg = WorldConfig(
        initial_blobs=36,
        ticks_per_day=120,
        daily_food_spawn=180,
        legacy_guild_scaffolding=False,
    )
    net = NetworkConfig(depth=2, width=24, recurrent_dim=4)
    world = SimulationWorld(world_cfg=cfg, net_cfg=net, seed=31)
    try:
        world.step(180)
        e_ledger = world.get_energy_ledger()
        m_ledger = world.get_mineral_ledger()

        for k in V4_ENERGY_LEDGER_KEYS:
            assert k in e_ledger, f"Missing v4 energy ledger key: {k}"
        for k in V5_EXTRA_ENERGY_LEDGER_KEYS:
            assert k in e_ledger, f"Missing v5 energy ledger key: {k}"
        for k in MINERAL_LEDGER_KEYS:
            assert k in m_ledger, f"Missing mineral ledger key: {k}"

        assert abs(float(e_ledger["drift_error_exact"])) < CONSERVATION_TOL
        assert abs(float(m_ledger["mineral_drift"])) < CONSERVATION_TOL
        assert e_ledger["conservation_ok"] is True
        assert m_ledger["mineral_ok"] is True
    finally:
        world.close()
