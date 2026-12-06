"""Pillar 4 Tests: Co-Evolving Pathogens, 6D S^5 Immunity, Diploid MHC & Endosymbiont Bridge."""

from __future__ import annotations

import numpy as np
import pytest

from blob_sim.pathogens import (
    BETA_0,
    ENDOSYMB_NU_MAX,
    ENDOSYMB_VERT_MIN,
    ENERGY_PER_FOOD,
    HELPER_FLORA_DIGEST,
    HELPER_MINERAL_RECYCLE,
    HELPER_NONE,
    HELPER_TOXIN_DETOX,
    HYPERSPHERE_RADIUS,
    IMMUNE_CLEARANCE_RATE,
    IMMUNE_SIGMA,
    NU_50,
    NU_MAX,
    NU_MIN,
    ZOONOTIC_DAILY_RATE,
    HostImmuneState,
    PathogenPool,
    anderson_may_beta_numba,
    hamilton_zuk_cue_numba,
    inherit_mhc_diploid,
    mhc_affinity_numba,
    mhc_heterozygosity,
    random_s5,
)


def test_s5_hypersphere_and_anderson_may_tradeoff() -> None:
    rng = np.random.default_rng(404)
    eps = random_s5(rng, (128,))
    norms = np.linalg.norm(eps, axis=1)
    assert np.max(np.abs(norms - HYPERSPHERE_RADIUS)) < 1e-5

    assert BETA_0 == pytest.approx(0.18, abs=1e-12)
    assert IMMUNE_CLEARANCE_RATE == pytest.approx(0.026, abs=1e-12)
    assert IMMUNE_SIGMA == pytest.approx(0.65, abs=1e-12)
    assert ZOONOTIC_DAILY_RATE == pytest.approx(0.015, abs=1e-12)
    assert ENDOSYMB_NU_MAX == pytest.approx(0.0008, abs=1e-12)
    assert ENDOSYMB_VERT_MIN == pytest.approx(0.45, abs=1e-12)

    b_min = anderson_may_beta_numba(NU_MIN)
    b_50 = anderson_may_beta_numba(NU_50)
    b_max = anderson_may_beta_numba(NU_MAX)
    assert b_50 == pytest.approx(0.5 * BETA_0, abs=1e-12)
    assert b_min < b_50 < b_max

    assert hamilton_zuk_cue_numba(0.0) == pytest.approx(1.0, abs=1e-12)
    assert hamilton_zuk_cue_numba(0.5) == pytest.approx(-0.2, abs=1e-12)
    assert hamilton_zuk_cue_numba(0.9) == pytest.approx(-1.0, abs=1e-12)


def test_diploid_mhc_heterozygote_advantage_and_mendelian_inheritance() -> None:
    rng = np.random.default_rng(505)
    strains = random_s5(rng, (2000,))
    mem = np.zeros((3, 6), dtype=np.float32)
    w = np.zeros(3, dtype=np.float32)

    a = random_s5(rng)
    b_anti = -a
    assert mhc_heterozygosity(a, a) == pytest.approx(0.0, abs=1e-6)
    assert mhc_heterozygosity(a, b_anti) == pytest.approx(1.0, abs=1e-6)

    homo_mean = float(np.mean([mhc_affinity_numba(a, a, mem, w, strains[i]) for i in range(2000)]))
    het_mean = float(np.mean([mhc_affinity_numba(a, b_anti, mem, w, strains[i]) for i in range(2000)]))
    assert het_mean > 1.45 * homo_mean

    ca, cb = inherit_mhc_diploid(a, a, b_anti, b_anti, rng=rng, mut_sigma=0.0, mut_prob=0.0)
    assert mhc_heterozygosity(ca, cb) == pytest.approx(1.0, abs=1e-5)

    # Scientific Ablation (Zaman et al. 2014 Red Queen): Sexual Mendelian recombination of two homozygous lineages
    # yields strictly higher mean immune affinity & heterozygosity than clonal selfing against novel S^5 strains!
    clonal_affs = []
    sexual_affs = []
    for k in range(300):
        # Clonal offspring retains homozygous (a, a)
        c_a, c_b = inherit_mhc_diploid(a, a, None, None, rng=rng, mut_sigma=0.05, mut_prob=0.10)
        # Sexual offspring recombines (a, a) x (b_anti, b_anti)
        s_a, s_b = inherit_mhc_diploid(a, a, b_anti, b_anti, rng=rng, mut_sigma=0.05, mut_prob=0.10)
        ep = strains[k]
        clonal_affs.append(mhc_affinity_numba(c_a, c_b, mem, w, ep))
        sexual_affs.append(mhc_affinity_numba(s_a, s_b, mem, w, ep))
    assert float(np.mean(sexual_affs)) > float(np.mean(clonal_affs)) * 1.35


def test_endosymbiont_transition_gate_and_helper_bonuses() -> None:
    rng = np.random.default_rng(606)
    pool = PathogenPool(max_strains=64, ny=60, nx=80)

    # Virulent vertical parasite CANNOT become endosymbiont
    s_vir = pool.register_strain(
        virulence=0.0015, trans_contact=0.1, trans_env=0.1, trans_vert=0.8,
        helper_trait=HELPER_FLORA_DIGEST, helper_strength=0.20, rng=rng,
    )
    assert pool.can_become_endosymbiont(s_vir) is False
    assert int(pool.helper_trait[s_vir]) == HELPER_NONE

    # Mild horizontal parasite CANNOT become endosymbiont
    s_hor = pool.register_strain(
        virulence=0.0002, trans_contact=0.5, trans_env=0.2, trans_vert=0.3,
        helper_trait=HELPER_TOXIN_DETOX, helper_strength=0.20, rng=rng,
    )
    assert pool.can_become_endosymbiont(s_hor) is False
    assert int(pool.helper_trait[s_hor]) == HELPER_NONE

    # Benign vertical strain (nu_s < 0.0004 & trans_vert > 0.60) unlocks helper trait
    s_ok = pool.register_strain(
        virulence=0.0002, trans_contact=0.1, trans_env=0.1, trans_vert=0.8,
        helper_trait=HELPER_TOXIN_DETOX, helper_strength=0.18, rng=rng,
    )
    assert pool.can_become_endosymbiont(s_ok) is True
    bonuses = pool.compute_endosymbiont_bonuses(s_ok, 0.18)
    assert bonuses[2] == pytest.approx(0.18, abs=1e-6)
    assert bonuses[0] == 0.0 and bonuses[1] == 0.0 and bonuses[3] == 0.0


def test_pathogen_siphoning_somatic_maturation_and_exact_conservation() -> None:
    rng = np.random.default_rng(707)
    for n in (48, 200):  # Both serial (<128) and parallel (>=128) paths
        pool = PathogenPool(max_strains=64, ny=60, nx=80)
        s_ep = pool.register_strain(virulence=0.0028, trans_contact=0.5, trans_env=0.4, trans_vert=0.1, rng=rng)
        s_sy = pool.register_strain(
            virulence=0.0002, trans_contact=0.1, trans_env=0.1, trans_vert=0.8,
            helper_trait=HELPER_MINERAL_RECYCLE, helper_strength=0.16, rng=rng,
        )

        hosts = HostImmuneState(cap=n, rng=rng)
        alive = np.ones(n, dtype=np.bool_)
        x = rng.uniform(0.0, 8000.0, size=n).astype(np.float32)
        y = rng.uniform(0.0, 6000.0, size=n).astype(np.float32)
        energy = rng.uniform(60.0, 110.0, size=n).astype(np.float64)
        mineral = rng.uniform(0.5, 1.1, size=n).astype(np.float64)
        g_imm = rng.uniform(0.3, 0.9, size=n).astype(np.float32)
        g_armor = rng.uniform(0.0, 0.8, size=n).astype(np.float32)

        hosts.inf_strain[: n // 2] = s_ep
        hosts.inf_load[: n // 2] = np.float32(0.35)
        hosts.inf_strain[n // 2 : n // 2 + 4] = s_sy
        hosts.inf_load[n // 2 : n // 2 + 4] = np.float32(0.10)

        soil_det = np.zeros((60, 80), dtype=np.float64)
        soil_morg = np.zeros((60, 80), dtype=np.float64)

        e0 = float(np.sum(energy) + np.sum(hosts.inf_energy) + np.sum(soil_det) * ENERGY_PER_FOOD)
        m0 = float(np.sum(mineral) + np.sum(hosts.inf_mineral) + np.sum(soil_morg))
        diss_blob = 0.0
        symb_conv = 0

        for t in range(120):
            res = pool.step_tick(
                n, 1, 100.0, alive, x, y, energy, mineral, g_imm,
                hosts.mhc_a, hosts.mhc_b, hosts.imm_mem, hosts.imm_mem_w,
                hosts.inf_strain, hosts.inf_load, hosts.inf_energy, hosts.inf_mineral,
                hosts.symb_strain, hosts.symb_strength, soil_det, soil_morg,
                rng=rng, run_env_transmission=(t % 5 == 0),
            )
            diss_blob += res["dissipation_blob_e"]
            symb_conv += res["symb_converted_count"]

        e1 = float(np.sum(energy) + np.sum(hosts.inf_energy) + np.sum(soil_det) * ENERGY_PER_FOOD + diss_blob)
        m1 = float(np.sum(mineral) + np.sum(hosts.inf_mineral) + np.sum(soil_morg))
        assert abs(e1 - e0) < 1e-9
        assert abs(m1 - m0) < 1e-9
        assert symb_conv >= 4
        assert float(np.max(hosts.imm_mem_w[: n // 2])) > 0.4, "3-slot somatic memory must mature during infection"

        # 2x intra-colony contact transmission & death conservation handoff
        src = np.arange(0, 16, dtype=np.int32)
        dst = np.arange(n - 16, n, dtype=np.int32)
        bonded = np.ones(16, dtype=np.bool_)
        pool.apply_contact_transmission(
            src, dst, bonded, alive, g_armor,
            hosts.mhc_a, hosts.mhc_b, hosts.imm_mem, hosts.imm_mem_w,
            hosts.inf_strain, hosts.inf_load, hosts.inf_energy, hosts.inf_mineral,
            rng=rng, current_tick=120,
        )
        if hosts.inf_energy[0] > 0.0:
            ce, cm, _, _ = pool.release_host_pathogen_on_death(
                int(hosts.inf_strain[0]), float(hosts.inf_load[0]),
                float(hosts.inf_energy[0]), float(hosts.inf_mineral[0]), 5, 5,
            )
            assert ce * ENERGY_PER_FOOD == pytest.approx(float(hosts.inf_energy[0]), abs=1e-12)
            assert cm == pytest.approx(float(hosts.inf_mineral[0]), abs=1e-12)
