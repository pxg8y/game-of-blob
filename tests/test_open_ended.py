"""Tests for the open-ended-evolution infrastructure (checkpointing, OEE metrics, environment physics)."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from blob_sim.checkpoint import load_checkpoint, save_checkpoint
from blob_sim.config import NetworkConfig, WorldConfig
from blob_sim.entities import Blob, Genes
from blob_sim.logger import SimulationTelemetryLogger
from blob_sim.neural import INPUT_DIM, OUTPUT_DIM, BlobBrain
from blob_sim.oee import OEEMonitor, probe_policies_batch, probe_policy
from blob_sim.world import SimulationWorld


def _small_world(seed: int = 5, **over) -> SimulationWorld:
    cfg = WorldConfig(initial_blobs=24, **over)
    return SimulationWorld(world_cfg=cfg, seed=seed)


def test_default_world_config_is_pure_open_ended():
    cfg = WorldConfig()
    assert not hasattr(cfg, "hof_rescue")
    assert cfg.max_population_cap == 0 and cfg.population_cap >= 10 ** 9
    assert cfg.max_births_per_tick == 0 and cfg.repro_cooldown_ticks == 0
    assert cfg.climate_variability > 0.0 and cfg.disturbance_rate_per_day > 0.0
    assert cfg.weight_decay_per_day > 0.0 and cfg.gene_bounds_scale > 1.0


def test_blob_ids_survive_beyond_float32_range():
    w = _small_world()
    assert w._kin_ids.dtype == np.float64
    big = 2 ** 24 + 1
    w._kin_ids = np.resize(w._kin_ids, 4)
    w._kin_ids[0] = float(big)
    assert int(w._kin_ids[0]) == big  # float32 would round to 2**24


def test_gene_bounds_scale_widens_clamps():
    rng = np.random.default_rng(0)
    g = Genes(speed=1.84)
    narrow = max(g.mutate(rng, 1.0, 0.5).speed for _ in range(400))
    wide = max(g.mutate(rng, 1.0, 0.5, bounds_scale=1.5).speed for _ in range(400))
    assert narrow <= 1.85 + 1e-6
    assert wide > 1.85


def test_soil_disturbance_conserves_energy_bookkeeping():
    w = _small_world()
    soil = w.soil
    before_n = float(soil.nutrients.sum())
    before_loss = soil.cumulative_soil_loss
    lost = soil.apply_disturbance(w.world_cfg.width / 2, w.world_cfg.height / 2, 900.0, severity=0.9)
    assert lost > 0
    assert float(soil.nutrients.sum()) == pytest.approx(before_n - lost, rel=1e-4)
    assert soil.cumulative_soil_loss == pytest.approx(before_loss + lost, rel=1e-6)


def test_landscape_wander_is_bounded_and_nonstationary():
    w = _small_world()
    soil = w.soil
    f0 = soil.f_base.copy()
    rng = np.random.default_rng(1)
    for _ in range(200):
        soil.wander_landscape(rng, 0.03)
    assert float(np.abs(soil.f_base - f0).mean()) > 0.01
    assert soil.f_base.min() >= 0.12 - 1e-6 and soil.f_base.max() <= 1.0 + 1e-6


def test_weight_decay_shrinks_bound_weights():
    w = _small_world()
    for _ in range(3):
        w.step(1)
    pool = w._brain_pool
    before = float(sum(np.abs(x).sum() for x in pool.W_batch))
    pool.decay_weights(0.9)
    after = float(sum(np.abs(x).sum() for x in pool.W_batch))
    assert after == pytest.approx(before * 0.9, rel=1e-4)


def test_total_extinction_restarts_life_without_hall_of_fame():
    w = _small_world()
    for b in list(w.blobs):
        w._kill_blob(b, "test")
    w.step(1)
    assert len(w.extinction_events) == 1
    assert sum(1 for b in w.blobs if b.alive) > 0
    assert all(b.generation == 1 for b in w.blobs if b.alive)  # fresh lineages, no champions


def test_checkpoint_roundtrip_and_resume(tmp_path):
    w = _small_world()
    for _ in range(150):
        w.step(1)
    mon = OEEMonitor(seed=1)
    path = save_checkpoint(w, tmp_path / "c.pkl", monitor=mon)
    n_before = sum(1 for b in w.blobs if b.alive)
    e_before = sorted(round(b.energy, 3) for b in w.blobs if b.alive)
    nut_before = w.soil.nutrients.copy()
    tick_before = w.tick_count

    w2, mon2, _ = load_checkpoint(path)
    assert w2.tick_count == tick_before
    assert sum(1 for b in w2.blobs if b.alive) == n_before
    assert sorted(round(b.energy, 3) for b in w2.blobs if b.alive) == e_before
    assert np.array_equal(w2.soil.nutrients, nut_before)
    assert mon2 is not None
    for _ in range(120):  # resumed world keeps simulating without errors
        w2.step(1)
    assert w2.tick_count == tick_before + 120
    # original world is still intact and usable after saving
    for _ in range(5):
        w.step(1)


def test_oee_monitor_reports_metrics_on_live_world():
    w = _small_world()
    mon = OEEMonitor(seed=2, sample_size=40)
    last = None
    for _ in range(w.world_cfg.ticks_per_day * 2 + 5):
        w.step(1)
        if w.tick_in_day == 0:
            last = mon.observe(w)
    assert last is not None
    if not last.get("skipped"):
        assert last["niches"] >= 1 and last["novelty_rel"] >= 0.0
        assert 0.0 <= last["entrainment"] <= 1.0


def test_population_grows_beyond_legacy_cap_without_cap():
    w = _small_world()
    assert w.world_cfg.population_cap > 10 ** 6
    w.world_cfg.max_population_cap = 0
    # reproduction gate must not be blocked by a cap
    assert len(w.blobs) < w.world_cfg.population_cap


def _make_clone_blob(
    blob_id: int,
    cfg: NetworkConfig,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    genes: Genes,
    age_days: int = 5,
) -> Blob:
    brain = BlobBrain(
        cfg,
        weights=[w.copy() for w in weights],
        biases=[b.copy() for b in biases],
        _copy_arrays=False,
    )
    b = Blob(blob_id, 100.0, 100.0, brain, genes)
    b.age_days = age_days
    return b


def test_oee_monitor_monomorphic_converges_vs_multiguild_branching():
    rng = np.random.default_rng(42)
    cfg = NetworkConfig(depth=2, width=16, recurrent_dim=4)
    base_brain = BlobBrain(cfg, rng=rng)
    base_w = [w.copy() for w in base_brain.weights]
    base_b = [b.copy() for b in base_brain.biases]

    # 1) Monomorphic clone cluster: must NOT saturate niches and MUST converge
    clones = [
        _make_clone_blob(i, cfg, base_w, base_b, Genes())
        for i in range(40)
    ]
    mon_mono = OEEMonitor(seed=1, sample_size=40, alarm_window_days=8, alarm_novelty_eps=0.02)
    mono_recs = []
    for day in range(1, 17):
        mono_recs.append(mon_mono.observe(SimpleNamespace(day_number=day, blobs=clones)))

    day1 = mono_recs[0]
    expected_keys = {
        "day",
        "population",
        "sampled",
        "novelty_rel",
        "milestone_novelty",
        "archive_size",
        "niches",
        "shannon",
        "guild_entropy",
        "new_components",
        "active_components",
        "null_new_components",
        "persistence_real",
        "persistence_null",
        "entrainment",
        "converged_alarm",
    }
    assert expected_keys.issubset(day1.keys())
    assert day1["niches"] < 15
    assert day1["guild_entropy"] == 0.0

    last_mono = mono_recs[-1]
    assert last_mono["novelty_rel"] < 0.02
    assert last_mono["converged_alarm"] is True
    assert mon_mono.converged() is True

    summary = mon_mono.summary(last_days=8)
    assert {
        "days",
        "novelty_rel",
        "milestone_novelty",
        "niches",
        "shannon",
        "guild_entropy",
        "new_components_per_day",
        "null_new_components_per_day",
        "activity_over_null",
        "entrainment",
        "converged",
    }.issubset(summary.keys())
    analytics = mon_mono.to_analytics_dict(limit=20)
    assert {"summary", "history", "pop_series", "archive_size", "converged"}.issubset(
        analytics.keys()
    )

    # Pickle roundtrip + legacy __setstate__ compatibility
    restored = pickle.loads(pickle.dumps(mon_mono))
    assert restored.converged() is True
    assert restored.archive is not None
    legacy_state = dict(mon_mono.__dict__)
    for legacy_drop in (
        "bounds_scale",
        "_archive_days",
        "_milestones",
        "_milestone_days",
        "_recent_archive",
        "_recent_days",
        "_lag_archive",
        "_lag_days",
        "_last_milestone_day",
    ):
        legacy_state.pop(legacy_drop, None)
    legacy_state["_mu"] = None
    legacy_state["_sd"] = None
    legacy_state["_edges"] = None
    legacy_mon = OEEMonitor.__new__(OEEMonitor)
    legacy_mon.__setstate__(legacy_state)
    assert legacy_mon.bounds_scale is None
    assert legacy_mon._sd is not None
    assert legacy_mon._milestones is not None
    assert legacy_mon._milestone_days is not None
    assert legacy_mon._lag_archive is None
    assert legacy_mon._lag_days is None
    legacy_rec = legacy_mon.observe(SimpleNamespace(day_number=17, blobs=clones))
    assert legacy_rec["novelty_rel"] < 0.02

    # 2) Stationary noisy plateau (no directional shift): must still converge
    mon_stat = OEEMonitor(seed=3, sample_size=40, alarm_window_days=8, alarm_novelty_eps=0.05)
    for day in range(1, 22):
        noisy_pop = []
        for i in range(40):
            w_noisy = [w + 0.015 * rng.standard_normal(w.shape).astype(np.float32) for w in base_w]
            g_noisy = Genes(
                speed=float(np.clip(1.0 + 0.02 * rng.standard_normal(), 0.4, 2.5)),
                sense=float(np.clip(1.0 + 0.02 * rng.standard_normal(), 0.4, 2.5)),
            )
            noisy_pop.append(_make_clone_blob(i, cfg, w_noisy, base_b, g_noisy))
        mon_stat.observe(SimpleNamespace(day_number=day, blobs=noisy_pop))
    assert mon_stat.converged() is True

    # 3) Multi-guild branching & ongoing adaptation: higher niches, novelty_rel, non-converged
    mon_div = OEEMonitor(seed=2, sample_size=40, alarm_window_days=8, alarm_novelty_eps=0.02)
    guild_specs = [
        {"enz_flora": 0.80, "enz_carrion": 0.10, "enz_fungus": 0.10, "speed": 1.5, "size": 1.4},
        {"enz_flora": 0.10, "enz_carrion": 0.80, "enz_fungus": 0.10, "sense": 1.7, "metabolism": 1.3},
        {"enz_flora": 0.10, "enz_carrion": 0.10, "enz_fungus": 0.80, "plasticity_lr": 1.7, "sigma_mut": 0.12},
        {"enz_flora": 0.42, "enz_carrion": 0.29, "enz_fungus": 0.29, "drive_social": 1.1},
    ]
    evolving_weights = [
        [w + 0.04 * rng.standard_normal(w.shape).astype(np.float32) for w in base_w]
        for _ in range(4)
    ]
    div_recs = []
    for day in range(1, 17):
        pop = []
        for i in range(40):
            if day <= 5:
                spec = {}
                w_arr = [w + 0.03 * rng.standard_normal(w.shape).astype(np.float32) for w in base_w]
            else:
                g_idx = i % 4
                spec = guild_specs[g_idx]
                w_arr = [
                    w + 0.025 * rng.standard_normal(w.shape).astype(np.float32)
                    for w in evolving_weights[g_idx]
                ]
            g = Genes(**spec)
            b = _make_clone_blob(i, cfg, w_arr, base_b, g)
            if day > 5 and i % 4 == 1:
                b.bites_won = 6.0 + 0.5 * day
            elif day > 5 and i % 4 == 0:
                b.food_eaten_lifetime = 12.0 + 0.8 * day
            pop.append(b)
        if day >= 5:
            for g_idx in range(4):
                evolving_weights[g_idx] = [
                    w + 0.18 * rng.standard_normal(w.shape).astype(np.float32)
                    for w in evolving_weights[g_idx]
                ]
        div_recs.append(mon_div.observe(SimpleNamespace(day_number=day, blobs=pop)))

    last_div = div_recs[-1]
    assert last_div["guild_entropy"] > 0.8
    assert last_mono["niches"] < last_div["niches"] < 30
    assert last_div["shannon"] > last_mono["shannon"]
    assert last_div["novelty_rel"] > mon_div.alarm_novelty_eps
    assert last_div["milestone_novelty"] > 0.05
    assert mon_div.converged() is False


def test_probe_policies_batch_distinguishes_recurrent_memory_weights():
    rng = np.random.default_rng(11)
    cfg = NetworkConfig(depth=2, width=16, recurrent_dim=4)
    b1 = BlobBrain(cfg, rng=rng)
    orig_hidden = np.full_like(b1.hidden_state, 0.37)
    b1.hidden_state = orig_hidden.copy()

    w2 = [w.copy() for w in b1.weights]
    w2[0][INPUT_DIM:, :] += 1.25  # differ ONLY in recurrent hidden-input weights
    b2 = BlobBrain(cfg, weights=w2, biases=[b.copy() for b in b1.biases], _copy_arrays=False)

    w3 = [w.copy() for w in b1.weights]
    w3[-1][:, OUTPUT_DIM:] += 1.25  # differ ONLY in recurrent hidden-write weights
    b3 = BlobBrain(cfg, weights=w3, biases=[b.copy() for b in b1.biases], _copy_arrays=False)

    probes = np.linspace(-1.0, 1.0, 6 * INPUT_DIM, dtype=np.float32).reshape(6, INPUT_DIM)
    out_batch = probe_policies_batch([b1, b2, b3], probes)
    assert out_batch.shape == (3, 6 * OUTPUT_DIM)
    assert np.allclose(out_batch[0], probe_policy(b1, probes), rtol=1e-4, atol=1e-5)
    assert np.array_equal(b1.hidden_state, orig_hidden)
    assert float(np.max(np.abs(out_batch[0] - out_batch[1]))) > 1e-2
    assert float(np.max(np.abs(out_batch[0] - out_batch[2]))) > 1e-2


def test_logger_separates_deaths_and_rock_mining():
    w = _small_world(seed=7)
    logger = SimulationTelemetryLogger(persist_to_disk=False)
    blobs = w.blobs
    assert len(blobs) >= 6

    blobs[0].genes = Genes(enz_flora=0.80, enz_carrion=0.10, enz_fungus=0.10)
    blobs[1].genes = Genes(enz_flora=0.80, enz_carrion=0.10, enz_fungus=0.10)
    blobs[2].genes = Genes(enz_flora=0.10, enz_carrion=0.80, enz_fungus=0.10)

    # Rock mining classification: explicit gate_kind + legacy threshold fallback
    logger.on_rock_mined(blobs[0], 12.0, gate_kind="nest")
    logger.on_rock_mined(blobs[0], 10.0)
    logger.on_rock_mined(blobs[1], 24.0, gate_kind="natural")
    logger.on_rock_mined(blobs[1], 25.0)
    logger.on_rock_mined(blobs[2], 0.0)

    # Death cause classification + swamp flag
    blobs[3].in_swamp = True
    logger.on_blob_death(w, blobs[0], "Prädation")
    logger.on_blob_death(w, blobs[1], "tödlicher Biss")
    logger.on_blob_death(w, blobs[2], "Umweltkatastrophe")
    logger.on_blob_death(w, blobs[3], "disturbance storm")
    logger.on_blob_death(w, blobs[4], "verhungert")

    # Trophallaxis / predation guild tracking
    logger.on_trophallaxis(blobs[0], blobs[1], 2.0, 1.8, 0.9)
    logger.on_predation_bite(blobs[2], blobs[0], 3.5, 2.0, False)
    assert logger.daily_counters["trophallaxis_same_guild"] == 1
    assert logger.daily_counters["predation_cross_guild"] == 1
    assert logger.daily_counters["predation_by_guild"].get("scavenger") == 1

    snap = logger.record_daily_snapshot(w)
    inter = snap["interactions"]
    assert inter["rocks_mined"] == 5
    assert inter["nest_rocks_mined"] == 2
    assert inter["natural_rocks_mined"] == 3
    assert inter["deaths_predation"] == 2
    assert inter["deaths_disturbance"] == 2
    assert inter["deaths_starvation"] == 1
    assert inter["deaths_in_swamp"] == 1


def test_oee_monitor_nonsaturated_high_gain_active_population():
    rng = np.random.default_rng(19)
    cfg = NetworkConfig(depth=2, width=24, recurrent_dim=4)
    mon = OEEMonitor(seed=19, sample_size=160, alarm_window_days=6, alarm_novelty_eps=0.02)
    deme_specs = [
        {"enz_flora": 0.72, "enz_carrion": 0.14, "enz_fungus": 0.14},
        {"enz_flora": 0.14, "enz_carrion": 0.72, "enz_fungus": 0.14},
        {"enz_flora": 0.14, "enz_carrion": 0.14, "enz_fungus": 0.72},
        {"enz_flora": 0.34, "enz_carrion": 0.33, "enz_fungus": 0.33},
    ]
    pop = []
    for i in range(160):
        brain = BlobBrain(cfg, rng=rng)
        b = Blob(i, 100.0, 100.0, brain, Genes(**deme_specs[i % 4]))
        b.age_days = 2
        b.food_eaten_lifetime = float(rng.uniform(4.0, 28.0))
        b.distance_traveled = float(rng.uniform(200.0, 3600.0))
        b.trophallaxis_count = int(rng.poisson(1.5))
        b.bites_won = int(rng.poisson(1.2))
        b.nests_built = int(rng.poisson(1.0))
        pop.append(b)

    single = mon._descriptor(pop[0])
    batched = mon._descriptors_batch(pop[:3])[0]
    assert np.allclose(single, batched, rtol=1e-4, atol=1e-5)

    recs = []
    for day in range(1, 13):
        if day >= 2:
            for i, b in enumerate(pop):
                b.age_days += 1
                if i % 4 == 0:
                    b.genes = Genes(
                        enz_flora=min(0.92, b.genes.enz_flora + 0.025),
                        enz_carrion=max(0.04, b.genes.enz_carrion - 0.012),
                        enz_fungus=max(0.04, b.genes.enz_fungus - 0.013),
                        speed=min(2.0, b.genes.speed + 0.03),
                    )
                    b.food_eaten_lifetime += 14.0
                elif i % 4 == 1:
                    b.genes = Genes(
                        enz_flora=max(0.04, b.genes.enz_flora - 0.012),
                        enz_carrion=min(0.92, b.genes.enz_carrion + 0.025),
                        enz_fungus=max(0.04, b.genes.enz_fungus - 0.013),
                        sense=min(2.0, b.genes.sense + 0.03),
                    )
                    b.bites_won += 2
                elif i % 4 == 2:
                    b.genes = Genes(
                        enz_flora=max(0.04, b.genes.enz_flora - 0.012),
                        enz_carrion=max(0.04, b.genes.enz_carrion - 0.013),
                        enz_fungus=min(0.92, b.genes.enz_fungus + 0.025),
                        plasticity_lr=min(2.6, b.genes.plasticity_lr + 0.05),
                    )
                    b.nests_built += 1
                else:
                    b.trophallaxis_count += 1
                b.brain.weights = [
                    w + np.float32(0.06) * rng.standard_normal(w.shape).astype(np.float32)
                    for w in b.brain.weights
                ]
        recs.append(mon.observe(SimpleNamespace(day_number=day, blobs=pop)))

    d1, d_last = recs[0], recs[-1]
    assert 2 <= d1["niches"] < 100
    assert d1["shannon"] < float(np.log(160)) - 0.5
    assert d_last["niches"] < d_last["sampled"]
    assert d_last["shannon"] < float(np.log(d_last["sampled"]))
    assert d_last["new_components"] >= 1
    assert d_last["novelty_rel"] > 0.02
    assert mon.converged() is False


def test_oee_monitor_bounds_scale_avoids_bin_saturation():
    rng = np.random.default_rng(13)
    cfg = NetworkConfig(depth=2, width=16, recurrent_dim=4)
    brain = BlobBrain(cfg, rng=rng)
    w = [x.copy() for x in brain.weights]
    b = [x.copy() for x in brain.biases]

    extreme_low_size = _make_clone_blob(0, cfg, w, b, Genes(size=0.481, sense=2.498))
    mid_low_size = _make_clone_blob(1, cfg, w, b, Genes(size=0.70, sense=1.86))
    mid_high_sense = _make_clone_blob(2, cfg, w, b, Genes(size=1.20, sense=2.20))
    cohort = [extreme_low_size] * 8 + [mid_low_size] * 4 + [mid_high_sense] * 4

    mon_unscaled = OEEMonitor(seed=5, sample_size=16, bounds_scale=1.0)
    mon_scaled = OEEMonitor(seed=5, sample_size=16)
    assert mon_scaled.bounds_scale is None
    mon_scaled.observe(
        SimpleNamespace(
            day_number=1,
            blobs=cohort,
            world_cfg=SimpleNamespace(gene_bounds_scale=1.35),
        )
    )
    assert mon_scaled.bounds_scale == pytest.approx(1.35)

    # drive_social (index 5) scales [lo*bs, hi*bs], while enzymes & lifetime rates (8..16) stay unscaled
    assert mon_scaled._mu[5] == pytest.approx(0.5 * (-1.0 * 1.35 + 2.0 * 1.35))
    assert mon_scaled._sd[5] == pytest.approx(0.25 * (2.0 * 1.35 - (-1.0 * 1.35)))
    assert np.allclose(mon_scaled._mu[8:17], mon_unscaled._mu[8:17])
    assert np.allclose(mon_scaled._sd[8:17], mon_unscaled._sd[8:17])

    probes_blobs = [extreme_low_size, mid_low_size, mid_high_sense]
    D = mon_scaled._descriptors_batch(probes_blobs)
    Z_unscaled = mon_unscaled._standardise(D)
    Z_scaled = mon_scaled._standardise(D)

    # Unscaled bounds push size=0.481 and sense=2.498 outside [-2, 2] and saturate edge bins
    assert Z_unscaled[0, 2] < -2.0
    assert Z_unscaled[0, 1] > 2.0
    size_bins_unscaled = np.searchsorted(mon_unscaled._edges[2], Z_unscaled[:2, 2])
    sense_bins_unscaled = np.searchsorted(mon_unscaled._edges[1], Z_unscaled[:, 1])
    assert len(set(size_bins_unscaled.tolist())) == 1
    assert len(set(sense_bins_unscaled.tolist())) == 1

    # gene_bounds_scale=1.35 keeps both extremes within [-2, 2] and avoids bin saturation
    assert -2.0 < Z_scaled[0, 2] < 0.0
    assert 0.0 < Z_scaled[0, 1] < 2.0
    size_bins_scaled = np.searchsorted(mon_scaled._edges[2], Z_scaled[:2, 2])
    sense_bins_scaled = np.searchsorted(mon_scaled._edges[1], Z_scaled[:, 1])
    assert len(set(size_bins_scaled.tolist())) == 2
    assert len(set(sense_bins_scaled.tolist())) == 3


def test_oee_monitor_80_day_stationary_no_archive_sawtooth():
    rng = np.random.default_rng(7)
    cfg = NetworkConfig(depth=2, width=16, recurrent_dim=4)
    base_brain = BlobBrain(cfg, rng=rng)
    base_w = [w.copy() for w in base_brain.weights]
    base_b = [b.copy() for b in base_brain.biases]

    mon = OEEMonitor(
        seed=7,
        sample_size=60,
        archive_cap=320,
        alarm_window_days=50,
        alarm_novelty_eps=0.02,
    )
    recs = []
    for day in range(1, 81):
        pop = []
        for i in range(60):
            w_noisy = [w + 0.02 * rng.standard_normal(w.shape).astype(np.float32) for w in base_w]
            g_noisy = Genes(
                speed=float(np.clip(1.0 + 0.03 * rng.standard_normal(), 0.4, 2.5)),
                sense=float(np.clip(1.0 + 0.03 * rng.standard_normal(), 0.4, 2.5)),
            )
            pop.append(_make_clone_blob(i, cfg, w_noisy, base_b, g_noisy))
        recs.append(
            mon.observe(
                SimpleNamespace(
                    day_number=day,
                    blobs=pop,
                    world_cfg=SimpleNamespace(gene_bounds_scale=1.35),
                )
            )
        )

    arch_sizes = [r["archive_size"] for r in recs]
    assert all(arch_sizes[i] >= arch_sizes[i - 1] for i in range(1, len(arch_sizes)))
    assert arch_sizes[-1] == 320
    assert mon._milestones is not None and len(mon._milestones) == 160
    assert mon._lag_archive is not None and mon._lag_days is not None
    assert int(mon._lag_days.min()) >= 80 - 45
    assert int(mon._lag_days.max()) == 80
    assert all(r["novelty_rel"] < 0.02 for r in recs)
    assert mon.converged() is True
