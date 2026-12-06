"""Regression tests guaranteeing bit-identical simulation results across all speed levels.

Verifies that every UI speed setting (`1x`, `2x`, `5x`, `15x`, `45x`, `150x`, `500x`),
dynamic mid-run speed changes, connected WebSocket clients (v1, v2, viewport-culled v2, lite),
REST inspection endpoints (`/api/state`, `/api/analytics`, `/api/export`, coupling/phylogeny/climate),
blob selection (`select_blob`), storm disturbances at day rollover, `learning_rate=0.0`, and
legacy guild scaffolding mode all produce 100% SHA-256 bit-identical world states.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from blob_sim.config import NetworkConfig, TrainingPreferences, WorldConfig
from blob_sim.server import DEFAULT_V2_MAP_MASK, SimulationController
from blob_sim.world import SimulationWorld


def _world_state_sha256(world: SimulationWorld) -> str:
    """Compute a comprehensive SHA-256 digest covering all simulation state & RNG streams."""
    h = hashlib.sha256()

    def feed(tag: str, val: Any) -> None:
        h.update(tag.encode("utf-8"))
        if isinstance(val, np.ndarray):
            h.update(np.ascontiguousarray(val).tobytes())
        else:
            h.update(repr(val).encode("utf-8"))

    feed("meta", (world.tick_count, world.day_number, world.tick_in_day, world._next_blob_id))

    n = world.blob_soa.count
    feed("n_blobs", n)
    soa = world.blob_soa
    for attr in (
        "id", "x", "y", "vx", "vy", "heading", "energy", "max_energy",
        "mineral", "mineral_cap", "food_today", "surplus_food", "stomach_mineral",
        "surplus_mineral", "size", "speed", "sense", "hue", "signal", "sprint",
        "age_ticks", "ticks_since_meal", "generation", "life_stage", "is_torpor",
        "in_swamp", "hit_rock", "infection_strain", "infection_load", "infection_mineral",
        "symbiont_strain", "symbiont_strength", "last_reward", "cumulative_reward",
        "enz_flora", "enz_carrion", "enz_fungus", "detox_vec", "detox_cap",
        "mhc_1", "mhc_2", "epigenetic_mat", "t_opt", "t_breadth",
    ):
        arr = getattr(soa, attr, None)
        if arr is not None:
            feed(f"soa.{attr}", arr[:n])

    feed("blob_brain_costs", world._blob_brain_costs[:n])
    feed("blob_active_h", world._blob_active_h[:n])

    fs = world.food_soa
    nf = fs.count
    feed("n_foods", nf)
    for attr in (
        "x", "y", "kind", "energy", "mineral", "age", "ttl",
        "palatability", "toxin_conc", "toxin_vec", "infectious_strain", "species_id",
    ):
        arr = getattr(fs, attr, None)
        if arr is not None:
            feed(f"food.{attr}", arr[:nf])

    if world.soil is not None:
        for attr in ("nutrients", "detritus", "humus", "mineral_inorg", "mineral_org", "pheromones"):
            arr = getattr(world.soil, attr, None)
            if arr is not None:
                feed(f"soil.{attr}", arr)
        feed("soil.rng", world.soil.rng.bit_generator.state)

    if world.climate is not None:
        for attr in (
            "temperature", "moisture", "ice_mask", "elevation",
            "solar_multiplier", "dust_optical_depth", "global_mean_temp_c",
        ):
            arr = getattr(world.climate, attr, None)
            if arr is not None:
                feed(f"clim.{attr}", arr)
        feed("clim.rng", world.climate.rng.bit_generator.state)

    if world.pathogens is not None:
        feed("path.env_spore", world.pathogens.env_spore_load)
        feed("path.n_strains", world.pathogens.active_strain_count)

    mc = world.multicell
    feed("mc.bond_deg", mc.bond_deg[:n])
    feed("mc.colony_size", mc.colony_size[:n])
    feed("mc.active_bonds", mc.active_bond_count)

    sb = world.seed_bank
    feed("sb.count", sb.count)
    if sb.count > 0:
        feed("sb.x", sb.x[:sb.count])
        feed("sb.energy", sb.energy[:sb.count])

    pool = world._brain_pool
    if pool._c_W:
        for li, cw in enumerate(pool._c_W):
            feed(f"pool.cW{li}", cw[:n])
        for li, b in enumerate(pool._B_cap):
            feed(f"pool.B{li}", b[:n])
        if pool._H_cap is not None and len(pool._H_cap) >= n:
            feed("pool.H", pool._H_cap[:n])
        feed("pool.accum_coef", pool._accum_coef_cap[:n, :pool._ring_ptr])
        feed("pool.ring_ptr", pool._ring_ptr)

    feed("world.rng", world.rng.bit_generator.state)
    if world.oee is not None:
        feed("oee.rng", world.oee.rng.bit_generator.state)
        feed("oee.history", json.dumps(world.oee.history, sort_keys=True, default=str))
    feed("telem.daily", json.dumps(world.telemetry.daily_logs, sort_keys=True, default=str))

    el = world.get_energy_ledger(round_display=False)
    ml = world.get_mineral_ledger()
    feed("energy_ledger", (el.get("system_energy"), el.get("drift_error")))
    feed("mineral_ledger", (ml.get("mineral_total"), ml.get("mineral_drift")))
    return h.hexdigest()


class _DummyWS:
    """Lightweight placeholder WebSocket handle for controller broadcast tests."""


def _run_controller_scenario(
    speed_schedule: Sequence[int],
    total_ticks: int,
    *,
    clients_spec: Iterable[str] = (),
    poll_rest_every: int = 0,
    rotate_selected_every: int = 0,
    world_cfg: Optional[WorldConfig] = None,
    net_cfg: Optional[NetworkConfig] = None,
    prefs: Optional[TrainingPreferences] = None,
    seed: int = 42,
) -> str:
    ctrl = SimulationController()
    ctrl.world = SimulationWorld(
        world_cfg=world_cfg,
        net_cfg=net_cfg,
        prefs=prefs,
        seed=seed,
        persist_telemetry=False,
    )
    ctrl.running = True

    ws_objs = []
    for kind in clients_spec:
        ws = _DummyWS()
        ws_objs.append((kind, ws))
        if kind == "lite":
            ctrl.lite_clients.add(ws)  # type: ignore[arg-type]
        elif kind == "v2":
            ctrl.clients.add(ws)  # type: ignore[arg-type]
            ctrl.client_protos[ws] = 2  # type: ignore[index]
            ctrl.client_map_masks[ws] = DEFAULT_V2_MAP_MASK  # type: ignore[index]
            ctrl.client_map_dirty.add(ws)  # type: ignore[arg-type]
        elif kind == "v2_vp":
            ctrl.clients.add(ws)  # type: ignore[arg-type]
            ctrl.client_protos[ws] = 2  # type: ignore[index]
            ctrl.client_viewports[ws] = (200.0, 200.0, 1200.0, 900.0)  # type: ignore[index]
            ctrl.client_map_masks[ws] = DEFAULT_V2_MAP_MASK  # type: ignore[index]
            ctrl.client_map_dirty.add(ws)  # type: ignore[arg-type]
        elif kind == "v1":
            ctrl.clients.add(ws)  # type: ignore[arg-type]
            ctrl.client_protos[ws] = 1  # type: ignore[index]

    done = 0
    step_idx = 0
    while done < total_ticks:
        spd = speed_schedule[step_idx % len(speed_schedule)]
        s = min(int(spd), total_ticks - done)
        ctrl.steps_per_frame = s
        res = ctrl._step_loop_worker()
        if res is not None:
            for kind, ws in ws_objs:
                if kind != "lite":
                    ctrl.client_topo_versions[ws] = res["topo_ver"]  # type: ignore[index]
                    ctrl.client_food_versions[ws] = res["food_ver"]  # type: ignore[index]
                    ctrl.client_map_dirty.discard(ws)  # type: ignore[arg-type]
        done += s
        step_idx += 1

        if rotate_selected_every and (step_idx % rotate_selected_every == 0) and ctrl.world.blobs:
            pick = ctrl.world.blobs[step_idx % len(ctrl.world.blobs)]
            ctrl.handle_command({"cmd": "select_blob", "blob_id": pick.id})

        if poll_rest_every and (step_idx % poll_rest_every == 0):
            ctrl.world.get_state_payload()
            ctrl.world.telemetry.get_analytics_payload(ctrl.world, since_day=0)
            ctrl.world.get_coupling_payload()
            ctrl.world.get_phylogeny_payload()
            ctrl.world.get_climate_payload()
            if step_idx % (poll_rest_every * 4) == 0:
                ctrl.world.export_population_json()

    return _world_state_sha256(ctrl.world)


class TestSpeedDeterminism(unittest.TestCase):
    """Bit-identical determinism across all UI speed tiers, WS protocols, and REST polling."""

    def test_readonly_inspection_never_mutates_brain_pool(self) -> None:
        """UI/inspector/export reads must not prematurely flush pending RL updates or Baldwin decay."""
        w = SimulationWorld(
            world_cfg=WorldConfig(initial_blobs=24, width=1200, height=900, ticks_per_day=180),
            seed=7,
            persist_telemetry=False,
        )
        # Advance 5 ticks (< 12-tick flush cadence) so pending RL accumulators are non-zero
        w.advance_ticks(5)

        pool = w._brain_pool
        n = w.blob_soa.count
        self.assertGreater(pool._ring_ptr, 0)
        cw_before = [cw[:n].copy() for cw in pool._c_W]
        accum_before = pool._accum_coef_cap[:n, :pool._ring_ptr].copy()
        pending_before = bool(pool._has_pending_w_updates)
        costs_before = w._blob_brain_costs[:n].copy()
        costs_tick_before = w._brain_costs_tick
        dirty_before = w._brain_stats_dirty

        # Trigger every read-only inspection / streaming / export path
        br = w.blobs[0].brain
        _ = br.to_inspector_payload()
        _ = br.spectral_modularity_q()
        _ = br.metabolic_cost(readonly=True)
        _ = br.to_dict(readonly=True)
        _ = w.get_state_payload()
        _ = w.get_ws_state_and_binary(include_topology=True, include_foods=True, proto=1)
        _ = w.get_ws_state_and_binary(include_topology=True, include_foods=True, proto=2, map_mask=DEFAULT_V2_MAP_MASK)
        _ = w.pack_ws_v2_binary(include_foods=True, map_mask=DEFAULT_V2_MAP_MASK)
        _ = w.telemetry.get_analytics_payload(w, since_day=0)
        _ = w.export_population_json()

        for li, prev in enumerate(cw_before):
            np.testing.assert_array_equal(pool._c_W[li][:n], prev)
        np.testing.assert_array_equal(pool._accum_coef_cap[:n, :pool._ring_ptr], accum_before)
        self.assertEqual(bool(pool._has_pending_w_updates), pending_before)
        np.testing.assert_array_equal(w._blob_brain_costs[:n], costs_before)
        self.assertEqual(w._brain_costs_tick, costs_tick_before)
        self.assertEqual(w._brain_stats_dirty, dirty_before)

    def test_all_ui_speed_levels_bit_identical_with_ws_and_rest(self) -> None:
        """All 7 UI speeds (1x..500x), mixed switching, WS v1/v2/lite, and REST polling are SHA-256 identical."""
        def make_cfg() -> WorldConfig:
            return WorldConfig(
                initial_blobs=36,
                width=1600,
                height=1200,
                ticks_per_day=180,
                disturbance_rate_per_day=3.0,
            )

        total_ticks = 640  # Crosses 3 full day rollovers + storms + >500-tick span
        baseline = _run_controller_scenario([1], total_ticks, world_cfg=make_cfg(), seed=42)

        for speed in (1, 2, 5, 15, 45, 150, 500):
            with self.subTest(ws="v2", speed=speed):
                got = _run_controller_scenario(
                    [speed],
                    total_ticks,
                    clients_spec=("v2",),
                    world_cfg=make_cfg(),
                    seed=42,
                )
                self.assertEqual(got, baseline, f"WS v2 at {speed}x diverged from headless 1x!")

        with self.subTest(mode="all_ws_rest_select_1x"):
            got = _run_controller_scenario(
                [1],
                total_ticks,
                clients_spec=("v1", "v2", "v2_vp", "lite"),
                poll_rest_every=29,
                rotate_selected_every=17,
                world_cfg=make_cfg(),
                seed=42,
            )
            self.assertEqual(got, baseline)

        with self.subTest(mode="dynamic_speed_switching_all_ws_rest"):
            got = _run_controller_scenario(
                [1, 500, 15, 45, 2, 150, 5, 1],
                total_ticks,
                clients_spec=("v1", "v2", "lite"),
                poll_rest_every=2,
                rotate_selected_every=1,
                world_cfg=make_cfg(),
                seed=42,
            )
            self.assertEqual(got, baseline)

    def test_zero_learning_rate_and_legacy_mode_speed_bit_identical(self) -> None:
        """Both learning_rate=0.0 and legacy_guild_scaffolding=True stay bit-identical across 1x vs 500x."""
        total_ticks = 560

        cfg_lr0 = lambda: WorldConfig(initial_blobs=28, width=1400, height=1000, ticks_per_day=180)
        base_lr0 = _run_controller_scenario(
            [1], total_ticks, world_cfg=cfg_lr0(), prefs=TrainingPreferences(learning_rate=0.0), seed=99
        )
        for spd in (1, 500):
            got = _run_controller_scenario(
                [spd],
                total_ticks,
                clients_spec=("v2",),
                world_cfg=cfg_lr0(),
                prefs=TrainingPreferences(learning_rate=0.0),
                seed=99,
            )
            self.assertEqual(got, base_lr0, f"learning_rate=0.0 at {spd}x diverged!")

        cfg_leg = lambda: WorldConfig(
            initial_blobs=28, width=1400, height=1000, ticks_per_day=180, legacy_guild_scaffolding=True
        )
        base_leg = _run_controller_scenario([1], total_ticks, world_cfg=cfg_leg(), seed=99)
        for spd in (1, 500):
            got = _run_controller_scenario(
                [spd],
                total_ticks,
                clients_spec=("v2",),
                world_cfg=cfg_leg(),
                seed=99,
            )
            self.assertEqual(got, base_leg, f"legacy_guild_scaffolding at {spd}x diverged!")


if __name__ == "__main__":
    unittest.main()
