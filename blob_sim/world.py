"""Core 2D Open-Ended Artificial Life & Online-RL Ecosystem Engine (v5 Century-Scale Pure-SoA).

Orchestrates the 11-step `dt_physics = 1` simulation loop across Pillars 1-8:
- Pillar 1: Exact Dual Conservation (1st-Law Energy `E_blob` + Zero-Loss 7-Pool Minerals `M_std`,
  `< 1e-9` drift) & Liebig's Law of the Minimum via `DualConservationLedger`.
- Pillar 2: Multi-Timescale `PlanetaryClimateEngine` (diurnal, seasonal, ENSO, Milankovitch,
  volcanic shocks, topography, geothermal refugia, Scheffer hysteresis, Huey-Stevenson TPC, torpor).
- Pillar 3: Co-evolving toxic/mutualistic `FoodSoA` + `SeedBankSoA` + `GutSeedBuffer` + Janzen-Connell
  fouling + cold-burrow refrigerated stashes (`90`-tick creator grace).
- Pillar 4: Co-evolving 6D `S^5` `PathogenPool` + diploid MHC + somatic affinity maturation + endosymbiosis.
- Pillar 5: Masked supernet `BatchedBrainPool` (`48x16` AVX2-aligned, pre-baked `W_eff`, Ohno duplication /
  silent-neuron deletion, dynamic `>85%` ceiling promotion, Clune wiring cost, ABCD plasticity,
  gated recurrence, strided spectral modularity `Q`).
- Pillar 6: Evo-Devo life stages, centered-deadzone 3-channel pheromones, auto-venom + self-toxicity,
  shelters (`hp=240, -2/day`), and non-Lamarckian observational social imitation.
- Pillar 7: Fixed-slot `MulticellularGraph` adhesion, vascular E/M/morphogen transport (`0.2%` heat),
  epigenetic differentiation, cheater autotomy, dirty-work core germline shielding, and HGT.
- Pillar 8: Century-scale `OEEMonitor` v2, `CoalescentPhylogeny`, multi-resolution telemetry,
  and WebSocket Binary Protocol v1 (`0x424C4F42`) + v2 (`0x424C4F32`).
"""

from __future__ import annotations

import dataclasses
import math
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .climate import PlanetaryClimateEngine
from .config import NetworkConfig, TrainingPreferences, WorldConfig
from .entities import (
    FEELER_BASE_LENGTH,
    LIFE_STAGE_ADULT,
    LIFE_STAGE_ELDER,
    LIFE_STAGE_JUVENILE,
    Blob,
    BlobSoA,
    Genes,
    TerrainObstacle,
)
from .flora import (
    FOOD_KIND_CARCASS,
    FOOD_KIND_FRUIT,
    FOOD_KIND_FUNGUS,
    FOOD_KIND_GOLDEN,
    FOOD_KIND_SPROUT,
    FOOD_KIND_STASH,
    GUT_TRANSIT_MAX_TICKS,
    GUT_TRANSIT_MIN_TICKS,
    KIND_CODE_TO_NAME,
    FoodListProxy,
    FoodSoA,
    GutSeedBuffer,
    SeedBankSoA,
    normalize_s3,
    step_flora_and_seeds_numba,
)
from .logger import SimulationTelemetryLogger
from .multicellular import (
    HGT_SOURCE_PATHOGEN,
    HGT_SOURCE_TROPHALLAXIS,
    MulticellularGraph,
    apply_hgt_module,
    dirty_work_mutation_mult_numba,
)
from .neural import (
    INPUT_DIM,
    OUTPUT_DIM,
    BatchedBrainPool,
    BlobBrain,
)
from .oee import OEEMonitor
from .pathogens import INITIAL_INF_LOAD, PathogenPool, mhc_affinity_numba
from .soil import (
    ENERGY_PER_FOOD,
    SoilGrid,
)
from .spatial import (
    INV_SPATIAL_CELL,
    apply_kinematics_and_metabolism_batch_numba,
    batch_point_hits_rock_csr,
    build_blob_csr_forage_into,
    build_blob_csr_grid_into,
    build_food_csr_grid_into,
    build_obstacle_csr_grid,
    build_spatial_linked_grid_into,
    compute_feelers_numba,
    configure_numba_threads,
    digest_stomachs_batch_numba,
    find_nearest_mineable_rocks_csr_numba,
    fused_foraging_detox_numba,
    fused_interactions_multicell_pathogen_numba,
    fused_kinematics_metabolism_tpc_rpe_numba,
    fused_mate_scan_numba,
    fused_perceive_48_numba,
    pack_binary_blobs_kernel,
    pack_binary_v2_frame,
    prep_step_observations_numba,
    query_nearest_foods_grid,
    query_nearest_peers_grid,
    scan_repro_and_starvation_numba,
    snapshot_tick_start_numba,
)
from .thermodynamics import (
    DualConservationLedger,
    autotroph_mineral_ratio,
    liebig_allocation,
    neumaier_sum,
)

# WS Binary v2 extended layer bits (bits 0..9 in soil.py, 10..13 world-level extensions)
MAP_BIT_PATHOGEN_SPORES: int = 1 << 10
MAP_BIT_SHELTER: int = 1 << 11
MAP_BIT_ICE_MASK: int = 1 << 12
MAP_BIT_MOISTURE: int = 1 << 13

_HGT_MODULE_NAMES: Dict[int, str] = {
    1: "detox_vec",
    2: "mhc_allele",
    3: "enzyme_simplex",
}


class SimulationWorld:
    """
    2D Open-Ended Artificial Life & Online-RL Ecosystem Engine with exact Dual Conservation (E + M),
    11-step `dt_physics = 1` Pure-SoA execution, and de-scaffolded Pillar 1-8 emergence.
    """

    def __init__(
        self,
        world_cfg: Optional[WorldConfig] = None,
        net_cfg: Optional[NetworkConfig] = None,
        prefs: Optional[TrainingPreferences] = None,
        seed: Optional[int] = None,
        persist_telemetry: bool = False,
    ) -> None:
        self.world_cfg = world_cfg or WorldConfig()
        self.net_cfg = net_cfg or NetworkConfig()
        self.prefs = prefs or TrainingPreferences()
        self.seed = int(seed) if seed is not None else 42
        self.rng = np.random.default_rng(self.seed)

        self.tick_count: int = 0
        self.day_number: int = 1
        self.tick_in_day: int = 0
        self._substep_count: int = 0

        # Authoritative Pure-SoA stores + lazy backward-compatible views
        init_cap = max(512, int(self.world_cfg.initial_blobs) + 128)
        self.blob_soa: BlobSoA = BlobSoA(initial_cap=init_cap)
        self.blobs: List[Blob] = []
        self._blobs_by_id: Dict[int, Blob] = {}

        self.food_soa: FoodSoA = FoodSoA(initial_cap=2048)
        self._foods_proxy: FoodListProxy = FoodListProxy(self.food_soa)
        self.seed_bank: SeedBankSoA = SeedBankSoA(
            ny=self.world_cfg.soil_grid_shape[0],
            nx=self.world_cfg.soil_grid_shape[1],
            cap=max(512, int(self.world_cfg.seed_bank_capacity)),
        )
        self.gut_seeds: GutSeedBuffer = GutSeedBuffer(initial_cap=256)

        self.obstacles: List[TerrainObstacle] = []
        self.map_zones: List[Dict[str, Any]] = []
        self._food_id_to_slot: Dict[int, int] = {}

        self._next_blob_id: int = 1
        self._next_obstacle_id: int = 1
        self._next_flora_strain_id: int = 1
        self.selected_blob_id: Optional[int] = None

        self.topology_version: int = 1
        self.food_version: int = 1
        self._ws_food_bump_count: int = 0

        # P1-P8 core subsystems
        self.soil: Optional[SoilGrid] = None
        self.climate: Optional[PlanetaryClimateEngine] = None
        self.pathogens: Optional[PathogenPool] = None
        self.multicell: MulticellularGraph = MulticellularGraph(capacity=init_cap)
        self.dual_ledger: DualConservationLedger = DualConservationLedger(
            tolerance=float(self.world_cfg.conservation_tolerance)
        )
        self.ledger: DualConservationLedger = self.dual_ledger  # convenience alias
        self.oee: Optional[OEEMonitor] = None
        self._brain_pool = BatchedBrainPool()
        self.telemetry = SimulationTelemetryLogger(
            persist_to_disk=persist_telemetry,
            daily_ring_cap=int(self.world_cfg.telemetry_daily_ring_days),
            decadal_bin_days=int(self.world_cfg.telemetry_decadal_bin_days),
            days_per_year=int(self.world_cfg.days_per_year),
            coupling_snapshot_cap=int(self.world_cfg.telemetry_coupling_snapshot_cap),
        )

        # Daily and cumulative physical interaction counters
        self.births_today: int = 0
        self.sexual_births_today: int = 0
        self.clonal_births_today: int = 0
        self.deaths_today: int = 0
        self.trophallaxis_today: int = 0
        self.bites_today: int = 0
        self.stashes_today: int = 0
        self.nests_today: int = 0
        self.rocks_mined_today: int = 0
        self.shoves_today: int = 0

        self.total_births_all_time: int = 0
        self.total_sexual_births_all_time: int = 0
        self.total_clonal_births_all_time: int = 0
        self.total_deaths_all_time: int = 0
        self.total_trophallaxis_all_time: int = 0
        self.total_bites_all_time: int = 0
        self.total_stashes_all_time: int = 0
        self.total_nests_all_time: int = 0
        self.total_rocks_mined_all_time: int = 0
        self.total_shoves_all_time: int = 0
        self._flora_sprouted_today_n: int = 0
        self._fungi_sprouted_today_n: int = 0

        # Open-Ended ecology & thermodynamic bookkeeping (synced with dual_ledger)
        self._climate_x: float = 0.0
        self.disturbances_total: int = 0
        self.extinction_events: List[Dict[str, Any]] = []
        self.last_tick_dissipation: float = 0.0

        self.recent_trophallaxis_lines: List[Dict[str, Any]] = []
        self.recent_bite_lines: List[Dict[str, Any]] = []
        self.recent_eaten_indices: List[int] = []
        self.history: List[Dict[str, Any]] = []
        self.event_log: List[Dict[str, Any]] = []

        # Cached rock & swamp arrays
        self._rock_x1 = np.empty(0, dtype=np.float32)
        self._rock_y1 = np.empty(0, dtype=np.float32)
        self._rock_dx = np.empty(0, dtype=np.float32)
        self._rock_dy = np.empty(0, dtype=np.float32)
        self._rock_inv_len_sq = np.empty(0, dtype=np.float32)
        self._rock_r = np.empty(0, dtype=np.float32)
        self._rock_feeler_r2 = np.empty(0, dtype=np.float32)
        self._rock_hp_buf = np.empty(0, dtype=np.float64)
        self._rock_e_buf = np.empty(0, dtype=np.float64)
        self._rock_m_buf = np.empty(0, dtype=np.float64)
        self._rock_creator_ids = np.empty(0, dtype=np.int32)
        self._rock_is_nest = np.empty(0, dtype=np.bool_)
        self._rock_objs: List[TerrainObstacle] = []
        self._rock_offsets = np.zeros(1, dtype=np.int32)
        self._rock_indices = np.empty(0, dtype=np.int32)
        self._rock_inv_cell: float = 0.01
        self._rock_gw: int = 1
        self._rock_gh: int = 1

        self._swamp_x1 = np.empty(0, dtype=np.float32)
        self._swamp_y1 = np.empty(0, dtype=np.float32)
        self._swamp_dx = np.empty(0, dtype=np.float32)
        self._swamp_dy = np.empty(0, dtype=np.float32)
        self._swamp_inv_len_sq = np.empty(0, dtype=np.float32)
        self._swamp_r = np.empty(0, dtype=np.float32)
        self._swamp_feeler_r2 = np.empty(0, dtype=np.float32)
        self._swamp_offsets = np.zeros(1, dtype=np.int32)
        self._swamp_indices = np.empty(0, dtype=np.int32)
        self._swamp_inv_cell: float = 0.01
        self._swamp_gw: int = 1
        self._swamp_gh: int = 1
        self._obstacles_dict_cache: Optional[List[Dict[str, Any]]] = None
        self._last_swamp_sig: Any = None
        self._last_shelter_sig: Any = None
        self._sh_mx = np.empty(64, dtype=np.float32)
        self._sh_my = np.empty(64, dtype=np.float32)
        self._sh_er = np.empty(64, dtype=np.float32)
        self._sh_count: int = 0
        self._sh_synced: bool = False
        self._rock_cap: int = 0
        self._rock_x1_cap = np.empty(0, dtype=np.float32)
        self._rock_y1_cap = np.empty(0, dtype=np.float32)
        self._rock_dx_cap = np.empty(0, dtype=np.float32)
        self._rock_dy_cap = np.empty(0, dtype=np.float32)
        self._rock_inv_len_sq_cap = np.empty(0, dtype=np.float32)
        self._rock_r_cap = np.empty(0, dtype=np.float32)
        self._rock_feeler_r2_cap = np.empty(0, dtype=np.float32)
        self._rock_hp_cap = np.empty(0, dtype=np.float64)
        self._rock_e_cap = np.empty(0, dtype=np.float64)
        self._rock_m_cap = np.empty(0, dtype=np.float64)
        self._rock_creator_ids_cap = np.empty(0, dtype=np.int32)
        self._rock_is_nest_cap = np.empty(0, dtype=np.bool_)

        # Preallocated spatial grids (linked-list legacy + contiguous CSR), WS buffers & cached config dicts
        self._food_grid_head = np.empty(0, dtype=np.int32)
        self._food_grid_next = np.empty(0, dtype=np.int32)
        self._blob_grid_head = np.empty(0, dtype=np.int32)
        self._blob_grid_next = np.empty(0, dtype=np.int32)
        self._b_csr_offsets = np.empty(0, dtype=np.int32)
        self._b_csr_idx = np.empty(init_cap, dtype=np.int32)
        self._b_csr_x = np.empty(init_cap, dtype=np.float64)
        self._b_csr_y = np.empty(init_cap, dtype=np.float64)
        self._b_csr_reach = np.empty(init_cap, dtype=np.float32)
        self._f_csr_offsets = np.empty(0, dtype=np.int32)
        self._f_csr_idx = np.empty(2048, dtype=np.int32)
        self._f_csr_x = np.empty(2048, dtype=np.float32)
        self._f_csr_y = np.empty(2048, dtype=np.float32)
        self._f_csr_kind = np.empty(2048, dtype=np.int8)
        self._f_csr_energy = np.empty(2048, dtype=np.float64)
        self._food_csr_version: int = -1
        self._food_csr_count: int = -1
        self._food_csr_next_id: int = -1
        self._food_csr_gw: int = 0
        self._food_csr_gh: int = 0
        self._food_partial_eat_dirty: bool = False
        self._empty_2d_f64 = np.empty((0, 0), dtype=np.float64)
        self._ix_pher_diss_buf = np.zeros(1, dtype=np.float64)
        self._inspector_modq_cache: Tuple[int, int, float] = (-1, -999, 0.0)
        self._pending_mating_rl: Dict[int, float] = {}
        self._dummy_i32_1 = np.full(1, -1, dtype=np.int32)
        self._dummy_i32_0 = np.empty(0, dtype=np.int32)
        self._dummy_f32_0 = np.empty(0, dtype=np.float32)
        self._ws_pack_u8 = np.empty(65536, dtype=np.uint8)
        self._ws_v2_u8 = np.empty(131072, dtype=np.uint8)
        self._ws_soil_counter: int = 0
        self._world_cfg_dict_cache: Optional[Dict[str, Any]] = None
        self._net_cfg_dict_cache: Optional[Dict[str, Any]] = None
        self._prefs_dict_cache: Optional[Dict[str, Any]] = None

        # Legacy food-array shims (views/caches backed by food_soa)
        self._food_dirty: bool = True
        self._food_xs = np.empty(0, dtype=np.float32)
        self._food_ys = np.empty(0, dtype=np.float32)
        self._food_base_reaches = np.empty(0, dtype=np.float32)
        self._food_golden = np.empty(0, dtype=np.bool_)
        self._food_kind_ids = np.empty(0, dtype=np.int8)
        self._food_kind_codes = np.empty(0, dtype=np.float32)
        self._food_nutritions = np.empty(0, dtype=np.float32)
        self._food_nutr_f64 = np.empty(0, dtype=np.float64)
        self._food_target_nutr = np.empty(0, dtype=np.float64)
        self._food_ages = np.empty(0, dtype=np.int32)
        self._food_trows = np.empty(0, dtype=np.int16)
        self._food_tcols = np.empty(0, dtype=np.int16)
        self._food_on_tile = np.empty(0, dtype=np.bool_)
        self._food_extra_reaches_buf = np.empty(2048, dtype=np.float32)

        # Per-blob persistent & scratch buffers (sized with blob_soa.capacity)
        self._kin_cap: int = 0
        self._kin_ids = np.empty(init_cap, dtype=np.float64)
        self._kin_static_dirty: bool = True
        self._kin_populated: bool = False
        self._has_dead_blobs: bool = False
        self._in_step_once: bool = False
        self._last_synced_blob_count: int = -1
        self._living_brains: List[BlobBrain] = []
        self._max_generation: int = 1
        self._last_actions_batch: np.ndarray = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        self._last_obs_n: int = 0
        self._obs_batch_cache: Optional[np.ndarray] = None
        self._last_min_p_idxs = np.empty(0, dtype=np.int32)
        self._step_grid_w: int = 1
        self._step_grid_h: int = 1
        self._multicell_dirty: bool = True
        self._pool_epoch: int = 1
        self._brain_stats_dirty: bool = True
        self._brain_costs_tick: int = -999
        self._active_h_tick: int = -999

        # Preallocated zero-allocation tick scratch arrays
        self._alloc_step_scratch(init_cap, 2048)
        self._bind_kin_aliases()

        self._configure_numba_threads()
        self.reset_world()

    # ------------------------------------------------------------------ Foods Proxy Property
    @property
    def foods(self) -> FoodListProxy:
        return self._foods_proxy

    @foods.setter
    def foods(self, value: Any) -> None:
        if value is self._foods_proxy:
            return
        self.food_soa.clear()
        if value is not None:
            self._foods_proxy.replace_from(value)
        if self.soil is not None:
            self.soil.tile_fruit_counts.fill(0)
            fs = self.food_soa
            gh, gw = self.soil.tile_fruit_counts.shape
            for fi in range(fs.count):
                if fs.on_soil_tile[fi]:
                    tr = int(fs.tile_row[fi])
                    tc = int(fs.tile_col[fi])
                    if 0 <= tr < gh and 0 <= tc < gw:
                        self.soil.tile_fruit_counts[tr, tc] += 1
        self._food_dirty = True
        self._food_csr_version = -1
        self._food_partial_eat_dirty = False

    @property
    def _next_food_id(self) -> int:
        return int(self.food_soa._next_id)

    @_next_food_id.setter
    def _next_food_id(self, value: int) -> None:
        v = max(1, int(value))
        if self.food_soa.count == 0:
            self.food_soa._next_id = v
        elif v > self.food_soa._next_id:
            self.food_soa._next_id = v

    @property
    def initial_system_energy(self) -> float:
        return float(self.dual_ledger.initial_energy)

    @initial_system_energy.setter
    def initial_system_energy(self, value: float) -> None:
        self.dual_ledger.initial_energy = float(value)

    @property
    def cumulative_dissipation(self) -> float:
        return float(self.dual_ledger.metabolic_dissipation.value)

    @cumulative_dissipation.setter
    def cumulative_dissipation(self, value: float) -> None:
        v = float(value)
        self.dual_ledger.metabolic_dissipation.reset(v)
        if v == 0.0:
            self.dual_ledger.pheromone_dissipation_energy.reset(0.0)
            self.dual_ledger.vascular_dissipation_energy.reset(0.0)

    @property
    def cumulative_external_energy_in(self) -> float:
        return float(self.dual_ledger.external_in.value)

    @cumulative_external_energy_in.setter
    def cumulative_external_energy_in(self, value: float) -> None:
        self.dual_ledger.external_in.reset(float(value))

    def _configure_numba_threads(self) -> None:
        """Auto-tune Numba thread pool (delegates to 8-core physical sweet spot in spatial.configure_numba_threads)."""
        try:
            configure_numba_threads()
        except Exception:
            return

    def invalidate_config_caches(self) -> None:
        """Invalidate memoized config dicts after live parameter updates or world resets."""
        self._world_cfg_dict_cache = None
        self._net_cfg_dict_cache = None
        self._prefs_dict_cache = None

    # ------------------------------------------------------------------ Scratch & Zero-Copy Aliases
    def _alloc_step_scratch(self, blob_cap: int, food_cap: int) -> None:
        bc = max(256, int(blob_cap))
        fc = max(512, int(food_cap))
        needs_blob_alloc = (
            not hasattr(self, "_step_nearest_food")
            or len(self._step_nearest_food) < bc
            or getattr(self, "_step_voluntary_e", None) is None
            or len(self._step_voluntary_e) < bc
            or getattr(self, "_step_peer_counts", None) is None
            or len(self._step_peer_counts) < bc
            or getattr(self, "_step_food_dig", None) is None
            or len(self._step_food_dig) < bc
            or getattr(self, "_step_cooldown_active", None) is None
            or len(self._step_cooldown_active) < bc
            or getattr(self, "_tick_start_food", None) is None
            or len(self._tick_start_food) < bc
            or getattr(self, "_ix_carc_count", None) is None
            or getattr(self, "_ix_adhesion_cands", None) is None
            or len(self._ix_adhesion_cands) < bc
            or getattr(self, "_repro_cands_buf", None) is None
            or len(self._repro_cands_buf) < bc
            or getattr(self, "_forage_inf_exp_blobs", None) is None
            or len(self._forage_inf_exp_blobs) < bc
            or getattr(self, "_forage_carc_eaters", None) is None
            or len(self._forage_carc_eaters) < bc
            or getattr(self, "_b_csr_idx", None) is None
            or len(self._b_csr_idx) < bc
        )
        if needs_blob_alloc:
            old_mut = getattr(self, "_blob_mutagen_stress", None)
            old_life = getattr(self, "_blob_food_eaten_life", None)
            old_pred = getattr(self, "_blob_killed_by_pred", None)
            old_bc = getattr(self, "_blob_brain_costs", None)
            old_ah = getattr(self, "_blob_active_h", None)
            old_n = self.blob_soa.count if hasattr(self, "blob_soa") else 0

            self._step_nearest_food = np.full(bc, -1, dtype=np.int32)
            self._step_nearest_peer = np.full(bc, -1, dtype=np.int32)
            self._step_nearest_peer_dist = np.full(bc, 999999.0, dtype=np.float32)
            self._step_peer_counts = np.zeros(bc, dtype=np.int32)
            self._step_cooldown_active = np.zeros(bc, dtype=np.bool_)
            self._step_voluntary_e = np.zeros(bc, dtype=np.float32)
            self._step_voluntary_f = np.zeros(bc, dtype=np.float32)
            self._step_kin_bonus = np.zeros(bc, dtype=np.float32)
            self._step_eff_visions = np.zeros(bc, dtype=np.float32)
            self._step_food_dig = np.zeros(bc, dtype=np.float32)
            self._step_food_nutr = np.zeros(bc, dtype=np.float32)
            self._step_det_dx = np.zeros(bc, dtype=np.float32)
            self._step_det_dy = np.zeros(bc, dtype=np.float32)
            self._step_foul_bal = np.zeros(bc, dtype=np.float32)

            self._tick_start_energy = np.zeros(bc, dtype=np.float64)
            self._tick_start_mineral = np.zeros(bc, dtype=np.float64)
            self._tick_start_food = np.zeros(bc, dtype=np.float64)
            self._step_rpe_out = np.zeros(bc, dtype=np.float32)
            self._step_m_eff_out = np.zeros(bc, dtype=np.float32)
            self._kin_diss_buf = np.zeros(bc, dtype=np.float64)
            self._kin_excr_m_buf = np.zeros(bc, dtype=np.float64)
            self._kin_tile_r_buf = np.zeros(bc, dtype=np.int32)
            self._kin_tile_c_buf = np.zeros(bc, dtype=np.int32)
            self._forage_inf_exposure = np.full(bc, -1, dtype=np.int32)
            self._forage_inf_exp_blobs = np.empty(bc, dtype=np.int32)
            self._forage_inf_exp_count = np.zeros(1, dtype=np.int32)
            self._forage_carc_eaters = np.empty(bc, dtype=np.int32)
            self._forage_carc_eater_count = np.zeros(1, dtype=np.int32)
            self._ix_pher_diss_buf = np.zeros(1, dtype=np.float64)
            self._ix_adhesion_cmd = np.zeros(bc, dtype=np.int8)
            self._ix_adhesion_cands = np.empty(bc, dtype=np.int32)
            self._ix_stash_cands = np.empty(bc, dtype=np.int32)
            self._ix_mine_broken = np.empty(256, dtype=np.int32)
            self._ix_mine_breaker = np.empty(256, dtype=np.int32)
            self._ix_troph_blobs = np.empty(bc, dtype=np.int32)
            self._ix_bite_blobs = np.empty(bc, dtype=np.int32)
            self._ix_counts_ext = np.zeros(8, dtype=np.int32)
            self._ix_nest_blob = np.zeros(64, dtype=np.int32)
            self._ix_nest_coords = np.zeros((64, 4), dtype=np.float32)
            self._ix_nest_e = np.zeros(64, dtype=np.float64)
            self._ix_nest_m = np.zeros(64, dtype=np.float64)
            self._ix_carc_victim = np.zeros(128, dtype=np.int32)
            self._ix_carc_e = np.zeros(128, dtype=np.float64)
            self._ix_carc_m = np.zeros(128, dtype=np.float64)
            self._ix_carc_count = np.zeros(1, dtype=np.int32)
            c_cap = max(256, bc * 2)
            self._ix_contact_src = np.zeros(c_cap, dtype=np.int32)
            self._ix_contact_dst = np.zeros(c_cap, dtype=np.int32)
            self._ix_contact_bonded = np.zeros(c_cap, dtype=np.uint8)
            self._ix_hgt_src = np.zeros(256, dtype=np.int32)
            self._ix_hgt_dst = np.zeros(256, dtype=np.int32)
            self._mate_out_buf = np.full(bc, -1, dtype=np.int32)
            self._stage_lr_buf = np.ones(bc, dtype=np.float32)
            self._repro_cands_buf = np.empty(bc, dtype=np.int32)
            self._starve_cands_buf = np.empty(bc, dtype=np.int32)
            self._dead_scan_buf = np.empty(bc, dtype=np.int32)
            self._b_csr_idx = np.empty(bc, dtype=np.int32)
            self._b_csr_x = np.empty(bc, dtype=np.float64)
            self._b_csr_y = np.empty(bc, dtype=np.float64)
            self._b_csr_reach = np.empty(bc, dtype=np.float32)

            mut_new = np.zeros(bc, dtype=np.float32)
            life_new = np.zeros(bc, dtype=np.float64)
            pred_new = np.zeros(bc, dtype=np.bool_)
            bc_new = np.zeros(bc, dtype=np.float64)
            ah_new = np.full(bc, 16, dtype=np.int32)
            if old_n > 0:
                if old_mut is not None:
                    k = min(old_n, len(old_mut), bc)
                    mut_new[:k] = old_mut[:k]
                if old_life is not None:
                    k = min(old_n, len(old_life), bc)
                    life_new[:k] = old_life[:k]
                if old_pred is not None:
                    k = min(old_n, len(old_pred), bc)
                    pred_new[:k] = old_pred[:k]
                if old_bc is not None:
                    k = min(old_n, len(old_bc), bc)
                    bc_new[:k] = old_bc[:k]
                if old_ah is not None:
                    k = min(old_n, len(old_ah), bc)
                    ah_new[:k] = old_ah[:k]
            self._blob_mutagen_stress = mut_new
            self._blob_food_eaten_life = life_new
            self._blob_killed_by_pred = pred_new
            self._blob_brain_costs = bc_new
            self._blob_active_h = ah_new

        if (
            not hasattr(self, "_forage_cand1")
            or len(self._forage_cand1) < fc
            or getattr(self, "_forage_eaten_indices", None) is None
            or len(self._forage_eaten_indices) < fc
            or getattr(self, "_f_csr_idx", None) is None
            or len(self._f_csr_idx) < fc
        ):
            self._forage_cand1 = np.full(fc, -1, dtype=np.int32)
            self._forage_cand2 = np.full(fc, -1, dtype=np.int32)
            self._forage_cmask = np.zeros(fc, dtype=np.uint8)
            self._forage_eaten_indices = np.empty(fc, dtype=np.int32)
            self._forage_eaten_count = np.zeros(1, dtype=np.int32)
            self._forage_seed_blob = np.zeros(fc, dtype=np.int32)
            self._forage_seed_food = np.zeros(fc, dtype=np.int32)
            self._forage_seed_e = np.zeros(fc, dtype=np.float64)
            self._forage_seed_m = np.zeros(fc, dtype=np.float64)
            self._food_extra_reaches_buf = np.full(fc, 8.0, dtype=np.float32)
            self._f_csr_idx = np.empty(fc, dtype=np.int32)
            self._f_csr_x = np.empty(fc, dtype=np.float32)
            self._f_csr_y = np.empty(fc, dtype=np.float32)
            self._f_csr_kind = np.empty(fc, dtype=np.int8)
            self._f_csr_energy = np.empty(fc, dtype=np.float64)

        if not hasattr(self, "_dummy_i32_1"):
            self._dummy_i32_1 = np.full(1, -1, dtype=np.int32)
            self._dummy_i32_0 = np.empty(0, dtype=np.int32)
            self._dummy_f32_0 = np.empty(0, dtype=np.float32)

    def _ensure_csr_cell_capacity(self, gw: int, gh: int) -> None:
        need = gw * gh + 1
        if len(self._b_csr_offsets) < need:
            cap = max(need, 4097)
            self._b_csr_offsets = np.empty(cap, dtype=np.int32)
            self._f_csr_offsets = np.empty(cap, dtype=np.int32)

    def _bind_kin_aliases(self) -> None:
        """Bind all legacy `_kin_*` array attributes zero-copy onto `self.blob_soa`."""
        soa = self.blob_soa
        cap = soa.capacity
        self._kin_cap = cap
        if len(self._kin_ids) < cap:
            new_ids = np.zeros(cap, dtype=np.float64)
            if soa.count > 0:
                new_ids[: soa.count] = soa.id[: soa.count].astype(np.float64)
            self._kin_ids = new_ids

        self._kin_xs = soa.x
        self._kin_ys = soa.y
        self._kin_vxs = soa.vx
        self._kin_vys = soa.vy
        self._kin_headings = soa.heading
        self._kin_energies = soa.energy
        self._kin_in_swamps = soa.in_swamp
        self._kin_foods_today = soa.food_today
        self._kin_surplus_foods = soa.surplus_food
        self._kin_icooldowns = soa.interaction_cooldown
        self._kin_ecooldowns = soa.env_cooldown
        self._kin_rcooldowns = soa.repro_cooldown
        self._kin_dcooldowns = soa.disgust_cooldown
        self._kin_age_ticks = soa.age_ticks
        self._kin_ticks_since_meal = soa.ticks_since_meal
        self._kin_signals = soa.signal
        self._kin_prev_food_prox = soa.prev_food_prox
        self._kin_max_speeds = soa.max_speed
        self._kin_body_radii = soa.body_radius
        self._kin_basal_costs = soa.basal_cost
        self._kin_vision_radii = soa.vision_radius
        self._kin_gene_rgbs = soa.gene_rgb
        self._kin_gene_sizes = soa.size
        self._kin_gene_speeds = soa.speed
        self._kin_gene_senses = soa.sense
        self._kin_gene_hues = soa.hue
        self._kin_enz_flora = soa.enz_flora
        self._kin_enz_carrion = soa.enz_carrion
        self._kin_enz_fungus = soa.enz_fungus
        self._kin_guild_flags = soa.guild_flag
        self._kin_drive_energy = soa.drive_energy
        self._kin_drive_pain = soa.drive_pain
        self._kin_drive_social = soa.drive_social
        self._kin_plasticity_lr = soa.plasticity_lr
        self._kin_mem_xs = soa.memory_x
        self._kin_mem_ys = soa.memory_y
        self._kin_mem_strengths = soa.memory_strength
        self._kin_hit_rocks = soa.hit_rock
        self._kin_disgust_pain = soa.disgust_pain
        self._kin_speed_norms = soa.speed_norm
        self._kin_sprints = soa.sprint
        self._kin_dist_traveled = soa.distance_traveled
        self._kin_cum_rewards = soa.cumulative_reward
        self._kin_last_rewards = soa.last_reward

        self.multicell.ensure_capacity(cap)
        self._alloc_step_scratch(cap, max(2048, self.food_soa.capacity))

    # ------------------------------------------------------------------ Conservation Recording Helpers
    def _record_dissipation(self, delta_e_blob: float, category: str = "metabolic") -> None:
        v = float(delta_e_blob)
        if v == 0.0:
            return
        self.dual_ledger.record_dissipation(v, category=category)
        self.last_tick_dissipation += v

    def _record_external_energy(self, delta_e_blob: float) -> None:
        v = float(delta_e_blob)
        if v == 0.0:
            return
        self.dual_ledger.record_external_blob_energy(v)

    def _record_external_mineral(self, delta_m_std: float) -> None:
        v = float(delta_m_std)
        if v == 0.0:
            return
        self.dual_ledger.record_external_mineral(v)

    # ------------------------------------------------------------------ Time & Climate Properties
    @property
    def time_of_day(self) -> float:
        tpd = max(1, int(self.world_cfg.ticks_per_day))
        return float(self.tick_in_day % tpd) / float(tpd)

    @property
    def is_night(self) -> bool:
        return self.time_of_day >= float(self.world_cfg.daylight_ratio)

    @property
    def season_info(self) -> Tuple[str, str, float, float, float]:
        if (
            self.climate is not None
            and self.world_cfg.climate_epochs_enabled
            and not self.world_cfg.legacy_guild_scaffolding
        ):
            return self.climate.get_season_tuple()
        cycle = ((max(1, self.day_number) - 1) // 4) % 4
        if cycle == 0:
            return ("spring", "Frühling", 1.15, 0.14, 0.96)
        if cycle == 1:
            return ("summer", "Sommer", 1.25, 0.20, 0.94)
        if cycle == 2:
            return ("autumn", "Herbst", 0.92, 0.10, 1.04)
        return ("winter", "Winter", 0.65, 0.05, 1.14)

    @property
    def climate_multiplier(self) -> float:
        """Current planetary/OU climate multiplier on solar influx (1.0 = neutral)."""
        if (
            self.climate is not None
            and self.world_cfg.climate_epochs_enabled
            and not self.world_cfg.legacy_guild_scaffolding
        ):
            v = float(self.climate.state.solar_multiplier)
            return 0.25 if v < 0.25 else (2.0 if v > 2.0 else v)
        v = 1.0 + float(getattr(self, "_climate_x", 0.0))
        return 0.3 if v < 0.3 else (2.0 if v > 2.0 else v)

    # ------------------------------------------------------------------ Logging & Blob Registry
    def log_event(self, kind: str, message: str) -> None:
        self.event_log.append(
            {"day": self.day_number, "tick": self.tick_count, "kind": kind, "message": message}
        )
        if len(self.event_log) > 80:
            self.event_log = self.event_log[-80:]
        self.telemetry.log_event(day=self.day_number, tick=self.tick_count, kind=kind, message=message)

    def _register_blob(self, blob: Blob) -> None:
        self._blobs_by_id[blob.id] = blob

    def _unregister_blob(self, blob: Blob) -> None:
        self._blobs_by_id.pop(blob.id, None)
        blob._kin_ref = None
        blob._kin_idx = -1
        blob._sim_idx = -1

    @staticmethod
    def _effective_basal_cost(blob: Blob, legacy_guild_scaffolding: bool = True) -> float:
        """Compute effective somatic basal cost including senescence ramp (and legacy ketosis if enabled)."""
        base = float(blob.basal_cost)
        if legacy_guild_scaffolding:
            ec = float(blob.genes.enz_carrion)
            if ec >= 0.48 and ec >= float(blob.genes.enz_flora) and ec >= float(blob.genes.enz_fungus):
                base *= 1.0 - 0.32 * min(1.0, (ec - 0.48) / 0.40)
            age_days = int(blob.age_days)
            if age_days <= 60:
                return base
            return base * min(2.5, 1.0 + 0.025 * float(age_days - 60))

        # v5 Evo-Devo senescence past evolvable `senescence_days`
        age_days = float(blob.age_days)
        sen_d = max(5.0, float(blob.genes.senescence_days))
        if age_days <= sen_d:
            return base
        return base * min(2.8, 1.0 + 0.035 * (age_days - sen_d))

    def _sync_static_blob_kin_arrays(self, living_blobs: List[Blob]) -> None:
        """Synchronize `living_blobs` contiguously into `self.blob_soa`, remapping `multicell` & mutagen buffers."""
        n = len(living_blobs)
        old_n = self.blob_soa.count
        old_to_new = np.full(old_n, -1, dtype=np.int32) if old_n > 0 else np.empty(0, dtype=np.int32)
        old_mut = self._blob_mutagen_stress[:old_n].copy() if old_n > 0 else None
        # Snapshot any already-bound blobs back onto their local fields before re-binding,
        # WITHOUT clobbering caller/test mutations to `b.genes` (enzymes/detox/MHC)!
        for new_idx, b in enumerate(living_blobs):
            if b._soa_ref is self.blob_soa and 0 <= b._soa_idx < old_n:
                old_to_new[b._soa_idx] = new_idx
                g_cur = b.genes
                saved_genes = (
                    g_cur.enz_flora,
                    g_cur.enz_carrion,
                    g_cur.enz_fungus,
                    g_cur._guild_flag,
                    g_cur.detox_vec,
                    g_cur.mhc_1,
                    g_cur.mhc_2,
                )
                self.blob_soa.sync_to_blob(b, b._soa_idx)
                (
                    g_cur.enz_flora,
                    g_cur.enz_carrion,
                    g_cur.enz_fungus,
                    g_cur._guild_flag,
                    g_cur.detox_vec,
                    g_cur.mhc_1,
                    g_cur.mhc_2,
                ) = saved_genes
            b._kin_ref = None
            b._kin_idx = -1

        self.blob_soa.bind_blobs(living_blobs)
        self._bind_kin_aliases()

        if old_n > 0:
            self._blob_mutagen_stress[:n] = 0.0
            if old_mut is not None:
                for oi in range(old_n):
                    ni = int(old_to_new[oi])
                    if 0 <= ni < n:
                        self._blob_mutagen_stress[ni] = old_mut[oi]
            if hasattr(self.multicell, "remap_slots"):
                self.multicell.remap_slots(old_to_new, n, epigenetic_mat=self.blob_soa.epigenetic_mat)
                self._multicell_dirty = True

        living_brains: List[BlobBrain] = []
        max_gen = 1
        soa = self.blob_soa
        wiring_on = bool(self.net_cfg.wiring_cost_enabled and not self.world_cfg.legacy_guild_scaffolding)
        for idx, b in enumerate(living_blobs):
            b._sim_idx = idx
            b._kin_ref = self
            b._kin_idx = idx
            g = b.genes
            living_brains.append(b.brain)
            if b.generation > max_gen:
                max_gen = b.generation
            soa.basal_cost[idx] = np.float32(
                self._effective_basal_cost(b, legacy_guild_scaffolding=self.world_cfg.legacy_guild_scaffolding)
            )
            b.vision_radius = (
                215.0 * g.sense * (0.78 + 0.22 * min(1.35, g.size))
                * (1.0 if self.world_cfg.legacy_guild_scaffolding else g.vision_gain)
            )
            soa.vision_radius[idx] = np.float32(b.vision_radius)
            self._kin_ids[idx] = float(b.id)
            self._blob_food_eaten_life[idx] = float(b.food_eaten_lifetime)
            self._blob_killed_by_pred[idx] = bool(getattr(b, "_killed_by_predation", False))
            self._blob_active_h[idx] = int(getattr(b.brain, "active_hidden_count", 16))
            self._blob_brain_costs[idx] = float(b.brain.metabolic_cost(readonly=True)) if wiring_on else 0.0

        self._last_actions_batch = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        self._living_brains = living_brains
        self._max_generation = max_gen
        self._last_synced_blob_count = n
        self._kin_populated = True
        self._kin_static_dirty = False
        self._has_dead_blobs = False
        self._pool_epoch += 1
        self._brain_stats_dirty = False
        self._brain_costs_tick = self.tick_count
        self._active_h_tick = self.tick_count

    def _append_blobs_to_kin_arrays(self, new_blobs: List[Blob]) -> None:
        """Append newborns directly onto `BlobSoA` tail in O(k) without touching indices 0..base-1."""
        k = len(new_blobs)
        if k == 0:
            return
        base = self.blob_soa.count
        if (
            self._last_synced_blob_count != base
            or not self._kin_populated
            or self._kin_static_dirty
            or self._has_dead_blobs
            or base + k != len(self.blobs)
        ):
            living = self._compact_living_blobs()
            self._sync_static_blob_kin_arrays(living)
            return

        need_cap = base + k
        if need_cap > self.blob_soa.capacity:
            self.blob_soa.ensure_capacity(need_cap)
            self._bind_kin_aliases()

        soa = self.blob_soa
        pool = self._brain_pool
        pool_synced = len(pool._bound_ids) == base and base > 0
        wiring_on = bool(self.net_cfg.wiring_cost_enabled and not self.world_cfg.legacy_guild_scaffolding)
        for b in new_blobs:
            idx = soa.add_blob(b)
            b._sim_idx = idx
            b._kin_ref = self
            b._kin_idx = idx
            g = b.genes
            self._living_brains.append(b.brain)
            if b.generation > self._max_generation:
                self._max_generation = b.generation
            soa.basal_cost[idx] = np.float32(
                self._effective_basal_cost(b, legacy_guild_scaffolding=self.world_cfg.legacy_guild_scaffolding)
            )
            b.vision_radius = (
                215.0 * g.sense * (0.78 + 0.22 * min(1.35, g.size))
                * (1.0 if self.world_cfg.legacy_guild_scaffolding else g.vision_gain)
            )
            soa.vision_radius[idx] = np.float32(b.vision_radius)
            self._kin_ids[idx] = float(b.id)
            self._blob_mutagen_stress[idx] = 0.0
            self._blob_food_eaten_life[idx] = float(b.food_eaten_lifetime)
            self._blob_killed_by_pred[idx] = False
            self._blob_active_h[idx] = int(getattr(b.brain, "active_hidden_count", 16))
            self._blob_brain_costs[idx] = float(b.brain.metabolic_cost(readonly=True)) if wiring_on else 0.0
            self.multicell.reset_blob(idx)
            self._pool_epoch += 1
            if pool_synced:
                pool_synced = pool.append_slot(b.brain, new_epoch=self._pool_epoch)

        self._last_synced_blob_count = soa.count
        self._kin_static_dirty = False

    def _compact_living_blobs(self) -> List[Blob]:
        """O(k) reverse swap-remove of dead blobs synchronized across `blobs`, `blob_soa`, `multicell`, `_living_brains`, and `_brain_pool`."""
        blobs = self.blobs
        if (
            not self._has_dead_blobs
            and not self._kin_static_dirty
            and self._kin_populated
            and self.blob_soa.count == len(blobs)
        ):
            return blobs

        if self._kin_static_dirty or not self._kin_populated or self.blob_soa.count != len(blobs):
            living = [b for b in blobs if b.alive]
            dead = [b for b in blobs if not b.alive]
            for db in dead:
                self._unregister_blob(db)
            self.blobs = living
            self._sync_static_blob_kin_arrays(living)
            return self.blobs

        soa = self.blob_soa
        mc = self.multicell
        pool = self._brain_pool
        n = len(blobs)
        if n == 0:
            self._has_dead_blobs = False
            return blobs

        # Single compiled O(N) scan of soa.alive (ZERO Python _AliveProp.__get__ calls!)
        if len(self._dead_scan_buf) < n:
            self._dead_scan_buf = np.empty(max(n, soa.capacity), dtype=np.int32)
        dead_buf, n_dead = soa.scan_dead_into(self._dead_scan_buf)
        if n_dead == 0:
            self._has_dead_blobs = False
            return blobs

        dead_blobs: List[Blob] = []
        act_batch = self._last_actions_batch
        act_len = len(act_batch)
        living_brains = self._living_brains
        pool_synced = len(pool._bound_ids) == n and n > 0

        # Strictly descending swap-remove: touches ONLY the k dead slots in O(k)!
        for k in range(n_dead - 1, -1, -1):
            i = int(dead_buf[k])
            last = n - 1
            dead_b = blobs[i]
            dead_b._kin_ref = None
            dead_b._kin_idx = -1
            dead_blobs.append(dead_b)

            # Compiled O(1) swap-remove in BlobSoA and MulticellularGraph
            soa.swap_remove_fast(i, sync_removed=True)
            mc.swap_remove_blob(i, last)

            moved_brain: Optional[BlobBrain] = None
            if i != last:
                moved_b = blobs[last]
                blobs[i] = moved_b
                moved_b._sim_idx = i
                moved_b._kin_ref = self
                moved_b._kin_idx = i
                if len(living_brains) > last:
                    moved_brain = living_brains[last]
                    living_brains[i] = moved_brain
                self._kin_ids[i] = self._kin_ids[last]
                self._blob_mutagen_stress[i] = self._blob_mutagen_stress[last]
                self._blob_food_eaten_life[i] = self._blob_food_eaten_life[last]
                self._blob_killed_by_pred[i] = self._blob_killed_by_pred[last]
                self._blob_brain_costs[i] = self._blob_brain_costs[last]
                self._blob_active_h[i] = self._blob_active_h[last]
                if i < act_len and last < act_len:
                    act_batch[i] = act_batch[last]

            blobs.pop()
            if len(living_brains) > last:
                living_brains.pop()
            self._kin_ids[last] = 0.0
            self._blob_mutagen_stress[last] = 0.0
            self._blob_food_eaten_life[last] = 0.0
            self._blob_killed_by_pred[last] = False
            self._blob_brain_costs[last] = 0.0
            self._blob_active_h[last] = 16

            self._pool_epoch += 1
            if pool_synced:
                pool_synced = pool.swap_remove_slot(
                    i, last, moved_brain=moved_brain, new_epoch=self._pool_epoch
                )
            n = last

        for db in dead_blobs:
            self._unregister_blob(db)
        self._last_synced_blob_count = n
        self._last_min_p_idxs = np.full(n, -1, dtype=np.int32)
        self._max_generation = int(np.max(soa.generation[:n])) if n > 0 else 1
        self._multicell_dirty = True
        self._has_dead_blobs = False
        return blobs

    def _run_linked_grid(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        inv_cell: float,
        gw: int,
        gh: int,
        head_attr: str,
        next_attr: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build an O(N) linked spatial grid using preallocated world buffers."""
        num_cells = gw * gh
        head = getattr(self, head_attr)
        if len(head) < num_cells:
            head = np.empty(max(num_cells, 4096), dtype=np.int32)
            setattr(self, head_attr, head)
        nxt = getattr(self, next_attr)
        n = len(xs)
        if len(nxt) < n:
            nxt = np.empty(max(n, 1024), dtype=np.int32)
            setattr(self, next_attr, nxt)
        build_spatial_linked_grid_into(xs, ys, inv_cell, gw, gh, head, nxt)
        return head, nxt

    def _sync_food_arrays(self) -> None:
        """Expose zero-copy views over `self.food_soa` for legacy callers/tests."""
        fs = self.food_soa
        n = fs.count
        if n > len(self._food_extra_reaches_buf):
            self._alloc_step_scratch(self.blob_soa.capacity, max(fs.capacity, n + 256))
        self._food_xs = fs.x[:n]
        self._food_ys = fs.y[:n]
        self._food_golden = fs.golden[:n]
        self._food_kind_ids = fs.kind[:n]
        self._food_kind_codes = fs.kind[:n].astype(np.float32)
        self._food_nutr_f64 = fs.energy[:n]
        self._food_nutritions = fs.energy[:n].astype(np.float32)
        self._food_target_nutr = fs.max_energy[:n]
        self._food_ages = fs.age[:n]
        self._food_trows = fs.tile_row[:n].astype(np.int16)
        self._food_tcols = fs.tile_col[:n].astype(np.int16)
        self._food_on_tile = fs.on_soil_tile[:n]
        if n > 0:
            self._food_base_reaches = np.where(
                (fs.kind[:n] == FOOD_KIND_GOLDEN) | (fs.kind[:n] == FOOD_KIND_CARCASS),
                np.float32(10.0),
                np.float32(8.0),
            )
            self._food_extra_reaches_buf[:n] = self._food_base_reaches
        else:
            self._food_base_reaches = np.empty(0, dtype=np.float32)
        self._food_dirty = False

    # ------------------------------------------------------------------ World Reset & Topography
    def reset_world(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.invalidate_config_caches()

        self.tick_count = 0
        self.day_number = 1
        self.tick_in_day = 0
        self._substep_count = 0

        self.blob_soa.clear()
        self.blobs.clear()
        self._blobs_by_id.clear()
        self._living_brains.clear()
        self._last_actions_batch = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        self._has_dead_blobs = False
        self._max_generation = 1
        self.food_soa.clear()
        self.obstacles.clear()
        self.map_zones.clear()
        self._food_id_to_slot.clear()
        self._brain_pool.invalidate()
        self._pool_epoch += 1
        self._brain_stats_dirty = True
        self._last_shelter_sig = None
        self._sh_count = 0
        self._sh_synced = False
        self._food_csr_version = -1
        self._food_partial_eat_dirty = False
        self._ws_food_bump_count = 0
        self._inspector_modq_cache = (-1, -999, 0.0)
        self._pending_mating_rl.clear()

        self._next_blob_id = 1
        self._next_food_id = 1
        self._next_obstacle_id = 1
        self._next_flora_strain_id = 1
        self.selected_blob_id = None

        self.births_today = 0
        self.sexual_births_today = 0
        self.clonal_births_today = 0
        self.deaths_today = 0
        self.trophallaxis_today = 0
        self.bites_today = 0
        self.stashes_today = 0
        self.nests_today = 0
        self.rocks_mined_today = 0
        self.shoves_today = 0

        self.total_births_all_time = 0
        self.total_sexual_births_all_time = 0
        self.total_clonal_births_all_time = 0
        self.total_deaths_all_time = 0
        self.total_trophallaxis_all_time = 0
        self.total_bites_all_time = 0
        self.total_stashes_all_time = 0
        self.total_nests_all_time = 0
        self.total_rocks_mined_all_time = 0
        self.total_shoves_all_time = 0
        self._flora_sprouted_today_n = 0
        self._fungi_sprouted_today_n = 0

        self._climate_x = 0.0
        self.disturbances_total = 0
        self.extinction_events.clear()
        self.last_tick_dissipation = 0.0
        self.cumulative_dissipation = 0.0
        self.cumulative_external_energy_in = 0.0

        self.recent_trophallaxis_lines.clear()
        self.recent_bite_lines.clear()
        self.recent_eaten_indices.clear()
        self.history.clear()
        self.event_log.clear()

        cfg = self.world_cfg
        self._generate_world_topography()

        self.soil = SoilGrid(
            world_width=cfg.width,
            world_height=cfg.height,
            tile_size=cfg.soil_grid_res,
            diffusion_rate=cfg.soil_diffusion_rate,
            lambda_loss=cfg.soil_lambda_loss,
            detritus_decay=cfg.soil_detritus_decay,
            p_sprout_max=cfg.soil_p_sprout_max,
            fruit_energy=cfg.soil_fruit_energy,
            drift_speed=cfg.soil_drift_speed,
            seed=int(self.rng.integers(0, 2 ** 31 - 1)),
            humus_mineralization=cfg.soil_humus_mineralization,
            abiotic_detritus_decay=cfg.soil_abiotic_detritus_decay,
            detritus_inhibition=cfg.soil_detritus_inhibition,
            p_fungus_max=cfg.soil_p_fungus_max,
            fungus_energy=cfg.soil_fungus_energy,
            slow_pde_stride=int(cfg.soil_slow_pde_stride),
            initial_mineral_inorg_per_tile=float(cfg.initial_soil_mineral_inorg_per_tile),
            initial_mineral_org_per_tile=float(cfg.initial_soil_mineral_org_per_tile),
            abiotic_mineralization_floor=float(cfg.soil_abiotic_mineralization_floor),
            chem_toxin_decay=float(cfg.soil_chem_toxin_decay_per_tick),
            jc_fouling_decay=float(cfg.jc_fouling_decay_per_tick),
            pheromone_tau_fast=float(cfg.pheromone_tau_fast),
            pheromone_tau_med=float(cfg.pheromone_tau_med),
            pheromone_tau_slow=float(cfg.pheromone_tau_slow),
        )
        self.soil.set_swamp_obstacles(self.obstacles)
        self.soil.update_shelter_buffer(self.obstacles)

        ny, nx = int(self.soil.grid_h), int(self.soil.grid_w)
        self.climate = PlanetaryClimateEngine(
            world_cfg=cfg,
            seed=int(self.rng.integers(0, 2 ** 31 - 1)),
            ny=ny,
            nx=nx,
            tile_size=float(self.soil.tile_size),
        )
        self.climate.update_fields(
            tick=0,
            canopy_biomass=self.soil.canopy_biomass,
            humus_norm=self.soil.get_humus_norm(),
            shelter_buffer=self.soil.shelter_buffer,
            day_number=1,
            time_of_day=0.0,
        )
        if cfg.climate_epochs_enabled and not cfg.legacy_guild_scaffolding:
            self.soil.set_climate_moisture(self.climate.moisture)
        self.seed_bank = SeedBankSoA(ny=ny, nx=nx, cap=max(512, int(cfg.seed_bank_capacity)))
        self.gut_seeds = GutSeedBuffer(initial_cap=256)
        self.pathogens = PathogenPool(
            max_strains=int(cfg.pathogen_max_strains),
            ny=ny,
            nx=nx,
            nu_50=float(cfg.pathogen_virulence_nu50),
            rng=self.rng,
            hypersphere_radius=float(cfg.pathogen_hypersphere_radius),
            virulence_min=float(cfg.pathogen_virulence_min),
            virulence_max=float(cfg.pathogen_virulence_max),
            endosymbiont_nu_max=float(cfg.pathogen_endosymbiont_nu_max),
            endosymbiont_vert_min=float(cfg.pathogen_endosymbiont_vert_min),
            immune_basal_e_cost=float(cfg.pathogen_immune_basal_e_cost),
            immune_active_e_cost=float(cfg.pathogen_immune_active_e_cost),
            immune_active_m_cost_e_equiv=float(cfg.pathogen_immune_active_m_cost_e_equiv),
            clearance_rate=float(cfg.pathogen_clearance_rate),
            colony_transmission_mult=float(cfg.pathogen_colony_transmission_mult),
        )
        self.multicell = MulticellularGraph(
            capacity=max(512, int(cfg.initial_blobs) + 128),
            max_bonds=int(cfg.multicellular_max_bonds),
            drag_size_cap=int(cfg.multicellular_drag_size_cap),
            drag_exponent=float(cfg.multicellular_drag_exponent),
            predation_refuge_coeff=float(cfg.multicellular_predation_refuge_coeff),
            vascular_max_outflow_frac=float(cfg.multicellular_vascular_max_outflow_frac),
            vascular_heat_loss_frac=float(cfg.multicellular_vascular_heat_loss_frac),
            core_germ_shield_mult=float(cfg.multicellular_core_germ_shield_mult),
            cheater_recip_threshold=float(cfg.multicellular_cheater_recip_threshold),
            cheater_grace_ticks=int(cfg.multicellular_cheater_grace_ticks),
            colony_transmission_mult=float(cfg.pathogen_colony_transmission_mult),
        )
        self._multicell_dirty = True

        # Pre-sprout initial ripe fruits and growing sprouts 1:1 from SoilGrid nutrients + minerals
        for _ in range(2):
            sprouts = self.soil._stochastic_sprouting(
                max_fruits_per_tile=2,
                sprout_energy=self.soil.fruit_energy,
            )
            if sprouts:
                self._spawn_sprouted_foods(sprouts, deducted_energy=self.soil.fruit_energy, as_ripe=True)
        sp_e = round(0.25 * float(self.soil.fruit_energy), 4)
        for _ in range(2):
            sprouts = self.soil._stochastic_sprouting(
                max_fruits_per_tile=2,
                sprout_energy=sp_e,
            )
            if sprouts:
                self._spawn_sprouted_foods(sprouts, deducted_energy=sp_e, as_ripe=False)

        # Seed initial detritus in swamps, fungi, and carcasses so all ecological guilds have live resources
        if (
            int(cfg.daily_food_spawn) > 0
            and float(cfg.soil_p_sprout_max) > 0.0
            and int(cfg.initial_blobs) >= 30
            and float(cfg.carcass_decay_rate) < 0.05
        ):
            if np.any(self.soil.swamp_mask > 0):
                self.soil.detritus[self.soil.swamp_mask > 0] += 1.2
            if float(cfg.soil_p_fungus_max) > 0.0:
                fung_e = float(self.soil.fungus_energy)
                for _ in range(4):
                    fx, fy = self._sample_fertile_spawn_point(pad=10.0, prefer_moist=True)
                    m_f = self._draw_soil_mineral_org(fx, fy, fung_e * 0.25) if cfg.stoichiometry_enabled else 0.0
                    self.food_soa.add_food(
                        x=fx,
                        y=fy,
                        energy=fung_e,
                        mineral=m_f,
                        kind=FOOD_KIND_FUNGUS,
                        max_energy=fung_e,
                        on_soil_tile=False,
                    )
            for carc_idx in range(6):
                cx, cy = self._sample_fertile_spawn_point(pad=10.0, prefer_ecotone=(carc_idx % 2 == 0))
                m_c = self._draw_soil_mineral_org(cx, cy, 0.25) if cfg.stoichiometry_enabled else 0.0
                self.food_soa.add_food(
                    x=cx,
                    y=cy,
                    energy=0.85,
                    mineral=m_c,
                    kind=FOOD_KIND_CARCASS,
                    max_energy=0.85,
                    on_soil_tile=False,
                )

        self.soil.update_canopy_biomass(
            self.food_soa.x,
            self.food_soa.y,
            self.food_soa.energy,
            self.food_soa.kind,
            self.food_soa.count,
            food_canopy=self.food_soa.canopy,
        )
        self.soil.flush_slow_pdes(dt_steps=1, fungi_active=False, recompute_perception=True)
        self.climate.update_fields(
            tick=0,
            canopy_biomass=self.soil.canopy_biomass,
            humus_norm=self.soil.get_humus_norm(),
            shelter_buffer=self.soil.shelter_buffer,
            day_number=1,
            time_of_day=0.0,
        )
        if cfg.climate_epochs_enabled and not cfg.legacy_guild_scaffolding:
            self.soil.set_climate_moisture(self.climate.moisture)

        # Spawn initial organisms
        n_init = max(0, int(cfg.initial_blobs))
        for _ in range(n_init):
            deme_idx = (max(1, int(self._next_blob_id)) - 1) % len(self._PRIMORDIAL_DEMES)
            bx, by = self._sample_fertile_spawn_point(
                pad=18.0,
                prefer_moist=(deme_idx == 2),
            )
            blob = self._create_primordial_blob(bx, by)
            self._register_blob(blob)
            self.blobs.append(blob)
            blob._sim_idx = len(self.blobs) - 1

        # Seed mild endemic pathogens on 5% of initial population when Pillar 4 is enabled
        if (
            cfg.pathogens_enabled
            and not cfg.legacy_guild_scaffolding
            and n_init >= 30
            and self.pathogens is not None
        ):
            seed_strains = [
                self.pathogens.register_strain(
                    rng=self.rng,
                    virulence=float(self.rng.uniform(0.0005, 0.0018)),
                    trans_contact=0.55,
                    trans_env=0.30,
                    trans_vert=0.15,
                    env_persistence=220.0,
                    current_tick=0,
                )
                for _ in range(3)
            ]
            n_seed_hosts = max(2, min(n_init // 15, 16))
            host_idxs = self.rng.choice(n_init, size=n_seed_hosts, replace=False)
            for k_h, h_idx in enumerate(host_idxs):
                hb = self.blobs[int(h_idx)]
                hb._infection_strain = int(seed_strains[k_h % len(seed_strains)])
                hb._infection_load = float(INITIAL_INF_LOAD)

        if self.blobs:
            self.selected_blob_id = self.blobs[0].id

        self._sync_food_arrays()
        self._sync_static_blob_kin_arrays(self.blobs)
        self.food_version += 1
        self.topology_version += 1

        self.oee = OEEMonitor(
            seed=int(self.rng.integers(0, 2 ** 31 - 1)),
            bounds_scale=float(cfg.gene_bounds_scale),
            persist_min_days=int(cfg.oee_persistence_min_days),
            persist_min_gens=int(cfg.oee_persistence_min_gens),
            persist_alt_gens=int(cfg.oee_persistence_alt_gens),
            modularity_stride_days=int(cfg.oee_spectral_probe_stride_days),
        )
        # Seed coalescent phylogeny roots for founding organisms
        for b in self.blobs:
            self.oee.phylogeny.on_birth(
                child_id=b.id,
                parent_id=-1,
                day=1,
                generation=b.generation,
                guild=b.genes.guild_name(),
            )

        # Initialize DualConservationLedger with EXACT t=0 energy and mineral totals (drift == 0.0)
        self.soil.cumulative_sun_absorbed = 0.0
        self.soil.cumulative_soil_loss = 0.0
        self.dual_ledger = DualConservationLedger(tolerance=float(cfg.conservation_tolerance))
        self.ledger = self.dual_ledger
        init_e = self._compute_exact_system_energy()
        init_m = self._compute_exact_system_mineral()
        self.dual_ledger.reset(initial_energy=init_e, initial_mineral=init_m)
        self.initial_system_energy = init_e

        self.telemetry.reset(self)
        self.record_daily_snapshot()
        self.log_event(
            "world",
            f"Open-Ended Ökosystem ({int(cfg.width)}x{int(cfg.height)}) mit {len(self.blobs)} "
            f"Primordial-Blobs & {len(self.foods)} Startfrüchten initialisiert.",
        )

    def _draw_soil_mineral_inorg(self, x: float, y: float, req_m: float) -> float:
        if self.soil is None or req_m <= 0.0:
            return 0.0
        return float(self.soil.withdraw_mineral_inorg(x, y, req_m))

    def _draw_soil_mineral_org(self, x: float, y: float, req_m: float) -> float:
        if self.soil is None or req_m <= 0.0:
            return 0.0
        c = max(0, min(self.soil.grid_w - 1, int(float(x) / float(self.soil.tile_size))))
        r = max(0, min(self.soil.grid_h - 1, int(float(y) / float(self.soil.tile_size))))
        before = float(self.soil.mineral_org[r, c])
        draw = min(before, float(req_m))
        if draw <= 0.0:
            return 0.0
        self.soil.mineral_org[r, c] = before - draw
        return max(0.0, before - float(self.soil.mineral_org[r, c]))

    def _add_obstacle(
        self,
        kind: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        radius: float,
        gate_kind: Optional[str] = None,
        hp: float = 100.0,
        stored_energy: float = 0.0,
        creator_id: int = 0,
        creator_genes: Optional[Genes] = None,
        mineral_store: float = 0.0,
        is_shelter: bool = False,
    ) -> TerrainObstacle:
        gk = gate_kind if gate_kind is not None else ""
        ob = TerrainObstacle(
            id=self._next_obstacle_id,
            kind=kind,
            x1=float(x1),
            y1=float(y1),
            x2=float(x2),
            y2=float(y2),
            radius=float(radius),
            gate_kind=gk,
            hp=float(hp),
            max_hp=float(hp),
            stored_energy=float(stored_energy),
            creator_id=int(creator_id),
            mineral_store=float(mineral_store),
            is_shelter=bool(is_shelter or gk == "nest"),
        )
        if creator_genes is not None:
            ob._creator_genes = creator_genes
        self._next_obstacle_id += 1
        self.obstacles.append(ob)
        return ob

    def _generate_world_topography(self) -> None:
        """Generate natural procedural rock ridges (carrying E + M) and swamp basins."""
        W = float(self.world_cfg.width)
        H = float(self.world_cfg.height)
        min_dim = min(W, H)
        is_large_world = (W >= 3000.0) and (H >= 2500.0)
        margin_x = min(180.0, max(40.0, W * 0.06))
        margin_y = min(180.0, max(40.0, H * 0.06))

        n_rocks = max(0, int(self.world_cfg.num_rock_formations))
        half_len_rock = max(24.0, min(115.0, min_dim * 0.020))
        rad_rock = max(14.0, min(34.0, min_dim * 0.0055))
        ridge_hlen_max = float(max(240, int(min_dim * 0.075)))
        nat_rock_m = float(self.world_cfg.natural_rock_mineral) if self.world_cfg.stoichiometry_enabled else 0.0
        for idx_rock in range(n_rocks):
            cx = float(self.rng.uniform(margin_x, W - margin_x))
            cy = float(self.rng.uniform(margin_y, H - margin_y))
            ang = float(self.rng.uniform(0.0, math.pi))
            if is_large_world and (idx_rock % 3 == 0):
                hlen = float(self.rng.uniform(220.0, ridge_hlen_max))
            else:
                hlen = half_len_rock * float(self.rng.uniform(0.65, 1.35))
            tx = math.cos(ang) * hlen
            ty = math.sin(ang) * hlen
            self._add_obstacle(
                "rock",
                np.clip(cx - tx, 30.0, W - 30.0),
                np.clip(cy - ty, 30.0, H - 30.0),
                np.clip(cx + tx, 30.0, W - 30.0),
                np.clip(cy + ty, 30.0, H - 30.0),
                radius=rad_rock * float(self.rng.uniform(0.85, 1.2)),
                gate_kind="natural_ridge",
                hp=120.0,
                stored_energy=float(self.world_cfg.natural_rock_energy),
                mineral_store=nat_rock_m,
            )

        self._rebuild_obstacle_arrays()

        n_swamps = max(0, int(self.world_cfg.num_swamps))
        if is_large_world:
            rad_swamp = max(110.0, min(260.0, min_dim * 0.036))
            half_len_swamp = max(85.0, min(240.0, min_dim * 0.032))
        else:
            rad_swamp = max(28.0, min(95.0, min_dim * 0.016))
            half_len_swamp = max(16.0, min(65.0, min_dim * 0.010))
        for _ in range(n_swamps):
            for _attempt in range(8):
                cx = float(self.rng.uniform(margin_x, W - margin_x))
                cy = float(self.rng.uniform(margin_y, H - margin_y))
                if not self._point_hits_rock(cx, cy, pad=rad_swamp * 0.6):
                    break
            ang = float(self.rng.uniform(0.0, math.pi))
            tx = math.cos(ang) * half_len_swamp
            ty = math.sin(ang) * half_len_swamp
            self._add_obstacle(
                "swamp",
                np.clip(cx - tx, 30.0, W - 30.0),
                np.clip(cy - ty, 30.0, H - 30.0),
                np.clip(cx + tx, 30.0, W - 30.0),
                np.clip(cy + ty, 30.0, H - 30.0),
                radius=rad_swamp * float(self.rng.uniform(0.8, 1.2)),
                gate_kind="natural_swamp",
                hp=9999.0,
            )

        self._rebuild_obstacle_arrays()

    @staticmethod
    def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx = x2 - x1
        dy = y2 - y1
        l2 = dx * dx + dy * dy
        if l2 <= 1e-6:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def _get_obstacles_dict_cache(self) -> List[Dict[str, Any]]:
        if self._obstacles_dict_cache is None:
            self._obstacles_dict_cache = [ob.to_dict() for ob in self.obstacles]
        return self._obstacles_dict_cache

    def _ensure_rock_capacity(self, needed: int, *, preserve: bool = True) -> None:
        cur_cap = int(getattr(self, "_rock_cap", 0))
        if (
            needed <= cur_cap
            and hasattr(self, "_rock_x1_cap")
            and hasattr(self, "_rock_creator_ids_cap")
            and len(self._rock_x1_cap) >= needed
            and len(self._rock_creator_ids_cap) >= needed
        ):
            return
        old_n = (len(self._rock_x1) if hasattr(self, "_rock_x1") else 0) if preserve else 0
        new_cap = max(128, int(needed), old_n, cur_cap * 2)
        x1 = np.empty(new_cap, dtype=np.float32)
        y1 = np.empty(new_cap, dtype=np.float32)
        dx = np.empty(new_cap, dtype=np.float32)
        dy = np.empty(new_cap, dtype=np.float32)
        il2 = np.empty(new_cap, dtype=np.float32)
        rr = np.empty(new_cap, dtype=np.float32)
        fr2 = np.empty(new_cap, dtype=np.float32)
        hp = np.empty(new_cap, dtype=np.float64)
        eb = np.empty(new_cap, dtype=np.float64)
        mb = np.empty(new_cap, dtype=np.float64)
        cid = np.empty(new_cap, dtype=np.int32)
        inest = np.empty(new_cap, dtype=np.bool_)
        if preserve and old_n > 0:
            x1[:old_n] = self._rock_x1[:old_n]
            y1[:old_n] = self._rock_y1[:old_n]
            dx[:old_n] = self._rock_dx[:old_n]
            dy[:old_n] = self._rock_dy[:old_n]
            il2[:old_n] = self._rock_inv_len_sq[:old_n]
            rr[:old_n] = self._rock_r[:old_n]
            fr2[:old_n] = self._rock_feeler_r2[:old_n] if hasattr(self, "_rock_feeler_r2") else 0.0
            hp[:old_n] = self._rock_hp_buf[:old_n] if hasattr(self, "_rock_hp_buf") else 0.0
            eb[:old_n] = self._rock_e_buf[:old_n] if hasattr(self, "_rock_e_buf") else 0.0
            mb[:old_n] = self._rock_m_buf[:old_n] if hasattr(self, "_rock_m_buf") else 0.0
            if hasattr(self, "_rock_creator_ids") and len(self._rock_creator_ids) >= old_n:
                cid[:old_n] = self._rock_creator_ids[:old_n]
                inest[:old_n] = self._rock_is_nest[:old_n]
            else:
                cid[:old_n] = 0
                inest[:old_n] = False
        self._rock_x1_cap = x1
        self._rock_y1_cap = y1
        self._rock_dx_cap = dx
        self._rock_dy_cap = dy
        self._rock_inv_len_sq_cap = il2
        self._rock_r_cap = rr
        self._rock_feeler_r2_cap = fr2
        self._rock_hp_cap = hp
        self._rock_e_cap = eb
        self._rock_m_cap = mb
        self._rock_creator_ids_cap = cid
        self._rock_is_nest_cap = inest
        self._rock_cap = new_cap

    def _append_rocks_to_obstacle_arrays(self, new_rocks: List[TerrainObstacle]) -> None:
        """O(k) incremental rock/nest append without rescanning all existing obstacles."""
        k = len(new_rocks)
        if k == 0:
            return
        old_n = len(self._rock_objs)
        if len(self._rock_x1) != old_n or not getattr(self, "_sh_synced", False):
            self._rebuild_obstacle_arrays()
            return
        new_n = old_n + k
        self._ensure_rock_capacity(new_n)
        x1 = self._rock_x1_cap
        y1 = self._rock_y1_cap
        dx = self._rock_dx_cap
        dy = self._rock_dy_cap
        il2 = self._rock_inv_len_sq_cap
        rr = self._rock_r_cap
        fr2 = self._rock_feeler_r2_cap
        hp = self._rock_hp_cap
        eb = self._rock_e_cap
        mb = self._rock_m_cap
        cid = self._rock_creator_ids_cap
        inest = self._rock_is_nest_cap

        soil = self.soil
        added_shelter = False
        sh_cnt = int(getattr(self, "_sh_count", 0))
        pad_sh = 1.25 * float(soil.tile_size) if soil is not None else 0.0

        for off, ob in enumerate(new_rocks):
            idx = old_n + off
            ox1 = float(ob.x1)
            oy1 = float(ob.y1)
            odx = float(ob.x2) - ox1
            ody = float(ob.y2) - oy1
            l2 = odx * odx + ody * ody
            if l2 < 1e-5:
                l2 = 1e-5
            orad = float(ob.radius)
            x1[idx] = ox1
            y1[idx] = oy1
            dx[idx] = odx
            dy[idx] = ody
            il2[idx] = 1.0 / l2
            rr[idx] = orad
            f_rad = orad + 56.0
            fr2[idx] = f_rad * f_rad
            hp[idx] = float(ob.hp)
            eb[idx] = float(getattr(ob, "stored_energy", 0.0))
            mb[idx] = float(getattr(ob, "mineral_store", 0.0))
            cid[idx] = int(getattr(ob, "creator_id", 0))
            inest[idx] = bool(getattr(ob, "gate_kind", "") == "nest" or getattr(ob, "is_shelter", False))
            self._rock_objs.append(ob)

            if soil is not None and (getattr(ob, "gate_kind", "") == "nest" or bool(getattr(ob, "is_shelter", False))):
                if not hasattr(self, "_sh_mx") or len(self._sh_mx) <= sh_cnt:
                    cap_sh = max(64, (sh_cnt + k) * 2)
                    new_mx = np.empty(cap_sh, dtype=np.float32)
                    new_my = np.empty(cap_sh, dtype=np.float32)
                    new_er = np.empty(cap_sh, dtype=np.float32)
                    if sh_cnt > 0 and hasattr(self, "_sh_mx"):
                        new_mx[:sh_cnt] = self._sh_mx[:sh_cnt]
                        new_my[:sh_cnt] = self._sh_my[:sh_cnt]
                        new_er[:sh_cnt] = self._sh_er[:sh_cnt]
                    self._sh_mx = new_mx
                    self._sh_my = new_my
                    self._sh_er = new_er
                self._sh_mx[sh_cnt] = 0.5 * (ox1 + float(ob.x2))
                self._sh_my[sh_cnt] = 0.5 * (oy1 + float(ob.y2))
                self._sh_er[sh_cnt] = orad + pad_sh
                sh_cnt += 1
                added_shelter = True

        self._rock_x1 = x1[:new_n]
        self._rock_y1 = y1[:new_n]
        self._rock_dx = dx[:new_n]
        self._rock_dy = dy[:new_n]
        self._rock_inv_len_sq = il2[:new_n]
        self._rock_r = rr[:new_n]
        self._rock_feeler_r2 = fr2[:new_n]
        self._rock_hp_buf = hp[:new_n]
        self._rock_e_buf = eb[:new_n]
        self._rock_m_buf = mb[:new_n]
        self._rock_creator_ids = cid[:new_n]
        self._rock_is_nest = inest[:new_n]

        self.topology_version += 1
        self._rock_offsets, self._rock_indices, self._rock_inv_cell, self._rock_gw, self._rock_gh = (
            build_obstacle_csr_grid(
                self._rock_x1,
                self._rock_y1,
                self._rock_dx,
                self._rock_dy,
                self._rock_r,
                64.0,
                self.world_cfg.width,
                self.world_cfg.height,
            )
        )
        if added_shelter and soil is not None:
            self._sh_count = sh_cnt
            soil.update_shelter_buffer_arrays(self._sh_mx, self._sh_my, self._sh_er, sh_cnt)
            self._last_shelter_sig = None
        self._obstacles_dict_cache = None

    def _rebuild_obstacle_arrays(self) -> None:
        self.topology_version += 1
        obs = self.obstacles
        n_obs = len(obs)
        self._ensure_rock_capacity(max(1, n_obs), preserve=False)
        x1 = self._rock_x1_cap
        y1 = self._rock_y1_cap
        dx = self._rock_dx_cap
        dy = self._rock_dy_cap
        il2 = self._rock_inv_len_sq_cap
        rr = self._rock_r_cap
        fr2 = self._rock_feeler_r2_cap
        hp = self._rock_hp_cap
        eb = self._rock_e_cap
        mb = self._rock_m_cap
        cid = self._rock_creator_ids_cap
        inest = self._rock_is_nest_cap

        rocks: List[TerrainObstacle] = []
        swamps: List[TerrainObstacle] = []
        shelters: List[TerrainObstacle] = []
        nr = 0
        for o in obs:
            knd = o.kind
            if knd == "rock":
                rocks.append(o)
                ox1 = float(o.x1)
                oy1 = float(o.y1)
                odx = float(o.x2) - ox1
                ody = float(o.y2) - oy1
                l2 = odx * odx + ody * ody
                if l2 < 1e-5:
                    l2 = 1e-5
                orad = float(o.radius)
                x1[nr] = ox1
                y1[nr] = oy1
                dx[nr] = odx
                dy[nr] = ody
                il2[nr] = 1.0 / l2
                rr[nr] = orad
                f_rad = orad + 56.0
                fr2[nr] = f_rad * f_rad
                hp[nr] = float(o.hp)
                eb[nr] = float(getattr(o, "stored_energy", 0.0))
                mb[nr] = float(getattr(o, "mineral_store", 0.0))
                cid[nr] = int(getattr(o, "creator_id", 0))
                inest[nr] = bool(getattr(o, "gate_kind", "") == "nest" or getattr(o, "is_shelter", False))
                nr += 1
            elif knd == "swamp":
                swamps.append(o)
            if getattr(o, "gate_kind", "") == "nest" or bool(getattr(o, "is_shelter", False)):
                shelters.append(o)

        self._rock_objs = rocks
        self._rock_x1 = x1[:nr]
        self._rock_y1 = y1[:nr]
        self._rock_dx = dx[:nr]
        self._rock_dy = dy[:nr]
        self._rock_inv_len_sq = il2[:nr]
        self._rock_r = rr[:nr]
        self._rock_feeler_r2 = fr2[:nr]
        self._rock_hp_buf = hp[:nr]
        self._rock_e_buf = eb[:nr]
        self._rock_m_buf = mb[:nr]
        self._rock_creator_ids = cid[:nr]
        self._rock_is_nest = inest[:nr]

        swamp_sig = (
            id(self.soil),
            self.world_cfg.width,
            self.world_cfg.height,
            tuple((o.x1, o.y1, o.x2, o.y2, o.radius) for o in swamps),
        )
        swamps_changed = swamp_sig != getattr(self, "_last_swamp_sig", None)
        if swamps_changed:
            if swamps:
                self._swamp_x1 = np.array([o.x1 for o in swamps], dtype=np.float32)
                self._swamp_y1 = np.array([o.y1 for o in swamps], dtype=np.float32)
                self._swamp_dx = np.array([o.x2 - o.x1 for o in swamps], dtype=np.float32)
                self._swamp_dy = np.array([o.y2 - o.y1 for o in swamps], dtype=np.float32)
                len_sq = np.maximum(np.float32(1e-5), self._swamp_dx ** 2 + self._swamp_dy ** 2)
                self._swamp_inv_len_sq = np.float32(1.0) / len_sq
                self._swamp_r = np.array([o.radius for o in swamps], dtype=np.float32)
                self._swamp_feeler_r2 = (self._swamp_r + np.float32(48.0)) ** 2
            else:
                self._swamp_x1 = np.empty(0, dtype=np.float32)
                self._swamp_y1 = np.empty(0, dtype=np.float32)
                self._swamp_dx = np.empty(0, dtype=np.float32)
                self._swamp_dy = np.empty(0, dtype=np.float32)
                self._swamp_inv_len_sq = np.empty(0, dtype=np.float32)
                self._swamp_r = np.empty(0, dtype=np.float32)
                self._swamp_feeler_r2 = np.empty(0, dtype=np.float32)

        self._rock_offsets, self._rock_indices, self._rock_inv_cell, self._rock_gw, self._rock_gh = (
            build_obstacle_csr_grid(
                self._rock_x1,
                self._rock_y1,
                self._rock_dx,
                self._rock_dy,
                self._rock_r,
                64.0,
                self.world_cfg.width,
                self.world_cfg.height,
            )
        )
        if swamps_changed:
            (
                self._swamp_offsets,
                self._swamp_indices,
                self._swamp_inv_cell,
                self._swamp_gw,
                self._swamp_gh,
            ) = build_obstacle_csr_grid(
                self._swamp_x1,
                self._swamp_y1,
                self._swamp_dx,
                self._swamp_dy,
                self._swamp_r,
                48.0,
                self.world_cfg.width,
                self.world_cfg.height,
            )
            if self.soil is not None:
                self.soil.set_swamp_obstacles(self.obstacles)
            self._last_swamp_sig = swamp_sig
        if self.soil is not None:
            shelter_sig = (
                id(self.soil),
                tuple((o.x1, o.y1, o.x2, o.y2, o.radius) for o in shelters),
            )
            if shelter_sig != getattr(self, "_last_shelter_sig", None):
                n_sh = len(shelters)
                if not hasattr(self, "_sh_mx") or len(self._sh_mx) < n_sh:
                    cap_sh = max(64, n_sh * 2)
                    self._sh_mx = np.empty(cap_sh, dtype=np.float32)
                    self._sh_my = np.empty(cap_sh, dtype=np.float32)
                    self._sh_er = np.empty(cap_sh, dtype=np.float32)
                pad_sh = 1.25 * float(self.soil.tile_size)
                mx_arr = self._sh_mx
                my_arr = self._sh_my
                er_arr = self._sh_er
                for si_sh, ob_sh in enumerate(shelters):
                    mx_arr[si_sh] = 0.5 * (ob_sh.x1 + ob_sh.x2)
                    my_arr[si_sh] = 0.5 * (ob_sh.y1 + ob_sh.y2)
                    er_arr[si_sh] = ob_sh.radius + pad_sh
                self._sh_count = n_sh
                self._sh_synced = True
                self.soil.update_shelter_buffer_arrays(mx_arr, my_arr, er_arr, n_sh)
                self._last_shelter_sig = shelter_sig
        self._obstacles_dict_cache = None

    def _point_hits_rock(self, px: float, py: float, pad: float = 12.0) -> bool:
        n_rocks = len(self._rock_x1)
        if n_rocks == 0:
            return False
        rx1 = self._rock_x1
        ry1 = self._rock_y1
        rdx = self._rock_dx
        rdy = self._rock_dy
        ril2 = self._rock_inv_len_sq
        rr = self._rock_r
        if pad <= 64.0 and self._rock_gw > 0 and self._rock_gh > 0 and len(self._rock_indices) > 0:
            gx = int(px * self._rock_inv_cell)
            gy = int(py * self._rock_inv_cell)
            if 0 <= gx < self._rock_gw and 0 <= gy < self._rock_gh:
                mcell = gx * self._rock_gh + gy
                start = int(self._rock_offsets[mcell])
                end = int(self._rock_offsets[mcell + 1])
                if start >= end:
                    return False
                for k in range(start, end):
                    idx = int(self._rock_indices[k])
                    sx1 = float(rx1[idx])
                    sy1 = float(ry1[idx])
                    sdx = float(rdx[idx])
                    sdy = float(rdy[idx])
                    t = ((px - sx1) * sdx + (py - sy1) * sdy) * float(ril2[idx])
                    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                    dx = px - (sx1 + t * sdx)
                    dy = py - (sy1 + t * sdy)
                    thresh = float(rr[idx]) + pad
                    if dx * dx + dy * dy < thresh * thresh:
                        return True
                return False
        elif pad <= 64.0 and len(self._rock_indices) == 0:
            return False

        for idx in range(n_rocks):
            sx1 = float(rx1[idx])
            sy1 = float(ry1[idx])
            sdx = float(rdx[idx])
            sdy = float(rdy[idx])
            t = ((px - sx1) * sdx + (py - sy1) * sdy) * float(ril2[idx])
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            dx = px - (sx1 + t * sdx)
            dy = py - (sy1 + t * sdy)
            thresh = float(rr[idx]) + pad
            if dx * dx + dy * dy < thresh * thresh:
                return True
        return False

    def _sample_fertile_spawn_point(
        self,
        pad: float = 18.0,
        prefer_moist: bool = False,
        prefer_ecotone: bool = False,
    ) -> Tuple[float, float]:
        W = float(self.world_cfg.width)
        H = float(self.world_cfg.height)
        if self.soil is not None and self.soil.grid_w > 0 and self.soil.grid_h > 0:
            if prefer_moist:
                weights = np.maximum(
                    0.02,
                    (
                        0.35
                        + self.soil.moisture_field.ravel().astype(np.float64)
                        + 1.2 * self.soil.swamp_mask.ravel().astype(np.float64)
                    )
                    ** 2.0,
                )
            elif prefer_ecotone:
                xs_t = (np.arange(self.soil.grid_w, dtype=np.float64) + 0.5) / max(1, self.soil.grid_w)
                ys_t = (np.arange(self.soil.grid_h, dtype=np.float64) + 0.5) / max(1, self.soil.grid_h)
                r2_c = ((xs_t[None, :] - 0.5) / 0.35) ** 2 + ((ys_t[:, None] - 0.5) / 0.35) ** 2
                center_w = np.exp(-0.5 * r2_c).ravel()
                moist_r = self.soil.moisture_field.ravel().astype(np.float64)
                ecotone_w = np.maximum(0.20, 1.0 - 1.4 * np.abs(moist_r - 0.50))
                fert_w = np.maximum(0.20, self.soil.f.ravel().astype(np.float64))
                weights = np.maximum(0.02, (center_w * ecotone_w * fert_w) ** 1.5)
            else:
                weights = np.maximum(0.02, self.soil.f.ravel().astype(np.float64) ** 2.0)
            weights /= float(np.sum(weights))
            ts = self.soil.tile_size
            gw = self.soil.grid_w
            for _ in range(16):
                flat_idx = int(self.rng.choice(len(weights), p=weights))
                row, col = divmod(flat_idx, gw)
                px = float(np.clip((col + self.rng.uniform(0.15, 0.85)) * ts, 25.0, W - 25.0))
                py = float(np.clip((row + self.rng.uniform(0.15, 0.85)) * ts, 25.0, H - 25.0))
                if not self._point_hits_rock(px, py, pad=pad):
                    return px, py
        for _ in range(16):
            px = float(self.rng.uniform(25.0, max(26.0, W - 25.0)))
            py = float(self.rng.uniform(25.0, max(26.0, H - 25.0)))
            if not self._point_hits_rock(px, py, pad=pad):
                return px, py
        return W * 0.5, H * 0.5

    _PRIMORDIAL_DEMES = (
        (120.0, 0.74, 0.14, 0.12),
        (18.0, 0.16, 0.70, 0.14),
        (278.0, 0.16, 0.12, 0.72),
        (195.0, 0.44, 0.40, 0.16),
    )

    def _create_primordial_blob(self, x: float, y: float) -> Blob:
        """Create a Gen-1 primordial organism.

        - Default open-ended mode (`legacy_guild_scaffolding=False`): unbiased sparse masked supernet
          (`open_ended_initial_active=True` when `complexification=True`), zero hand-wired neural circuits,
          diverse continuous P1-P7 biophysical traits (enzyme simplex, 4D detox, TPC, diploid S^5 MHC,
          body plan, social & multicellular genes).
        - Legacy opt-in mode (`legacy_guild_scaffolding=True`): preserves exact v4 4-deme primordial circuits.
        """
        cfg = self.world_cfg
        legacy = bool(cfg.legacy_guild_scaffolding)

        if not legacy:
            # Continuous Dirichlet near-generalist enzyme standing variation (zero hardcoded guild buckets!)
            # Primordial protocells start capable of digesting primary autotrophs (dig_fruit >= 0.25 at ef >= 0.43)
            # while mutations freely radiate into specialized herbivores, scavengers, and saprophytes.
            enz = self.rng.dirichlet([14.0, 5.5, 5.5])
            if float(enz[0]) < 0.43:
                enz[0] = 0.43
                rem = max(1e-6, float(enz[1] + enz[2]))
                scale = (1.0 - 0.43) / rem
                enz[1] *= scale
                enz[2] *= scale
            base_hue = float(self.rng.uniform(0.0, 360.0))
            local_t = 20.0
            if self.climate is not None:
                local_t = float(self.climate.sample_at(x, y).get("temperature", 20.0))
            t_opt = float(np.clip(local_t + float(self.rng.normal(0.0, 4.5)), 4.0, 40.0))
            t_breadth = float(np.clip(self.rng.uniform(6.5, 11.5), 4.0, 16.0))
            detox_v = normalize_s3(self.rng.normal(0.0, 1.0, size=4).astype(np.float32))
            venom_v = normalize_s3(self.rng.normal(0.0, 1.0, size=4).astype(np.float32))
            m1 = self.rng.normal(0.0, 1.0, size=6).astype(np.float32)
            m1 *= np.float32(1.6 / max(1e-6, float(np.linalg.norm(m1))))
            m2 = self.rng.normal(0.0, 1.0, size=6).astype(np.float32)
            m2 *= np.float32(1.6 / max(1e-6, float(np.linalg.norm(m2))))

            genes = Genes(
                speed=round(float(self.rng.uniform(0.84, 1.22)), 3),
                sense=round(float(self.rng.uniform(0.84, 1.22)), 3),
                size=round(float(self.rng.uniform(0.82, 1.18)), 3),
                metabolism=1.0,
                hue=round(base_hue, 1),
                drive_energy=round(float(self.rng.uniform(0.78, 1.25)), 3),
                drive_pain=round(float(self.rng.uniform(0.78, 1.25)), 3),
                drive_social=round(float(self.rng.uniform(-0.15, 0.75)), 3),
                plasticity_lr=round(float(self.rng.uniform(0.75, 1.25)), 3),
                enz_flora=round(float(enz[0]), 4),
                enz_carrion=round(float(enz[1]), 4),
                enz_fungus=round(float(enz[2]), 4),
                detox_vec=detox_v,
                detox_cap=round(float(self.rng.uniform(0.05, 0.30)), 4),
                t_opt=round(t_opt, 3),
                t_breadth=round(t_breadth, 3),
                mhc_1=m1,
                mhc_2=m2,
                imm_invest=round(float(self.rng.uniform(0.15, 0.42)), 4),
                maturation_days=round(float(self.rng.uniform(1.2, 2.8)), 3),
                senescence_days=round(float(self.rng.uniform(16.0, 26.0)), 3),
                abcd_A=round(float(self.rng.uniform(0.08, 0.28)), 4),
                abcd_B=round(float(self.rng.normal(0.0, 0.05)), 4),
                abcd_C=round(float(self.rng.normal(0.0, 0.05)), 4),
                abcd_D=round(float(self.rng.normal(0.0, 0.03)), 4),
                abcd_eta=round(float(self.rng.uniform(0.015, 0.040)), 5),
                armor=round(float(self.rng.uniform(0.0, 0.18)), 4),
                venom=round(float(self.rng.uniform(0.0, 0.12)), 4),
                venom_vec=venom_v,
                insulation=round(float(self.rng.uniform(0.0, 0.25)), 4),
                imitate_propensity=round(float(self.rng.uniform(0.10, 0.45)), 4),
                copy_bias=round(float(self.rng.uniform(0.25, 0.75)), 4),
                stay_attached_prob=round(float(self.rng.uniform(0.0, 0.12)), 4),
                vasc_conductance=round(float(self.rng.uniform(0.15, 0.45)), 4),
                hgt_prob=round(float(self.rng.uniform(0.0005, 0.0025)), 6),
            )
            use_sparse = bool(self.net_cfg.complexification and min(self.net_cfg.get_hidden_dims()) >= 24)
            init_dens = (
                float(getattr(self.net_cfg, "initial_connection_density", 0.55))
                if use_sparse
                else None
            )
            brain = BlobBrain(
                config=self.net_cfg,
                rng=self.rng,
                open_ended_initial_active=use_sparse,
                initial_connection_density=init_dens,
            )
            # Single source of truth: sync Genes.abcd_* -> BlobBrain per-layer ABCD arrays
            if hasattr(brain, "sync_abcd_from_genes"):
                brain.sync_abcd_from_genes(genes)
            # Isotropic active-fan-in Xavier variance preservation for sparse masked supernets
            # (zero directional bias, zero hand-wired circuits: compensates solely for dormant-slot masking)
            if use_sparse and not brain._is_fully_dense:
                n_l = len(brain.weights)
                for l_idx in range(n_l):
                    cm = brain.conn_masks[l_idx]
                    full_in = float(cm.shape[0])
                    act_cols = (
                        (brain.node_masks[l_idx] > 0.5)
                        if l_idx < len(brain.node_masks)
                        else np.ones(cm.shape[1], dtype=bool)
                    )
                    if l_idx > 0:
                        prev_act = brain.node_masks[l_idx - 1] > 0.5
                        eff_cm = cm[prev_act][:, act_cols]
                    else:
                        eff_cm = cm[:, act_cols]
                    mean_fan_in = float(np.mean(np.sum(eff_cm > 0.5, axis=0))) if eff_cm.size > 0 else full_in
                    scale = min(2.6, max(1.0, math.sqrt(full_in / max(1.0, mean_fan_in))))
                    if scale > 1.001:
                        s_f32 = np.float32(scale)
                        brain.weights[l_idx] = np.clip(brain.weights[l_idx] * s_f32, np.float32(-3.5), np.float32(3.5))
                        if brain.innate_weights and l_idx < len(brain.innate_weights):
                            brain.innate_weights[l_idx] = np.clip(
                                brain.innate_weights[l_idx] * s_f32, np.float32(-3.5), np.float32(3.5)
                            )
                brain.rebake_effective_weights()
            blob = Blob(
                blob_id=self._next_blob_id,
                x=x,
                y=y,
                brain=brain,
                genes=genes,
                generation=1,
                parent_id=None,
            )
            blob._heading = float(self.rng.uniform(-math.pi, math.pi))
            blob._life_stage = LIFE_STAGE_ADULT
            self._next_blob_id += 1
            return blob

        # Legacy v4 4-deme primordial seeding (only when `legacy_guild_scaffolding=True`)
        deme_idx = (max(1, int(self._next_blob_id)) - 1) % len(self._PRIMORDIAL_DEMES)
        base_hue, base_ef, base_ec, base_em = self._PRIMORDIAL_DEMES[deme_idx]
        if base_ec >= 0.50:
            init_size = float(self.rng.uniform(0.90, 1.18))
            init_speed = float(self.rng.uniform(0.94, 1.24))
            init_sense = float(self.rng.uniform(0.88, 1.20))
        elif base_ef >= 0.50 or base_em >= 0.50:
            init_size = float(self.rng.uniform(0.80, 1.14))
            init_speed = float(self.rng.uniform(0.84, 1.20))
            init_sense = float(self.rng.uniform(0.84, 1.26))
        else:
            init_size = float(self.rng.uniform(0.84, 1.18))
            init_speed = float(self.rng.uniform(0.84, 1.24))
            init_sense = float(self.rng.uniform(0.84, 1.28))
        genes = Genes(
            speed=round(init_speed, 3),
            sense=round(init_sense, 3),
            size=round(init_size, 3),
            metabolism=1.0,
            hue=round((base_hue + float(self.rng.normal(0.0, 8.0))) % 360.0, 1),
            drive_energy=round(float(self.rng.uniform(0.78, 1.22)), 3),
            drive_pain=round(float(self.rng.uniform(0.78, 1.22)), 3),
            drive_social=round(float(self.rng.uniform(-0.15, 0.75)), 3),
            plasticity_lr=round(float(self.rng.uniform(0.75, 1.25)), 3),
            enz_flora=round(max(0.04, base_ef + float(self.rng.normal(0.0, 0.025))), 4),
            enz_carrion=round(max(0.04, base_ec + float(self.rng.normal(0.0, 0.025))), 4),
            enz_fungus=round(max(0.04, base_em + float(self.rng.normal(0.0, 0.025))), 4),
        )
        brain = BlobBrain(config=self.net_cfg, rng=self.rng)
        g_name = genes.guild_name()
        if getattr(brain, "biases", None) and brain.biases[-1].shape[0] > 4:
            ws = getattr(brain, "weights", None)
            has_6u = bool(ws and len(ws) >= 2 and ws[0].shape[0] >= 24 and ws[0].shape[1] >= 6 and ws[-1].shape[1] >= 5)
            iws = getattr(brain, "innate_weights", None)
            targets = (ws, iws) if (has_6u and iws and len(iws) == len(ws)) else ((ws,) if has_6u else ())
            b_sets = (brain.biases, brain.innate_biases) if getattr(brain, "innate_biases", None) else (brain.biases,)
            if g_name == "scavenger":
                for b_arrs in b_sets:
                    b_arrs[-1][0] = np.float32(0.48)
                    b_arrs[-1][4] = np.float32(0.28)
                    if len(b_arrs) >= 2 and len(b_arrs[0]) >= 6:
                        b_arrs[0][:3] = np.float32(-0.80)
                        b_arrs[0][3] = np.float32(-0.20)
                        b_arrs[0][4:6] = np.float32(-0.45)
                for arrs in targets:
                    w0, wlast = arrs[0], arrs[-1]
                    w0[:, :6] *= np.float32(0.20)
                    w0[0:5, 6:] *= np.float32(0.25)
                    w0[0, 0], w0[21, 0] = np.float32(0.80), np.float32(1.60)
                    w0[1, 1], w0[21, 1] = np.float32(0.95), np.float32(1.60)
                    w0[1, 2], w0[21, 2] = np.float32(-0.95), np.float32(1.60)
                    w0[3, 3], w0[5, 3], w0[7, 3] = np.float32(0.90), np.float32(0.55), np.float32(-0.85)
                    w0[4, 4], w0[7, 4], w0[23, 4] = np.float32(0.95), np.float32(-1.30), np.float32(0.25)
                    w0[4, 5], w0[7, 5], w0[23, 5] = np.float32(-0.95), np.float32(-1.30), np.float32(-0.25)
                    for k in range(1, len(arrs) - 1):
                        if arrs[k].shape[0] >= 6 and arrs[k].shape[1] >= 6:
                            arrs[k][:, :6] *= np.float32(0.20)
                            for u in range(6):
                                arrs[k][u, u] = np.float32(1.05)
                    wlast[:6, :5] = np.float32(0.0)
                    wlast[0, 0], wlast[0, 2] = np.float32(0.35), np.float32(0.30)
                    wlast[1, 1], wlast[2, 1] = np.float32(1.05), np.float32(-1.05)
                    wlast[3, 0], wlast[3, 2], wlast[3, 4] = np.float32(0.55), np.float32(0.65), np.float32(0.55)
                    wlast[4, 1], wlast[5, 1] = np.float32(1.00), np.float32(-1.00)
            elif g_name == "saprophyte":
                for b_arrs in b_sets:
                    b_arrs[-1][0] = np.float32(0.42)
                    if len(b_arrs) >= 2 and len(b_arrs[0]) >= 4:
                        b_arrs[0][:3] = np.float32(-0.80)
                        b_arrs[0][3] = np.float32(0.0)
                for arrs in targets:
                    w0, wlast = arrs[0], arrs[-1]
                    w0[:, :4] *= np.float32(0.20)
                    w0[0:3, 4:] *= np.float32(0.25)
                    w0[0, 0], w0[21, 0] = np.float32(0.85), np.float32(1.60)
                    w0[1, 1], w0[21, 1] = np.float32(0.95), np.float32(1.60)
                    w0[1, 2], w0[21, 2] = np.float32(-0.95), np.float32(1.60)
                    w0[23, 3] = np.float32(0.85)
                    w0[22, 0] += np.float32(0.35)
                    for k in range(1, len(arrs) - 1):
                        if arrs[k].shape[0] >= 4 and arrs[k].shape[1] >= 4:
                            arrs[k][:, :4] *= np.float32(0.20)
                            for u in range(4):
                                arrs[k][u, u] = np.float32(1.05)
                    wlast[:4, :3] = np.float32(0.0)
                    wlast[0, 0], wlast[1, 1], wlast[2, 1], wlast[3, 1] = (
                        np.float32(0.40), np.float32(1.10), np.float32(-1.10), np.float32(0.65)
                    )
            elif g_name == "herbivore":
                for b_arrs in b_sets:
                    b_arrs[-1][0] = np.float32(0.36)
                    if len(b_arrs) >= 2 and len(b_arrs[0]) >= 4:
                        b_arrs[0][:3] = np.float32(-0.80)
                        b_arrs[0][3] = np.float32(0.0)
                for arrs in targets:
                    w0, wlast = arrs[0], arrs[-1]
                    w0[:, :4] *= np.float32(0.20)
                    w0[0:3, 4:] *= np.float32(0.30)
                    w0[0, 0], w0[21, 0] = np.float32(0.80), np.float32(1.60)
                    w0[1, 1], w0[21, 1] = np.float32(0.90), np.float32(1.60)
                    w0[1, 2], w0[21, 2] = np.float32(-0.90), np.float32(1.60)
                    w0[12, 3] = np.float32(0.65)
                    for k in range(1, len(arrs) - 1):
                        if arrs[k].shape[0] >= 4 and arrs[k].shape[1] >= 4:
                            arrs[k][:, :4] *= np.float32(0.20)
                            for u in range(4):
                                arrs[k][u, u] = np.float32(1.05)
                    wlast[:4, :3] = np.float32(0.0)
                    wlast[0, 0], wlast[1, 1], wlast[2, 1], wlast[3, 1] = (
                        np.float32(0.40), np.float32(1.05), np.float32(-1.05), np.float32(0.50)
                    )
            brain.rebake_effective_weights()

        blob = Blob(
            blob_id=self._next_blob_id,
            x=x,
            y=y,
            brain=brain,
            genes=genes,
            generation=1,
            parent_id=None,
        )
        blob._heading = float(self.rng.uniform(-math.pi, math.pi))
        self._next_blob_id += 1
        return blob

    # ------------------------------------------------------------------ Step 2 & 3: Soil & Flora
    def _step_soil_cycle(self, recompute_perception: bool = True) -> None:
        if self.soil is None:
            return
        self.soil.update_topography_drift(self.tick_count, day_number=self.day_number)

        cfg = self.world_cfg
        day_ticks = max(60.0, float(cfg.ticks_per_day))
        daylight_ticks = max(80.0, day_ticks * float(cfg.daylight_ratio))
        daily_budget = max(0.0, float(cfg.daily_food_spawn))
        if daily_budget <= 0.0:
            i_sun_base = 0.0
        else:
            i_sun_base = (daily_budget / daylight_ticks) / max(
                10.0, float(self.soil.grid_w * self.soil.grid_h) * 0.45
            )
            i_sun_base = max(0.0005, min(0.06, i_sun_base * 1.24))

        use_clim_fields = (
            self.climate is not None
            and cfg.climate_epochs_enabled
            and not cfg.legacy_guild_scaffolding
        )
        clim_active = use_clim_fields or float(cfg.climate_variability) > 0.0

        _, _, season_food_mult, _, _ = self.season_info
        min_season = 0.5
        if use_clim_fields:
            # climate.solar_field already includes exp(-tau) * ou_solar_mod * abs_ratio;
            # do NOT multiply by self.climate_multiplier a second time!
            wild_mult = season_food_mult
        elif clim_active:
            wild_mult = season_food_mult * self.climate_multiplier
        else:
            wild_mult = season_food_mult

        n_tiles = max(1, self.soil.grid_w * self.soil.grid_h)
        n_foods_cur = self.food_soa.count
        if n_foods_cur == 0:
            n_flora_cur = 0
            n_fungi_cur = 0
        else:
            k_cnts = self.food_soa.kind_counts
            n_flora_cur = int(k_cnts[0]) + int(k_cnts[1]) + int(k_cnts[2])
            n_fungi_cur = int(k_cnts[4])
        max_active_flora = max(350, int(daily_budget * 2.35))
        max_active_fungi = max(120, int(daily_budget * 0.31))

        eff_p_sprout: Optional[float] = None
        if float(self.soil.p_sprout_max) > 0.0:
            if (
                daily_budget <= 0.0
                or n_flora_cur >= max_active_flora
                or self._flora_sprouted_today_n >= int(max(120.0, daily_budget * 1.40))
            ):
                eff_p_sprout = 0.0
            else:
                eff_p_sprout = min(
                    float(self.soil.p_sprout_max),
                    ((daily_budget * 1.05) / daylight_ticks) / max(1.0, float(n_tiles) * 0.14),
                )

        eff_p_fungus: Optional[float] = None
        if float(self.soil.p_fungus_max) > 0.0:
            if (
                daily_budget <= 0.0
                or n_fungi_cur >= max_active_fungi
                or self._fungi_sprouted_today_n >= int(max(48.0, daily_budget * 0.31))
            ):
                eff_p_fungus = 0.0
            else:
                raw_foul = getattr(self.soil, "last_foul_tiles", -1)
                if raw_foul < 0 or self.soil.ticks_simulated == 0:
                    raw_foul = self.soil.count_foul_tiles()
                foul_tiles = max(8.0, float(raw_foul))
                eff_p_fungus = min(
                    float(self.soil.p_fungus_max),
                    ((daily_budget * 0.27) / day_ticks) / foul_tiles,
                )

        if clim_active:
            clim_m = float(self.climate_multiplier)
            if eff_p_sprout is not None and eff_p_sprout > 0.0:
                eff_p_sprout *= min(1.45, max(0.55, 0.72 + 0.42 * clim_m))
            if eff_p_fungus is not None and eff_p_fungus > 0.0:
                eff_p_fungus *= min(1.85, max(0.45, 1.52 - 0.52 * clim_m))

        if self.soil.cumulative_sun_absorbed == 0.0 and self.dual_ledger.solar_absorbed.value != 0.0:
            self.dual_ledger.solar_absorbed.reset(0.0)
        if self.soil.cumulative_soil_loss == 0.0 and self.dual_ledger.soil_abiotic_loss.value != 0.0:
            self.dual_ledger.soil_abiotic_loss.reset(0.0)

        sprout_e = round(0.25 * float(self.soil.fruit_energy), 4)
        self.soil.step(
            I_sun_base=i_sun_base,
            time_of_day=self.time_of_day,
            season_mult=wild_mult,
            max_fruits_per_tile=1,
            min_season_mult=min_season,
            recompute_perception=recompute_perception,
            is_night=self.is_night,
            sprout_energy=sprout_e,
            p_sprout_override=eff_p_sprout,
            p_fungus_override=eff_p_fungus,
            solar_field=self.climate.solar_field if use_clim_fields else None,
            moisture_override=self.climate.moisture if use_clim_fields else None,
            return_lists=False,
            row_daylight=self.climate.row_daylight if use_clim_fields else None,
            daylight_ratio=float(cfg.daylight_ratio),
        )
        if self.soil.last_tick_sun > 0.0:
            self.dual_ledger.record_solar_food_energy(self.soil.last_tick_sun)
        if self.soil.last_tick_loss > 0.0:
            self.dual_ledger.record_soil_loss_food_energy(self.soil.last_tick_loss)

        sp_cnt = int(self.soil.last_sprout_count)
        if sp_cnt > 0:
            self._spawn_sprouted_foods_batch(
                self.soil._sprout_x,
                self.soil._sprout_y,
                self.soil._sprout_row,
                self.soil._sprout_col,
                sp_cnt,
                deducted_energy=sprout_e,
                as_ripe=False,
            )
        fg_cnt = int(self.soil.last_fungus_count)
        if fg_cnt > 0:
            self._spawn_fungus_foods_batch(
                self.soil._fungus_x,
                self.soil._fungus_y,
                self.soil._fungus_row,
                self.soil._fungus_col,
                fg_cnt,
            )

    def _spawn_sprouted_foods_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        n_in: int,
        deducted_energy: Optional[float] = None,
        as_ripe: bool = False,
    ) -> None:
        if n_in <= 0:
            return
        soil = self.soil
        cfg = self.world_cfg
        fruit_e = float(soil.fruit_energy) if soil is not None else float(cfg.soil_fruit_energy)
        ded_e = fruit_e if deducted_energy is None else float(deducted_energy)
        gold_prob = self.season_info[3] * 0.5
        flora_on = bool(cfg.flora_coevolution_enabled and not cfg.legacy_guild_scaffolding)
        stoich_on = bool(cfg.stoichiometry_enabled)
        n_added, new_sid = self.food_soa.spawn_sprouts_batch(
            xs,
            ys,
            rows,
            cols,
            n_in=int(n_in),
            deducted_energy=ded_e,
            fruit_energy=fruit_e,
            gold_prob=gold_prob,
            as_ripe=as_ripe,
            flora_on=flora_on,
            stoich_on=stoich_on,
            rng=self.rng,
            next_strain_id=self._next_flora_strain_id,
            soil_nutrients=soil.nutrients if soil is not None else None,
            soil_mineral_inorg=soil.mineral_inorg if soil is not None else None,
            soil_last_flora_vec=soil.last_flora_vec if soil is not None else None,
            tile_fruit_counts=soil.tile_fruit_counts if soil is not None else None,
            temp_field=self.climate.temperature if self.climate is not None else None,
            rock_x1=self._rock_x1,
            rock_y1=self._rock_y1,
            rock_dx=self._rock_dx,
            rock_dy=self._rock_dy,
            rock_inv_len_sq=self._rock_inv_len_sq,
            rock_r=self._rock_r,
            rock_offsets=self._rock_offsets,
            rock_indices=self._rock_indices,
            rock_inv_cell=self._rock_inv_cell,
            rock_gw=self._rock_gw,
            rock_gh=self._rock_gh,
            rock_pad=6.0,
            autotroph_mineral_km=float(cfg.autotroph_mineral_km),
            autotroph_mineral_base_ratio=float(cfg.autotroph_mineral_base_ratio),
            autotroph_mineral_toxin_slope=float(cfg.autotroph_mineral_toxin_slope),
            autotroph_mineral_min_ratio=float(cfg.autotroph_mineral_min_ratio),
            autotroph_mineral_max_ratio=float(cfg.autotroph_mineral_max_ratio),
        )
        self._next_flora_strain_id = int(new_sid)
        if n_added > 0:
            if self.tick_count > 0:
                self._flora_sprouted_today_n += n_added
            self.food_version += 1
            self.recent_eaten_indices.clear()
            self._food_dirty = True

    def _spawn_fungus_foods_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        n_in: int,
    ) -> None:
        if n_in <= 0:
            return
        soil = self.soil
        cfg = self.world_cfg
        fung_e = float(soil.fungus_energy) if soil is not None else float(cfg.soil_fungus_energy)
        stoich_on = bool(cfg.stoichiometry_enabled)
        n_added = self.food_soa.spawn_fungus_batch(
            xs,
            ys,
            rows,
            cols,
            n_in=int(n_in),
            fungus_energy=fung_e,
            stoich_on=stoich_on,
            soil_detritus=soil.detritus if soil is not None else None,
            soil_mineral_org=soil.mineral_org if soil is not None else None,
            tile_fruit_counts=soil.tile_fruit_counts if soil is not None else None,
            rock_x1=self._rock_x1,
            rock_y1=self._rock_y1,
            rock_dx=self._rock_dx,
            rock_dy=self._rock_dy,
            rock_inv_len_sq=self._rock_inv_len_sq,
            rock_r=self._rock_r,
            rock_offsets=self._rock_offsets,
            rock_indices=self._rock_indices,
            rock_inv_cell=self._rock_inv_cell,
            rock_gw=self._rock_gw,
            rock_gh=self._rock_gh,
            rock_pad=6.0,
        )
        if n_added > 0:
            if self.tick_count > 0:
                self._fungi_sprouted_today_n += n_added
            self.food_version += 1
            self.recent_eaten_indices.clear()
            self._food_dirty = True

    def _spawn_sprouted_foods(
        self,
        sprouts: List[Tuple[float, float, int, int]],
        deducted_energy: Optional[float] = None,
        as_ripe: bool = False,
    ) -> None:
        soil = self.soil
        cfg = self.world_cfg
        fruit_e = float(soil.fruit_energy) if soil is not None else float(cfg.soil_fruit_energy)
        ded_e = fruit_e if deducted_energy is None else float(deducted_energy)
        gold_prob = self.season_info[3] * 0.5
        flora_on = bool(cfg.flora_coevolution_enabled and not cfg.legacy_guild_scaffolding)
        stoich_on = bool(cfg.stoichiometry_enabled)
        n_added = 0

        for fx, fy, row, col in sprouts:
            if self._point_hits_rock(fx, fy, pad=6.0):
                if soil is not None:
                    soil.nutrients[row, col] += ded_e
                    soil.on_fruit_eaten(row, col)
                continue
            is_gold = bool(self.rng.random() < gold_prob)
            target_e = ded_e if as_ripe else fruit_e * (1.2 if is_gold else 1.0)
            kc = (FOOD_KIND_GOLDEN if is_gold else FOOD_KIND_FRUIT) if as_ripe else FOOD_KIND_SPROUT

            if flora_on:
                t_loc = float(self.climate.temperature[row, col]) if self.climate is not None else 20.0
                prev_v = soil.last_flora_vec[row, col] if soil is not None else None
                if prev_v is not None and float(np.dot(prev_v, prev_v)) > 0.1:
                    tv = normalize_s3(prev_v + self.rng.normal(0.0, 0.35, size=4).astype(np.float32))
                else:
                    tv = normalize_s3(self.rng.normal(0.0, 1.0, size=4).astype(np.float32))
                tc = float(self.rng.uniform(0.05, 0.28))
                pal = float(self.rng.uniform(0.35, 0.78))
                gr = float(self.rng.uniform(0.85, 1.25))
                topt = float(np.clip(t_loc + float(self.rng.normal(0.0, 4.0)), 4.0, 42.0))
                dtmp = float(np.clip(t_loc - float(self.rng.uniform(4.0, 12.0)), 2.0, 24.0))
                can = float(self.rng.uniform(0.20, 0.65))
                disp = float(self.rng.uniform(0.20, 0.65))
                sid = self._next_flora_strain_id
                self._next_flora_strain_id += 1
            else:
                tv = None
                tc = 0.0
                pal = 0.5
                gr = 1.0
                topt = 20.0
                dtmp = 8.0
                can = 0.35
                disp = 0.30
                sid = 0

            # Exact 1:1 mineral uptake from inorganic soil pool
            m_drawn = 0.0
            if stoich_on and soil is not None:
                m_avail = float(soil.mineral_inorg[row, col])
                if m_avail > 0.0:
                    r_m = autotroph_mineral_ratio(
                        m_avail,
                        tc,
                        km=float(cfg.autotroph_mineral_km),
                        base_ratio=float(cfg.autotroph_mineral_base_ratio),
                        toxin_slope=float(cfg.autotroph_mineral_toxin_slope),
                        r_min=float(cfg.autotroph_mineral_min_ratio),
                        r_max=float(cfg.autotroph_mineral_max_ratio),
                    )
                    req_m = min(m_avail, ded_e * r_m)
                    before_m = m_avail
                    soil.mineral_inorg[row, col] = before_m - req_m
                    m_drawn = max(0.0, before_m - float(soil.mineral_inorg[row, col]))

            self.food_soa.add_food(
                x=fx,
                y=fy,
                energy=ded_e,
                mineral=m_drawn,
                kind_code=kc,
                golden=is_gold,
                max_energy=target_e,
                age=0,
                tile_row=row,
                tile_col=col,
                on_soil_tile=True,
                toxin_vec=tv,
                toxin_conc=tc,
                palatability=pal,
                growth_rate=gr,
                t_opt=topt,
                dormancy_temp=dtmp,
                canopy=can,
                dispersal=disp,
                strain_id=sid,
            )
            n_added += 1

        if n_added > 0:
            if self.tick_count > 0:
                self._flora_sprouted_today_n += n_added
            self.food_version += 1
            self.recent_eaten_indices.clear()
            self._food_dirty = True

    def _enqueue_gut_seed_exact(self, blob_id: int, food_idx: int, seed_e: float, seed_m: float) -> None:
        """Insert a seed already deducted from `food_soa[food_idx]` into `self.gut_seeds` with 0 drift."""
        gs = self.gut_seeds
        fs = self.food_soa
        if gs.count >= gs.capacity:
            gs._grow(gs.count + 1)
        slot = gs.count
        gs.blob_id[slot] = np.int32(blob_id)
        gs.ticks_remaining[slot] = np.int32(
            int(self.rng.integers(GUT_TRANSIT_MIN_TICKS, GUT_TRANSIT_MAX_TICKS + 1))
        )
        gs.energy[slot] = float(seed_e)
        gs.mineral[slot] = float(seed_m)
        if 0 <= food_idx < fs.count:
            gs.toxin_vec[slot] = fs.toxin_vec[food_idx]
            gs.toxin_conc[slot] = fs.toxin_conc[food_idx]
            gs.palatability[slot] = fs.palatability[food_idx]
            gs.growth_rate[slot] = fs.growth_rate[food_idx]
            gs.t_opt[slot] = fs.t_opt[food_idx]
            gs.dormancy_temp[slot] = fs.dormancy_temp[food_idx]
            gs.canopy[slot] = fs.canopy[food_idx]
            gs.dispersal[slot] = fs.dispersal[food_idx]
            gs.strain_id[slot] = fs.strain_id[food_idx]
        gs.count = slot + 1

    def _step_food_lifecycle(self, dt: int = 1) -> None:
        """Advance FoodSoA, SeedBankSoA, and GutSeedBuffer with exact E + M conservation."""
        soil = self.soil
        if soil is None:
            return
        cfg = self.world_cfg
        is_day = not self.is_night
        tpd_cur = max(180.0, float(cfg.ticks_per_day))
        if tpd_cur > 600.0:
            food_day_scale = 600.0 / tpd_cur
            rot_scale = 600.0 / tpd_cur
        else:
            food_day_scale = max(1.0, 420.0 / tpd_cur)
            rot_scale = max(1.0, (360.0 / tpd_cur) * 0.75)
        # Note: flora.step_flora_and_seeds_numba scales rates by float(dt) internally!
        ripen_rate = float(cfg.sprout_ripen_rate) * food_day_scale
        rot_ticks = max(1, round(float(cfg.fruit_rot_ticks) / rot_scale))
        use_clim = self.climate is not None and cfg.climate_epochs_enabled and not cfg.legacy_guild_scaffolding
        clim_active = use_clim or float(cfg.climate_variability) > 0.0
        clim_rot = (
            min(1.10, max(0.35, float(self.climate_multiplier)))
            if clim_active
            else 1.0
        )
        carcass_rate = float(cfg.carcass_decay_rate) * food_day_scale * clim_rot

        if use_clim and self.climate is not None:
            temp_f = self.climate.temperature
            moist_f = self.climate.moisture
        else:
            if not hasattr(self, "_flat_temp_field") or self._flat_temp_field.shape != soil.nutrients.shape:
                self._flat_temp_field = np.full(soil.nutrients.shape, 20.0, dtype=np.float32)
                self._flat_moist_field = np.full(soil.nutrients.shape, 0.55, dtype=np.float32)
            temp_f = self._flat_temp_field
            moist_f = self._flat_moist_field

        flora_on = bool(cfg.flora_coevolution_enabled and not cfg.legacy_guild_scaffolding)
        run_germ = bool(
            flora_on
            and self.seed_bank.count > 0
            and (self.tick_count % max(1, int(cfg.seed_germination_stride)) == 0)
        )
        res = step_flora_and_seeds_numba(
            self.food_soa,
            self.seed_bank,
            dt=int(dt),
            is_day=is_day,
            run_germination=run_germ,
            base_ripen_rate=ripen_rate,
            fruit_rot_ticks=rot_ticks,
            carcass_rate=carcass_rate,
            fungus_rot_ticks=max(1, round(600.0 / rot_scale)),
            stash_rot_ticks=max(1, round((1200.0 if not cfg.legacy_guild_scaffolding else 600.0) / rot_scale)),
            tile_size=float(soil.tile_size),
            world_width=float(cfg.width),
            world_height=float(cfg.height),
            soil_nutrients=soil.nutrients,
            soil_humus=soil.humus,
            soil_detritus=soil.detritus,
            soil_mineral_inorg=soil.mineral_inorg,
            soil_mineral_org=soil.mineral_org,
            soil_chem_toxin_energy=soil.chem_toxin_energy,
            soil_chem_toxin_vec=soil.chem_toxin_vec,
            soil_last_flora_vec=soil.last_flora_vec,
            soil_jc_fouling=soil.jc_fouling,
            soil_swamp=soil.swamp_mask,
            tile_fruit_counts=soil.tile_fruit_counts,
            temp_field=temp_f,
            moisture_field=moist_f,
            shelter_buffer=soil.shelter_buffer,
            rng=self.rng,
            base_germ_prob=0.08,
            tile_fruit_cap=2,
            enable_seed_drop=flora_on,
            seed_drop_energy=float(cfg.seed_endozoochory_energy),
            sprout_target_energy=float(soil.fruit_energy),
            stoichiometry_enabled=bool(cfg.stoichiometry_enabled),
            seed_dormant_decay_per_tick=float(cfg.seed_dormant_decay_per_tick),
            seed_germination_min_moisture=float(cfg.seed_germination_min_moisture),
            jc_conspecific_dot_threshold=float(cfg.jc_conspecific_dot_threshold),
            jc_germination_penalty_coeff=float(cfg.jc_germination_penalty_coeff),
            flora_toxin_growth_penalty=float(cfg.flora_toxin_growth_penalty),
            flora_toxin_convex_exp=float(cfg.flora_toxin_convex_exp),
            flora_toxin_energy_lock_frac=float(cfg.flora_toxin_energy_lock_frac),
            autotroph_mineral_km=float(cfg.autotroph_mineral_km),
            autotroph_mineral_base_ratio=float(cfg.autotroph_mineral_base_ratio),
            autotroph_mineral_toxin_slope=float(cfg.autotroph_mineral_toxin_slope),
            autotroph_mineral_min_ratio=float(cfg.autotroph_mineral_min_ratio),
            autotroph_mineral_max_ratio=float(cfg.autotroph_mineral_max_ratio),
            rock_x1=self._rock_x1,
            rock_y1=self._rock_y1,
            rock_dx=self._rock_dx,
            rock_dy=self._rock_dy,
            rock_inv_len_sq=self._rock_inv_len_sq,
            rock_r=self._rock_r,
            rock_offsets=self._rock_offsets,
            rock_indices=self._rock_indices,
            rock_inv_cell=self._rock_inv_cell,
            rock_gw=self._rock_gw,
            rock_gh=self._rock_gh,
            rock_pad=6.0,
        )

        # Gut-seed transit & defecation (SoA-direct zero-dict fast path)
        if self.gut_seeds.count > 0:
            soa = self.blob_soa
            self.gut_seeds.step_and_defecate_soa(
                int(dt),
                soa.id,
                soa.x,
                soa.y,
                soa.count,
                soa._id_to_idx,
                self.seed_bank,
                float(soil.tile_size),
                soil.detritus,
                soil.mineral_org,
                blob_alive=soa.alive,
            )

        if res["foods_removed"] > 0 or res["foods_transitioned"] > 0 or res["seeds_germinated"] > 0:
            self.recent_eaten_indices.clear()
            self.food_version += 1
            self._food_dirty = True

    def update_network_architecture(self, new_cfg: NetworkConfig, reset_weights: bool = False) -> None:
        """Update neural network depth/width/activation/recurrent/Baldwin architecture for all living blobs."""
        if not reset_weights:
            if hasattr(self._brain_pool, "flush_all"):
                self._brain_pool.flush_all()
            else:
                self._brain_pool.flush_weights()
        self.net_cfg = new_cfg
        self._net_cfg_dict_cache = None
        use_sparse = bool(
            new_cfg.complexification
            and min(new_cfg.get_hidden_dims()) >= 24
            and not self.world_cfg.legacy_guild_scaffolding
        )
        for blob in self.blobs:
            if reset_weights:
                blob.brain = BlobBrain(
                    config=new_cfg,
                    rng=self.rng,
                    open_ended_initial_active=use_sparse,
                    initial_connection_density=float(new_cfg.initial_connection_density) if use_sparse else None,
                )
            else:
                blob.brain = blob.brain.adapt_to_config(new_cfg)
        self._living_brains = [b.brain for b in self.blobs if b.alive]
        self._brain_pool.invalidate()
        self._pool_epoch += 1
        self._brain_stats_dirty = True
        self._brain_costs_tick = -999
        self._active_h_tick = -999
        self._inspector_modq_cache = (-1, -999, 0.0)
        self.log_event(
            "brain",
            f"Netz-Architektur aktualisiert: Tiefe={len(new_cfg.get_hidden_dims())}, "
            f"Hidden={new_cfg.get_hidden_dims()}, Rekurrent={new_cfg.get_recurrent_dim()}, "
            f"Baldwin={'ON' if new_cfg.baldwin_plasticity else 'OFF'}, "
            f"Aktivierung={new_cfg.activation.upper()}",
        )

    # ------------------------------------------------------------------ Legacy Perception Shims (Cat-A/C)
    def _query_nearest_foods(
        self,
        blob_xs: np.ndarray,
        blob_ys: np.ndarray,
        eff_visions: np.ndarray,
        n_blobs: int,
    ) -> np.ndarray:
        if len(self._step_food_dig) < n_blobs:
            self._alloc_step_scratch(max(n_blobs, 256), self.food_soa.capacity)
        n_foods = self.food_soa.count
        if n_foods == 0 or n_blobs == 0:
            if n_blobs > 0:
                self._step_food_dig[:n_blobs] = np.float32(0.0)
                self._step_food_nutr[:n_blobs] = np.float32(0.0)
            return np.zeros((n_blobs, 3), dtype=np.float32)

        self._sync_food_arrays()
        grid_w = self._step_grid_w
        grid_h = self._step_grid_h
        food_cell_head, food_next = self._run_linked_grid(
            self._food_xs, self._food_ys, INV_SPATIAL_CELL, grid_w, grid_h,
            "_food_grid_head", "_food_grid_next",
        )
        return query_nearest_foods_grid(
            blob_xs,
            blob_ys,
            eff_visions,
            self._food_xs,
            self._food_ys,
            food_cell_head,
            food_next,
            INV_SPATIAL_CELL,
            grid_w,
            grid_h,
            self._rock_x1,
            self._rock_y1,
            self._rock_dx,
            self._rock_dy,
            self._rock_inv_len_sq,
            self._rock_r,
            self._rock_offsets,
            self._rock_indices,
            self._rock_inv_cell,
            self._rock_gw,
            self._rock_gh,
            food_kinds=self._food_kind_ids,
            enz_flora=self.blob_soa.enz_flora[:n_blobs],
            enz_carrion=self.blob_soa.enz_carrion[:n_blobs],
            enz_fungus=self.blob_soa.enz_fungus[:n_blobs],
            out_digestibility=self._step_food_dig[:n_blobs],
            food_nutritions=self._food_nutritions,
            out_food_nutrition=self._step_food_nutr[:n_blobs],
        )

    def _compute_spatial_perception(
        self,
        living_blobs: List[Blob],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Backward-compatible spatial perception query wrapper (used by legacy mode & Cat-A tests)."""
        n_blobs = len(living_blobs)
        if n_blobs == 0:
            self._last_min_p_idxs = np.empty(0, dtype=np.int32)
            z3 = np.zeros((0, 3), dtype=np.float32)
            z4 = np.zeros((0, 4), dtype=np.float32)
            z1 = np.empty(0, dtype=np.float32)
            return z3, z4, np.empty(0, dtype=np.int32), z1, z1, z1, z1, z3

        if (
            self._kin_static_dirty
            or self._last_synced_blob_count != n_blobs
            or self.blob_soa.count != n_blobs
        ):
            self._sync_static_blob_kin_arrays(living_blobs)

        soa = self.blob_soa
        blob_xs = soa.x[:n_blobs]
        blob_ys = soa.y[:n_blobs]
        headings = soa.heading[:n_blobs]
        eff_visions = self._step_eff_visions[:n_blobs]

        light = 0.5 + 0.5 * math.sin(2.0 * math.pi * (self.time_of_day - 0.15))
        eff_visions[:] = soa.vision_radius[:n_blobs] * np.float32(0.62 + 0.38 * light)

        self._step_grid_w = max(1, int(self.world_cfg.width * INV_SPATIAL_CELL) + 2)
        self._step_grid_h = max(1, int(self.world_cfg.height * INV_SPATIAL_CELL) + 2)

        food_vecs = self._query_nearest_foods(blob_xs, blob_ys, eff_visions, n_blobs)

        if n_blobs > 1:
            b_head, b_next = self._run_linked_grid(
                blob_xs, blob_ys, INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
                "_blob_grid_head", "_blob_grid_next",
            )
            if self.world_cfg.legacy_guild_scaffolding:
                ec_arr = soa.enz_carrion[:n_blobs]
                ef_arr = soa.enz_flora[:n_blobs]
                em_arr = soa.enz_fungus[:n_blobs]
                carn_vis_mask = (ec_arr >= np.float32(0.40)) & (ec_arr >= ef_arr) & (ec_arr >= em_arr)
                peer_visions = (
                    soa.vision_radius[:n_blobs]
                    * np.where(
                        carn_vis_mask,
                        np.float32(0.86 + 0.14 * light)
                        * (np.float32(1.0) + np.float32(2.18) * np.maximum(np.float32(0.0), ec_arr - np.float32(0.30))),
                        np.float32(0.62 + 0.38 * light),
                    )
                ).astype(np.float32, copy=False)
                use_apostatic = int(self.world_cfg.ticks_per_day) >= 300 and n_blobs >= 20
                if use_apostatic:
                    gf_slice = soa.guild_flag[:n_blobs]
                    gc_p = np.bincount(gf_slice >> 6, minlength=5)
                    inv_nb = 1.0 / float(n_blobs)
                    h_sh = float(gc_p[1]) * inv_nb
                    s_sh = float(gc_p[4]) * inv_nb
                    prey_lut = np.array(
                        [0.20, 0.22 if h_sh >= 0.25 else 2.25, 1.15, 1.00, 0.22 if s_sh >= 0.25 else 2.25],
                        dtype=np.float32,
                    )
                else:
                    gf_slice = None
                    prey_lut = None
                peer_vecs, min_p_idxs, min_p_dists = query_nearest_peers_grid(
                    blob_xs, blob_ys, peer_visions, soa.energy[:n_blobs], soa.size[:n_blobs],
                    b_head, b_next, INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
                    out_peer_counts=self._step_peer_counts[:n_blobs],
                    enz_carrion=ec_arr if use_apostatic else None,
                    guild_flags=gf_slice,
                    prey_salience_lut=prey_lut,
                )
            else:
                peer_vecs, min_p_idxs, min_p_dists = query_nearest_peers_grid(
                    blob_xs, blob_ys, eff_visions, soa.energy[:n_blobs], soa.size[:n_blobs],
                    b_head, b_next, INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
                    out_peer_counts=self._step_peer_counts[:n_blobs],
                )
        else:
            peer_vecs = np.zeros((n_blobs, 4), dtype=np.float32)
            min_p_idxs = np.full(n_blobs, -1, dtype=np.int32)
            min_p_dists = np.full(n_blobs, 999999.0, dtype=np.float32)
            self._step_peer_counts[:n_blobs] = 0

        self._last_min_p_idxs = min_p_idxs

        feeler_vecs = compute_feelers_numba(
            blob_xs, blob_ys, headings,
            self._rock_x1, self._rock_y1, self._rock_dx, self._rock_dy,
            self._rock_inv_len_sq, self._rock_r, self._rock_feeler_r2,
            self._swamp_x1, self._swamp_y1, self._swamp_dx, self._swamp_dy,
            self._swamp_inv_len_sq, self._swamp_r, self._swamp_feeler_r2,
            self._rock_offsets, self._rock_indices, self._rock_inv_cell, self._rock_gw, self._rock_gh,
            self._swamp_offsets, self._swamp_indices, self._swamp_inv_cell, self._swamp_gw, self._swamp_gh,
            float(self.world_cfg.width), float(self.world_cfg.height),
        )

        if self.soil is not None:
            soil_dx, soil_dy, soil_fert = self.soil.compute_blob_sensory(blob_xs, blob_ys, headings, egocentric=True)
            det_dx, det_dy, foul_bal = self.soil.compute_detritus_sensory(blob_xs, blob_ys, headings, egocentric=True)
            self._step_det_dx = det_dx
            self._step_det_dy = det_dy
            self._step_foul_bal = foul_bal
        else:
            soil_dx = np.zeros(n_blobs, dtype=np.float32)
            soil_dy = np.zeros(n_blobs, dtype=np.float32)
            soil_fert = np.full(n_blobs, 0.5, dtype=np.float32)
            z0 = np.zeros(n_blobs, dtype=np.float32)
            self._step_det_dx = z0
            self._step_det_dy = z0
            self._step_foul_bal = z0

        return food_vecs, peer_vecs, min_p_idxs, min_p_dists, soil_dx, soil_dy, soil_fert, feeler_vecs

    def _prepare_step_observations(
        self,
        living_blobs: List[Blob],
        food_vecs: np.ndarray,
        peer_vecs: np.ndarray,
        min_p_idxs: np.ndarray,
        soil_dx: np.ndarray,
        soil_dy: np.ndarray,
        soil_fert: np.ndarray,
        feeler_vecs: np.ndarray,
        tod: float,
        repro_target: float,
        dt: int,
    ) -> Tuple[np.ndarray, int]:
        """Backward-compatible observation assembler (48 channels, zero-filling 32..47 when legacy)."""
        n_living = len(living_blobs)
        if self._obs_batch_cache is None or len(self._obs_batch_cache) < n_living or self._obs_batch_cache.shape[1] != INPUT_DIM:
            self._obs_batch_cache = np.zeros((max(n_living + 256, 1024), INPUT_DIM), dtype=np.float32)
        obs_batch = self._obs_batch_cache[:n_living]
        self._last_obs_n = n_living

        if not self._in_step_once:
            self._sync_static_blob_kin_arrays(living_blobs)

        soa = self.blob_soa
        soa.age_ticks[:n_living] += dt
        soa.ticks_since_meal[:n_living] += dt
        np.maximum(0, soa.interaction_cooldown[:n_living] - dt, out=soa.interaction_cooldown[:n_living])
        np.maximum(0, soa.env_cooldown[:n_living] - dt, out=soa.env_cooldown[:n_living])
        np.maximum(0, soa.repro_cooldown[:n_living] - dt, out=soa.repro_cooldown[:n_living])
        np.maximum(0, soa.disgust_cooldown[:n_living] - dt, out=soa.disgust_cooldown[:n_living])

        obs_batch[:, 0:3] = food_vecs
        obs_batch[:, 3:7] = peer_vecs
        obs_batch[:, 11] = soil_dx
        obs_batch[:, 12] = soil_dy
        obs_batch[:, 13] = soil_fert
        obs_batch[:, 16:19] = feeler_vecs

        cd_active = self._step_cooldown_active[:n_living]
        np.logical_or(soa.interaction_cooldown[:n_living] > 0, soa.env_cooldown[:n_living] > 0, out=cd_active)

        tod_sig = -math.cos(2.0 * math.pi * float(tod))
        prep_step_observations_numba(
            obs_batch,
            soa.x[:n_living], soa.y[:n_living], soa.heading[:n_living],
            soa.food_today[:n_living], soa.energy[:n_living],
            soa.size[:n_living], soa.speed[:n_living], soa.sense[:n_living], soa.hue[:n_living],
            soa.signal[:n_living], min_p_idxs,
            1.0 / max(0.5, float(repro_target)), tod_sig,
            soa.memory_x[:n_living], soa.memory_y[:n_living], soa.memory_strength[:n_living],
            food_dig=self._step_food_dig[:n_living],
            det_dx=self._step_det_dx[:n_living],
            det_dy=self._step_det_dy[:n_living],
            foul_bal=self._step_foul_bal[:n_living],
            enz_flora=soa.enz_flora[:n_living],
            enz_carrion=soa.enz_carrion[:n_living],
            enz_fungus=soa.enz_fungus[:n_living],
            surplus_foods=soa.surplus_food[:n_living],
            target_food_nutr=self._step_food_nutr[:n_living],
            peer_counts=self._step_peer_counts[:n_living],
            in_swamps=soa.in_swamp[:n_living],
            cooldown_active=cd_active,
            g_armor=soa.armor[:n_living],
            colony_sizes=self.multicell.colony_size[:n_living],
        )
        soa.memory_strength[:n_living] *= np.float64(0.9985 ** dt)
        return obs_batch, self._resolve_inspect_idx(living_blobs)

    def _resolve_inspect_idx(self, living_blobs: List[Blob]) -> int:
        sel_id = self.selected_blob_id
        if sel_id is None:
            return -1
        idx = self.blob_soa.index_of_id(sel_id)
        if 0 <= idx < len(living_blobs) and self.blob_soa.alive[idx]:
            return idx
        return -1

    # ------------------------------------------------------------------ Exact dt_physics=1 Stepping
    def step(self, dt_ticks: int = 1) -> int:
        """Advance the ecosystem by `dt_ticks` exact `dt_physics = 1` simulation ticks (zero rock tunneling)."""
        steps = max(1, int(dt_ticks))
        executed = 0
        for _ in range(steps):
            executed += self._step_once(1)
        return executed

    def advance_ticks(self, total_ticks: int) -> int:
        """Advance `total_ticks` exact `dt_physics = 1` ticks deterministically."""
        steps = max(0, int(total_ticks))
        executed = 0
        for _ in range(steps):
            executed += self._step_once(1)
        return executed

    def _step_once(self, dt: int = 1) -> int:
        self._in_step_once = True
        try:
            return self._do_step_once(1)
        finally:
            self._in_step_once = False

    def _refresh_cached_brain_stats(self, brains: List[BlobBrain], force: bool = False) -> None:
        n = len(brains)
        if n == 0:
            return
        if force or (self._brain_stats_dirty and (self.tick_count - self._brain_costs_tick) >= 12):
            stats = self._brain_pool.compute_complexity_stats_batch(
                brains,
                neuron_cost=float(self.net_cfg.clune_neuron_cost),
                synapse_l1_cost=float(self.net_cfg.clune_synapse_cost),
                recurrent_cost=float(self.net_cfg.clune_recurrent_cost),
                pool_epoch=self._pool_epoch,
            )
            if self.net_cfg.wiring_cost_enabled and not self.world_cfg.legacy_guild_scaffolding:
                self._blob_brain_costs[:n] = stats["metabolic_costs"]
            else:
                self._blob_brain_costs[:n] = 0.0
            self._blob_active_h[:n] = stats["active_neurons"]
            self._brain_costs_tick = self.tick_count
            self._active_h_tick = self.tick_count
            self._brain_stats_dirty = False

    def _do_step_once(self, dt: int = 1) -> int:
        cfg = self.world_cfg
        legacy = bool(cfg.legacy_guild_scaffolding)
        self._substep_count += 1
        self.tick_count += 1
        self.tick_in_day += 1
        self.last_tick_dissipation = 0.0

        # Ensure contiguous living blobs
        if self._has_dead_blobs or self._kin_static_dirty or self.blob_soa.count != len(self.blobs):
            living_blobs = self._compact_living_blobs()
        else:
            living_blobs = self.blobs

        # Abiogenesis on total extinction
        if not living_blobs:
            self._abiogenesis_after_extinction()
            living_blobs = self._compact_living_blobs()
            if not living_blobs:
                return 1

        n = len(living_blobs)
        soa = self.blob_soa
        soil = self.soil
        clim = self.climate
        mc = self.multicell

        # ---- Step 1: Planetary Climate Field Update (stride = 10 + tick 1) ----
        if clim is not None and (self.tick_count == 1 or self.tick_count % max(1, int(cfg.climate_update_stride)) == 0):
            if soil is not None:
                soil.update_canopy_biomass(
                    self.food_soa.x,
                    self.food_soa.y,
                    self.food_soa.energy,
                    self.food_soa.kind,
                    self.food_soa.count,
                    food_canopy=self.food_soa.canopy,
                )
                clim.update_fields(
                    self.tick_count,
                    canopy_biomass=soil.canopy_biomass,
                    humus_norm=soil.get_humus_norm(),
                    shelter_buffer=soil.shelter_buffer,
                    step_stochastic=False,
                    day_number=self.day_number,
                    time_of_day=self.time_of_day,
                )
            else:
                clim.update_fields(
                    self.tick_count,
                    day_number=self.day_number,
                    time_of_day=self.time_of_day,
                )

        # ---- Step 2: SoilGrid Cycle (fast per tick, slow PDE stride = 4) ----
        self._step_soil_cycle(recompute_perception=True)

        # ---- Step 3: Flora Lifecycle, Seed Bank & Gut-Seed Defecation ----
        self._step_food_lifecycle(1)

        # ---- Step 4: Unified Spatial Grids & 48-Ch Sensory Perception ----
        repro_target = max(0.5, float(cfg.reproduction_food_need))
        tod = self.time_of_day
        tod_sig = -math.cos(2.0 * math.pi * tod)
        light = 0.5 + 0.5 * math.sin(2.0 * math.pi * (tod - 0.15))
        daylight_vis = 0.62 + 0.38 * light

        self._step_grid_w = max(1, int(cfg.width * INV_SPATIAL_CELL) + 2)
        self._step_grid_h = max(1, int(cfg.height * INV_SPATIAL_CELL) + 2)

        if self._obs_batch_cache is None or len(self._obs_batch_cache) < n or self._obs_batch_cache.shape[1] != INPUT_DIM:
            self._obs_batch_cache = np.zeros((max(n + 256, 1024), INPUT_DIM), dtype=np.float32)
        obs_batch = self._obs_batch_cache[:n]
        self._last_obs_n = n

        if not legacy:
            fs = self.food_soa
            nf = fs.count
            gw_s = self._step_grid_w
            gh_s = self._step_grid_h
            self._ensure_csr_cell_capacity(gw_s, gh_s)
            if (
                len(self._b_csr_idx) < n
                or len(self._f_csr_idx) < nf
                or len(self._step_peer_counts) < n
                or len(self._step_cooldown_active) < n
            ):
                self._alloc_step_scratch(max(n, soa.capacity), max(nf, fs.capacity))

            # Build contiguous CSR blob + food spatial buckets (eliminates linked-list pointer chasing!)
            build_blob_csr_grid_into(
                soa.x, soa.y, n, INV_SPATIAL_CELL, gw_s, gh_s,
                self._b_csr_offsets, self._b_csr_idx, self._b_csr_x, self._b_csr_y,
            )
            if nf > 0:
                sim_food_ver = self.food_version - self._ws_food_bump_count
                if (
                    self._food_csr_version == sim_food_ver
                    and self._food_csr_count == nf
                    and self._food_csr_next_id == fs._next_id
                    and self._food_csr_gw == gw_s
                    and self._food_csr_gh == gh_s
                ):
                    kc_f = fs.kind_counts
                    if (
                        self._food_partial_eat_dirty
                        or (not self.is_night and int(kc_f[FOOD_KIND_SPROUT]) > 0)
                        or int(kc_f[FOOD_KIND_CARCASS]) > 0
                    ):
                        self._f_csr_energy[:nf] = fs.energy[self._f_csr_idx[:nf]]
                        self._food_partial_eat_dirty = False
                else:
                    build_food_csr_grid_into(
                        fs.x, fs.y, fs.kind, fs.energy, nf, INV_SPATIAL_CELL, gw_s, gh_s,
                        self._f_csr_offsets, self._f_csr_idx, self._f_csr_x, self._f_csr_y,
                        self._f_csr_kind, self._f_csr_energy,
                    )
                    self._food_csr_version = sim_food_ver
                    self._food_csr_count = nf
                    self._food_csr_next_id = fs._next_id
                    self._food_csr_gw = gw_s
                    self._food_csr_gh = gh_s
                    self._food_partial_eat_dirty = False

            if soil is not None:
                s_perc = soil.perception_field
                s_K = soil.K
                s_gx = soil.grad_x
                s_gy = soil.grad_y
                s_dgx = soil.det_grad_x
                s_dgy = soil.det_grad_y
                s_hum = soil.humus
                s_det = soil.detritus
                s_mgx = soil.mineral_grad_x
                s_mgy = soil.mineral_grad_y
                s_ph = soil.pheromones
                s_pgx = soil.pheromone_grad_x
                s_pgy = soil.pheromone_grad_y
                ts_val = float(soil.tile_size)
            else:
                if not hasattr(self, "_dummy_grid1"):
                    self._dummy_grid1 = np.zeros((1, 1), dtype=np.float32)
                    self._dummy_grid1_f64 = np.zeros((1, 1), dtype=np.float64)
                    self._dummy_pher1 = np.zeros((3, 1, 1), dtype=np.float32)
                s_perc = s_K = s_gx = s_gy = s_dgx = s_dgy = s_mgx = s_mgy = s_pgx = s_pgy = self._dummy_grid1
                s_hum = s_det = self._dummy_grid1_f64
                s_ph = self._dummy_pher1
                ts_val = 100.0

            cd_active = self._step_cooldown_active[:n]
            use_clim = clim is not None and cfg.climate_epochs_enabled
            fused_perceive_48_numba(
                n, nf, obs_batch,
                self._step_nearest_food, self._step_nearest_peer, self._step_nearest_peer_dist, self._step_peer_counts,
                soa.x, soa.y, soa.heading, soa.energy, soa.food_today, soa.surplus_food,
                soa.mineral, soa.mineral_cap, soa.size, soa.speed, soa.sense, soa.hue, soa.signal,
                soa.enz_flora, soa.enz_carrion, soa.enz_fungus,
                soa.sense_vision, soa.sense_chemo, soa.sense_mechano,
                soa.detox_vec, soa.detox_cap, soa.t_opt, soa.t_breadth, soa.armor,
                mc.colony_size, mc.bond_deg, mc.morphogen[:, 0],
                soa.infection_load, soa.is_torpor, soa.life_stage, soa.in_swamp, cd_active,
                soa.memory_x, soa.memory_y, soa.memory_strength,
                soa.vision_radius, daylight_vis, 1.0 / repro_target, tod_sig,
                self._dummy_i32_1, self._dummy_i32_0, self._dummy_i32_1, self._dummy_i32_0,
                INV_SPATIAL_CELL, gw_s, gh_s,
                fs.x, fs.y, fs.kind, fs.energy, fs.toxin_vec, fs.toxin_conc, fs.palatability,
                self._rock_x1, self._rock_y1, self._rock_dx, self._rock_dy,
                self._rock_inv_len_sq, self._rock_r, self._rock_feeler_r2,
                self._rock_offsets, self._rock_indices, self._rock_inv_cell, self._rock_gw, self._rock_gh,
                self._swamp_x1, self._swamp_y1, self._swamp_dx, self._swamp_dy,
                self._swamp_inv_len_sq, self._swamp_r, self._swamp_feeler_r2,
                self._swamp_offsets, self._swamp_indices, self._swamp_inv_cell, self._swamp_gw, self._swamp_gh,
                float(cfg.width), float(cfg.height), ts_val,
                s_perc, s_K, s_gx, s_gy, s_dgx, s_dgy, s_hum, s_det,
                s_mgx, s_mgy, s_ph, s_pgx, s_pgy,
                climate_temp=clim.temperature if use_clim else None,
                climate_elev=clim.elevation if use_clim else None,
                age_ticks=soa.age_ticks,
                ticks_since_meal=soa.ticks_since_meal,
                icd=soa.interaction_cooldown,
                ecd=soa.env_cooldown,
                rcd=soa.repro_cooldown,
                dcd=soa.disgust_cooldown,
                update_inline_timers=True,
                b_csr_offsets=self._b_csr_offsets,
                b_csr_idx=self._b_csr_idx,
                b_csr_x=self._b_csr_x,
                b_csr_y=self._b_csr_y,
                f_csr_offsets=self._f_csr_offsets if nf > 0 else None,
                f_csr_idx=self._f_csr_idx if nf > 0 else None,
                f_csr_x=self._f_csr_x if nf > 0 else None,
                f_csr_y=self._f_csr_y if nf > 0 else None,
                f_csr_kind=self._f_csr_kind if nf > 0 else None,
                f_csr_energy=self._f_csr_energy if nf > 0 else None,
                apply_vision_gain=False,
                epi_sensory_mult=mc.trait_mult[:, 4] if cfg.multicellular_enabled else None,
            )
            min_p_idxs = self._step_nearest_peer[:n]
            min_p_dists = self._step_nearest_peer_dist[:n]
            self._last_min_p_idxs = min_p_idxs
            inspect_idx = self._resolve_inspect_idx(living_blobs)
            food_vecs = peer_vecs = None
        else:
            food_vecs, peer_vecs, min_p_idxs, min_p_dists, soil_dx, soil_dy, soil_fert, feeler_vecs = (
                self._compute_spatial_perception(living_blobs)
            )
            obs_batch, inspect_idx = self._prepare_step_observations(
                living_blobs, food_vecs, peer_vecs, min_p_idxs, soil_dx, soil_dy, soil_fert,
                feeler_vecs, tod, repro_target, 1,
            )

        # ---- Step 5: Masked Supernet Forward + Gated Recurrence + Trace Recording ----
        brains = self._living_brains
        explore_noise = 0.04 if self.prefs.learning_rate > 0.0 else 0.0
        actions_batch = self._brain_pool.forward_and_trace(
            brains,
            obs_batch,
            explore_noise=explore_noise,
            rng=self.rng,
            inspect_idx=inspect_idx,
            update_traces=(self.prefs.learning_rate > 0.0 or self.net_cfg.abcd_plasticity),
            pool_epoch=self._pool_epoch,
            use_kernel_rng=True,
        )
        self._last_actions_batch = actions_batch
        soa.last_actions[:n] = actions_batch

        if n < 40 or (self.tick_count % 4 == 0):
            self.telemetry.record_step_actions_fast(n, actions_batch, 1 if n < 40 else 4)

        # Snapshot pre-Step-6 energy, mineral & stomach food for exact same-tick interoceptive RPE
        snapshot_tick_start_numba(
            n,
            soa.energy,
            soa.mineral,
            soa.food_today,
            soa.surplus_food,
            self._tick_start_energy,
            self._tick_start_mineral,
            self._tick_start_food,
            self._step_voluntary_e,
            self._step_kin_bonus,
            soa.disgust_pain,
        )
        if legacy and self.is_night and len(self._rock_x1) > 0:
            near_sh = self._batch_near_rock(soa.x[:n], soa.y[:n], pad=60.0)
            if np.any(near_sh):
                self._step_kin_bonus[:n] += np.where(near_sh, np.float32(0.002), np.float32(0.0))

        # ---- Step 6: Multicellular Springs/Vascular, Clune Cost, Kinematics, TPC & Stomach Digestion ----
        _, _, _, _, cold_mult = self.season_info
        has_soil = soil is not None
        if not legacy:
            # 6a. Multicellular spring physics + exact vascular E/M/morphogen transport + fused colony update
            if not cfg.multicellular_enabled:
                if mc.active_bond_count > 0:
                    if hasattr(mc, "reset_all"):
                        mc.reset_all(n)
                    else:
                        for i_r in range(n):
                            if int(mc.bond_deg[i_r]) > 0:
                                mc.reset_blob(i_r)
                    self._multicell_dirty = False
            elif mc.active_bond_count > 0:
                run_colonies_6a = self._multicell_dirty or (self.tick_count % 4 == 0)
                bstats, _n_col, _max_sz, did_col = mc.step_bonds_vascular_and_colonies(
                    n,
                    soa.x, soa.y, soa.vx, soa.vy, soa.size,
                    soa.energy, soa.max_energy, soa.mineral, soa.mineral_cap,
                    soa.vasc_conductance,
                    adhesion_out=actions_batch[:n, 14],
                    signal_out=soa.signal,
                    hue=soa.hue, speed=soa.speed, sense=soa.sense, size=soa.size,
                    enz_flora=soa.enz_flora, enz_carrion=soa.enz_carrion, enz_fungus=soa.enz_fungus,
                    epigenetic_mat=soa.epigenetic_mat,
                    force_colonies=run_colonies_6a,
                    k_spring=float(cfg.multicellular_spring_k),
                    c_damp=float(cfg.multicellular_spring_damping),
                    f_break=float(cfg.multicellular_bond_break_force),
                )
                if bstats.heat_blob_e > 0.0:
                    self._record_dissipation(bstats.heat_blob_e, category="vascular")
                if did_col:
                    self._multicell_dirty = False
                elif bstats.broken_stress > 0 or bstats.broken_voluntary > 0 or bstats.broken_autotomy > 0:
                    self._multicell_dirty = True
                if bstats.broken_autotomy > 0:
                    dc = self.telemetry.daily_counters
                    dc["bonds_autotomy_today"] = dc.get("bonds_autotomy_today", 0) + int(bstats.broken_autotomy)
            elif self._multicell_dirty:
                mc.update_colonies_and_epigenetics(n, epigenetic_mat=soa.epigenetic_mat)
                self._multicell_dirty = False

            # 6b. Cached Clune brain metabolic costs
            self._refresh_cached_brain_stats(brains)

            # 6c + 6d. Fused kinematics + Huey-Stevenson TPC + Torpor + Clune + organ costs + exact 1:1 stomach digestion
            use_clim = clim is not None and cfg.climate_epochs_enabled
            if use_clim and clim is not None:
                t_field = clim.temperature
                e_field = clim.elevation
            else:
                if not hasattr(self, "_flat_kin_temp"):
                    sh = soil.nutrients.shape if soil is not None else (1, 1)
                    self._flat_kin_temp = np.full(sh, 20.0, dtype=np.float32)
                    self._flat_kin_elev = np.zeros(sh, dtype=np.float32)
                t_field = self._flat_kin_temp
                e_field = self._flat_kin_elev

            if has_soil and soil is not None:
                s_morg = soil.mineral_org
                s_det_k = soil.detritus
                s_hum_k = soil.humus
                ts_k = float(soil.tile_size)
            else:
                if not hasattr(self, "_dummy_morg1"):
                    self._dummy_morg1 = np.zeros((1, 1), dtype=np.float64)
                s_morg = self._dummy_morg1
                s_det_k = None
                s_hum_k = None
                ts_k = 100.0

            diss_kin, _m_excr, rock_hits, swamp_cnt, _torp_cnt = fused_kinematics_metabolism_tpc_rpe_numba(
                n,
                soa.x, soa.y, soa.vx, soa.vy, soa.heading,
                soa.energy, soa.mineral, soa.in_swamp, soa.is_torpor,
                soa.tpc_mult, soa.hit_rock, soa.speed_norm, soa.distance_traveled,
                self._step_rpe_out, self._step_m_eff_out, soa.signal, soa.sprint,
                soa.max_speed, soa.body_radius, soa.basal_cost, soa.size,
                soa.enz_fungus, soa.enz_carrion, soa.t_opt, soa.t_breadth,
                soa.insulation, soa.armor, soa.detox_cap, soa.venom,
                soa.infection_load, soa.life_stage, mc.colony_size,
                self._blob_brain_costs, mc.trait_mult[:, 1],
                actions_batch, self._tick_start_energy, self._tick_start_mineral,
                soa.max_energy, soa.mineral_cap,
                self._step_voluntary_e, soa.disgust_pain, self._step_kin_bonus,
                soa.drive_energy, soa.drive_pain, soa.drive_social,
                t_field, e_field, s_morg, ts_k,
                self._rock_x1, self._rock_y1, self._rock_dx, self._rock_dy,
                self._rock_inv_len_sq, self._rock_r,
                self._rock_offsets, self._rock_indices, self._rock_inv_cell, self._rock_gw, self._rock_gh,
                self._swamp_x1, self._swamp_y1, self._swamp_dx, self._swamp_dy,
                self._swamp_inv_len_sq, self._swamp_r,
                self._swamp_offsets, self._swamp_indices, self._swamp_inv_cell, self._swamp_gw, self._swamp_gh,
                float(cfg.width), float(cfg.height),
                float(cfg.ticks_per_day), (1.0 if use_clim else float(cold_mult)), 1.0, self.is_night,
                diss_buf=self._kin_diss_buf,
                excr_m_buf=self._kin_excr_m_buf,
                tile_r_buf=self._kin_tile_r_buf,
                tile_c_buf=self._kin_tile_c_buf,
                bond_degrees=mc.bond_deg,
                compute_rpe=False,
                digest_stomachs=True,
                food_today=soa.food_today,
                surplus_food=soa.surplus_food,
                soil_detritus=s_det_k,
                soil_humus=s_hum_k,
                digest_amt=0.012,
                repro_target=repro_target,
                has_soil_digest=has_soil,
                has_soil_m=has_soil,
                symb_trait=soa.symbiont_trait if cfg.pathogens_enabled else None,
                symb_strength=soa.symbiont_strength if cfg.pathogens_enabled else None,
                tpc_specialist_exp=float(cfg.tpc_specialist_exponent),
                torpor_thresh=float(cfg.torpor_output_threshold),
                torpor_speed_mult=float(cfg.torpor_speed_mult),
                torpor_basal_mult=float(cfg.torpor_basal_mult),
                torpor_thermal_damage_mult=float(cfg.torpor_thermal_damage_mult),
                detox_basal_cost_coeff=float(cfg.detox_basal_cost_coeff),
                venom_basal_cost_coeff=float(cfg.venom_basal_cost_coeff),
                elder_sprint_mult=float(cfg.elder_sprint_mult),
                drag_size_cap=int(cfg.multicellular_drag_size_cap),
                drag_exponent=float(cfg.multicellular_drag_exponent),
            )
            if diss_kin > 0.0:
                self._record_dissipation(diss_kin, category="metabolic")
            if rock_hits > 0:
                self.telemetry.on_rock_collision(rock_hits)
            if swamp_cnt > 0:
                self.telemetry.daily_counters["swamp_immersions"] += swamp_cnt
        else:
            e_before_kin = float(np.sum(soa.energy[:n], dtype=np.float64))
            soa.signal[:n] = actions_batch[:n, 6]
            soa.sprint[:n] = (actions_batch[:n, 2] + np.float32(1.0)) * np.float32(0.5)
            apply_kinematics_and_metabolism_batch_numba(
                soa.x[:n], soa.y[:n], soa.vx[:n], soa.vy[:n], soa.heading[:n],
                soa.energy[:n], soa.in_swamp[:n], soa.max_speed[:n], soa.body_radius[:n], soa.basal_cost[:n],
                actions_batch,
                self._rock_x1, self._rock_y1, self._rock_dx, self._rock_dy, self._rock_inv_len_sq, self._rock_r,
                self._swamp_x1, self._swamp_y1, self._swamp_dx, self._swamp_dy, self._swamp_inv_len_sq, self._swamp_r,
                float(cfg.width), float(cfg.height), float(cfg.ticks_per_day), float(cold_mult), 1.0, self.is_night,
                soa.hit_rock[:n], soa.speed_norm[:n],
                rock_offsets=self._rock_offsets, rock_indices=self._rock_indices,
                rock_inv_cell=self._rock_inv_cell, rock_gw=self._rock_gw, rock_gh=self._rock_gh,
                swamp_offsets=self._swamp_offsets, swamp_indices=self._swamp_indices,
                swamp_inv_cell=self._swamp_inv_cell, swamp_gw=self._swamp_gw, swamp_gh=self._swamp_gh,
                dist_traveled_out=soa.distance_traveled[:n],
                enz_fungus=soa.enz_fungus[:n],
                enz_carrion=soa.enz_carrion[:n],
            )
            e_after_kin = float(np.sum(soa.energy[:n], dtype=np.float64))
            if e_before_kin > e_after_kin:
                self._record_dissipation(e_before_kin - e_after_kin, category="metabolic")
            rc_hits = int(np.count_nonzero(soa.hit_rock[:n]))
            if rc_hits > 0:
                self.telemetry.on_rock_collision(rc_hits)

            # 6d (legacy). Exact 1:1 stomach digestion (food_today -> somatic energy)
            diss_dig = digest_stomachs_batch_numba(
                n,
                soa.x, soa.y, soa.energy, soa.size, soa.food_today, soa.surplus_food,
                0.012, repro_target, ENERGY_PER_FOOD, has_soil,
                soil.detritus if has_soil else np.empty((1, 1), dtype=np.float64),
                float(soil.tile_size) if has_soil else 100.0,
                int(soil.grid_w) if has_soil else 1,
                int(soil.grid_h) if has_soil else 1,
                soil_humus=soil.humus if has_soil else None,
                enz_fungus=soa.enz_fungus,
                enz_carrion=soa.enz_carrion,
            )
            if diss_dig > 0.0:
                self._record_dissipation(diss_dig, category="metabolic")

        # ---- Step 7: Single Post-Kinematics Blob Grid (CSR) + Fused Foraging, 4D Detox & Gut-Seeds ----
        if not legacy:
            build_blob_csr_forage_into(
                soa.x, soa.y, soa.body_radius, n,
                INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
                self._b_csr_offsets, self._b_csr_idx, self._b_csr_x, self._b_csr_y, self._b_csr_reach,
                9.5,
            )
            b_head_post = self._dummy_i32_1
            b_next_post = self._dummy_i32_0
            self._step_foraging_v5(n, actions_batch, b_head_post, b_next_post, repro_target, use_b_csr=True)
        else:
            b_head_post, b_next_post = self._run_linked_grid(
                soa.x[:n], soa.y[:n], INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
                "_blob_grid_head", "_blob_grid_next",
            )
            self._process_foraging(living_blobs, 1.0, actions_batch=actions_batch)

        # ---- Step 8: Interactions, Venom, Pheromones, Mining, Shelters, Stashes, Adhesion, Pathogens, HGT & Imitation ----
        if not legacy:
            self._step_interactions_v5(
                living_blobs, n, actions_batch, min_p_idxs, min_p_dists, brains
            )
        else:
            self._process_emergent_interactions(living_blobs, actions_batch, min_p_idxs, min_p_dists, 1.0)

        # ---- Step 9: Same-Tick Interoceptive RPE + ABCD Neuromodulation + 12-Tick Flush ----
        self._step_plasticity_and_rpe(
            n, brains, actions_batch, obs_batch, food_vecs, peer_vecs, min_p_idxs, legacy
        )

        # ---- Step 10: Single-Pass Repro/Starvation Scan, CSR Mate Scan, Liebig Reproduction, Death/Carrion & O(k) Compaction ----
        allow_repro = (
            len(self.blobs) < cfg.population_cap
            and not (n >= 45 and 0 < self.tick_count < 8 and int(cfg.daily_food_spawn) > 0)
        )
        max_starve = int(cfg.max_starvation_ticks)
        if legacy:
            eff_starve = min(max_starve, max(50, round(0.75 * float(cfg.ticks_per_day)))) if max_starve > 0 else 0
        else:
            eff_starve = max_starve if max_starve > 0 else 0
        n_repro_cands, n_starve_cands = scan_repro_and_starvation_numba(
            n,
            soa.repro_cooldown, soa.energy, soa.max_energy, soa.food_today,
            soa.size, soa.mineral, soa.is_torpor, soa.life_stage, soa.ticks_since_meal,
            repro_target, legacy, bool(cfg.stoichiometry_enabled),
            int(LIFE_STAGE_ADULT), max_starve, eff_starve, allow_repro,
            self._repro_cands_buf, self._starve_cands_buf, True,
        )

        if n_repro_cands > 0:
            midtick_babies, clonal_bond_reqs = self._process_reproduction_v5(
                living_blobs, min_p_idxs, min_p_dists, repro_target, actions_batch, b_head_post, b_next_post,
                precomputed_cands=self._repro_cands_buf[:n_repro_cands],
                use_b_csr=(not legacy),
            )
        else:
            midtick_babies = []
            clonal_bond_reqs = []

        # Starvation & predation death check -> 100% conserved carrion + pathogen/gut-seed release
        if n_starve_cands > 0:
            self._check_starvation(living_blobs, precomputed_dead=self._starve_cands_buf[:n_starve_cands])
        if self._has_dead_blobs:
            self._compact_living_blobs()

        if midtick_babies:
            base_idx = len(self.blobs)
            self.blobs.extend(midtick_babies)
            self._append_blobs_to_kin_arrays(midtick_babies)
            # Apply P7 clonal stay-together bonds using post-compaction parent slots
            if clonal_bond_reqs and cfg.multicellular_enabled and not legacy:
                for p_id, child_off, rest_len, stay_p, p_o14 in clonal_bond_reqs:
                    p_slot = self.blob_soa.index_of_id(p_id)
                    c_slot = base_idx + child_off
                    if 0 <= p_slot < self.blob_soa.count and 0 <= c_slot < self.blob_soa.count and p_slot != c_slot:
                        if self.multicell.try_clonal_bond(
                            p_slot, c_slot, rest_len, stay_p, float(self.rng.random()), p_o14
                        ):
                            self._multicell_dirty = True
                            dc = self.telemetry.daily_counters
                            dc["bonds_formed_today"] = dc.get("bonds_formed_today", 0) + 1

        # ---- Step 11: Daily Rollover ----
        if self.tick_in_day >= int(cfg.ticks_per_day):
            self._handle_day_rollover()

        return 1

    # ------------------------------------------------------------------ Step 7: Fused Foraging v5
    def _step_foraging_v5(
        self,
        n: int,
        actions_batch: np.ndarray,
        b_head: np.ndarray,
        b_next: np.ndarray,
        repro_target: float,
        *,
        use_b_csr: bool = False,
    ) -> None:
        fs = self.food_soa
        nf = fs.count
        if nf == 0 or n == 0:
            return
        if nf > len(self._forage_cand1) or nf > len(self._forage_eaten_indices) or n > len(self._forage_inf_exp_blobs):
            self._alloc_step_scratch(max(n, self.blob_soa.capacity), max(fs.capacity, nf + 256))

        soa = self.blob_soa
        soil = self.soil
        has_soil = soil is not None
        # Legacy kin-stash lock (<120 ticks blocks creator's kin >= 0.30, allows non-kin raiders)
        fs_x_eff = fs.x
        if self.world_cfg.legacy_guild_scaffolding:
            fresh_stashes = np.flatnonzero(
                (fs.kind[:nf] == FOOD_KIND_STASH) & (fs.age[:nf] < 120) & (fs.creator_id[:nf] > 0)
            )
            if len(fresh_stashes) > 0:
                copied_fx = False
                for fi_raw in fresh_stashes:
                    fi = int(fi_raw)
                    cid = int(fs.creator_id[fi])
                    c_blob = self._blobs_by_id.get(cid)
                    if c_blob is None:
                        continue
                    fx_s = float(fs.x[fi])
                    fy_s = float(fs.y[fi])
                    dx_s = soa.x[:n] - fx_s
                    dy_s = soa.y[:n] - fy_s
                    rad_s = soa.body_radius[:n] + np.float32(17.5)
                    near_idxs = np.flatnonzero(dx_s * dx_s + dy_s * dy_s <= rad_s * rad_s)
                    if len(near_idxs) > 0:
                        has_nonkin = False
                        for ni_raw in near_idxs:
                            ni = int(ni_raw)
                            nb = self._blobs_by_id.get(int(soa.id[ni]))
                            if nb is not None and nb.id != cid and nb.genes.kinship_with(c_blob.genes) < 0.30:
                                has_nonkin = True
                                break
                        if not has_nonkin:
                            if not copied_fx:
                                fs_x_eff = fs.x.copy()
                                copied_fx = True
                            fs_x_eff[fi] = np.float32(-1e6)

        if has_soil and soil is not None:
            s_hum = soil.humus
            s_det = soil.detritus
            s_morg = soil.mineral_org
            ts_f = float(soil.tile_size)
        else:
            if not hasattr(self, "_dummy_grid1_f64"):
                self._dummy_grid1_f64 = np.zeros((1, 1), dtype=np.float64)
            s_hum = s_det = s_morg = self._dummy_grid1_f64
            ts_f = 100.0

        _cmask, diss_f, _se_tot, _sm_tot, f_cnt, d_cnt, s_cnt = fused_foraging_detox_numba(
            n, nf,
            soa.id, soa.x, soa.y, soa.body_radius,
            soa.energy, soa.max_energy, soa.mineral, soa.mineral_cap,
            soa.food_today, soa.surplus_food, soa.size,
            soa.enz_flora, soa.enz_carrion, soa.enz_fungus,
            soa.detox_vec, soa.detox_cap, soa.is_torpor,
            soa.disgust_cooldown, soa.disgust_pain, self._blob_mutagen_stress,
            self._blob_food_eaten_life, soa.ticks_since_meal,
            soa.memory_x, soa.memory_y, soa.memory_strength,
            actions_batch,
            fs_x_eff, fs.y, self._dummy_f32_0, fs.kind, fs.energy, fs.mineral,
            fs.age, fs.creator_id, fs.toxin_vec, fs.toxin_conc, fs.palatability, fs.infectious_strain,
            b_head, b_next, INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
            s_hum, s_det, s_morg, ts_f,
            repro_need=repro_target,
            has_soil=has_soil,
            legacy_stash_lock=bool(self.world_cfg.legacy_guild_scaffolding),
            rng_seed=int(self.rng.integers(1, 2 ** 31 - 1)),
            cand1_buf=self._forage_cand1,
            cand2_buf=self._forage_cand2,
            consumed_mask_out=self._forage_cmask,
            out_seed_blob=self._forage_seed_blob,
            out_seed_food=self._forage_seed_food,
            out_seed_e=self._forage_seed_e,
            out_seed_m=self._forage_seed_m,
            out_inf_exposure=self._forage_inf_exposure,
            out_eaten_indices=self._forage_eaten_indices,
            out_eaten_count=self._forage_eaten_count,
            out_inf_exp_blobs=self._forage_inf_exp_blobs,
            out_inf_exp_count=self._forage_inf_exp_count,
            inline_reaches=True,
            blob_reach_pad=9.5,
            b_csr_offsets=self._b_csr_offsets if use_b_csr else None,
            b_csr_idx=self._b_csr_idx if use_b_csr else None,
            b_csr_x=self._b_csr_x if use_b_csr else None,
            b_csr_y=self._b_csr_y if use_b_csr else None,
            b_csr_reach=self._b_csr_reach if use_b_csr else None,
            epi_enzyme_mult=(
                self.multicell.trait_mult[:, 2]
                if (self.world_cfg.multicellular_enabled and not self.world_cfg.legacy_guild_scaffolding)
                else None
            ),
            symb_trait=soa.symbiont_trait if self.world_cfg.pathogens_enabled else None,
            symb_strength=soa.symbiont_strength if self.world_cfg.pathogens_enabled else None,
            enable_gut_seeds=bool(has_soil),
            stash_grace_ticks=int(self.world_cfg.stash_creator_grace_ticks),
            toxin_energy_lock_frac=float(self.world_cfg.flora_toxin_energy_lock_frac),
            palatability_detox_mask=float(self.world_cfg.flora_palatability_detox_mask),
            seed_endozoochory_energy=float(self.world_cfg.seed_endozoochory_energy),
        )
        if diss_f > 0.0:
            self._record_dissipation(diss_f, category="metabolic")

        # Enqueue ingested endozoochorous gut-seeds BEFORE removing consumed foods (exact E+M!)
        if s_cnt > 0:
            if self.world_cfg.flora_coevolution_enabled and has_soil:
                for k in range(s_cnt):
                    b_idx = int(self._forage_seed_blob[k])
                    f_idx = int(self._forage_seed_food[k])
                    bid = int(soa.id[b_idx]) if 0 <= b_idx < n else 0
                    self._enqueue_gut_seed_exact(
                        bid, f_idx, float(self._forage_seed_e[k]), float(self._forage_seed_m[k])
                    )
            elif has_soil and soil is not None:
                # Flora coevolution ablated: conserve deducted seed E+M straight to soil
                for k in range(s_cnt):
                    f_idx = int(self._forage_seed_food[k])
                    fx = float(fs.x[f_idx]) if 0 <= f_idx < nf else 0.0
                    fy = float(fs.y[f_idx]) if 0 <= f_idx < nf else 0.0
                    soil.deposit_detritus(fx, fy, float(self._forage_seed_e[k]))
                    soil.deposit_mineral_org(fx, fy, float(self._forage_seed_m[k]))

        if f_cnt > 0:
            dc = self.telemetry.daily_counters
            dc["foraged_count"] += int(f_cnt)
            self._food_partial_eat_dirty = True
        if d_cnt > 0:
            dc = self.telemetry.daily_counters
            dc["disgust_contacts"] = dc.get("disgust_contacts", 0) + int(d_cnt)

        # Batch swap-remove fully consumed foods in strictly descending order (O(k) compiled!)
        eaten_cnt = int(self._forage_eaten_count[0])
        if eaten_cnt > 0:
            eaten_arr = self._forage_eaten_indices
            fbk = self.telemetry.daily_counters.setdefault(
                "foraged_by_kind", {"sprout": 0, "fruit": 0, "carcass": 0, "fungus": 0, "stash": 0}
            )
            fs_kind = fs.kind
            fs_on_soil = fs.on_soil_tile
            fs_tr = fs.tile_row
            fs_tc = fs.tile_col
            for ek in range(eaten_cnt):
                fi = int(eaten_arr[ek])
                kc = int(fs_kind[fi])
                kname = KIND_CODE_TO_NAME[kc] if 0 <= kc < len(KIND_CODE_TO_NAME) else "fruit"
                fbk[kname] = fbk.get(kname, 0) + 1
                if kc == FOOD_KIND_GOLDEN:
                    self.telemetry.daily_counters["foraged_golden_count"] += 1
                if has_soil and soil is not None and fs_on_soil[fi]:
                    tr = int(fs_tr[fi])
                    tc = int(fs_tc[fi])
                    if tr >= 0 and tc >= 0:
                        soil.on_fruit_eaten(tr, tc)
            fs.remove_indices_descending(eaten_arr, eaten_cnt)
            self.recent_eaten_indices.clear()
            self.food_version += 1
            self._food_dirty = True

        # Food-borne pathogen exposure from infectious carcasses (Pillar 4, compact O(k) list)
        inf_cnt = int(self._forage_inf_exp_count[0])
        if inf_cnt > 0:
            inf_blobs = self._forage_inf_exp_blobs
            inf_exp = self._forage_inf_exposure
            do_inf = bool(self.world_cfg.pathogens_enabled and self.pathogens is not None)
            pp = self.pathogens
            for ek in range(inf_cnt):
                bi = int(inf_blobs[ek])
                sid = int(inf_exp[bi])
                inf_exp[bi] = -1
                if do_inf and pp is not None and soa.infection_strain[bi] < 0 and 0 <= sid < pp.max_strains and pp.active[sid]:
                    aff = mhc_affinity_numba(
                        soa.mhc_1[bi], soa.mhc_2[bi], soa.imm_mem[bi], soa.imm_mem_w[bi],
                        pp.epitope[sid], pp.sigma_i,
                    )
                    p_inf = 0.45 * (1.0 - 0.75 * aff)
                    if float(self.rng.random()) < p_inf:
                        soa.infection_strain[bi] = np.int32(sid)
                        soa.infection_load[bi] = np.float32(INITIAL_INF_LOAD)
                        if hasattr(pp, "on_host_infected"):
                            pp.on_host_infected(sid, current_tick=self.tick_count)

    # ------------------------------------------------------------------ Step 8: Fused Interactions v5
    def _step_interactions_v5(
        self,
        living_blobs: List[Blob],
        n: int,
        actions_batch: np.ndarray,
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
        brains: List[BlobBrain],
        run_ambient_subsystems: bool = True,
    ) -> None:
        soa = self.blob_soa
        soil = self.soil
        mc = self.multicell
        cfg = self.world_cfg
        has_soil = soil is not None

        if has_soil and soil is not None:
            s_nutr = soil.nutrients
            s_hum = soil.humus
            s_det = soil.detritus
            s_min = soil.mineral_inorg
            s_morg = soil.mineral_org
            s_pher = soil.pheromones
            ts_v = float(soil.tile_size)
        else:
            if not hasattr(self, "_dummy_grid1_f64"):
                self._dummy_grid1_f64 = np.zeros((1, 1), dtype=np.float64)
            if not hasattr(self, "_dummy_pher1"):
                self._dummy_pher1 = np.zeros((3, 1, 1), dtype=np.float32)
            s_nutr = s_hum = s_det = s_min = s_morg = self._dummy_grid1_f64
            s_pher = self._dummy_pher1
            ts_v = 100.0

        max_new_nests = max(0, min(64, int(cfg.max_obstacles) - len(self.obstacles)))
        nest_e_cost = 14.0
        nest_m_cost = 0.15 if cfg.stoichiometry_enabled else 0.0
        legacy = bool(cfg.legacy_guild_scaffolding)

        # Newborn juvenile grace shield executes inline inside fused_interactions_multicell_pathogen_numba!
        # Legacy rare-guild predation refuge runs ONLY when `legacy_guild_scaffolding=True` and N >= 45.
        acts_eff = actions_batch
        if legacy and n >= 45 and np.any(actions_batch[:n, 4] > np.float32(0.35)):
            bit_cands = np.flatnonzero(
                (actions_batch[:n, 4] > np.float32(0.35))
                & (soa.interaction_cooldown[:n] <= 0)
                & (min_p_idxs[:n] >= 0)
                & (min_p_dists[:n] < np.float32(62.0))
            )
            if len(bit_cands) > 0:
                copied_acts = False
                g_counts: Dict[str, int] = {}
                g_names = [b.genes.guild_name() for b in living_blobs[:n]]
                for gn in g_names:
                    g_counts[gn] = g_counts.get(gn, 0) + 1
                esc_cd = self._scaled_cooldown(8, 3)
                for bi_raw in bit_cands:
                    bi = int(bi_raw)
                    bj = int(min_p_idxs[bi])
                    if not (0 <= bj < n and bj != bi):
                        continue
                    v_share = float(g_counts.get(g_names[bj], 0)) / float(n)
                    if v_share < 0.23 and float(self.rng.random()) >= 0.06:
                        if not copied_acts:
                            acts_eff = actions_batch.copy()
                            copied_acts = True
                        acts_eff[bi, 4] = np.float32(0.0)
                        soa.interaction_cooldown[bi] = np.int32(esc_cd)

        if n > len(self._ix_adhesion_cands):
            self._alloc_step_scratch(max(n, soa.capacity), self.food_soa.capacity)

        self._ix_carc_count[0] = 0
        self._ix_pher_diss_buf[0] = 0.0
        self._ix_counts_ext[:] = 0
        (
            diss_ix,
            troph_cnt,
            bite_cnt,
            _venom_cnt,
            mine_brk,
            shove_cnt,
            nest_cnt,
            contact_cnt,
            hgt_cnt,
        ) = fused_interactions_multicell_pathogen_numba(
            n,
            soa.x, soa.y, soa.vx, soa.vy, soa.heading,
            soa.energy, soa.max_energy, soa.mineral, soa.mineral_cap,
            soa.body_radius, soa.size, soa.speed, soa.sense, soa.hue,
            soa.enz_flora, soa.enz_carrion, soa.enz_fungus,
            soa.armor, soa.venom, soa.venom_vec, soa.detox_cap, soa.detox_vec,
            mc.colony_size, mc.bond_deg, mc.bond_peer,
            soa.infection_strain, soa.infection_load, soa.is_torpor,
            soa.interaction_cooldown, soa.env_cooldown,
            min_p_idxs, min_p_dists, acts_eff,
            self._step_voluntary_e, soa.disgust_pain, self._step_kin_bonus, self._blob_mutagen_stress,
            self._rock_x1, self._rock_y1, self._rock_dx, self._rock_dy,
            self._rock_inv_len_sq, self._rock_r,
            self._rock_hp_buf, self._rock_e_buf, self._rock_m_buf,
            self._rock_offsets, self._rock_indices, self._rock_inv_cell, self._rock_gw, self._rock_gh,
            s_nutr, s_hum, s_det, s_min, s_morg, s_pher,
            ts_v, float(cfg.width), float(cfg.height), 1.0,
            nest_e_cost, nest_m_cost, max_new_nests,
            self._ix_adhesion_cmd, self._ix_nest_blob, self._ix_nest_coords, self._ix_nest_e, self._ix_nest_m,
            self._ix_contact_src, self._ix_contact_dst, self._ix_contact_bonded,
            self._ix_hgt_src, self._ix_hgt_dst,
            soa.food_today, soa.surplus_food,
            self._ix_carc_victim, self._ix_carc_e, self._ix_carc_m, self._ix_carc_count,
            soa.age_ticks, soa.parent_id,
            self._ix_adhesion_cands, self._ix_stash_cands,
            self._ix_mine_broken, self._ix_mine_breaker,
            self._ix_troph_blobs, self._ix_bite_blobs,
            self._ix_counts_ext,
            has_soil=has_soil,
            epi_armor_mult=mc.trait_mult[:, 0] if (cfg.multicellular_enabled and not legacy) else None,
            blob_ids=soa.id,
            rock_creator_ids=self._rock_creator_ids,
            rock_is_nest=self._rock_is_nest,
            out_pher_diss=self._ix_pher_diss_buf,
            pheromone_emit_cost=float(cfg.pheromone_emit_cost_per_intensity),
            venom_self_tox_thresh=float(cfg.venom_self_tox_match_threshold),
            predation_refuge_coeff=float(cfg.multicellular_predation_refuge_coeff),
        )
        pher_d = float(self._ix_pher_diss_buf[0])
        if pher_d > 0.0:
            self._record_dissipation(pher_d, category="pheromone")
        met_d = diss_ix - pher_d
        if met_d > 0.0:
            self._record_dissipation(met_d, category="metabolic")
        pher_mask = int(self._ix_counts_ext[6])
        if pher_mask and has_soil and soil is not None:
            soil.mark_pheromone_active(pher_mask)

        adh_cnt = int(self._ix_counts_ext[0])
        stash_cnt = int(self._ix_counts_ext[1])
        mine_brk_l_cnt = int(self._ix_counts_ext[2])
        troph_l_cnt = int(self._ix_counts_ext[3])
        bite_l_cnt = int(self._ix_counts_ext[4])
        rock_hit_cnt = int(self._ix_counts_ext[5])

        dc = self.telemetry.daily_counters
        if troph_cnt > 0:
            self.trophallaxis_today += int(troph_cnt)
            self.total_trophallaxis_all_time += int(troph_cnt)
            dc["trophallaxis_count"] += int(troph_cnt)
            troph_arr = self._ix_troph_blobs
            for k_f in range(troph_l_cnt):
                fi = int(troph_arr[k_f])
                fj = int(min_p_idxs[fi])
                if 0 <= fj < n and fj != fi:
                    living_blobs[fi].trophallaxis_count += 1
                    if k_f < 8:
                        self.recent_trophallaxis_lines.append({
                            "x1": round(float(soa.x[fi]), 1),
                            "y1": round(float(soa.y[fi]), 1),
                            "x2": round(float(soa.x[fj]), 1),
                            "y2": round(float(soa.y[fj]), 1),
                            "tick": self.tick_count,
                        })
            if len(self.recent_trophallaxis_lines) > 40:
                self.recent_trophallaxis_lines = self.recent_trophallaxis_lines[-40:]
        if bite_cnt > 0:
            self.bites_today += int(bite_cnt)
            self.total_bites_all_time += int(bite_cnt)
            dc["predation_bites"] += int(bite_cnt)
            bite_arr = self._ix_bite_blobs
            for k_b in range(bite_l_cnt):
                bi = int(bite_arr[k_b])
                bj = int(min_p_idxs[bi])
                if 0 <= bj < n and bj != bi:
                    living_blobs[bi].bites_won += 1
                    if k_b < 8:
                        self.recent_bite_lines.append({
                            "x1": round(float(soa.x[bi]), 1),
                            "y1": round(float(soa.y[bi]), 1),
                            "x2": round(float(soa.x[bj]), 1),
                            "y2": round(float(soa.y[bj]), 1),
                            "tick": self.tick_count,
                        })
                    if soa.energy[bj] <= 0.0:
                        self._blob_killed_by_pred[bj] = True
                        living_blobs[bj]._killed_by_predation = True
            if len(self.recent_bite_lines) > 40:
                self.recent_bite_lines = self.recent_bite_lines[-40:]

        # 8a-0. Spawn exact (E, M, infectious_strain) floor carcasses from lethal predation kills
        carc_cnt = int(self._ix_carc_count[0])
        if carc_cnt > 0:
            spawned_carc = False
            for ck in range(carc_cnt):
                vj = int(self._ix_carc_victim[ck])
                ce = float(self._ix_carc_e[ck])
                cm = float(self._ix_carc_m[ck])
                if not (0 <= vj < n):
                    continue
                self._blob_killed_by_pred[vj] = True
                living_blobs[vj]._killed_by_predation = True
                vx = float(soa.x[vj])
                vy = float(soa.y[vj])
                cf = ce / ENERGY_PER_FOOD
                raw_inf = int(soa.infection_strain[vj])
                if (
                    cfg.pathogens_enabled
                    and self.pathogens is not None
                    and 0 <= raw_inf < self.pathogens.max_strains
                    and self.pathogens.active[raw_inf]
                    and float(soa.infection_load[vj]) > 0.02
                ):
                    v_inf = raw_inf
                    v_ttl = max(1, round(float(self.pathogens.env_persistence[raw_inf])))
                else:
                    v_inf = -1
                    v_ttl = 0
                if cf >= 0.01 and not self._point_hits_rock(vx, vy, pad=2.0):
                    self.food_soa.add_food(
                        x=vx,
                        y=vy,
                        energy=cf,
                        mineral=cm,
                        kind_code=FOOD_KIND_CARCASS,
                        golden=False,
                        max_energy=cf,
                        age=0,
                        on_soil_tile=False,
                        infectious_strain=v_inf,
                        infectious_ttl=v_ttl,
                    )
                    spawned_carc = True
                elif has_soil and soil is not None:
                    if cf > 0.0:
                        soil.deposit_detritus(vx, vy, cf)
                    if cm > 0.0:
                        soil.deposit_mineral_org(vx, vy, cm)
                else:
                    if ce > 0.0:
                        self._record_dissipation(ce, category="metabolic")
                    if cm > 0.0:
                        self._record_external_mineral(-cm)
            if spawned_carc:
                self.food_version += 1
                self.recent_eaten_indices.clear()
                self._food_dirty = True
        if shove_cnt > 0:
            self.shoves_today += int(shove_cnt)
            self.total_shoves_all_time += int(shove_cnt)
            self.telemetry.on_crowd_shove(int(shove_cnt))

        # 8a. New built shelters (exact E + M already deducted from builder blob inside kernel)
        topo_dirty = False
        new_nests: List[TerrainObstacle] = []
        if nest_cnt > 0:
            for k in range(nest_cnt):
                b_i = int(self._ix_nest_blob[k])
                cid = int(soa.id[b_i]) if 0 <= b_i < n else 0
                ob = TerrainObstacle.create_shelter(
                    obstacle_id=self._next_obstacle_id,
                    x1=float(self._ix_nest_coords[k, 0]),
                    y1=float(self._ix_nest_coords[k, 1]),
                    x2=float(self._ix_nest_coords[k, 2]),
                    y2=float(self._ix_nest_coords[k, 3]),
                    radius=16.0,
                    creator_id=cid,
                    stored_energy=float(self._ix_nest_e[k]),
                    mineral_store=float(self._ix_nest_m[k]),
                    legacy_guild_scaffolding=bool(cfg.legacy_guild_scaffolding),
                    hp_open_ended=float(cfg.nest_hp_v5),
                )
                self._next_obstacle_id += 1
                self.obstacles.append(ob)
                new_nests.append(ob)
                if 0 <= b_i < n:
                    living_blobs[b_i].nests_built += 1
                    self.telemetry.on_nest_built(living_blobs[b_i])
                self.nests_today += 1
                self.total_nests_all_time += 1

        # 8b. Rock mining sync & vein depletion (compact broken-rock list; zero scan when rock_hit_cnt == 0!)
        if rock_hit_cnt > 0 and self._rock_objs:
            if mine_brk > 0:
                broken_ids = set()
                rock_objs = self._rock_objs
                if rock_hit_cnt > mine_brk_l_cnt:
                    for r_i, ob_w in enumerate(rock_objs):
                        ob_w.hp = float(self._rock_hp_buf[r_i])
                if mine_brk <= mine_brk_l_cnt:
                    for mk in range(mine_brk_l_cnt):
                        r_i = int(self._ix_mine_broken[mk])
                        if not (0 <= r_i < len(rock_objs)):
                            continue
                        ob = rock_objs[r_i]
                        ob.hp = float(self._rock_hp_buf[r_i])
                        ob.stored_energy = float(self._rock_e_buf[r_i])
                        ob.mineral_store = float(self._rock_m_buf[r_i])
                        broken_ids.add(id(ob))
                        self.rocks_mined_today += 1
                        self.total_rocks_mined_all_time += 1
                        best_mi = int(self._ix_mine_breaker[mk])
                        if not (0 <= best_mi < n):
                            continue
                        miner_blob = living_blobs[best_mi]
                        # Anti-wireheading: kernel already grants 0 E for self-nest mining; deny voluntary-cost RPE credit
                        if ob.gate_kind == "nest" and int(getattr(ob, "creator_id", 0)) == int(miner_blob.id):
                            self._step_voluntary_e[best_mi] = np.float32(0.0)
                        miner_blob.rocks_mined += 1
                        self.telemetry.on_rock_mined(
                            miner_blob,
                            0.0,
                            gate_kind=ob.gate_kind,
                            vein_depleted=True,
                            day=self.day_number,
                            tick=self.tick_count,
                        )
                else:
                    miner_cands = np.flatnonzero(actions_batch[:n, 7] > np.float32(0.35))
                    for r_i, ob in enumerate(rock_objs):
                        ob.hp = float(self._rock_hp_buf[r_i])
                        ob.stored_energy = float(self._rock_e_buf[r_i])
                        ob.mineral_store = float(self._rock_m_buf[r_i])
                        if ob.hp <= 0.0:
                            broken_ids.add(id(ob))
                            self.rocks_mined_today += 1
                            self.total_rocks_mined_all_time += 1
                            if len(miner_cands) == 0:
                                continue
                            mx_r = 0.5 * (ob.x1 + ob.x2)
                            my_r = 0.5 * (ob.y1 + ob.y2)
                            dx_m = soa.x[miner_cands] - mx_r
                            dy_m = soa.y[miner_cands] - my_r
                            best_mi = int(miner_cands[int(np.argmin(dx_m * dx_m + dy_m * dy_m))])
                            miner_blob = living_blobs[best_mi]
                            if ob.gate_kind == "nest" and int(getattr(ob, "creator_id", 0)) == int(miner_blob.id):
                                self._step_voluntary_e[best_mi] = np.float32(0.0)
                            miner_blob.rocks_mined += 1
                            self.telemetry.on_rock_mined(
                                miner_blob,
                                0.0,
                                gate_kind=ob.gate_kind,
                                vein_depleted=True,
                                day=self.day_number,
                                tick=self.tick_count,
                            )
                if broken_ids:
                    self.obstacles = [ob for ob in self.obstacles if id(ob) not in broken_ids]
                    topo_dirty = True
            else:
                for r_i, ob in enumerate(self._rock_objs):
                    ob.hp = float(self._rock_hp_buf[r_i])
                self._obstacles_dict_cache = None

        if topo_dirty:
            self._rebuild_obstacle_arrays()
        elif new_nests:
            self._append_rocks_to_obstacle_arrays(new_nests)

        # 8c. Food Stashing (compact candidate list from kernel — zero np.flatnonzero!)
        if stash_cnt > 0:
            stash_amt = 0.28
            w_lim = float(cfg.width) - 12.0
            h_lim = float(cfg.height) - 12.0
            stash_arr = self._ix_stash_cands
            stashed_any = False
            for ks in range(stash_cnt):
                si = int(stash_arr[ks])
                old_surp = float(soa.surplus_food[si])
                if old_surp < stash_amt:
                    continue
                hd = float(soa.heading[si])
                r_off = float(soa.body_radius[si]) + 8.0
                sx_raw = float(soa.x[si]) - math.cos(hd) * r_off
                sy_raw = float(soa.y[si]) - math.sin(hd) * r_off
                sx = 12.0 if sx_raw < 12.0 else (w_lim if sx_raw > w_lim else sx_raw)
                sy = 12.0 if sy_raw < 12.0 else (h_lim if sy_raw > h_lim else sy_raw)
                if self._point_hits_rock(sx, sy, pad=6.0):
                    continue
                soa.surplus_food[si] = max(0.0, old_surp - stash_amt)
                stashed_e = old_surp - float(soa.surplus_food[si])
                if stashed_e <= 0.0:
                    continue
                # Optional small proportional mineral transfer from surplus/body mineral
                stashed_m = 0.0
                if cfg.stoichiometry_enabled and float(soa.mineral[si]) > 0.15:
                    m_req = min(0.05, 0.10 * float(soa.mineral[si]))
                    old_m = float(soa.mineral[si])
                    soa.mineral[si] = old_m - m_req
                    stashed_m = old_m - float(soa.mineral[si])
                self.food_soa.add_food(
                    x=sx,
                    y=sy,
                    energy=stashed_e,
                    mineral=stashed_m,
                    kind_code=FOOD_KIND_STASH,
                    golden=False,
                    max_energy=stashed_e,
                    age=0,
                    on_soil_tile=False,
                    creator_id=int(soa.id[si]),
                )
                soa.env_cooldown[si] = 45
                self._step_voluntary_e[si] += np.float32(stashed_e * ENERGY_PER_FOOD)
                living_blobs[si].foods_stashed += 1
                self.stashes_today += 1
                self.total_stashes_all_time += 1
                self.telemetry.on_food_stashed(living_blobs[si], stashed_e)
                stashed_any = True
            if stashed_any:
                self.food_version += 1
                self.recent_eaten_indices.clear()
                self._food_dirty = True

        # 8d. Pillar 7 Aggregative Adhesion (single batched Numba call!) & Colony/Epigenetic Update
        if cfg.multicellular_enabled:
            if adh_cnt > 0:
                use_adh_csr = bool(not legacy and len(self._b_csr_offsets) > 1 and self._step_grid_w > 0 and self._step_grid_h > 0)
                if use_adh_csr:
                    formed = mc.try_aggregative_bonds_batch(
                        n,
                        self._ix_adhesion_cmd,
                        min_p_idxs,
                        min_p_dists,
                        soa.body_radius,
                        actions_batch[:n, 14],
                        cand_indices=self._ix_adhesion_cands,
                        n_cands=adh_cnt,
                        x=soa.x,
                        y=soa.y,
                        csr_offsets=self._b_csr_offsets,
                        csr_idx=self._b_csr_idx,
                        inv_cell=INV_SPATIAL_CELL,
                        grid_w=self._step_grid_w,
                        grid_h=self._step_grid_h,
                    )
                else:
                    formed = mc.try_aggregative_bonds_batch(
                        n,
                        self._ix_adhesion_cmd,
                        min_p_idxs,
                        min_p_dists,
                        soa.body_radius,
                        actions_batch[:n, 14],
                        cand_indices=self._ix_adhesion_cands,
                        n_cands=adh_cnt,
                    )
                if formed > 0:
                    self._multicell_dirty = True
                    dc["bonds_formed_today"] = dc.get("bonds_formed_today", 0) + int(formed)
            if self._multicell_dirty or (not self._in_step_once and mc.active_bond_count > 0 and self.tick_count % 4 == 0):
                mc.update_colonies_and_epigenetics(n, epigenetic_mat=soa.epigenetic_mat)
                self._multicell_dirty = False

        # 8e. Pillar 4 Pathogen Dynamics (zero-alloc tuple fast path) & Contact Transmission
        if run_ambient_subsystems and cfg.pathogens_enabled and self.pathogens is not None:
            # Exclude predation-killed corpses (still awaiting Step 10 _kill_blob) from active host immunity/shedding
            alive_eff = (
                (soa.alive[:n] & (~self._blob_killed_by_pred[:n]))
                if (carc_cnt > 0 or bite_cnt > 0)
                else soa.alive
            )
            diss_p, _cleared_p, _symb_p, _env_tx_p, _act_spores_p = self.pathogens.step_tick_fast(
                n, 1, ts_v,
                alive_eff, soa.x, soa.y, soa.energy, soa.mineral,
                soa.imm_invest, soa.mhc_1, soa.mhc_2, soa.imm_mem, soa.imm_mem_w,
                soa.infection_strain, soa.infection_load, soa.infection_energy, soa.infection_mineral,
                soa.symbiont_strain, soa.symbiont_strength,
                s_det, s_morg,
                rng=self.rng,
                run_env_transmission=True,
                blob_symb_trait=soa.symbiont_trait,
            )
            if diss_p > 0.0:
                self._record_dissipation(diss_p, category="metabolic")
            if contact_cnt > 0:
                n_tx, _n_mut = self.pathogens.apply_contact_transmission(
                    self._ix_contact_src[:contact_cnt],
                    self._ix_contact_dst[:contact_cnt],
                    self._ix_contact_bonded[:contact_cnt],
                    alive_eff, soa.armor, soa.mhc_1, soa.mhc_2, soa.imm_mem, soa.imm_mem_w,
                    soa.infection_strain, soa.infection_load, soa.infection_energy, soa.infection_mineral,
                    self.rng, current_tick=self.tick_count, n_blobs=n,
                )
                # Pillar 7 viral transduction HGT on successful pathogen contact transmission
                if n_tx > 0 and not legacy and float(cfg.hgt_max_prob) > 0.0:
                    max_p_hgt = float(cfg.hgt_max_prob)
                    for k_tx in range(contact_cnt):
                        src_i = int(self._ix_contact_src[k_tx])
                        dst_i = int(self._ix_contact_dst[k_tx])
                        if 0 <= src_i < n and 0 <= dst_i < n and src_i != dst_i and soa.infection_strain[dst_i] >= 0:
                            mod_id = apply_hgt_module(
                                dst_idx=dst_i,
                                p_hgt=float(soa.hgt_prob[dst_i]),
                                detox_vec=soa.detox_vec,
                                mhc_a=soa.mhc_1,
                                mhc_b=soa.mhc_2,
                                enz_flora=soa.enz_flora,
                                enz_carrion=soa.enz_carrion,
                                enz_fungus=soa.enz_fungus,
                                src_idx=src_i,
                                source_kind=HGT_SOURCE_PATHOGEN,
                                rng=self.rng,
                                max_hgt_prob=max_p_hgt,
                            )
                            if mod_id > 0:
                                soa.sync_to_blob(living_blobs[dst_i], dst_i)
                                self.telemetry.on_hgt_event(
                                    self.day_number,
                                    self.tick_count,
                                    _HGT_MODULE_NAMES.get(mod_id, "module"),
                                    HGT_SOURCE_PATHOGEN,
                                )

        # 8f. Pillar 7 Horizontal Gene Transfer (HGT) on non-kin trophallaxis pairs
        if hgt_cnt > 0 and float(cfg.hgt_max_prob) > 0.0:
            max_p_hgt = float(cfg.hgt_max_prob)
            for k in range(hgt_cnt):
                src_i = int(self._ix_hgt_src[k])
                dst_i = int(self._ix_hgt_dst[k])
                if 0 <= src_i < n and 0 <= dst_i < n and src_i != dst_i:
                    mod_id = apply_hgt_module(
                        dst_idx=dst_i,
                        p_hgt=float(soa.hgt_prob[dst_i]),
                        detox_vec=soa.detox_vec,
                        mhc_a=soa.mhc_1,
                        mhc_b=soa.mhc_2,
                        enz_flora=soa.enz_flora,
                        enz_carrion=soa.enz_carrion,
                        enz_fungus=soa.enz_fungus,
                        src_idx=src_i,
                        source_kind=HGT_SOURCE_TROPHALLAXIS,
                        rng=self.rng,
                        max_hgt_prob=max_p_hgt,
                    )
                    if mod_id > 0:
                        soa.sync_to_blob(living_blobs[dst_i], dst_i)
                        self.telemetry.on_hgt_event(
                            self.day_number,
                            self.tick_count,
                            _HGT_MODULE_NAMES.get(mod_id, "module"),
                            HGT_SOURCE_TROPHALLAXIS,
                        )

        # 8g. Pillar 6 Observational Social Imitation (12-tick stride, non-Lamarckian somatic update!)
        if (
            run_ambient_subsystems
            and cfg.social_learning_enabled
            and self.prefs.learning_rate > 0.0
            and (self._substep_count % max(1, int(cfg.social_imitation_stride)) == 0)
        ):
            self._step_social_imitation(n, brains, actions_batch, min_p_idxs, min_p_dists)

    def _step_social_imitation(
        self,
        n: int,
        brains: List[BlobBrain],
        actions_batch: np.ndarray,
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
    ) -> None:
        if n <= 1:
            return
        soa = self.blob_soa
        cfg = self.world_cfg
        stride = float(max(1, int(cfg.social_imitation_stride)))
        total_im_diss, n_learners = self._brain_pool.step_social_imitation_soa(
            n,
            brains,
            soa.energy,
            soa.imitate_propensity,
            soa.copy_bias,
            soa.is_torpor,
            soa.life_stage,
            actions_batch,
            min_p_idxs,
            min_p_dists,
            base_lr=float(self.prefs.learning_rate),
            stride=stride,
            cost_coeff=float(cfg.social_imitation_cost_coeff),
            elder_prestige_mult=float(cfg.elder_prestige_mult),
            juvenile_social_mult=float(cfg.juvenile_social_mult),
            pool_epoch=self._pool_epoch,
        )
        if total_im_diss > 0.0:
            self._record_dissipation(total_im_diss, category="metabolic")
        if n_learners > 0:
            self._brain_stats_dirty = True

    # ------------------------------------------------------------------ Step 9: Plasticity & Interoceptive RPE
    def _step_plasticity_and_rpe(
        self,
        n: int,
        brains: List[BlobBrain],
        actions_batch: np.ndarray,
        obs_batch: np.ndarray,
        food_vecs: Optional[np.ndarray],
        peer_vecs: Optional[np.ndarray],
        min_p_idxs: np.ndarray,
        legacy: bool,
    ) -> None:
        soa = self.blob_soa
        cfg = self.world_cfg

        # Inject any Step-10 mating RL bonuses carried over from the previous tick
        if self._pending_mating_rl:
            for bid_m, bonus_m in self._pending_mating_rl.items():
                slot_m = soa.index_of_id(bid_m)
                if 0 <= slot_m < n:
                    self._step_kin_bonus[slot_m] += np.float32(bonus_m)
            self._pending_mating_rl.clear()

        if not legacy:
            # Compiled single-pass Step-9: exact interoceptive RPE + ABCD M_eff + online RL + fused PG/ABCD flush!
            lr_val = float(self.prefs.learning_rate)
            self._brain_pool.step_rpe_abcd_and_rl(
                n,
                brains,
                soa.energy,
                soa.max_energy,
                soa.mineral,
                soa.mineral_cap,
                soa.food_today,
                soa.surplus_food,
                soa.hit_rock,
                soa.disgust_pain,
                soa.drive_energy,
                soa.drive_pain,
                soa.plasticity_lr,
                soa.life_stage,
                soa.last_reward,
                soa.cumulative_reward,
                self._tick_start_energy,
                self._tick_start_mineral,
                self._tick_start_food,
                self._step_voluntary_e,
                self._step_kin_bonus,
                actions_batch,
                energy_per_food=float(ENERGY_PER_FOOD),
                stoich_enabled=bool(cfg.stoichiometry_enabled),
                learning_rate=lr_val,
                abcd_enabled=bool(self.net_cfg.abcd_plasticity),
                rl_enabled=(lr_val > 0.0),
                baldwin_plasticity=bool(self.net_cfg.baldwin_plasticity),
                mod_gain=float(self.net_cfg.abcd_modulator_gain),
                rpe_gain=float(self.net_cfg.abcd_rpe_gain),
                abcd_flush_stride=int(cfg.abcd_flush_stride),
                juvenile_plasticity_mult=float(cfg.juvenile_plasticity_mult),
                elder_plasticity_mult=float(cfg.elder_plasticity_mult),
                abcd_flush_decay=float(self.net_cfg.abcd_flush_decay),
                abcd_weight_cap=float(self.net_cfg.abcd_weight_cap),
                pool_epoch=self._pool_epoch,
                drive_social=soa.drive_social,
            )
            if lr_val > 0.0 or self.net_cfg.abcd_plasticity:
                self._brain_stats_dirty = True
            return

        # ---- Legacy v4 dense shaping RL branch (only when `legacy_guild_scaffolding=True`) ----
        max_e = np.maximum(1.0, soa.max_energy[:n])
        cur_food = soa.food_today[:n] + soa.surplus_food[:n]
        stomach_delta_e = (cur_food - self._tick_start_food[:n]) * ENERGY_PER_FOOD
        de_raw = (
            (soa.energy[:n] - self._tick_start_energy[:n])
            + stomach_delta_e
            + self._step_voluntary_e[:n].astype(np.float64)
        )
        delta_e = (de_raw / max_e).astype(np.float32)
        pain = np.where(soa.hit_rock[:n] > 0, np.float32(0.08), np.float32(0.0)) + soa.disgust_pain[:n]

        prox = food_vecs[:, 2] if food_vecs is not None else np.zeros(n, dtype=np.float32)
        food_fwd = obs_batch[:n, 0] if obs_batch.shape[1] > 0 else np.zeros(n, dtype=np.float32)
        prev_p = soa.prev_food_prox[:n]
        approach_raw = np.where(prev_p >= np.float32(0.0), prox - prev_p, np.float32(0.0))
        prev_p[:] = prox
        jaw_open = (
            (actions_batch[:n, 10] > np.float32(-0.35))
            if actions_batch.shape[1] > 10
            else np.ones(n, dtype=np.bool_)
        )
        edible_mask = (self._step_food_dig[:n] >= np.float32(0.24)) & (prox > np.float32(0.02)) & jaw_open
        shaping_scale = (
            1.0 if self.day_number <= 15
            else max(0.25, 1.0 - 0.75 * ((float(self.day_number) - 15.0) / 75.0))
        )
        fwd_drive = np.maximum(np.float32(0.0), food_fwd) * soa.speed_norm[:n] * prox * np.float32(0.085)
        approach_term = np.clip(approach_raw, np.float32(-0.15), np.float32(0.15)) + fwd_drive
        approach_shaping = np.where(
            edible_mask & (soa.drive_energy[:n] > np.float32(0.0)),
            approach_term * np.float32(shaping_scale),
            np.float32(0.0),
        ).astype(np.float32)

        kin_ch = obs_batch[:n, 7]
        p_prox = peer_vecs[:, 2] if peer_vecs is not None else np.zeros(n, dtype=np.float32)
        p_fwd = obs_batch[:n, 3] if obs_batch.shape[1] > 3 else np.zeros(n, dtype=np.float32)
        not_starving = (soa.energy[:n] > 28.0).astype(np.float32)
        social_term = (
            np.float32(0.0004) * soa.drive_social[:n] * p_prox
            * np.maximum(np.float32(0.0), kin_ch - np.float32(0.15)) * not_starving
            + self._step_kin_bonus[:n]
        )
        pursuit_mask = (
            (soa.enz_carrion[:n] >= np.float32(0.40))
            & (p_prox > np.float32(0.02))
            & (kin_ch < np.float32(0.30))
            & (soa.drive_energy[:n] > np.float32(0.0))
        )
        pursuit_shaping = np.where(
            pursuit_mask,
            p_fwd * soa.speed_norm[:n] * p_prox * np.float32(0.11) * np.float32(shaping_scale),
            np.float32(0.0),
        ).astype(np.float32)
        base_intrinsic = (
            soa.drive_energy[:n] * delta_e - soa.drive_pain[:n] * pain + social_term + approach_shaping + pursuit_shaping
        ).astype(np.float32)
        soa.last_reward[:n] = base_intrinsic
        soa.cumulative_reward[:n] += base_intrinsic
        if self.prefs.learning_rate > 0.0:
            step_rewards = (base_intrinsic * np.float32(2.5)).astype(np.float32)
            somatic_gain = np.float32(4.5) if self.net_cfg.baldwin_plasticity else np.float32(1.0)
            eff_lrs = (soa.plasticity_lr[:n] * somatic_gain).astype(np.float32)
            self._brain_pool.apply_online_learning_batch(
                brains, step_rewards, float(self.prefs.learning_rate), lr_scales=eff_lrs, pool_epoch=self._pool_epoch
            )
            self._brain_stats_dirty = True

    # ------------------------------------------------------------------ Legacy Micro-Interaction API (Tests + Legacy Mode)
    def _scaled_cooldown(self, base_ticks: int, min_ticks: int = 1) -> int:
        cd_scale = min(1.0, max(60.0, float(self.world_cfg.ticks_per_day)) / 420.0)
        return max(min_ticks, round(float(base_ticks) * cd_scale))

    def _process_foraging(
        self,
        alive_blobs: List[Blob],
        dt_scale: float,
        actions_batch: Optional[np.ndarray] = None,
    ) -> None:
        """Backward-compatible foraging processor (used in legacy mode and direct unit tests)."""
        n_foods = self.food_soa.count
        n_alive = len(alive_blobs)
        if n_foods == 0 or n_alive == 0:
            return
        if self._kin_static_dirty or self.blob_soa.count != n_alive:
            self._sync_static_blob_kin_arrays(alive_blobs)
        self._sync_food_arrays()
        soa = self.blob_soa
        self._step_grid_w = max(1, int(self.world_cfg.width * INV_SPATIAL_CELL) + 2)
        self._step_grid_h = max(1, int(self.world_cfg.height * INV_SPATIAL_CELL) + 2)
        b_head, b_next = self._run_linked_grid(
            soa.x[:n_alive], soa.y[:n_alive], INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
            "_blob_grid_head", "_blob_grid_next",
        )
        acts = actions_batch if actions_batch is not None else np.zeros((n_alive, OUTPUT_DIM), dtype=np.float32)
        self._step_foraging_v5(
            n_alive, acts, b_head, b_next, max(0.5, float(self.world_cfg.reproduction_food_need))
        )
        # Mirror non-descriptor foraging fields back onto Blob views for direct callers/tests
        for i in range(min(n_alive, soa.count)):
            b = alive_blobs[i]
            b.memory_x = float(soa.memory_x[i])
            b.memory_y = float(soa.memory_y[i])
            b.memory_strength = float(soa.memory_strength[i])
            b.food_eaten_lifetime = float(self._blob_food_eaten_life[i])

    def _process_rock_mining(self, *args: Any) -> None:
        """Direct rock-mining helper supporting both legacy 5-arg and 3-arg call signatures.

        - Legacy 5-arg: `(miner_idxs, living_blobs, act_mine_1d, kin_energies, dt_scale)`
        - 3-arg: `(living_blobs, actions_batch, dt_scale)`
        """
        if len(args) == 5:
            miner_idxs_in, living_blobs, act_mine_in, kin_energies_in, dt_scale = args
            act_mine_arr = np.asarray(act_mine_in, dtype=np.float32)
            explicit_miners = np.asarray(miner_idxs_in, dtype=np.int32).ravel()
            kin_energies_arg: Optional[np.ndarray] = kin_energies_in
        elif len(args) == 3:
            living_blobs, actions_batch, dt_scale = args
            act_mine_arr = np.asarray(actions_batch[:, 7], dtype=np.float32)
            explicit_miners = None
            kin_energies_arg = None
        else:
            raise TypeError(
                f"_process_rock_mining expects 3 or 5 positional arguments, got {len(args)}"
            )

        n = len(living_blobs)
        if n == 0 or len(self._rock_objs) == 0:
            return
        if self._kin_static_dirty or self.blob_soa.count != n:
            self._sync_static_blob_kin_arrays(living_blobs)
        soa = self.blob_soa
        if kin_energies_arg is not None and kin_energies_arg is not soa.energy:
            soa.energy[:n] = np.asarray(kin_energies_arg[:n], dtype=np.float64)

        # Sync any test-mutated rock hp/energy/mineral into rock buffers
        for r_i, ob in enumerate(self._rock_objs):
            self._rock_hp_buf[r_i] = float(ob.hp)
            self._rock_e_buf[r_i] = float(getattr(ob, "stored_energy", 0.0))
            self._rock_m_buf[r_i] = float(getattr(ob, "mineral_store", 0.0))

        soil = self.soil
        if explicit_miners is not None:
            miner_idxs = explicit_miners[
                (explicit_miners >= 0) & (explicit_miners < n)
            ]
        else:
            miner_idxs = np.flatnonzero((act_mine_arr[:n] > np.float32(0.35)) & (soa.energy[:n] > 10.0)).astype(
                np.int32
            )
        if len(miner_idxs) == 0:
            return
        use_csr = bool(self._rock_gw > 0 and self._rock_gh > 0 and len(self._rock_offsets) > 1)
        hits = find_nearest_mineable_rocks_csr_numba(
            miner_idxs.astype(np.int32),
            soa.x[:n], soa.y[:n], soa.body_radius[:n],
            self._rock_x1, self._rock_y1, self._rock_dx, self._rock_dy,
            self._rock_inv_len_sq, self._rock_r,
            self._rock_offsets, self._rock_indices, self._rock_inv_cell, self._rock_gw, self._rock_gh,
            use_csr,
        )
        broken_ids = set()
        for k, m_raw in enumerate(miner_idxs):
            r_idx = int(hits[k])
            if r_idx < 0 or r_idx >= len(self._rock_objs):
                continue
            mi = int(m_raw)
            ob = self._rock_objs[r_idx]
            if ob.hp <= 0.0:
                continue
            act_m = float(act_mine_arr[mi])
            old_e = float(soa.energy[mi])
            cost = min(old_e, 0.45 * act_m * float(dt_scale))
            soa.energy[mi] = old_e - cost
            act_cost = old_e - float(soa.energy[mi])
            if act_cost > 0.0:
                self._record_dissipation(act_cost, category="metabolic")
                self._step_voluntary_e[mi] += np.float32(act_cost)
            dmg = (12.0 + 6.0 * living_blobs[mi].combat_power) * act_m * float(dt_scale)
            ob.hp = max(0.0, float(ob.hp) - dmg)
            self._rock_hp_buf[r_idx] = ob.hp
            if ob.hp <= 0.0:
                broken_ids.add(id(ob))
                st_e = max(0.0, float(ob.stored_energy))
                ob.stored_energy = 0.0
                self._rock_e_buf[r_idx] = 0.0
                mid_x = 0.5 * (ob.x1 + ob.x2)
                mid_y = 0.5 * (ob.y1 + ob.y2)
                if st_e > 0.0:
                    is_self_nest = (
                        ob.gate_kind == "nest"
                        and int(getattr(ob, "creator_id", 0)) == int(living_blobs[mi].id)
                    )
                    if is_self_nest:
                        act_gain = 0.0
                        self._step_voluntary_e[mi] = np.float32(0.0)
                    else:
                        ef_m = float(soa.enz_fungus[mi])
                        ashare = min(0.55, 0.20 + 0.35 * ef_m)
                        cur_e = float(soa.energy[mi])
                        room = max(0.0, float(soa.max_energy[mi]) - cur_e)
                        gain = min(room, st_e * ashare)
                        soa.energy[mi] = cur_e + gain
                        act_gain = float(soa.energy[mi]) - cur_e
                    rem = st_e - act_gain
                    if rem > 0.0:
                        if soil is not None:
                            rec = 0.85 * rem
                            soil.deposit_nutrients(mid_x, mid_y, rec / ENERGY_PER_FOOD)
                            self._record_dissipation(rem - rec, category="metabolic")
                        else:
                            self._record_dissipation(rem, category="metabolic")
                st_m = max(0.0, float(getattr(ob, "mineral_store", 0.0)))
                ob.mineral_store = 0.0
                self._rock_m_buf[r_idx] = 0.0
                if st_m > 0.0:
                    cur_m = float(soa.mineral[mi])
                    room_m = max(0.0, float(soa.mineral_cap[mi]) - cur_m)
                    gain_m = min(room_m, st_m * 0.45)
                    soa.mineral[mi] = cur_m + gain_m
                    rem_m = st_m - (float(soa.mineral[mi]) - cur_m)
                    if rem_m > 0.0:
                        if soil is not None:
                            soil.deposit_mineral_inorg(mid_x, mid_y, rem_m)
                        else:
                            soa.mineral[mi] += rem_m
                living_blobs[mi].rocks_mined += 1
                self.rocks_mined_today += 1
                self.total_rocks_mined_all_time += 1
                self.telemetry.on_rock_mined(
                    living_blobs[mi], st_e, gate_kind=ob.gate_kind,
                    vein_depleted=True, day=self.day_number, tick=self.tick_count,
                )
        if kin_energies_arg is not None and kin_energies_arg is not soa.energy:
            kin_energies_arg[:n] = soa.energy[:n]
        if broken_ids:
            self.obstacles = [ob for ob in self.obstacles if id(ob) not in broken_ids]
            self._rebuild_obstacle_arrays()

    def _process_emergent_interactions(
        self,
        living_blobs: List[Blob],
        actions_batch: np.ndarray,
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
        dt_scale: float,
    ) -> None:
        """Backward-compatible interaction entrypoint (used by legacy mode & micro-audit tests)."""
        n = len(living_blobs)
        if n == 0:
            return
        if self._kin_static_dirty or self.blob_soa.count != n:
            self._sync_static_blob_kin_arrays(living_blobs)
        # Sync any test-mutated rock hp/energy/mineral into buffers before fused kernel!
        for r_i, ob in enumerate(self._rock_objs):
            self._rock_hp_buf[r_i] = float(ob.hp)
            self._rock_e_buf[r_i] = float(getattr(ob, "stored_energy", 0.0))
            self._rock_m_buf[r_i] = float(getattr(ob, "mineral_store", 0.0))
        self._step_interactions_v5(
            living_blobs,
            n,
            actions_batch,
            min_p_idxs,
            min_p_dists,
            self._living_brains,
            run_ambient_subsystems=False,
        )

    # ------------------------------------------------------------------ Step 10: Reproduction & Death
    def _is_mate_eligible(
        self,
        parent: Blob,
        cand: Blob,
        c_i: int,
        cand_idx: int,
        kin_min: float,
        has_mate_gate: bool,
        actions_batch: Optional[np.ndarray],
    ) -> bool:
        if has_mate_gate and actions_batch is not None and c_i < len(actions_batch) and cand_idx < len(actions_batch):
            m_th = -0.58 if self.world_cfg.legacy_guild_scaffolding else float(self.world_cfg.mate_output_threshold)
            if float(actions_batch[c_i, 11]) < m_th or float(actions_batch[cand_idx, 11]) < m_th:
                return False
            bite_cap_i = 0.92 if float(parent.genes.enz_carrion) >= 0.40 else 0.68
            bite_cap_j = 0.92 if float(cand.genes.enz_carrion) >= 0.40 else 0.68
            if float(actions_batch[c_i, 4]) > bite_cap_i or float(actions_batch[cand_idx, 4]) > bite_cap_j:
                return False
        if not cand.alive or float(cand.energy) <= 20.0:
            return False
        return parent.genes.kinship_with(cand.genes) >= kin_min

    def _find_sexual_partner(
        self,
        parent: Blob,
        c_i: int,
        living_blobs: List[Blob],
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
        kin_min: float,
        has_mate_gate: bool,
        actions_batch: Optional[np.ndarray],
        xs_arr: Optional[np.ndarray] = None,
        ys_arr: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[Blob], int]:
        n_living = len(living_blobs)
        if has_mate_gate and actions_batch is not None and c_i < len(actions_batch):
            m_th = -0.58 if self.world_cfg.legacy_guild_scaffolding else float(self.world_cfg.mate_output_threshold)
            bite_cap_i = 0.92 if float(parent.genes.enz_carrion) >= 0.40 else 0.68
            if float(actions_batch[c_i, 11]) < m_th or float(actions_batch[c_i, 4]) > bite_cap_i:
                return None, -1
        base_rad = 260.0 if n_living >= 45 else (225.0 if n_living >= 5 else 165.0)
        mate_rad = 360.0 if float(parent.genes.enz_carrion) >= 0.45 else base_rad
        first_idx = int(min_p_idxs[c_i]) if len(min_p_idxs) > c_i else -1
        if 0 <= first_idx < n_living and first_idx != c_i:
            cand = living_blobs[first_idx]
            if self._is_mate_eligible(parent, cand, c_i, first_idx, kin_min, has_mate_gate, actions_batch):
                return cand, first_idx
        if xs_arr is None or ys_arr is None:
            xs_arr = self.blob_soa.x[:n_living]
            ys_arr = self.blob_soa.y[:n_living]
        dx = xs_arr - xs_arr[c_i]
        dy = ys_arr - ys_arr[c_i]
        d2 = dx * dx + dy * dy
        near = np.flatnonzero(d2 <= mate_rad * mate_rad)
        if len(near) <= 1:
            return None, -1
        for o_i in np.argsort(d2[near]):
            cand_idx = int(near[o_i])
            if cand_idx == c_i or cand_idx == first_idx:
                continue
            cand = living_blobs[cand_idx]
            if self._is_mate_eligible(parent, cand, c_i, cand_idx, kin_min, has_mate_gate, actions_batch):
                return cand, cand_idx
        return None, -1

    def _apply_parent_food_for_birth(
        self,
        parent: Blob,
        food_cost_frac: float,
        shift_target: float,
        repro_target: float,
        child: Blob,
        child_food_frac: float,
    ) -> None:
        old_parent_food = float(parent.total_food)
        food_cost = min(float(parent.food_today), repro_target * food_cost_frac)
        parent.food_today = max(0.0, float(parent.food_today) - food_cost)
        if parent.surplus_food > 0.0 and parent.food_today < shift_target:
            shift = min(float(parent.surplus_food), shift_target - float(parent.food_today))
            parent.surplus_food = max(0.0, float(parent.surplus_food) - shift)
            parent.food_today = float(parent.food_today) + shift
        actual_food_deducted = max(0.0, old_parent_food - float(parent.total_food))
        child.food_today = min(
            float(self.world_cfg.survival_food_need) * child_food_frac,
            actual_food_deducted,
            float(child.max_food_capacity),
        )
        rem_food = max(0.0, actual_food_deducted - float(child.food_today))
        if rem_food > 0.0:
            if self.soil is not None:
                self.soil.deposit_detritus(parent.x, parent.y, rem_food)
            else:
                self._record_dissipation(rem_food * ENERGY_PER_FOOD, category="metabolic")

    def _process_reproduction(
        self,
        living_blobs: List[Blob],
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
        repro_target: float,
        actions_batch: Optional[np.ndarray] = None,
    ) -> List[Blob]:
        """Backward-compatible reproduction entrypoint for tests."""
        n = len(living_blobs)
        if n == 0:
            return []
        if self._kin_static_dirty or self.blob_soa.count != n:
            self._sync_static_blob_kin_arrays(living_blobs)
        self._step_grid_w = max(1, int(self.world_cfg.width * INV_SPATIAL_CELL) + 2)
        self._step_grid_h = max(1, int(self.world_cfg.height * INV_SPATIAL_CELL) + 2)
        b_head, b_next = self._run_linked_grid(
            self.blob_soa.x[:n], self.blob_soa.y[:n], INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
            "_blob_grid_head", "_blob_grid_next",
        )
        babies, _ = self._process_reproduction_v5(
            living_blobs, min_p_idxs, min_p_dists, repro_target, actions_batch, b_head, b_next
        )
        return babies

    def _process_reproduction_v5(
        self,
        living_blobs: List[Blob],
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
        repro_target: float,
        actions_batch: Optional[np.ndarray],
        b_head: np.ndarray,
        b_next: np.ndarray,
        *,
        precomputed_cands: Optional[np.ndarray] = None,
        use_b_csr: bool = False,
    ) -> Tuple[List[Blob], List[Tuple[int, int, float, float, float]]]:
        n = len(living_blobs)
        cfg = self.world_cfg
        legacy = bool(cfg.legacy_guild_scaffolding)
        pop_cap = cfg.population_cap
        if n == 0 or len(self.blobs) >= pop_cap:
            return [], []
        if n >= 45 and 0 < self.tick_count < 8 and int(cfg.daily_food_spawn) > 0:
            return [], []

        soa = self.blob_soa
        energies = soa.energy[:n]
        max_energies = soa.max_energy[:n]

        if precomputed_cands is not None:
            cand_indices = precomputed_cands
            if len(cand_indices) == 0:
                return [], []
        else:
            rcooldowns = soa.repro_cooldown[:n]
            foods_today = soa.food_today[:n]
            size_factors = np.maximum(np.float32(0.84), soa.size[:n])
            eff_repro_arr = np.float32(repro_target) * size_factors
            e_req_arr = np.maximum(np.float32(52.0), np.float32(0.60) * max_energies)
            f_req_arr = eff_repro_arr * np.float32(0.55)

            repro_mask = (rcooldowns == 0) & (energies >= e_req_arr) & (foods_today >= f_req_arr)
            if not legacy:
                repro_mask &= (~soa.is_torpor[:n]) & (soa.life_stage[:n] >= LIFE_STAGE_ADULT)
                if cfg.stoichiometry_enabled:
                    repro_mask &= soa.mineral[:n] >= 0.08
            cand_indices = np.flatnonzero(repro_mask).astype(np.int32)
            if len(cand_indices) == 0:
                return [], []

        max_births = int(cfg.max_births_per_tick)
        if max_births > 0 and len(cand_indices) > max_births:
            cand_indices = cand_indices[np.argsort(-energies[cand_indices])[:max_births]]
        rem_slots = pop_cap - len(self.blobs)
        if len(cand_indices) > rem_slots:
            cand_indices = cand_indices[:rem_slots]

        kin_min = float(cfg.speciation_kinship_min)
        has_mate_gate = actions_batch is not None and actions_batch.shape[1] > 11 and len(actions_batch) >= n
        mate_thresh = -0.58 if legacy else float(cfg.mate_output_threshold)

        batch_partner_idxs: Optional[np.ndarray] = None
        if n > 1:
            act_bite = actions_batch[:n, 4] if has_mate_gate else np.zeros(n, dtype=np.float32)
            act_mate = actions_batch[:n, 11] if has_mate_gate else np.ones(n, dtype=np.float32)
            batch_partner_idxs = fused_mate_scan_numba(
                cand_indices if cand_indices.dtype == np.int32 else cand_indices.astype(np.int32),
                soa.x[:n], soa.y[:n], soa.energy[:n], soa.mineral[:n],
                soa.hue[:n], soa.speed[:n], soa.sense[:n], soa.size[:n],
                soa.enz_flora[:n], soa.enz_carrion[:n], soa.enz_fungus[:n],
                soa.mhc_1[:n] if not legacy else None,
                soa.mhc_2[:n] if not legacy else None,
                soa.infection_load[:n], soa.is_torpor[:n], soa.life_stage[:n],
                act_bite, act_mate,
                b_head, b_next, INV_SPATIAL_CELL, self._step_grid_w, self._step_grid_h,
                kin_min=kin_min,
                mate_thresh=mate_thresh,
                has_mate_gate=has_mate_gate,
                min_partner_energy=20.0,
                min_partner_mineral=0.04 if (not legacy and cfg.stoichiometry_enabled) else 0.0,
                lock_juveniles=not legacy,
                out_buf=self._mate_out_buf,
                b_csr_offsets=self._b_csr_offsets if use_b_csr else None,
                b_csr_idx=self._b_csr_idx if use_b_csr else None,
                b_csr_x=self._b_csr_x if use_b_csr else None,
                b_csr_y=self._b_csr_y if use_b_csr else None,
            )

        babies: List[Blob] = []
        clonal_bonds: List[Tuple[int, int, float, float, float]] = []
        w_w = float(cfg.width)
        w_h = float(cfg.height)
        cd_cfg = max(0, int(cfg.repro_cooldown_ticks))
        sexual_cd = max(cd_cfg, self._scaled_cooldown(8, 3)) if n >= 30 else cd_cfg
        soil = self.soil
        clim = self.climate
        mc = self.multicell
        legacy_guild_counts: Dict[str, int] = {}
        if legacy and n >= 20:
            for b_g in living_blobs[:n]:
                gn = b_g.genes.guild_name()
                legacy_guild_counts[gn] = legacy_guild_counts.get(gn, 0) + 1

        mated_this_tick: set[int] = set()
        rt32 = np.float32(repro_target)
        for k_cand, c_i_raw in enumerate(cand_indices):
            c_i = int(c_i_raw)
            if c_i in mated_this_tick:
                continue
            parent = living_blobs[c_i]
            if not parent.alive or int(soa.repro_cooldown[c_i]) > 0:
                continue
            sz_c = np.float32(soa.size[c_i])
            sf_c = sz_c if sz_c >= np.float32(0.84) else np.float32(0.84)
            eff_repro_i = float(rt32 * sf_c)
            epi_repro = (
                float(mc.trait_mult[c_i, 3])
                if (not legacy and cfg.multicellular_enabled and c_i < mc.capacity)
                else 1.0
            )
            if epi_repro < 0.5:
                epi_repro = 0.5
            elif epi_repro > 1.5:
                epi_repro = 1.5
            inv_epi_repro = 1.0 / epi_repro
            base_e_req = max(52.0, float(np.float32(0.60) * np.float32(max_energies[c_i])))
            base_f_req = float((rt32 * sf_c) * np.float32(0.55))
            e_req_i = base_e_req * inv_epi_repro if inv_epi_repro > 1.0 else base_e_req
            f_req_i = base_f_req * inv_epi_repro if inv_epi_repro > 1.0 else base_f_req
            if float(soa.energy[c_i]) < e_req_i or float(soa.food_today[c_i]) < f_req_i:
                continue

            partner: Optional[Blob] = None
            p_idx = -1
            if batch_partner_idxs is not None:
                cand_p_idx = int(batch_partner_idxs[k_cand])
                if (
                    0 <= cand_p_idx < n
                    and cand_p_idx != c_i
                    and cand_p_idx not in mated_this_tick
                    and living_blobs[cand_p_idx].alive
                    and float(soa.energy[cand_p_idx]) > 20.0
                ):
                    partner = living_blobs[cand_p_idx]
                    p_idx = cand_p_idx

            is_rare_pioneer = False
            if partner is None:
                # Clonal budding requires higher energy + food surplus (pure anisogamy, NO rare-pioneer bailout in v5!)
                if not legacy:
                    clonal_e_min = max(base_e_req, max(72.0, 0.84 * float(max_energies[c_i])) * inv_epi_repro)
                    clonal_f_min = max(base_f_req, (eff_repro_i * 0.92) * inv_epi_repro)
                else:
                    if n >= 20 and (float(legacy_guild_counts.get(parent.genes.guild_name(), 0)) / float(n)) < 0.12:
                        is_rare_pioneer = True
                        clonal_e_min = 68.0
                        clonal_f_min = 1.25
                    else:
                        clonal_e_min = max(84.0, 0.955 * float(max_energies[c_i])) if n >= 45 else max(72.0, 0.892 * float(max_energies[c_i]))
                        clonal_f_min = eff_repro_i * (1.32 if n >= 45 else 0.995)
                if float(soa.energy[c_i]) < clonal_e_min or float(soa.food_today[c_i]) < clonal_f_min:
                    continue

            # Dirty-work UV + toxin germline mutation rate + P7 core germ shielding + accumulated germline damage!
            germline_mult = 1.0
            if not legacy:
                uv_loc = 0.0
                if clim is not None and cfg.climate_epochs_enabled and soil is not None:
                    tr = max(0, min(clim.ny - 1, int(float(soa.y[c_i]) / float(soil.tile_size))))
                    tc = max(0, min(clim.nx - 1, int(float(soa.x[c_i]) / float(soil.tile_size))))
                    uv_loc = float(clim.uv_field[tr, tc])
                mut_s = float(self._blob_mutagen_stress[c_i])
                eff_deg = (
                    int(mc.bond_deg[c_i])
                    if (cfg.multicellular_enabled and c_i < mc.capacity and int(mc.colony_size[c_i]) >= 4)
                    else 0
                )
                gdmg_i = float(mc.germline_damage[c_i]) if (cfg.multicellular_enabled and c_i < mc.capacity) else 0.0
                germline_mult = float(
                    dirty_work_mutation_mult_numba(
                        eff_deg,
                        uv_loc,
                        min(2.0, mut_s),
                        gdmg_i,
                        float(cfg.multicellular_core_germ_shield_mult),
                    )
                )

            # Mutate genes first so we can pre-check Liebig mineral availability BEFORE expensive brain crossover!
            is_stressed = bool(float(soa.energy[c_i]) < 0.72 * float(max_energies[c_i]) or int(parent.age_days) >= 15)
            child_genes = parent.genes.mutate(
                rng=self.rng,
                mutation_rate=float(self.prefs.mutation_rate),
                mutation_strength=float(self.prefs.mutation_strength),
                partner=partner.genes if partner is not None else None,
                bounds_scale=float(cfg.gene_bounds_scale),
                parent_stressed=is_stressed,
                germline_mut_mult=germline_mult,
            )

            p_m_avail = max(0.0, float(soa.mineral[c_i]) - 0.03)
            m_m_avail = max(0.0, float(soa.mineral[p_idx]) - 0.03) if (partner is not None and p_idx >= 0) else 0.0
            if not legacy and cfg.stoichiometry_enabled:
                min_m_need = child_genes.birth_mineral_requirement(0, 0)
                if (p_m_avail + m_m_avail) < 0.30 * min_m_need:
                    continue

            # Mutate brain (Ohno dup/del + active Hungarian LSA crossover)
            parent_sig = (
                float(parent.genes.sigma_mut)
                if partner is None
                else (0.65 * float(parent.genes.sigma_mut) + 0.35 * float(partner.genes.sigma_mut))
            )
            sig_raw = parent_sig / 0.05
            sig_scale = 0.25 if sig_raw < 0.25 else (2.2 if sig_raw > 2.2 else sig_raw)
            brain_mut_str = (
                0.0 if self.prefs.mutation_strength <= 0.0 else float(self.prefs.mutation_strength) * sig_scale
            )
            assim = (
                0.06
                if (
                    self.net_cfg.baldwin_plasticity
                    and parent.age_days >= 3
                    and float(soa.cumulative_reward[c_i]) > 0.0
                    and self.prefs.mutation_rate > 0.0
                )
                else 0.0
            )
            if assim > 0.0 and hasattr(self._brain_pool, "sync_single_blob"):
                self._brain_pool.sync_single_blob(parent.brain)
                if partner is not None and p_idx >= 0:
                    self._brain_pool.sync_single_blob(partner.brain)
            child_brain = parent.brain.clone_and_mutate(
                mutation_rate=float(self.prefs.mutation_rate) * germline_mult,
                mutation_strength=brain_mut_str,
                partner=partner.brain if partner is not None else None,
                assimilation_rate=assim,
                structural_mutation=bool(self.net_cfg.complexification and not legacy),
            )
            if not legacy and hasattr(child_brain, "sync_abcd_from_genes"):
                # Keep child brain ABCD parameters synchronized with mutated Genes.abcd_*
                child_brain.sync_abcd_from_genes(child_genes)
            if (
                legacy
                and float(self.prefs.mutation_rate) > 0.0
                and float(self.prefs.mutation_strength) > 0.0
            ):
                c_guild = child_genes.guild_name()
                p_guild = parent.genes.guild_name()
                m_guild = partner.genes.guild_name() if partner is not None else p_guild
                if c_guild != p_guild and c_guild != m_guild:
                    out_b = child_brain.biases[-1]
                    out_ib = child_brain.innate_biases[-1]
                    for ch_uf in (4, 5, 7, 10, 11):
                        if ch_uf < len(out_ib) and float(out_ib[ch_uf]) < -0.5:
                            unfrozen = np.float32(max(-0.5, float(out_ib[ch_uf]) * 0.30))
                            out_ib[ch_uf] = unfrozen
                            out_b[ch_uf] = unfrozen

            # Pillar 1: Exact Liebig Mineral Check (including child brain structure) BEFORE committing birth
            m_need = child_genes.birth_mineral_requirement(
                int(getattr(child_brain, "active_hidden_count", 0)),
                int(getattr(child_brain, "active_synapse_count", 0)),
            )
            if not legacy and cfg.stoichiometry_enabled:
                if (p_m_avail + m_m_avail) < 0.30 * m_need:
                    continue

            # Pick collision-free child spawn point
            px, py = float(soa.x[c_i]), float(soa.y[c_i])
            bx, by = px, py
            child_radius = 7.5 * child_genes.size
            max_x = max(25.0, w_w - 25.0)
            max_y = max(25.0, w_h - 25.0)
            for _ in range(6):
                rad = float(self.rng.uniform(22.0, 42.0))
                ang = float(self.rng.uniform(-math.pi, math.pi))
                cx_r = px + math.cos(ang) * rad
                cy_r = py + math.sin(ang) * rad
                cx = 25.0 if cx_r < 25.0 else (max_x if cx_r > max_x else cx_r)
                cy = 25.0 if cy_r < 25.0 else (max_y if cy_r > max_y else cy_r)
                if not self._point_hits_rock(cx, cy, pad=child_radius + 4.0):
                    bx, by = cx, cy
                    break

            child = Blob(
                blob_id=self._next_blob_id,
                x=bx,
                y=by,
                brain=child_brain,
                genes=child_genes,
                generation=parent.generation + 1,
                parent_id=parent.id,
                lineage_id=self._next_blob_id if partner is not None else parent.lineage_id,
                parent_lineage_id=parent.lineage_id,
            )
            child._heading = float(self.rng.uniform(-math.pi, math.pi))
            child._energy = 0.0
            child._mineral = 0.0
            child._life_stage = (
                LIFE_STAGE_JUVENILE if (not legacy and child_genes.maturation_days > 0.05) else LIFE_STAGE_ADULT
            )
            self._next_blob_id += 1

            # Exact 1:1 Energy & Food transfer (parent + optional partner -> child + detritus/dissipation)
            child_sz_f = max(0.75, float(child.genes.size))
            if partner is not None and p_idx >= 0:
                e_before_p = float(soa.energy[c_i])
                e_before_m = float(soa.energy[p_idx])
                p_share = min(0.24 * e_before_p, float(child.max_energy), max(0.0, e_before_p - 1.0))
                room_after = max(0.0, float(child.max_energy) - p_share)
                m_share = (
                    min(0.12 * e_before_m, room_after, max(0.0, e_before_m - 1.0))
                    if (e_before_m > 34.0 and room_after > 0.0)
                    else 0.0
                )
                soa.energy[c_i] = e_before_p - p_share
                act_p = e_before_p - float(soa.energy[c_i])
                act_m = 0.0
                if m_share > 0.0:
                    soa.energy[p_idx] = e_before_m - m_share
                    act_m = e_before_m - float(soa.energy[p_idx])
                child._energy = act_p + act_m

                self._apply_parent_food_for_birth(
                    parent=parent, food_cost_frac=0.55, shift_target=eff_repro_i * 0.55,
                    repro_target=eff_repro_i, child=child, child_food_frac=0.70 * child_sz_f,
                )
                eff_sex_cd = max(cd_cfg, round(float(sexual_cd) * inv_epi_repro)) if not legacy else sexual_cd
                soa.repro_cooldown[c_i] = eff_sex_cd
                soa.repro_cooldown[p_idx] = max(int(soa.repro_cooldown[p_idx]), sexual_cd)
                partner.children_count += 1
                mated_this_tick.add(c_i)
                mated_this_tick.add(p_idx)
                if legacy:
                    # Visible same-tick scratch (Step-9 already ran) + carried into next tick's Step-9 RPE by blob id
                    self._step_kin_bonus[c_i] += np.float32(0.006)
                    self._step_kin_bonus[p_idx] += np.float32(0.006)
                    self._pending_mating_rl[parent.id] = self._pending_mating_rl.get(parent.id, 0.0) + 0.006
                    self._pending_mating_rl[partner.id] = self._pending_mating_rl.get(partner.id, 0.0) + 0.006
            else:
                e_before = float(soa.energy[c_i])
                t_inv = min(0.36 * e_before, max(0.0, e_before - 1.0))
                soa.energy[c_i] = e_before - t_inv
                act_inv = e_before - float(soa.energy[c_i])
                if not legacy:
                    eff_share = 0.72
                elif is_rare_pioneer:
                    eff_share = 0.88
                elif n >= 45:
                    eff_share = 0.52
                elif n >= 30:
                    eff_share = 0.70
                else:
                    eff_share = 0.78
                child._energy = min(float(child.max_energy), eff_share * act_inv)
                clonal_diss = max(0.0, act_inv - child._energy)
                if clonal_diss > 0.0:
                    self._record_dissipation(clonal_diss, category="metabolic")
                self._apply_parent_food_for_birth(
                    parent=parent, food_cost_frac=0.68, shift_target=eff_repro_i * 0.80,
                    repro_target=eff_repro_i, child=child, child_food_frac=0.60 * child_sz_f,
                )
                if is_rare_pioneer:
                    clonal_cd = max(cd_cfg, self._scaled_cooldown(50, 25))
                elif legacy:
                    clonal_cd = max(cd_cfg, self._scaled_cooldown(420 if n >= 45 else 140, 70))
                else:
                    clonal_cd = max(cd_cfg, round(float(self._scaled_cooldown(180, 60)) * inv_epi_repro))
                soa.repro_cooldown[c_i] = clonal_cd

            # Exact 1:1 Zero-Loss Mineral Transfer (parent + optional partner -> child)
            if cfg.stoichiometry_enabled:
                m_cap_c = float(child.mineral_cap)
                target_m = min(m_cap_c, m_need)
                if partner is not None and p_idx >= 0:
                    _, _, p_m_draw = liebig_allocation(1.0, p_m_avail, 1.0, 0.65 * target_m)
                    _, _, m_m_draw = liebig_allocation(1.0, m_m_avail, 1.0, max(0.0, target_m - p_m_draw))
                    old_pm = float(soa.mineral[c_i])
                    soa.mineral[c_i] = old_pm - p_m_draw
                    act_pm = old_pm - float(soa.mineral[c_i])
                    old_mm = float(soa.mineral[p_idx])
                    soa.mineral[p_idx] = old_mm - m_m_draw
                    act_mm = old_mm - float(soa.mineral[p_idx])
                    child._mineral = act_pm + act_mm
                else:
                    _, _, p_m_draw = liebig_allocation(1.0, p_m_avail, 1.0, target_m)
                    old_pm = float(soa.mineral[c_i])
                    soa.mineral[c_i] = old_pm - p_m_draw
                    child._mineral = old_pm - float(soa.mineral[c_i])

            # Pillar 4: Vertical pathogen & endosymbiont inheritance (0 E/M jump)
            if cfg.pathogens_enabled and self.pathogens is not None:
                c_inf_s, c_inf_l, c_symb_s, c_symb_str = self.pathogens.vertical_transmission_on_birth(
                    int(soa.infection_strain[c_i]),
                    float(soa.infection_load[c_i]),
                    int(soa.symbiont_strain[c_i]),
                    float(soa.symbiont_strength[c_i]),
                    self.rng,
                    current_tick=self.tick_count,
                )
                child._infection_strain = int(c_inf_s)
                child._infection_load = float(c_inf_l)
                child._symbiont_strain = int(c_symb_s)
                child._symbiont_strength = float(c_symb_str)
                if 0 <= c_symb_s < self.pathogens.max_strains:
                    child._symbiont_trait = int(self.pathogens.helper_trait[c_symb_s])

            # Pillar 7: Queue clonal stay-together bond request (applied once child is appended to SoA)
            if partner is None and cfg.multicellular_enabled and not legacy and float(parent.genes.stay_attached_prob) > 0.0:
                p_o14 = float(actions_batch[c_i, 14]) if (actions_batch is not None and actions_batch.shape[1] > 14) else 0.0
                rest_len = float(soa.body_radius[c_i]) + child.body_radius + 2.0
                clonal_bonds.append((int(parent.id), len(babies), rest_len, float(parent.genes.stay_attached_prob), p_o14))

            parent.children_count += 1
            self.births_today += 1
            self.total_births_all_time += 1
            if partner is not None:
                self.sexual_births_today += 1
                self.total_sexual_births_all_time += 1
            else:
                self.clonal_births_today += 1
                self.total_clonal_births_all_time += 1

            self._register_blob(child)
            if self.oee is not None:
                self.oee.phylogeny.on_birth(
                    child_id=child.id,
                    parent_id=parent.id,
                    day=self.day_number,
                    generation=child.generation,
                    guild=child.genes.guild_name(),
                )
            self.telemetry.on_birth(parent, partner, child)
            babies.append(child)

        return babies, clonal_bonds

    def _check_starvation(
        self,
        living_blobs: List[Blob],
        precomputed_dead: Optional[np.ndarray] = None,
    ) -> None:
        n = len(living_blobs)
        if n == 0:
            return
        soa = self.blob_soa
        energies = soa.energy[:n]
        if precomputed_dead is not None:
            dead_idxs = precomputed_dead
        else:
            cfg = self.world_cfg
            max_starve = int(cfg.max_starvation_ticks)
            if cfg.legacy_guild_scaffolding:
                eff_starve = min(max_starve, max(50, round(0.75 * float(cfg.ticks_per_day)))) if max_starve > 0 else 0
            else:
                eff_starve = max_starve if max_starve > 0 else 0
            dead_mask = energies <= 0.0
            if max_starve > 0:
                soma_floor = np.maximum(np.float32(8.0), np.float32(14.0) * soa.size[:n])
                dead_mask = dead_mask | ((energies <= soma_floor) & (soa.ticks_since_meal[:n] >= eff_starve))
            dead_idxs = np.flatnonzero(dead_mask)
        if len(dead_idxs) == 0:
            return
        for idx_raw in dead_idxs:
            ii = int(idx_raw)
            blob = living_blobs[ii]
            if not blob.alive:
                continue
            if (self._blob_killed_by_pred[ii] or getattr(blob, "_killed_by_predation", False)) and float(energies[ii]) <= 0.0:
                reason = "prädation (Biss)"
            elif int(soa.infection_strain[ii]) >= 0 and float(soa.infection_load[ii]) > 0.35 and float(energies[ii]) <= 0.0:
                reason = "pathogen (Infektion)"
            elif float(blob.age_days) > float(blob.genes.senescence_days) + 12.0:
                reason = "senescence (Altersschwäche)"
            else:
                reason = "verhungert (Energie leer)"
            self._kill_blob(blob, reason=reason)

    def _kill_blob(self, blob: Blob, reason: str) -> None:
        """Terminate `blob` with 100% exact E + M conservation across carcass, pathogens, and gut-seeds."""
        if not blob.alive:
            return
        self._has_dead_blobs = True
        soa = self.blob_soa
        sidx = blob._soa_idx
        if blob._soa_ref is soa and 0 <= sidx < soa.count:
            blob.food_eaten_lifetime = float(self._blob_food_eaten_life[sidx])
            soa.sync_to_blob(blob, sidx)

        self.telemetry.on_blob_death(self, blob, reason)
        blob.alive = False
        blob.cause_of_death = reason
        self.deaths_today += 1
        self.total_deaths_all_time += 1

        if self.oee is not None:
            self.oee.phylogeny.on_death(blob.id, self.day_number)

        bx = float(blob.x)
        by = float(blob.y)
        soil = self.soil

        # 1. Release carried gut seeds at death site (exact E+M conserved into seed bank / soil)
        if self.gut_seeds.count > 0 and soil is not None:
            self.gut_seeds.release_for_dead_blob(
                blob.id, bx, by, self.seed_bank, float(soil.tile_size), soil.detritus, soil.mineral_org
            )

        # 2. Release intra-host pathogen biomass + environmental spore burst
        inf_s = int(blob._infection_strain)
        inf_l = float(blob._infection_load)
        inf_e = max(0.0, float(blob._infection_energy))
        inf_m = max(0.0, float(blob._infection_mineral))
        carc_inf_s = -1
        carc_inf_ttl = 0
        if self.pathogens is not None and soil is not None and (inf_s >= 0 or inf_e > 0.0 or inf_m > 0.0):
            tr = max(0, min(soil.grid_h - 1, int(by / float(soil.tile_size))))
            tc = max(0, min(soil.grid_w - 1, int(bx / float(soil.tile_size))))
            extra_ef, extra_m, carc_inf_s, carc_inf_ttl = self.pathogens.release_host_pathogen_on_death(
                inf_s, inf_l, inf_e, inf_m, tr, tc
            )
            path_e_blob = extra_ef * ENERGY_PER_FOOD
            path_m_std = extra_m
        else:
            path_e_blob = inf_e
            path_m_std = inf_m

        # 3. Total conserved body + stomach + pathogen E & M
        carried_e = (
            max(0.0, float(blob._energy))
            + max(0.0, float(blob._surplus_energy))
            + ENERGY_PER_FOOD * max(0.0, float(blob._food_today) + float(blob._surplus_food))
            + path_e_blob
        )
        carried_m = (
            max(0.0, float(blob._mineral))
            + max(0.0, float(blob._stomach_mineral))
            + max(0.0, float(blob._surplus_mineral))
            + path_m_std
        )

        # Zero blob conserved fields immediately to prevent double-counting before compaction!
        blob._energy = 0.0
        blob._surplus_energy = 0.0
        blob._food_today = 0.0
        blob._surplus_food = 0.0
        blob._mineral = 0.0
        blob._stomach_mineral = 0.0
        blob._surplus_mineral = 0.0
        blob._infection_strain = -1
        blob._infection_load = 0.0
        blob._infection_energy = 0.0
        blob._infection_mineral = 0.0
        if blob._soa_ref is soa and 0 <= sidx < soa.count:
            soa.alive[sidx] = False
            soa.energy[sidx] = 0.0
            soa.surplus_energy[sidx] = 0.0
            soa.food_today[sidx] = 0.0
            soa.surplus_food[sidx] = 0.0
            soa.mineral[sidx] = 0.0
            soa.stomach_mineral[sidx] = 0.0
            soa.surplus_mineral[sidx] = 0.0
            soa.infection_strain[sidx] = np.int32(-1)
            soa.infection_load[sidx] = np.float32(0.0)
            soa.infection_energy[sidx] = 0.0
            soa.infection_mineral[sidx] = 0.0

        if carried_e > 0.0 or carried_m > 0.0:
            if soil is not None:
                carried_food = carried_e / ENERGY_PER_FOOD
                if carried_food >= 0.08 and not self._point_hits_rock(bx, by, pad=2.0):
                    self.food_soa.add_food(
                        x=bx,
                        y=by,
                        energy=carried_food,
                        mineral=carried_m,
                        kind_code=FOOD_KIND_CARCASS,
                        golden=False,
                        max_energy=carried_food,
                        on_soil_tile=False,
                        infectious_strain=carc_inf_s,
                        infectious_ttl=carc_inf_ttl,
                    )
                    self.food_version += 1
                    self.recent_eaten_indices.clear()
                    self._food_dirty = True
                else:
                    if carried_food > 0.0:
                        soil.deposit_detritus(bx, by, carried_food)
                    if carried_m > 0.0:
                        soil.deposit_mineral_org(bx, by, carried_m)
            else:
                if carried_e > 0.0:
                    self._record_dissipation(carried_e, category="metabolic")
                if carried_m > 0.0:
                    self._record_external_mineral(-carried_m)

        self._unregister_blob(blob)
        if self.selected_blob_id == blob.id:
            living = [b for b in self.blobs if b.alive]
            if living:
                best = max(
                    living,
                    key=lambda b: b.food_eaten_lifetime * 1.5 + b.children_count * 3.0 + b.cumulative_reward * 0.3,
                )
                self.selected_blob_id = best.id
            else:
                self.selected_blob_id = None

    # ------------------------------------------------------------------ Step 11: Daily Rollover & Non-Stationarity
    def _handle_day_rollover(self) -> None:
        soa = self.blob_soa
        n = soa.count
        cfg = self.world_cfg
        legacy = bool(cfg.legacy_guild_scaffolding)

        # Advance age_days, Evo-Devo life stages (using exact fractional age_ticks / ticks_per_day), and senescence basal costs
        if n > 0:
            soa.age_days[:n] += 1
            tpd_f = np.float32(max(1, int(cfg.ticks_per_day)))
            age_days_f = soa.age_ticks[:n].astype(np.float32) / tpd_f
            ad_f32 = soa.age_days[:n].astype(np.float32)
            if not legacy:
                soa.life_stage[:n] = np.where(
                    age_days_f < soa.maturation_days[:n],
                    np.int8(LIFE_STAGE_JUVENILE),
                    np.where(
                        age_days_f >= soa.senescence_days[:n],
                        np.int8(LIFE_STAGE_ELDER),
                        np.int8(LIFE_STAGE_ADULT),
                    ),
                )
            sen_thresh = np.maximum(np.float32(5.0), soa.senescence_days[:n]) if not legacy else np.float32(60.0)
            sen_idxs = np.flatnonzero((age_days_f if not legacy else ad_f32) > sen_thresh)
            age_arr = soa.age_days
            alive_arr = soa.alive
            life_arr = self._blob_food_eaten_life
            for i, b in enumerate(self.blobs):
                if alive_arr[i]:
                    b.age_days = int(age_arr[i])
                    b.food_eaten_lifetime = float(life_arr[i])
            for si_raw in sen_idxs:
                si = int(si_raw)
                if alive_arr[si]:
                    soa.basal_cost[si] = np.float32(
                        self._effective_basal_cost(self.blobs[si], legacy_guild_scaffolding=legacy)
                    )
            # Step Pillar 7 daily germline UV/toxin damage accumulation (before mutagen stress decay)
            if not legacy and cfg.multicellular_enabled and hasattr(self.multicell, "step_germline_damage"):
                uv_arr = np.zeros(n, dtype=np.float32)
                if self.climate is not None and cfg.climate_epochs_enabled and self.soil is not None:
                    inv_ts_u = 1.0 / max(1.0, float(self.soil.tile_size))
                    tr_u = np.clip((soa.y[:n] * inv_ts_u).astype(np.int32), 0, self.climate.ny - 1)
                    tc_u = np.clip((soa.x[:n] * inv_ts_u).astype(np.int32), 0, self.climate.nx - 1)
                    uv_arr[:] = self.climate.uv_field[tr_u, tc_u]
                self.multicell.step_germline_damage(n, uv_arr, self._blob_mutagen_stress[:n])
            # Mild daily decay of accumulated mutagen stress
            self._blob_mutagen_stress[:n] *= np.float32(0.85)

        # Flush pending weights from pool into BlobBrain before decay / promotion / OEE / telemetry
        if hasattr(self._brain_pool, "flush_all"):
            self._brain_pool.flush_all()
        else:
            self._brain_pool.flush_weights()

        self._step_open_ended_daily()
        # Compact any storm-killed blobs deterministically at end-of-day so _do_step_once
        # always exits clean (prevents speed-dependent WS broadcast compaction timing!).
        if self._has_dead_blobs:
            self._compact_living_blobs()

        # Pillar 5: Dynamic Ceiling Promotion (> 85% utilization -> H_max + 16, unbounded over centuries!)
        if self.net_cfg.complexification and not legacy and self._living_brains:
            promoted = self._brain_pool.maybe_promote_ceiling(
                self._living_brains,
                utilization_threshold=float(self.net_cfg.promotion_utilization_threshold),
                step=int(self.net_cfg.promotion_step),
                max_ceiling=int(self.net_cfg.evolution_max_hidden_ceiling),
            )
            if promoted and self._living_brains:
                new_dims = list(self._living_brains[0].config.get_hidden_dims())
                self.net_cfg.width = max(new_dims)
                if len(set(new_dims)) > 1:
                    self.net_cfg.custom_layers = new_dims
                else:
                    self.net_cfg.custom_layers = None
                self._net_cfg_dict_cache = None
                self._pool_epoch += 1
                self._brain_stats_dirty = True
                self._brain_costs_tick = -999
                self.log_event(
                    "brain",
                    f"Kognitive Kapazität erweitert (Ohno-Decke): H_max -> {new_dims}",
                )

        # Pillar 4: Daily pathogen host recount/GC & zoonotic spillover check
        if cfg.pathogens_enabled and self.pathogens is not None:
            self.pathogens.recount_hosts_and_gc(
                soa.count,
                soa.alive,
                soa.infection_strain,
                soa.symbiont_strain,
                self.tick_count,
                food_inf_strain=self.food_soa.infectious_strain,
                n_foods=self.food_soa.count,
            )
            if self.soil is not None and not legacy:
                # Note: PathogenPool.try_zoonotic_emergence applies the 3x empty-strain boost internally.
                self.pathogens.try_zoonotic_emergence(
                    self.soil.detritus,
                    self.rng,
                    current_tick=self.tick_count,
                    daily_rate=float(cfg.pathogen_zoonotic_rate_per_day),
                    ticks_per_day=1,  # called once per day!
                )

        # Mirror live SoA pathogen/colony aliases onto living Blob views for OEE v2 observation
        if self.oee is not None:
            mc = self.multicell
            for i, b in enumerate(self.blobs):
                if i < soa.count:
                    b.inf_strain = int(soa.infection_strain[i])
                    b.inf_load = float(soa.infection_load[i])
                    b.symb_strain = int(soa.symbiont_strain[i])
                    b.symb_strength = float(soa.symbiont_strength[i])
                    if i < mc.capacity:
                        b.colony_id = int(mc.colony_id[i])
                        b.colony_size = int(mc.colony_size[i])
                        b.is_clonal_colony = bool(mc.is_clonal_colony[i])
                        b.epigenetic_role = int(mc.epigenetic_role[i])
            self.oee.observe(self)

        self.record_daily_snapshot()

        self.day_number += 1
        self.tick_in_day = 0
        self.births_today = 0
        self.sexual_births_today = 0
        self.clonal_births_today = 0
        self.deaths_today = 0
        self.trophallaxis_today = 0
        self.bites_today = 0
        self.stashes_today = 0
        self.nests_today = 0
        self.rocks_mined_today = 0
        self.shoves_today = 0
        self._flora_sprouted_today_n = 0
        self._fungi_sprouted_today_n = 0

    def _batch_near_rock(self, px: np.ndarray, py: np.ndarray, pad: float) -> np.ndarray:
        n = len(px)
        if n == 0 or len(self._rock_x1) == 0:
            return np.zeros(n, dtype=np.bool_)
        pad_f = float(pad)
        if pad_f <= 64.0 and self._rock_gw > 0 and self._rock_gh > 0 and len(self._rock_offsets) > 1:
            px64 = np.ascontiguousarray(px, dtype=np.float64)
            py64 = np.ascontiguousarray(py, dtype=np.float64)
            return batch_point_hits_rock_csr(
                px64,
                py64,
                pad_f,
                self._rock_x1,
                self._rock_y1,
                self._rock_dx,
                self._rock_dy,
                self._rock_inv_len_sq,
                self._rock_r,
                self._rock_offsets,
                self._rock_indices,
                self._rock_inv_cell,
                self._rock_gw,
                self._rock_gh,
            )
        # Chunked fallback for large pads (>64) to bound peak memory at O(256 * M) instead of O(N * M)
        out = np.zeros(n, dtype=np.bool_)
        rx1 = self._rock_x1[None, :]
        ry1 = self._rock_y1[None, :]
        rdx = self._rock_dx[None, :]
        rdy = self._rock_dy[None, :]
        ril2 = self._rock_inv_len_sq[None, :]
        thresh2 = (self._rock_r[None, :] + np.float32(pad_f)) ** 2
        chunk = 256
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            px32 = px[start:end, None].astype(np.float32, copy=False)
            py32 = py[start:end, None].astype(np.float32, copy=False)
            vx = px32 - rx1
            vy = py32 - ry1
            t = np.clip((vx * rdx + vy * rdy) * ril2, 0.0, 1.0)
            cx = rx1 + t * rdx
            cy = ry1 + t * rdy
            dist2 = (px32 - cx) ** 2 + (py32 - cy) ** 2
            out[start:end] = np.any(dist2 <= thresh2, axis=1)
        return out

    def _apply_ecosystem_disturbance(self, cx: float, cy: float, radius: float, severity: float) -> float:
        """Apply abiotic disturbance with 65% shelter protection & EXACT E + ZERO-LOSS M conservation."""
        soil = self.soil
        if soil is None:
            return 0.0
        rad = float(radius)
        sev = min(1.0, max(0.0, float(severity)))
        shelter_mask: Optional[np.ndarray] = None
        if len(self._rock_x1) > 0:
            ts = float(soil.tile_size)
            cols = (np.arange(soil.grid_w, dtype=np.float32) + np.float32(0.5)) * np.float32(ts)
            rows = (np.arange(soil.grid_h, dtype=np.float32) + np.float32(0.5)) * np.float32(ts)
            d2 = (cols[None, :] - np.float32(cx)) ** 2 + (rows[:, None] - np.float32(cy)) ** 2
            disc_idx = np.argwhere(d2 <= np.float32(rad) ** 2)
            if len(disc_idx) > 0:
                px = (disc_idx[:, 1].astype(np.float32) + np.float32(0.5)) * np.float32(ts)
                py = (disc_idx[:, 0].astype(np.float32) + np.float32(0.5)) * np.float32(ts)
                near = self._batch_near_rock(px, py, pad=90.0)
                if np.any(near):
                    shelter_mask = np.zeros((soil.grid_h, soil.grid_w), dtype=np.bool_)
                    shelter_mask[disc_idx[near, 0], disc_idx[near, 1]] = True

        lost_soil = soil.apply_disturbance(
            cx, cy, rad, severity=sev, shelter_mask=shelter_mask, detritus_conversion=0.38
        )
        if lost_soil > 0.0:
            soil.last_tick_loss += lost_soil
            self.dual_ledger.record_soil_loss_food_energy(lost_soil)

        rad2 = rad * rad
        food_loss_units = 0.0
        fs = self.food_soa
        nf = fs.count
        food_changed = False
        rem_food_idxs: List[int] = []
        for fi in range(nf):
            fx = float(fs.x[fi])
            fy = float(fs.y[fi])
            if (fx - cx) ** 2 + (fy - cy) ** 2 <= rad2:
                sheltered = self._point_hits_rock(fx, fy, pad=90.0)
                frac = min(1.0, sev * (0.35 if sheltered else 1.0) * 0.50)
                before_e = float(fs.energy[fi])
                before_m = float(fs.mineral[fi])
                after_e = before_e * (1.0 - frac)
                destroyed = after_e <= 0.01
                if destroyed:
                    removed_e = before_e
                    removed_m = before_m
                    fs.energy[fi] = 0.0
                    fs.mineral[fi] = 0.0
                    rem_food_idxs.append(fi)
                    food_changed = True
                elif after_e < before_e:
                    fs.energy[fi] = after_e
                    removed_e = max(0.0, before_e - float(fs.energy[fi]))
                    m_frac = (removed_e / before_e) if before_e > 1e-12 else 0.0
                    m_drop = min(before_m, before_m * m_frac)
                    fs.mineral[fi] = before_m - m_drop
                    removed_m = max(0.0, before_m - float(fs.mineral[fi]))
                    food_changed = True
                else:
                    removed_e = 0.0
                    removed_m = 0.0

                if removed_e > 0.0:
                    kc = int(fs.kind[fi])
                    if kc in (FOOD_KIND_FRUIT, FOOD_KIND_GOLDEN, FOOD_KIND_SPROUT):
                        hum_f = 0.30 * removed_e
                        det_f = 0.30 * removed_e
                        soil.deposit_humus(fx, fy, hum_f)
                        soil.deposit_detritus(fx, fy, det_f)
                        food_loss_units += removed_e - (hum_f + det_f)
                    else:
                        food_loss_units += removed_e
                # STRICT ZERO-LOSS MINERAL: return 100% of damaged/destroyed food mineral to soil_org!
                if removed_m > 0.0:
                    soil.deposit_mineral_org(fx, fy, removed_m)
                if destroyed and fs.on_soil_tile[fi]:
                    tr = int(fs.tile_row[fi])
                    tc = int(fs.tile_col[fi])
                    if tr >= 0 and tc >= 0:
                        soil.on_fruit_eaten(tr, tc)

        if rem_food_idxs:
            for fi in reversed(rem_food_idxs):
                fs.remove_at(fi)
        if food_changed:
            self.food_version += 1
            self._food_dirty = True
            self.recent_eaten_indices.clear()

        blob_loss_e = 0.0
        soa = self.blob_soa
        for b in list(self.blobs):
            if not b.alive:
                continue
            bx, by = float(b.x), float(b.y)
            if (bx - cx) ** 2 + (by - cy) ** 2 <= rad2:
                sheltered = self._point_hits_rock(bx, by, pad=90.0)
                old_e = float(b.energy)
                raw_loss = (0.45 * old_e + 14.0) * sev * (0.35 if sheltered else 1.0)
                if (not sheltered) and (old_e - raw_loss <= 4.0):
                    carcass_rem = min(old_e, max(0.0, 6.5 * float(b.genes.size)))
                    b.energy = carcass_rem
                    blob_loss_e += max(0.0, old_e - float(b.energy))
                    self._kill_blob(b, reason="Umweltkatastrophe (Sturm)")
                else:
                    loss = min(max(0.0, old_e - 1.0), raw_loss)
                    if loss > 0.0:
                        b.energy = old_e - loss
                        blob_loss_e += max(0.0, old_e - float(b.energy))
                        sidx = b._soa_idx
                        if b._soa_ref is soa and 0 <= sidx < soa.count:
                            soa.disgust_pain[sidx] += np.float32(min(0.45, loss / 35.0))
        if self._has_dead_blobs and not self._in_step_once:
            self._compact_living_blobs()

        total_diss = food_loss_units * ENERGY_PER_FOOD + blob_loss_e
        if total_diss > 0.0:
            self._record_dissipation(total_diss, category="metabolic")
        return lost_soil

    def _lithify_tectonic_rock(self) -> None:
        """Regenerate up to 3 natural rocks/day drawing BOTH nutrients AND inorganic mineral (0 drift)."""
        soil = self.soil
        if soil is None or len(self.obstacles) >= int(self.world_cfg.max_obstacles):
            return
        cfg = self.world_cfg
        target_nat = max(0, int(cfg.num_rock_formations))
        nat_count = sum(
            1 for ob in self.obstacles if ob.kind == "rock" and ob.gate_kind in ("natural", "natural_ridge")
        )
        deficit = target_nat - nat_count
        if deficit <= 0:
            return
        n_regen = min(3, max(1, deficit // 5))
        W = float(cfg.width)
        H = float(cfg.height)
        ts = float(soil.tile_size)
        living_xy = [(float(b.x), float(b.y)) for b in self.blobs if b.alive]
        min_dim = min(W, H)
        is_large_world = (W >= 3000.0) and (H >= 2500.0)
        nat_ridge_count = sum(
            1 for ob in self.obstacles if ob.kind == "rock" and ob.gate_kind == "natural_ridge"
        )
        target_ridges = target_nat // 3
        rad_rock = max(14.0, min(34.0, min_dim * 0.0055))
        added_any = False

        for rock_i in range(n_regen):
            if len(self.obstacles) >= int(cfg.max_obstacles):
                break
            cand = np.argwhere(soil.nutrients > 1.2)
            if len(cand) == 0:
                break
            tries = min(16, len(cand))
            perm = self.rng.choice(len(cand), size=tries, replace=False)
            make_ridge = is_large_world and (nat_ridge_count < target_ridges or (rock_i % 3 == 0))
            if make_ridge:
                half_len = float(self.rng.uniform(160.0, 320.0))
                gate_k = "natural_ridge"
            else:
                half_len = max(18.0, min(85.0, min_dim * 0.016))
                gate_k = "natural"
            safe_dist = rad_rock + 35.0
            chosen: Optional[Tuple[int, int, float, float, float, float]] = None
            for idx_c in perm:
                r = int(cand[idx_c, 0])
                c = int(cand[idx_c, 1])
                cx = (c + 0.5) * ts
                cy = (r + 0.5) * ts
                if cx < 40.0 or cx > W - 40.0 or cy < 40.0 or cy > H - 40.0:
                    continue
                ang = float(self.rng.uniform(0.0, math.pi))
                tx = math.cos(ang) * half_len
                ty = math.sin(ang) * half_len
                rx1 = float(np.clip(cx - tx, 30.0, W - 30.0))
                ry1 = float(np.clip(cy - ty, 30.0, H - 30.0))
                rx2 = float(np.clip(cx + tx, 30.0, W - 30.0))
                ry2 = float(np.clip(cy + ty, 30.0, H - 30.0))
                if any(self._point_to_seg_dist(bx, by, rx1, ry1, rx2, ry2) < safe_dist for bx, by in living_xy):
                    continue
                chosen = (r, c, rx1, ry1, rx2, ry2)
                break
            if chosen is None:
                continue
            r, c, rx1, ry1, rx2, ry2 = chosen
            before_tile = float(soil.nutrients[r, c])
            req_units = min(before_tile - 0.5, float(cfg.natural_rock_energy) / ENERGY_PER_FOOD)
            if req_units <= 0.1:
                continue
            soil.nutrients[r, c] = max(0.0, before_tile - req_units)
            actual_units = max(0.0, before_tile - float(soil.nutrients[r, c]))
            if actual_units <= 0.0:
                continue

            # Zero-loss inorganic mineral lithification into the new rock vein
            actual_m = 0.0
            if cfg.stoichiometry_enabled:
                before_m = float(soil.mineral_inorg[r, c])
                req_m = min(before_m * 0.50, float(cfg.natural_rock_mineral))
                if req_m > 0.0:
                    soil.mineral_inorg[r, c] = before_m - req_m
                    actual_m = max(0.0, before_m - float(soil.mineral_inorg[r, c]))

            if make_ridge:
                nat_ridge_count += 1
            self._add_obstacle(
                "rock",
                rx1,
                ry1,
                rx2,
                ry2,
                radius=rad_rock,
                gate_kind=gate_k,
                hp=160.0,
                stored_energy=actual_units * ENERGY_PER_FOOD,
                mineral_store=actual_m,
            )
            added_any = True
        if added_any:
            self._rebuild_obstacle_arrays()

    def _step_open_ended_daily(self) -> None:
        """Daily non-stationarity: weight decay, shelter/rock weathering, climate epochs, disturbances, lithification."""
        cfg = self.world_cfg
        legacy = bool(cfg.legacy_guild_scaffolding)

        wd = float(cfg.weight_decay_per_day)
        if wd > 0.0:
            if self.net_cfg.baldwin_plasticity and hasattr(self._brain_pool, "decay_baldwin_plastic_pool"):
                self._brain_pool.decay_baldwin_plastic_pool(1.0 - wd, 1.0 - 0.18 * wd, sync_logical=True)
            elif self.net_cfg.baldwin_plasticity and hasattr(self._brain_pool, "decay_baldwin_plastic"):
                self._brain_pool.decay_baldwin_plastic(1.0 - wd, 1.0 - 0.18 * wd)
            else:
                self._brain_pool.decay_weights(1.0 - wd)
            self._brain_stats_dirty = True

        # Shelter weathering (-2 HP/day in v5 vs -6 HP/day in legacy; 100% mineral return!)
        nest_decay = TerrainObstacle.shelter_decay_per_day(
            legacy_guild_scaffolding=legacy,
            decay_open_ended=float(cfg.nest_weathering_per_day_v5),
        )
        weathered_nests: List[TerrainObstacle] = []
        w_rate = float(cfg.rock_weathering_mineral_rate)
        soil = self.soil
        any_rock_changed = False

        for ob in self.obstacles:
            if getattr(ob, "gate_kind", "") == "nest":
                ob.hp -= nest_decay
                any_rock_changed = True
                if ob.hp <= 0.0:
                    weathered_nests.append(ob)
            elif (
                ob.kind == "rock"
                and not legacy
                and cfg.stoichiometry_enabled
                and soil is not None
                and w_rate > 0.0
                and getattr(ob, "mineral_store", 0.0) > 0.10
            ):
                # Slow natural rock mineral weathering (strictly zero-sum ob.mineral_store -> soil.mineral_inorg)
                before_m = float(ob.mineral_store)
                dm = before_m * w_rate
                ob.mineral_store = before_m - dm
                actual_dm = before_m - float(ob.mineral_store)
                if actual_dm > 0.0:
                    soil.deposit_mineral_inorg(0.5 * (ob.x1 + ob.x2), 0.5 * (ob.y1 + ob.y2), actual_dm)
                    any_rock_changed = True

        if weathered_nests:
            weathered_ids = {id(ob) for ob in weathered_nests}
            self.obstacles = [ob for ob in self.obstacles if id(ob) not in weathered_ids]
            for ob in weathered_nests:
                mid_x = 0.5 * (ob.x1 + ob.x2)
                mid_y = 0.5 * (ob.y1 + ob.y2)
                st_energy = max(0.0, float(getattr(ob, "stored_energy", 0.0)))
                if st_energy > 0.0:
                    if soil is not None:
                        rec_e = 0.85 * st_energy
                        soil.deposit_nutrients(mid_x, mid_y, rec_e / ENERGY_PER_FOOD)
                        diss_e = st_energy - rec_e
                    else:
                        diss_e = st_energy
                    if diss_e > 0.0:
                        self._record_dissipation(diss_e, category="metabolic")
                st_m = max(0.0, float(getattr(ob, "mineral_store", 0.0)))
                if st_m > 0.0:
                    if soil is not None:
                        soil.deposit_mineral_inorg(mid_x, mid_y, st_m)
                    else:
                        self._record_external_mineral(-st_m)
            self._rebuild_obstacle_arrays()
        elif self._rock_objs:
            # Keep SoA rock buffers strictly synchronized with daily shelter HP decay & rock mineral weathering!
            for r_i, ob in enumerate(self._rock_objs):
                self._rock_hp_buf[r_i] = float(ob.hp)
                self._rock_e_buf[r_i] = float(getattr(ob, "stored_energy", 0.0))
                self._rock_m_buf[r_i] = float(getattr(ob, "mineral_store", 0.0))
            if any_rock_changed:
                self._obstacles_dict_cache = None

        # Advance multi-timescale PlanetaryClimateEngine
        if self.climate is not None and cfg.climate_epochs_enabled:
            prev_epoch = self.climate.state.epoch_id
            prev_volc = self.climate.state.volcanic_shocks_total
            self.climate.step_day(self.day_number, n_days=1)
            self._climate_x = float(self.climate.state.ou_state)
            shocked_or_shifted = False
            if self.climate.state.volcanic_shocks_total > prev_volc:
                shocked_or_shifted = True
                self.log_event(
                    "volcanic_shock",
                    f"Vulkanischer Ausbruch an Tag {self.day_number} (optische Tiefe τ={self.climate.state.dust_optical_depth:.2f}).",
                )
            elif self.climate.state.epoch_id != prev_epoch:
                shocked_or_shifted = True
                self.log_event(
                    "climate_epoch",
                    f"Klima-Epochenwechsel an Tag {self.day_number}: {prev_epoch} -> {self.climate.state.epoch_label}.",
                )
            if shocked_or_shifted:
                self.climate.update_fields(
                    self.tick_count,
                    canopy_biomass=soil.canopy_biomass if soil is not None else None,
                    humus_norm=soil.get_humus_norm() if soil is not None else None,
                    shelter_buffer=soil.shelter_buffer if soil is not None else None,
                    step_stochastic=False,
                    day_number=self.day_number,
                    time_of_day=self.time_of_day,
                )
        elif float(cfg.climate_variability) > 0.0:
            tau = max(1.0, float(cfg.climate_timescale_days))
            x = float(self._climate_x)
            x += -x / tau + float(cfg.climate_variability) * math.sqrt(2.0 / tau) * float(self.rng.normal())
            self._climate_x = float(np.clip(x, -0.7, 1.0))

        if soil is None:
            return

        rate = float(cfg.disturbance_rate_per_day)
        if rate > 0.0:
            for _ in range(int(self.rng.poisson(rate))):
                cx = float(self.rng.uniform(0.0, cfg.width))
                cy = float(self.rng.uniform(0.0, cfg.height))
                radius = float(cfg.disturbance_radius) * float(self.rng.uniform(0.5, 1.4))
                sev = float(self.rng.uniform(0.6, 0.97))
                pre_soil_e = float(np.sum(soil.nutrients) + np.sum(soil.humus) + np.sum(soil.detritus))
                lost = self._apply_ecosystem_disturbance(cx, cy, radius, sev)
                lost_pct = (100.0 * lost / pre_soil_e) if pre_soil_e > 1e-9 else 0.0
                self.disturbances_total += 1
                self.telemetry.on_disturbance(self.day_number, self.tick_count, cx, cy, radius, lost, lost_pct=lost_pct)
                self.log_event(
                    "disturbance",
                    f"Katastrophe bei ({cx:.0f}, {cy:.0f}), r={radius:.0f}: {lost:.1f} Nährstoff-Einheiten zerstört.",
                )

        self._lithify_tectonic_rock()

        wander = float(cfg.landscape_wander)
        if wander > 0.0:
            soil.wander_landscape(self.rng, wander)

    def _abiogenesis_after_extinction(self) -> None:
        """World-level restart of life from unbiased Gen-1 networks upon total extinction (exact E + M tracking)."""
        n_new = max(8, int(self.world_cfg.initial_blobs))
        self.extinction_events.append({"day": self.day_number, "tick": self.tick_count, "seeded": n_new})
        self.telemetry.on_extinction(self.day_number, self.tick_count, n_new)
        self.log_event(
            "extinction",
            f"Totales Aussterben an Tag {self.day_number}: Abiogenese startet {n_new} frische Gen-1 Zufalls-Blobs.",
        )
        added_e = 0.0
        added_m = 0.0
        for _ in range(n_new):
            deme_idx = (max(1, int(self._next_blob_id)) - 1) % len(self._PRIMORDIAL_DEMES)
            bx, by = self._sample_fertile_spawn_point(pad=18.0, prefer_moist=(deme_idx == 2))
            blob = self._create_primordial_blob(bx, by)
            added_e += float(blob._energy) + float(blob._surplus_energy) + (float(blob._food_today) + float(blob._surplus_food)) * ENERGY_PER_FOOD
            added_m += float(blob._mineral) + float(blob._stomach_mineral) + float(blob._surplus_mineral)
            self._register_blob(blob)
            self.blobs.append(blob)
            blob._sim_idx = len(self.blobs) - 1
            if self.oee is not None:
                self.oee.phylogeny.on_birth(blob.id, -1, self.day_number, 1, guild=blob.genes.guild_name())
        self._record_external_energy(added_e)
        self._record_external_mineral(added_m)
        self._kin_static_dirty = True

    def record_daily_snapshot(self) -> None:
        soa = self.blob_soa
        soa_synced = (
            not self._has_dead_blobs
            and not self._kin_static_dirty
            and self._kin_populated
            and soa.count == len(self.blobs)
        )
        pop = soa.count if soa_synced else sum(1 for b in self.blobs if b.alive)
        if pop > 0:
            if soa_synced:
                avg_speed = float(np.mean(soa.speed[:pop], dtype=np.float64))
                avg_sense = float(np.mean(soa.sense[:pop], dtype=np.float64))
                avg_size = float(np.mean(soa.size[:pop], dtype=np.float64))
                avg_reward = float(np.mean(soa.cumulative_reward[:pop], dtype=np.float64))
                max_gen = self._max_generation
            else:
                living = [b for b in self.blobs if b.alive]
                inv_pop = 1.0 / pop
                avg_speed = sum(b.genes.speed for b in living) * inv_pop
                avg_sense = sum(b.genes.sense for b in living) * inv_pop
                avg_size = sum(b.genes.size for b in living) * inv_pop
                avg_reward = sum(b.cumulative_reward for b in living) * inv_pop
                max_gen = max(b.generation for b in living)
        else:
            avg_speed = avg_sense = avg_size = 1.0
            avg_reward = 0.0
            max_gen = 1

        snap = {
            "day": self.day_number,
            "population": pop,
            "births": self.births_today,
            "sexual_births": self.sexual_births_today,
            "clonal_births": self.clonal_births_today,
            "deaths": self.deaths_today,
            "trophallaxis": self.trophallaxis_today,
            "bites": self.bites_today,
            "stashes": self.stashes_today,
            "nests": self.nests_today,
            "rocks_mined": self.rocks_mined_today,
            "shoves": self.shoves_today,
            "avg_speed": round(avg_speed, 3),
            "avg_sense": round(avg_sense, 3),
            "avg_size": round(avg_size, 3),
            "avg_reward": round(avg_reward, 2),
            "max_gen": max_gen,
            "climate_mult": round(self.climate_multiplier, 3),
        }
        if self.history and self.history[-1]["day"] == self.day_number:
            self.history[-1] = snap
        else:
            self.history.append(snap)
        if len(self.history) > 180:
            self.history = self.history[-180:]
        self.telemetry.record_daily_snapshot(self)

    # ------------------------------------------------------------------ Interactive God-Tools (Dual Conserved!)
    def spawn_custom_food_cluster(self, x: float, y: float, count: int = 8) -> None:
        added_nutr = 0.0
        added_m = 0.0
        spawned_n = 0
        stoich = bool(self.world_cfg.stoichiometry_enabled)
        for _ in range(max(0, int(count))):
            fx = float(np.clip(x + self.rng.normal(0.0, 26.0), 15.0, self.world_cfg.width - 15.0))
            fy = float(np.clip(y + self.rng.normal(0.0, 26.0), 15.0, self.world_cfg.height - 15.0))
            if self._point_hits_rock(fx, fy, pad=6.0):
                continue
            is_golden = bool(self.rng.random() < 0.25)
            nutr = 1.2 if is_golden else 0.6
            m_val = nutr * 0.22 if stoich else 0.0
            self.food_soa.add_food(
                x=fx,
                y=fy,
                energy=nutr,
                mineral=m_val,
                kind_code=FOOD_KIND_GOLDEN if is_golden else FOOD_KIND_FRUIT,
                golden=is_golden,
                max_energy=nutr,
            )
            added_nutr += nutr
            added_m += m_val
            spawned_n += 1
        if spawned_n > 0:
            self._record_external_energy(added_nutr * ENERGY_PER_FOOD)
            self._record_external_mineral(added_m)
            self.food_version += 1
            self.recent_eaten_indices.clear()
            self._sync_food_arrays()
        self.log_event("god", f"Nahrungs-Cluster ({spawned_n}x) bei ({int(x)}, {int(y)}) gesät.")

    def toggle_rock_at(self, x: float, y: float) -> None:
        for idx, ob in enumerate(self.obstacles):
            if ob.kind == "rock":
                d = self._point_to_seg_dist(x, y, ob.x1, ob.y1, ob.x2, ob.y2)
                if d <= ob.radius + 45.0:
                    removed = self.obstacles.pop(idx)
                    mid_x = 0.5 * (removed.x1 + removed.x2)
                    mid_y = 0.5 * (removed.y1 + removed.y2)
                    if removed.stored_energy > 0.0:
                        if self.soil is not None:
                            self.soil.deposit_nutrients(mid_x, mid_y, removed.stored_energy / ENERGY_PER_FOOD)
                        else:
                            self._record_dissipation(float(removed.stored_energy), category="metabolic")
                    rem_m = float(getattr(removed, "mineral_store", 0.0))
                    if rem_m > 0.0:
                        if self.soil is not None:
                            self.soil.deposit_mineral_inorg(mid_x, mid_y, rem_m)
                        else:
                            self._record_external_mineral(-rem_m)
                    self._rebuild_obstacle_arrays()
                    self.log_event("god", f"Fels-Riegel #{removed.id} bei ({int(x)}, {int(y)}) entfernt.")
                    return

        angle = float(self.rng.uniform(0.0, math.pi))
        half_len = 135.0
        x1 = float(np.clip(x - math.cos(angle) * half_len, 60.0, self.world_cfg.width - 60.0))
        y1 = float(np.clip(y - math.sin(angle) * half_len, 60.0, self.world_cfg.height - 60.0))
        x2 = float(np.clip(x + math.cos(angle) * half_len, 60.0, self.world_cfg.width - 60.0))
        y2 = float(np.clip(y + math.sin(angle) * half_len, 60.0, self.world_cfg.height - 60.0))
        ob = self._add_obstacle("rock", x1, y1, x2, y2, 38.0, gate_kind="god_rock", hp=120.0)
        self._rebuild_obstacle_arrays()
        self.log_event("god", f"Fels-Riegel #{ob.id} bei ({int(x)}, {int(y)}) errichtet.")

    def spawn_custom_blob(self, x: float, y: float) -> Blob:
        w_lim = max(26.0, float(self.world_cfg.width) - 25.0)
        h_lim = max(26.0, float(self.world_cfg.height) - 25.0)
        bx = float(np.clip(x, 25.0, w_lim))
        by = float(np.clip(y, 25.0, h_lim))
        if self._point_hits_rock(bx, by, pad=14.0):
            for rad in (24.0, 48.0, 80.0, 120.0):
                found = False
                for k_ang in range(8):
                    ang = (2.0 * math.pi * k_ang) / 8.0
                    cx = float(np.clip(bx + math.cos(ang) * rad, 25.0, w_lim))
                    cy = float(np.clip(by + math.sin(ang) * rad, 25.0, h_lim))
                    if not self._point_hits_rock(cx, cy, pad=14.0):
                        bx, by = cx, cy
                        found = True
                        break
                if found:
                    break
        blob = self._create_primordial_blob(bx, by)
        self._record_external_energy(
            float(blob._energy) + float(blob._surplus_energy) + (float(blob._food_today) + float(blob._surplus_food)) * ENERGY_PER_FOOD
        )
        self._record_external_mineral(
            float(blob._mineral) + float(blob._stomach_mineral) + float(blob._surplus_mineral)
        )
        self._register_blob(blob)
        self.blobs.append(blob)
        self._append_blobs_to_kin_arrays([blob])
        if self.oee is not None:
            self.oee.phylogeny.on_birth(blob.id, -1, self.day_number, 1, guild=blob.genes.guild_name())
        self.selected_blob_id = blob.id
        self.log_event("god", f"Neuer Blob #{blob.id} bei ({int(bx)}, {int(by)}) erschaffen.")
        return blob

    def trigger_disturbance_at(self, x: float, y: float, radius: Optional[float] = None, severity: float = 0.88) -> float:
        if self.soil is None:
            return 0.0
        rad = float(radius if radius is not None else self.world_cfg.disturbance_radius)
        pre_soil_e = float(np.sum(self.soil.nutrients) + np.sum(self.soil.humus) + np.sum(self.soil.detritus))
        lost = self._apply_ecosystem_disturbance(float(x), float(y), rad, severity)
        lost_pct = (100.0 * lost / pre_soil_e) if pre_soil_e > 1e-9 else 0.0
        self.disturbances_total += 1
        self.telemetry.on_disturbance(self.day_number, self.tick_count, float(x), float(y), rad, lost, lost_pct=lost_pct)
        self.log_event("disturbance", f"Manuelle Katastrophe bei ({int(x)}, {int(y)}), r={int(rad)}: {lost:.1f} Einheiten vernichtet.")
        return lost

    # ------------------------------------------------------------------ Dual Conservation & Telemetry APIs
    def _get_cached_cfg_dicts(self) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        if self._world_cfg_dict_cache is None:
            self._world_cfg_dict_cache = self.world_cfg.to_dict()
        if self._net_cfg_dict_cache is None:
            self._net_cfg_dict_cache = self.net_cfg.to_dict()
        if self._prefs_dict_cache is None:
            self._prefs_dict_cache = self.prefs.to_dict()
        return self._world_cfg_dict_cache, self._net_cfg_dict_cache, self._prefs_dict_cache

    def _compute_exact_system_energy(self) -> float:
        return float(self.get_energy_ledger(round_display=False)["system_energy"])

    def _compute_exact_system_mineral(self) -> float:
        return float(self.get_mineral_ledger()["system_mineral"])

    def get_system_energy(self) -> float:
        """Total 1st-Law thermodynamic energy across soil, flora/foods, seeds, blobs, pathogens, rocks & nests."""
        return float(self.get_energy_ledger(round_display=False)["system_energy"])

    def get_energy_ledger(self, round_display: bool = False) -> Dict[str, Any]:
        """Exact closed 1st-Law thermodynamic accounting ledger preserving all 20 v4 + 10 v5 keys."""
        soil = self.soil
        fs = self.food_soa
        soa = self.blob_soa
        n_b = soa.count

        nat_e = 0.0
        nest_e = 0.0
        for ob in self.obstacles:
            se = float(getattr(ob, "stored_energy", 0.0))
            if getattr(ob, "gate_kind", "") == "nest":
                nest_e += se
            else:
                nat_e += se

        seeds_e_food = (
            neumaier_sum(self.seed_bank.energy, n=self.seed_bank.count)
            + neumaier_sum(self.gut_seeds.energy, n=self.gut_seeds.count)
        )
        if not self._has_dead_blobs and not self._kin_static_dirty and n_b == len(self.blobs):
            blob_e = soa.energy
            blob_surp_e = soa.surplus_energy
            stomach_f = neumaier_sum(soa.food_today, n=n_b) + neumaier_sum(soa.surplus_food, n=n_b)
            path_e = soa.infection_energy
            nb_arg: Optional[int] = n_b
        else:
            living = [b for b in self.blobs if b.alive]
            blob_e = sum(float(b.energy) for b in living)
            blob_surp_e = sum(float(b.surplus_energy) for b in living)
            stomach_f = sum(float(b.total_food) for b in living)
            path_e = sum(float(b.infection_energy) for b in living)
            nb_arg = None

        if soil is not None:
            # Honor legacy test helpers that zero `soil.cumulative_*` directly before checking drift
            if soil.cumulative_sun_absorbed == 0.0 and self.dual_ledger.solar_absorbed.value != 0.0:
                self.dual_ledger.solar_absorbed.reset(0.0)
            if soil.cumulative_soil_loss == 0.0 and self.dual_ledger.soil_abiotic_loss.value != 0.0:
                self.dual_ledger.soil_abiotic_loss.reset(0.0)

        return self.dual_ledger.energy_ledger(
            soil_nutrients=soil.nutrients if soil is not None else 0.0,
            soil_humus=soil.humus if soil is not None else 0.0,
            soil_detritus=soil.detritus if soil is not None else 0.0,
            soil_chem_toxin=soil.chem_toxin_energy if soil is not None else 0.0,
            food_energies=fs.energy,
            food_kinds=fs.kind,
            n_foods=fs.count,
            seed_energies=seeds_e_food,
            blob_energies=blob_e,
            blob_surplus_energies=blob_surp_e,
            blob_stomach_food=stomach_f,
            pathogen_energies=path_e,
            n_blobs=nb_arg,
            natural_rocks_energy=nat_e,
            built_nests_energy=nest_e,
            round_display=round_display,
        )

    def get_mineral_ledger(self) -> Dict[str, Any]:
        """Exact closed 7-pool Zero-Loss mineral conservation ledger in uniform `M_std`."""
        soil = self.soil
        fs = self.food_soa
        soa = self.blob_soa
        n_b = soa.count

        nat_m = 0.0
        nest_m = 0.0
        for ob in self.obstacles:
            sm = float(getattr(ob, "mineral_store", 0.0))
            if getattr(ob, "gate_kind", "") == "nest":
                nest_m += sm
            else:
                nat_m += sm

        seeds_m = (
            neumaier_sum(self.seed_bank.mineral, n=self.seed_bank.count)
            + neumaier_sum(self.gut_seeds.mineral, n=self.gut_seeds.count)
        )
        if not self._has_dead_blobs and not self._kin_static_dirty and n_b == len(self.blobs):
            blobs_m = soa.mineral
            blobs_surp_m = neumaier_sum(soa.surplus_mineral, n=n_b) + neumaier_sum(soa.stomach_mineral, n=n_b)
            path_m = soa.infection_mineral
            nb_arg: Optional[int] = n_b
        else:
            living = [b for b in self.blobs if b.alive]
            blobs_m = sum(float(b.mineral) for b in living)
            blobs_surp_m = sum(float(b.surplus_mineral) + float(b.stomach_mineral) for b in living)
            path_m = sum(float(b.infection_mineral) for b in living)
            nb_arg = None

        return self.dual_ledger.mineral_ledger(
            soil_inorg_m=soil.mineral_inorg if soil is not None else 0.0,
            soil_org_m=soil.mineral_org if soil is not None else 0.0,
            natural_rocks_m=nat_m,
            built_nests_m=nest_m,
            foods_m=fs.mineral,
            n_foods=fs.count,
            seeds_m=seeds_m,
            blobs_m=blobs_m,
            blobs_surplus_m=blobs_surp_m,
            pathogens_m=path_m,
            n_blobs=nb_arg,
        )

    def mineral_ledger(self) -> Dict[str, Any]:
        """Alias for `get_mineral_ledger()`."""
        return self.get_mineral_ledger()

    def get_climate_summary(self) -> Dict[str, Any]:
        """Return structured PlanetaryClimateEngine summary for HUD and century analytics."""
        if self.climate is not None:
            return self.climate.get_summary()
        sid, slabel, w_mult, _, _ = self.season_info
        return {
            "day": self.day_number,
            "year": 1,
            "year_number": round(self.day_number / float(max(1, self.world_cfg.days_per_year)), 2),
            "season_id": sid,
            "season_label": slabel,
            "epoch_id": "temperate",
            "epoch_label": "Gemäßigt",
            "global_mean_temp_c": 20.0,
            "ice_fraction": 0.0,
            "dust_optical_depth": 0.0,
            "solar_multiplier": round(w_mult * self.climate_multiplier, 3),
        }

    def get_phylogeny_payload(self, max_nodes: int = 400) -> Dict[str, Any]:
        return self.telemetry.get_phylogeny_payload(self, max_nodes=max_nodes)

    def get_coupling_payload(self, day: Any = "latest") -> Dict[str, Any]:
        return self.telemetry.get_coupling_payload(day=day)

    def get_climate_payload(self, max_points: int = 600) -> Dict[str, Any]:
        return self.telemetry.get_climate_payload(self, max_points=max_points)

    # ------------------------------------------------------------------ Inspector & WebSocket v1/v2 Serialization
    def _select_inspector_payload(self, living: List[Blob]) -> Optional[Dict[str, Any]]:
        selected_blob: Optional[Blob] = None
        if self.selected_blob_id is not None:
            cand = self._blobs_by_id.get(self.selected_blob_id)
            if cand is not None and cand.alive:
                selected_blob = cand
        if selected_blob is None and living:
            selected_blob = max(
                living,
                key=lambda b: b.food_eaten_lifetime * 1.5 + b.children_count * 3.0 + b.cumulative_reward * 0.3,
            )
            self.selected_blob_id = selected_blob.id
        if selected_blob is None:
            return None

        light = 0.5 + 0.5 * math.sin(2.0 * math.pi * (self.time_of_day - 0.15))
        sidx = selected_blob._soa_idx
        col_sz = 1
        bond_deg = 0
        epi_role = 0
        is_clonal_col = False
        epi_sens_mult = 1.0
        if 0 <= sidx < self.multicell.capacity:
            col_sz = int(self.multicell.colony_size[sidx])
            bond_deg = int(self.multicell.bond_deg[sidx])
            epi_role = int(self.multicell.epigenetic_role[sidx])
            is_clonal_col = bool(self.multicell.is_clonal_colony[sidx])
            if self.world_cfg.multicellular_enabled and not self.world_cfg.legacy_guild_scaffolding:
                epi_sens_mult = max(0.5, min(1.5, float(self.multicell.trait_mult[sidx, 4])))
        eff_vision = selected_blob.vision_radius * (0.62 + 0.38 * light) * epi_sens_mult
        local_temp_c = 20.0
        local_elev = 0.0
        if self.climate is not None:
            cs = self.climate.sample_at(selected_blob.x, selected_blob.y)
            local_temp_c = float(cs.get("temperature", 20.0))
            local_elev = float(cs.get("elevation", 0.0))

        br = selected_blob.brain
        max_h = int(sum(br.config.get_hidden_dims()))
        act_h = int(getattr(br, "active_hidden_count", max_h))
        act_s = int(getattr(br, "active_synapse_count", br.parameter_count()))
        act_r = int(getattr(br, "active_recurrent_dim", br.recurrent_dim))
        e_ratio = float(selected_blob.energy) / max(1.0, float(selected_blob.max_energy))
        m_ratio = float(selected_blob.mineral) / max(1e-6, float(selected_blob.mineral_cap))
        liebig_limiter = "mineral" if (self.world_cfg.stoichiometry_enabled and m_ratio < e_ratio) else "energy"

        modq_bucket = self.tick_count // 12
        cache_bid, cache_bkt, cache_q = self._inspector_modq_cache
        if cache_bid == selected_blob.id and cache_bkt == modq_bucket:
            mod_q = cache_q
        else:
            mod_q = float(br.spectral_modularity_q(readonly=True))
            self._inspector_modq_cache = (selected_blob.id, modq_bucket, mod_q)

        return {
            "blob": selected_blob.to_summary_dict(),
            "ticks_since_meal": selected_blob.ticks_since_last_meal,
            "vision_radius": round(eff_vision, 1),
            "local_temp_c": round(local_temp_c, 2),
            "local_elevation": round(local_elev, 3),
            "liebig_limiter": liebig_limiter,
            "mineral": round(float(selected_blob.mineral), 3),
            "mineral_cap": round(float(selected_blob.mineral_cap), 3),
            "colony_size": col_sz,
            "bond_degree": bond_deg,
            "epigenetic_role": epi_role,
            "is_clonal_colony": is_clonal_col,
            "life_stage": int(selected_blob.life_stage),
            "in_torpor": bool(selected_blob.is_torpor),
            "inf_strain": int(selected_blob.infection_strain),
            "inf_load": round(float(selected_blob.infection_load), 3),
            "symb_strain": int(selected_blob.symbiont_strain),
            "symb_strength": round(float(selected_blob.symbiont_strength), 3),
            "active_hidden": act_h,
            "max_hidden": max_h,
            "active_synapses": act_s,
            "active_recurrent": act_r,
            "modularity_q": round(mod_q, 4),
            "brain": br.to_inspector_payload(),
        }

    def _current_day_in_season(self) -> int:
        days_per_season = (
            max(1, int(self.world_cfg.days_per_year) // 4)
            if (
                self.climate is not None
                and self.world_cfg.climate_epochs_enabled
                and not self.world_cfg.legacy_guild_scaffolding
            )
            else 4
        )
        return ((max(1, int(self.day_number)) - 1) % days_per_season) + 1

    def get_state_payload(self) -> Dict[str, Any]:
        clean = (
            not self._has_dead_blobs
            and not self._kin_static_dirty
            and self._kin_populated
            and self.blob_soa.count == len(self.blobs)
        )
        living = self.blobs if clean else [b for b in self.blobs if b.alive]
        max_gen = self._max_generation if clean else max((b.generation for b in living), default=1)
        sid, slabel, w_mult, _, _ = self.season_info
        return {
            "tick": self.tick_count,
            "day": self.day_number,
            "tick_in_day": self.tick_in_day,
            "ticks_per_day": self.world_cfg.ticks_per_day,
            "time_of_day": round(self.time_of_day, 3),
            "is_night": self.is_night,
            "feeler_base_len": FEELER_BASE_LENGTH,
            "season": {
                "id": sid,
                "label": slabel,
                "day_in_season": self._current_day_in_season(),
                "food_mult": round(w_mult * self.climate_multiplier, 3),
                "climate_mult": round(self.climate_multiplier, 3),
            },
            "climate": self.get_climate_summary(),
            "thermodynamics": self.get_energy_ledger(round_display=True),
            "minerals": self.get_mineral_ledger(),
            "world": self.world_cfg.to_dict(),
            "stats": {
                "population": len(living),
                "foods_count": len(self.foods),
                "seeds_count": self.seed_bank.count,
                "births_today": self.births_today,
                "sexual_births_today": self.sexual_births_today,
                "clonal_births_today": self.clonal_births_today,
                "deaths_today": self.deaths_today,
                "trophallaxis_today": self.trophallaxis_today,
                "bites_today": self.bites_today,
                "stashes_today": self.stashes_today,
                "nests_today": self.nests_today,
                "rocks_mined_today": self.rocks_mined_today,
                "shoves_today": self.shoves_today,
                "total_births": self.total_births_all_time,
                "total_sexual_births": self.total_sexual_births_all_time,
                "total_clonal_births": self.total_clonal_births_all_time,
                "total_deaths": self.total_deaths_all_time,
                "total_trophallaxis": self.total_trophallaxis_all_time,
                "total_bites": self.total_bites_all_time,
                "total_rocks_mined": self.total_rocks_mined_all_time,
                "disturbances_total": self.disturbances_total,
                "extinction_count": len(self.extinction_events),
                "max_gen": max_gen,
            },
            "obstacles": self._get_obstacles_dict_cache(),
            "selected": self._select_inspector_payload(living),
            "history": self.history[-50:],
            "events": self.event_log[-18:],
            "net_cfg": self.net_cfg.to_dict(),
            "prefs": self.prefs.to_dict(),
            "soil": self.soil.to_display_payload() if self.soil is not None else None,
        }

    def _gather_readonly_ws_blobs(
        self,
        viewport: Optional[Tuple[float, float, float, float]],
    ) -> Tuple[List[Blob], Optional[np.ndarray]]:
        """Strictly read-only blob gather when SoA is not synced with `self.blobs` (never mutates state!)."""
        living = [b for b in self.blobs if b.alive]
        if viewport is not None and living:
            min_x, min_y, max_x, max_y = viewport
            living = [b for b in living if min_x <= float(b.x) <= max_x and min_y <= float(b.y) <= max_y]
        return living, None

    def pack_ws_binary(
        self,
        include_foods: bool = True,
        viewport: Optional[Tuple[float, float, float, float]] = None,
    ) -> bytes:
        """Legacy WS Binary Protocol v1 packer (`magic = 0x424C4F42`), strictly read-only."""
        soa = self.blob_soa
        soa_aligned = self._kin_populated and not self._kin_static_dirty and soa.count == len(self.blobs)
        n_foods = self.food_soa.count if include_foods else 0
        n_foods_packed = n_foods if (include_foods and n_foods > 0) else 0

        if soa_aligned:
            n_blobs = soa.count
            if n_blobs > 0 and (self._has_dead_blobs or viewport is not None):
                mask = soa.alive[:n_blobs].copy() if self._has_dead_blobs else np.ones(n_blobs, dtype=np.bool_)
                if viewport is not None:
                    min_x, min_y, max_x, max_y = viewport
                    mask &= (
                        (soa.x[:n_blobs] >= min_x) & (soa.x[:n_blobs] <= max_x)
                        & (soa.y[:n_blobs] >= min_y) & (soa.y[:n_blobs] <= max_y)
                    )
                vis_idx: Optional[np.ndarray] = np.flatnonzero(mask)
                n_blobs_packed = int(len(vis_idx))
            else:
                vis_idx = None
                n_blobs_packed = n_blobs

            total_bytes = 16 + n_blobs_packed * 32 + n_foods_packed * 12
            if len(self._ws_pack_u8) < total_bytes:
                self._ws_pack_u8 = np.empty(max(total_bytes, 65536), dtype=np.uint8)
            buf_u8 = self._ws_pack_u8
            struct.pack_into("<IIII", memoryview(buf_u8), 0, 0x424C4F42, n_blobs_packed, n_foods_packed, self.tick_count)
            blob_end = 16 + n_blobs_packed * 32
            if n_blobs_packed > 0:
                blobs_f32 = buf_u8[16:blob_end].view(np.float32).reshape(n_blobs_packed, 8)
                if vis_idx is not None:
                    pack_binary_blobs_kernel(
                        blobs_f32,
                        soa.x[vis_idx], soa.y[vis_idx], soa.heading[vis_idx], soa.body_radius[vis_idx],
                        soa.food_today[vis_idx], self._kin_ids[vis_idx], soa.gene_rgb[vis_idx],
                        soa.in_swamp[vis_idx], soa.surplus_food[vis_idx], soa.sprint[vis_idx],
                        soa.signal[vis_idx], n_blobs_packed, soa.guild_flag[vis_idx],
                    )
                else:
                    pack_binary_blobs_kernel(
                        blobs_f32,
                        soa.x, soa.y, soa.heading, soa.body_radius,
                        soa.food_today, self._kin_ids, soa.gene_rgb,
                        soa.in_swamp, soa.surplus_food, soa.sprint,
                        soa.signal, n_blobs_packed, soa.guild_flag,
                    )
        else:
            sel_blobs, _ = self._gather_readonly_ws_blobs(viewport)
            n_blobs_packed = len(sel_blobs)
            total_bytes = 16 + n_blobs_packed * 32 + n_foods_packed * 12
            if len(self._ws_pack_u8) < total_bytes:
                self._ws_pack_u8 = np.empty(max(total_bytes, 65536), dtype=np.uint8)
            buf_u8 = self._ws_pack_u8
            struct.pack_into("<IIII", memoryview(buf_u8), 0, 0x424C4F42, n_blobs_packed, n_foods_packed, self.tick_count)
            blob_end = 16 + n_blobs_packed * 32
            if n_blobs_packed > 0:
                blobs_f32 = buf_u8[16:blob_end].view(np.float32).reshape(n_blobs_packed, 8)
                xs = np.array([float(b.x) for b in sel_blobs], dtype=np.float64)
                ys = np.array([float(b.y) for b in sel_blobs], dtype=np.float64)
                hd = np.array([float(b.heading) for b in sel_blobs], dtype=np.float32)
                rr = np.array([float(b.body_radius) for b in sel_blobs], dtype=np.float32)
                ft = np.array([float(b.food_today) for b in sel_blobs], dtype=np.float64)
                ids = np.array([float(b.id) for b in sel_blobs], dtype=np.float64)
                rgbs = np.array([int(getattr(b.genes, "_rgb_int", 0x38BDF8)) for b in sel_blobs], dtype=np.uint32)
                swp = np.array([bool(b.in_swamp) for b in sel_blobs], dtype=np.bool_)
                sf = np.array([float(b.surplus_food) for b in sel_blobs], dtype=np.float64)
                spr = np.array([float(b.sprint_intensity) for b in sel_blobs], dtype=np.float32)
                sig = np.array([float(b.signal_value) for b in sel_blobs], dtype=np.float32)
                gfl = np.array([int(getattr(b.genes, "_guild_flag", 0)) for b in sel_blobs], dtype=np.uint16)
                pack_binary_blobs_kernel(blobs_f32, xs, ys, hd, rr, ft, ids, rgbs, swp, sf, spr, sig, n_blobs_packed, gfl)

        if n_foods_packed > 0:
            fs = self.food_soa
            foods_f32 = buf_u8[blob_end:total_bytes].view(np.float32).reshape(n_foods_packed, 3)
            foods_f32[:, 0] = fs.x[:n_foods_packed]
            foods_f32[:, 1] = fs.y[:n_foods_packed]
            foods_f32[:, 2] = fs.kind[:n_foods_packed].astype(np.float32)

        return buf_u8[:total_bytes].tobytes()

    def _export_v2_grid_maps(self, map_mask: int) -> bytes:
        """Pack requested WS Binary v2 Section D `Uint8Array` grid maps (bits 0..9 + extended bits 10..13)."""
        mask = int(map_mask)
        if mask == 0 or self.soil is None:
            return b""
        base = self.soil.export_binary_layers(mask & 0x3FF, climate=self.climate)
        extra_mask = mask & ~0x3FF
        if extra_mask == 0:
            return base
        chunks = [base] if base else []
        ny, nx = self.soil.grid_h, self.soil.grid_w
        if mask & MAP_BIT_PATHOGEN_SPORES:
            if self.pathogens is not None:
                arr = np.rint(np.clip(self.pathogens.env_spore_load / 1.5, 0.0, 1.0) * 255.0).astype(np.uint8)
                chunks.append(arr.tobytes())
            else:
                chunks.append(bytes(ny * nx))
        if mask & MAP_BIT_SHELTER:
            chunks.append(self.soil.export_uint8_layer("shelter_buffer").tobytes())
        if mask & MAP_BIT_ICE_MASK:
            if self.climate is not None:
                arr = np.rint(np.clip(self.climate.ice_mask, 0.0, 1.0) * 255.0).astype(np.uint8)
                chunks.append(arr.tobytes())
            else:
                chunks.append(bytes(ny * nx))
        if mask & MAP_BIT_MOISTURE:
            if self.climate is not None:
                chunks.append(self.climate.export_uint8_layer("moisture").tobytes())
            else:
                chunks.append(bytes(ny * nx))
        return b"".join(chunks)

    def pack_ws_v2_binary(
        self,
        include_foods: bool = True,
        viewport: Optional[Tuple[float, float, float, float]] = None,
        map_mask: int = 0,
        include_bonds: bool = True,
    ) -> bytes:
        """Pack WebSocket Binary Protocol v2 (`magic = 0x424C4F32`), strictly read-only."""
        soa = self.blob_soa
        soa_aligned = self._kin_populated and not self._kin_static_dirty and soa.count == len(self.blobs)
        fs = self.food_soa
        n_fp = fs.count if include_foods else 0
        grid_bytes = self._export_v2_grid_maps(map_mask) if map_mask else b""

        if not soa_aligned:
            sel_blobs, _ = self._gather_readonly_ws_blobs(viewport)
            n_bp = len(sel_blobs)
            vp_culled = viewport is not None and n_bp > 0
            xs = np.array([float(b.x) for b in sel_blobs], dtype=np.float64)
            ys = np.array([float(b.y) for b in sel_blobs], dtype=np.float64)
            hd = np.array([float(b.heading) for b in sel_blobs], dtype=np.float32)
            rr = np.array([float(b.body_radius) for b in sel_blobs], dtype=np.float32)
            en = np.array([float(b.energy) for b in sel_blobs], dtype=np.float64)
            me = np.array([float(b.max_energy) for b in sel_blobs], dtype=np.float64)
            bids = np.array([int(b.id) & 0xFFFFFFFF for b in sel_blobs], dtype=np.uint32)
            rgbs = np.array([int(getattr(b.genes, "_rgb_int", 0x38BDF8)) & 0xFFFFFF for b in sel_blobs], dtype=np.uint32)
            swp = np.array([bool(b.in_swamp) for b in sel_blobs], dtype=np.bool_)
            trp = np.array([bool(b.is_torpor) for b in sel_blobs], dtype=np.bool_)
            infl = np.array([float(b.infection_load) for b in sel_blobs], dtype=np.float32)
            symbs = np.array([float(b.symbiont_strength) for b in sel_blobs], dtype=np.float32)
            lstg = np.array([int(b.life_stage) for b in sel_blobs], dtype=np.int8)
            arm = np.array([float(b.genes.armor) for b in sel_blobs], dtype=np.float32)
            ven = np.array([float(b.genes.venom) for b in sel_blobs], dtype=np.float32)
            gfl = np.array([int(getattr(b.genes, "_guild_flag", 0)) for b in sel_blobs], dtype=np.uint16)
            mc = self.multicell
            bdeg = np.array(
                [int(mc.bond_deg[b._soa_idx]) if (b._soa_ref is soa and 0 <= b._soa_idx < mc.capacity) else 0 for b in sel_blobs],
                dtype=np.int32,
            )
            acth = np.array([int(getattr(b.brain, "active_hidden_count", 0)) for b in sel_blobs], dtype=np.int32)
            mins = np.array([float(b.mineral) for b in sel_blobs], dtype=np.float64)
            mcap = np.array([float(b.mineral_cap) for b in sel_blobs], dtype=np.float64)
            sigs = np.array([float(b.signal_value) for b in sel_blobs], dtype=np.float32)
            sprs = np.array([float(b.sprint_intensity) for b in sel_blobs], dtype=np.float32)
            sf = np.array([float(b.surplus_food) for b in sel_blobs], dtype=np.float64)
            n_bonds = 0
            bond_a = None
            bond_b = None
            if include_bonds and self.world_cfg.multicellular_enabled and n_bp > 0 and mc.active_bond_count > 0 and soa.count > 0:
                idx_map = np.full(soa.count, -1, dtype=np.int32)
                for k_p, b in enumerate(sel_blobs):
                    if b._soa_ref is soa and 0 <= b._soa_idx < soa.count:
                        idx_map[b._soa_idx] = k_p
                edges = mc.pack_bond_edges(soa.count, index_map=idx_map, as_bytes=False)
                if isinstance(edges, np.ndarray) and edges.ndim == 2 and len(edges) > 0:
                    n_bonds = int(len(edges))
                    bond_a = np.ascontiguousarray(edges[:, 0], dtype=np.uint32)
                    bond_b = np.ascontiguousarray(edges[:, 1], dtype=np.uint32)
            return pack_binary_v2_frame(
                tick_count=self.tick_count, n_blobs=n_bp,
                xs=xs, ys=ys, headings=hd, radii=rr, energies=en, max_energies=me,
                blob_ids=bids, gene_rgbs=rgbs, in_swamps=swp, is_torpor=trp,
                inf_load=infl, symb_strength=symbs, life_stage=lstg, g_armor=arm, g_venom=ven,
                guild_flags=gfl, bond_degrees=bdeg, active_h_counts=acth,
                minerals=mins, max_minerals=mcap, signals=sigs, sprints=sprs, surplus_foods=sf,
                n_foods=n_fp,
                food_xs=fs.x if n_fp else None, food_ys=fs.y if n_fp else None,
                food_kinds=fs.kind if n_fp else None, food_palatability=fs.palatability if n_fp else None,
                food_toxin_conc=fs.toxin_conc if n_fp else None, food_toxin_vec=fs.toxin_vec if n_fp else None,
                food_inf_strain=fs.infectious_strain if n_fp else None, food_energies=fs.energy if n_fp else None,
                n_bonds=n_bonds, bond_idx_a=bond_a, bond_idx_b=bond_b,
                map_mask=int(map_mask), grid_maps_bytes=grid_bytes, viewport_culled=vp_culled,
                out_buf=self._ws_v2_u8,
            )

        n_b = soa.count
        vp_culled = False
        if n_b > 0 and (self._has_dead_blobs or viewport is not None):
            mask = soa.alive[:n_b].copy() if self._has_dead_blobs else np.ones(n_b, dtype=np.bool_)
            if viewport is not None:
                min_x, min_y, max_x, max_y = viewport
                mask &= (
                    (soa.x[:n_b] >= min_x) & (soa.x[:n_b] <= max_x)
                    & (soa.y[:n_b] >= min_y) & (soa.y[:n_b] <= max_y)
                )
                vp_culled = True
            vis_idx = np.flatnonzero(mask)
            n_bp = int(len(vis_idx))
        else:
            vis_idx = None
            n_bp = n_b

        # Section C: Multicellular bonds remapped to packed indices
        n_bonds = 0
        bond_a = None
        bond_b = None
        if include_bonds and self.world_cfg.multicellular_enabled and n_bp > 0 and self.multicell.active_bond_count > 0:
            if vis_idx is not None:
                idx_map = np.full(n_b, -1, dtype=np.int32)
                idx_map[vis_idx] = np.arange(n_bp, dtype=np.int32)
                edges = self.multicell.pack_bond_edges(n_b, index_map=idx_map, as_bytes=False)
            else:
                edges = self.multicell.pack_bond_edges(n_b, as_bytes=False)
            if isinstance(edges, np.ndarray) and edges.ndim == 2 and len(edges) > 0:
                n_bonds = int(len(edges))
                bond_a = np.ascontiguousarray(edges[:, 0], dtype=np.uint32)
                bond_b = np.ascontiguousarray(edges[:, 1], dtype=np.uint32)

        if vis_idx is not None:
            return pack_binary_v2_frame(
                tick_count=self.tick_count,
                n_blobs=n_bp,
                xs=soa.x[vis_idx], ys=soa.y[vis_idx], headings=soa.heading[vis_idx],
                radii=soa.body_radius[vis_idx], energies=soa.energy[vis_idx], max_energies=soa.max_energy[vis_idx],
                blob_ids=soa.id[vis_idx], gene_rgbs=soa.gene_rgb[vis_idx],
                in_swamps=soa.in_swamp[vis_idx], is_torpor=soa.is_torpor[vis_idx],
                inf_load=soa.infection_load[vis_idx], symb_strength=soa.symbiont_strength[vis_idx],
                life_stage=soa.life_stage[vis_idx], g_armor=soa.armor[vis_idx], g_venom=soa.venom[vis_idx],
                guild_flags=soa.guild_flag[vis_idx], bond_degrees=self.multicell.bond_deg[vis_idx],
                active_h_counts=self._blob_active_h[vis_idx],
                minerals=soa.mineral[vis_idx], max_minerals=soa.mineral_cap[vis_idx],
                signals=soa.signal[vis_idx], sprints=soa.sprint[vis_idx], surplus_foods=soa.surplus_food[vis_idx],
                n_foods=n_fp,
                food_xs=fs.x if n_fp else None, food_ys=fs.y if n_fp else None,
                food_kinds=fs.kind if n_fp else None, food_palatability=fs.palatability if n_fp else None,
                food_toxin_conc=fs.toxin_conc if n_fp else None, food_toxin_vec=fs.toxin_vec if n_fp else None,
                food_inf_strain=fs.infectious_strain if n_fp else None, food_energies=fs.energy if n_fp else None,
                n_bonds=n_bonds, bond_idx_a=bond_a, bond_idx_b=bond_b,
                map_mask=int(map_mask), grid_maps_bytes=grid_bytes, viewport_culled=vp_culled,
                out_buf=self._ws_v2_u8,
            )

        return pack_binary_v2_frame(
            tick_count=self.tick_count,
            n_blobs=n_bp,
            xs=soa.x, ys=soa.y, headings=soa.heading,
            radii=soa.body_radius, energies=soa.energy, max_energies=soa.max_energy,
            blob_ids=soa.id, gene_rgbs=soa.gene_rgb,
            in_swamps=soa.in_swamp, is_torpor=soa.is_torpor,
            inf_load=soa.infection_load, symb_strength=soa.symbiont_strength,
            life_stage=soa.life_stage, g_armor=soa.armor, g_venom=soa.venom,
            guild_flags=soa.guild_flag, bond_degrees=self.multicell.bond_deg,
            active_h_counts=self._blob_active_h,
            minerals=soa.mineral, max_minerals=soa.mineral_cap,
            signals=soa.signal, sprints=soa.sprint, surplus_foods=soa.surplus_food,
            n_foods=n_fp,
            food_xs=fs.x if n_fp else None, food_ys=fs.y if n_fp else None,
            food_kinds=fs.kind if n_fp else None, food_palatability=fs.palatability if n_fp else None,
            food_toxin_conc=fs.toxin_conc if n_fp else None, food_toxin_vec=fs.toxin_vec if n_fp else None,
            food_inf_strain=fs.infectious_strain if n_fp else None, food_energies=fs.energy if n_fp else None,
            n_bonds=n_bonds, bond_idx_a=bond_a, bond_idx_b=bond_b,
            map_mask=int(map_mask), grid_maps_bytes=grid_bytes, viewport_culled=False,
            out_buf=self._ws_v2_u8,
        )

    def pack_ws_v2_frame(
        self,
        include_foods: bool = True,
        include_bonds: bool = True,
        map_mask: int = 0,
        viewport: Optional[Tuple[float, float, float, float]] = None,
    ) -> bytes:
        """Alias for `pack_ws_v2_binary`."""
        return self.pack_ws_v2_binary(
            include_foods=include_foods, viewport=viewport, map_mask=map_mask, include_bonds=include_bonds
        )

    def get_ws_state_and_binary(
        self,
        include_topology: bool = True,
        include_foods: bool = True,
        viewport: Optional[Tuple[float, float, float, float]] = None,
        include_binary: bool = True,
        lite: bool = False,
        proto: int = 1,
        map_mask: int = 0,
        include_bonds: bool = True,
        clear_eaten: bool = True,
    ) -> Tuple[Dict[str, Any], bytes]:
        """Build lightweight JSON metadata + Binary v1/v2 frame for 60 FPS WebSocket streaming (read-only on sim state)."""
        clean = (
            not self._has_dead_blobs
            and not self._kin_static_dirty
            and self._kin_populated
            and self.blob_soa.count == len(self.blobs)
        )
        living = self.blobs if clean else [b for b in self.blobs if b.alive]
        n_blobs = len(living)
        n_foods = self.food_soa.count
        max_gen = (self._max_generation if n_blobs > 0 else 1) if clean else max((b.generation for b in living), default=1)

        if include_binary and not lite:
            if int(proto) >= 2:
                binary_payload = self.pack_ws_v2_binary(
                    include_foods=include_foods,
                    viewport=viewport,
                    map_mask=map_mask,
                    include_bonds=include_bonds,
                )
            else:
                binary_payload = self.pack_ws_binary(include_foods=include_foods, viewport=viewport)
        else:
            binary_payload = b""

        sid, slabel, w_mult, _, _ = self.season_info
        if lite:
            eaten_copy: List[int] = []
            if clear_eaten and len(self.recent_eaten_indices) > 512:
                self.recent_eaten_indices.clear()
                self.food_version += 1
                self._ws_food_bump_count += 1
        elif clear_eaten:
            eaten_copy = list(self.recent_eaten_indices)
            self.recent_eaten_indices.clear()
        else:
            eaten_copy = []

        world_d, net_d, prefs_d = self._get_cached_cfg_dicts()
        soil_payload = None
        if not lite and self.soil is not None and int(proto) < 2:
            if include_topology or (self._ws_soil_counter % 4 == 0):
                soil_payload = self.soil.to_display_payload()
            self._ws_soil_counter += 1

        meta: Dict[str, Any] = {
            "binary_frame": bool(not lite),
            "proto": int(proto),
            "feeler_base_len": FEELER_BASE_LENGTH,
            "topology_version": self.topology_version,
            "food_version": self.food_version,
            "eaten_foods": eaten_copy,
            "tick": self.tick_count,
            "day": self.day_number,
            "tick_in_day": self.tick_in_day,
            "ticks_per_day": self.world_cfg.ticks_per_day,
            "time_of_day": round(self.time_of_day, 3),
            "is_night": self.is_night,
            "season": {
                "id": sid,
                "label": slabel,
                "day_in_season": self._current_day_in_season(),
                "food_mult": round(w_mult * self.climate_multiplier, 3),
                "climate_mult": round(self.climate_multiplier, 3),
            },
            "climate": self.get_climate_summary(),
            "thermodynamics": self.get_energy_ledger(round_display=True),
            "minerals": self.get_mineral_ledger(),
            "world": world_d,
            "stats": {
                "population": n_blobs,
                "foods_count": n_foods,
                "seeds_count": self.seed_bank.count,
                "births_today": self.births_today,
                "sexual_births_today": self.sexual_births_today,
                "clonal_births_today": self.clonal_births_today,
                "deaths_today": self.deaths_today,
                "trophallaxis_today": self.trophallaxis_today,
                "bites_today": self.bites_today,
                "stashes_today": self.stashes_today,
                "nests_today": self.nests_today,
                "rocks_mined_today": self.rocks_mined_today,
                "shoves_today": self.shoves_today,
                "total_births": self.total_births_all_time,
                "total_sexual_births": self.total_sexual_births_all_time,
                "total_clonal_births": self.total_clonal_births_all_time,
                "total_deaths": self.total_deaths_all_time,
                "total_trophallaxis": self.total_trophallaxis_all_time,
                "total_bites": self.total_bites_all_time,
                "total_rocks_mined": self.total_rocks_mined_all_time,
                "disturbances_total": self.disturbances_total,
                "extinction_count": len(self.extinction_events),
                "max_gen": max_gen,
                "soil_mean_fert": round(self.soil.mean_fertility(), 3) if self.soil is not None else 0.0,
            },
            "trophallaxis_lines": [] if lite else self.recent_trophallaxis_lines[-40:],
            "bite_lines": [] if lite else self.recent_bite_lines[-40:],
            "selected": None if lite else self._select_inspector_payload(living),
            "history": self.history[-50:],
            "events": self.event_log[-18:],
            "net_cfg": net_d,
            "prefs": prefs_d,
            "soil": soil_payload,
        }
        if include_topology and not lite:
            meta["obstacles"] = self._get_obstacles_dict_cache()

        return meta, binary_payload

    # ------------------------------------------------------------------ JSON Export / Import & Lifecycle
    def export_population_json(self) -> Dict[str, Any]:
        living = [b for b in self.blobs if b.alive]
        exported_blobs: List[Dict[str, Any]] = []
        for b in living:
            try:
                br_dict = b.brain.to_dict(readonly=True, compact=True)
            except TypeError:
                br_dict = b.brain.to_dict(readonly=True)
            exported_blobs.append(
                {
                    "generation": b.generation,
                    "age_days": b.age_days,
                    "children": b.children_count,
                    "genes": b.genes.to_dict(),
                    "brain": br_dict,
                }
            )
        return {
            "version": "5.0.0",
            "day": self.day_number,
            "seed": self.seed,
            "net_cfg": self.net_cfg.to_dict(),
            "prefs": self.prefs.to_dict(),
            "world_cfg": self.world_cfg.to_dict(),
            "blobs": exported_blobs,
        }

    @staticmethod
    def _validate_import_schema(data: Any) -> None:
        if not isinstance(data, dict):
            raise ValueError("Population import payload must be a JSON object")
        blobs = data.get("blobs")
        if blobs is not None:
            if not isinstance(blobs, list):
                raise ValueError("'blobs' must be a list")
            for idx, item in enumerate(blobs):
                if not isinstance(item, dict):
                    raise ValueError(f"blobs[{idx}] must be an object")
                br = item.get("brain")
                if not isinstance(br, dict):
                    raise ValueError(f"blobs[{idx}].brain must be an object")
        for cfg_key in ("net_cfg", "prefs", "world_cfg"):
            if cfg_key in data and data[cfg_key] is not None and not isinstance(data[cfg_key], dict):
                raise ValueError(f"'{cfg_key}' must be an object")
        if "day" in data and data["day"] is not None:
            if isinstance(data["day"], bool):
                raise ValueError("'day' must be an integer")
            int(data["day"])
        if "seed" in data and data["seed"] is not None:
            if isinstance(data["seed"], bool):
                raise ValueError("'seed' must be an integer")
            int(data["seed"])

    def _apply_imported_configs(self, data: Dict[str, Any]) -> None:
        self.invalidate_config_caches()
        if isinstance(data.get("net_cfg"), dict):
            nc = data["net_cfg"]
            allowed_nc = {f.name for f in dataclasses.fields(NetworkConfig)}
            for k, v in nc.items():
                if k not in allowed_nc:
                    continue
                try:
                    cur = getattr(self.net_cfg, k)
                    if isinstance(cur, bool):
                        setattr(self.net_cfg, k, bool(v))
                    elif isinstance(cur, int):
                        setattr(self.net_cfg, k, int(v))
                    elif isinstance(cur, float):
                        fv = float(v)
                        if math.isfinite(fv):
                            setattr(self.net_cfg, k, fv)
                    elif k == "custom_layers":
                        setattr(self.net_cfg, k, [int(x) for x in v] if isinstance(v, list) else None)
                    elif k == "activation" and isinstance(v, str):
                        setattr(self.net_cfg, k, v)
                except (TypeError, ValueError, AttributeError):
                    pass
            self.net_cfg.__post_init__()
        if isinstance(data.get("prefs"), dict):
            allowed_pr = {f.name for f in dataclasses.fields(TrainingPreferences)}
            for k, v in data["prefs"].items():
                if k not in allowed_pr:
                    continue
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        setattr(self.prefs, k, fv)
                except (TypeError, ValueError, AttributeError):
                    pass
            self.prefs.__post_init__()
        if isinstance(data.get("world_cfg"), dict):
            wc = data["world_cfg"]
            allowed_wc = {f.name for f in dataclasses.fields(WorldConfig)}
            for k, v in wc.items():
                if k == "reproduction_food_multiplier" and "reproduction_food_Multiplier" not in wc:
                    k = "reproduction_food_Multiplier"
                if k not in allowed_wc:
                    continue
                try:
                    cur = getattr(self.world_cfg, k)
                    if isinstance(cur, bool):
                        setattr(self.world_cfg, k, bool(v))
                    elif isinstance(cur, int):
                        setattr(self.world_cfg, k, int(v))
                    elif isinstance(cur, float):
                        fv = float(v)
                        if math.isfinite(fv):
                            setattr(self.world_cfg, k, fv)
                except (TypeError, ValueError, AttributeError):
                    pass
            self.world_cfg.__post_init__()

    def import_population_json(self, data: Dict[str, Any]) -> None:
        self._validate_import_schema(data)
        # Pre-validate brains/genes BEFORE mutating configs or resetting live world!
        raw_blobs = data.get("blobs") or []
        parsed_entries: List[Tuple[Genes, Dict[str, Any], int, int, int]] = []
        for bdata in raw_blobs:
            genes = Genes.from_dict(bdata.get("genes", {}) if isinstance(bdata.get("genes"), dict) else {})
            br_dict = bdata["brain"]
            # Dry-parse brain to catch schema errors before touching live world state
            BlobBrain.from_dict(br_dict, rng=np.random.default_rng(0))
            parsed_entries.append(
                (
                    genes,
                    br_dict,
                    max(1, int(bdata.get("generation", 1))),
                    max(0, int(bdata.get("age_days", 0))),
                    max(0, int(bdata.get("children", 0))),
                )
            )

        self._apply_imported_configs(data)
        self.reset_world(seed=data.get("seed"))
        if "day" in data and data["day"] is not None:
            self.day_number = max(1, int(data["day"]))
        self.tick_count = 0
        self.tick_in_day = 0

        if parsed_entries:
            self.blob_soa.clear()
            self.blobs.clear()
            self._blobs_by_id.clear()
            self._living_brains.clear()
            self._next_blob_id = 1
            if hasattr(self.multicell, "reset_all"):
                self.multicell.reset_all(len(parsed_entries))
            else:
                self.multicell = MulticellularGraph(
                    capacity=max(512, len(parsed_entries) + 128),
                    max_bonds=int(self.world_cfg.multicellular_max_bonds),
                    drag_size_cap=int(self.world_cfg.multicellular_drag_size_cap),
                    drag_exponent=float(self.world_cfg.multicellular_drag_exponent),
                    predation_refuge_coeff=float(self.world_cfg.multicellular_predation_refuge_coeff),
                    vascular_max_outflow_frac=float(self.world_cfg.multicellular_vascular_max_outflow_frac),
                    vascular_heat_loss_frac=float(self.world_cfg.multicellular_vascular_heat_loss_frac),
                    core_germ_shield_mult=float(self.world_cfg.multicellular_core_germ_shield_mult),
                    cheater_recip_threshold=float(self.world_cfg.multicellular_cheater_recip_threshold),
                    cheater_grace_ticks=int(self.world_cfg.multicellular_cheater_grace_ticks),
                    colony_transmission_mult=float(self.world_cfg.pathogen_colony_transmission_mult),
                )
            if self.oee is not None:
                self.oee = OEEMonitor()
            for genes, br_dict, gen, age_d, ch_cnt in parsed_entries:
                bx, by = self._sample_fertile_spawn_point(pad=18.0)
                brain = BlobBrain.from_dict(br_dict, rng=self.rng).adapt_to_config(self.net_cfg)
                blob = Blob(
                    blob_id=self._next_blob_id,
                    x=bx,
                    y=by,
                    brain=brain,
                    genes=genes,
                    generation=gen,
                )
                blob.age_days = age_d
                blob.children_count = ch_cnt
                self._next_blob_id += 1
                self._register_blob(blob)
                self.blobs.append(blob)
                blob._sim_idx = len(self.blobs) - 1
                if self.oee is not None:
                    self.oee.phylogeny.on_birth(blob.id, -1, self.day_number, gen, guild=blob.genes.guild_name())
            if self.blobs:
                self.selected_blob_id = self.blobs[0].id

        self._sync_static_blob_kin_arrays(self.blobs)
        if self.climate is not None:
            self.climate.update_fields(
                0,
                canopy_biomass=self.soil.canopy_biomass if self.soil is not None else None,
                humus_norm=self.soil.get_humus_norm() if self.soil is not None else None,
                shelter_buffer=self.soil.shelter_buffer if self.soil is not None else None,
                step_stochastic=False,
                day_number=self.day_number,
                time_of_day=self.time_of_day,
            )
        if self.soil is not None:
            self.soil.cumulative_sun_absorbed = 0.0
            self.soil.cumulative_soil_loss = 0.0
        init_e = self._compute_exact_system_energy()
        init_m = self._compute_exact_system_mineral()
        self.dual_ledger.reset(initial_energy=init_e, initial_mineral=init_m)
        self.initial_system_energy = init_e
        self.record_daily_snapshot()
        self.log_event("world", f"Population aus JSON geladen ({len(self.blobs)} Blobs).")

    def __getstate__(self) -> Dict[str, Any]:
        # Flush any compact L3 neural weights to logical BlobBrain arrays before pickling!
        pool = getattr(self, "_brain_pool", None)
        if pool is not None:
            if hasattr(pool, "flush_all"):
                pool.flush_all()
            elif hasattr(pool, "flush_weights"):
                pool.flush_weights()
        # Snapshot live BlobSoA values into Blob objects before pickling so restored views match bit-for-bit
        soa = getattr(self, "blob_soa", None)
        if soa is not None and soa.count > 0:
            life_arr = getattr(self, "_blob_food_eaten_life", None)
            for b in getattr(self, "blobs", ()):
                sidx = getattr(b, "_soa_idx", -1)
                if getattr(b, "_soa_ref", None) is soa and 0 <= sidx < soa.count:
                    soa.sync_to_blob(b, sidx)
                    if life_arr is not None and sidx < len(life_arr):
                        b.food_eaten_lifetime = float(life_arr[sidx])
        return self.__dict__.copy()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        # Re-bind lazy Blob views & zero-copy _kin_* aliases cleanly without overwriting live BlobSoA!
        soa = getattr(self, "blob_soa", None)
        blobs = getattr(self, "blobs", None) or []
        if soa is not None:
            n = len(blobs)
            ids_match = (
                soa.count == n
                and all(int(soa.id[i]) == int(blobs[i].id) for i in range(n))
            )
            if ids_match:
                if len(soa._blobs) < soa.capacity:
                    soa._blobs = [None] * soa.capacity
                soa._id_to_idx = {}
                for i, b in enumerate(blobs):
                    b.bind_soa(soa, i, sync_from_blob=False)
                    soa.sync_to_blob(b, i)
                    b._kin_ref = self
                    b._kin_idx = i
                    b._sim_idx = i
            else:
                soa.bind_blobs(blobs)
                for i, b in enumerate(blobs):
                    b._kin_ref = self
                    b._kin_idx = i
                    b._sim_idx = i
            self._bind_kin_aliases()
            for i, b in enumerate(blobs):
                self._kin_ids[i] = float(b.id)
        if getattr(self, "food_soa", None) is not None and not hasattr(self, "_foods_proxy"):
            self._foods_proxy = FoodListProxy(self.food_soa)
        if getattr(self, "dual_ledger", None) is not None:
            self.ledger = self.dual_ledger
        if not hasattr(self, "_ws_pack_u8") or self._ws_pack_u8 is None:
            self._ws_pack_u8 = np.empty(65536, dtype=np.uint8)
        if not hasattr(self, "_ws_v2_u8") or self._ws_v2_u8 is None:
            self._ws_v2_u8 = np.empty(131072, dtype=np.uint8)
        if not hasattr(self, "_b_csr_offsets") or self._b_csr_offsets is None:
            self._b_csr_offsets = np.empty(0, dtype=np.int32)
            self._f_csr_offsets = np.empty(0, dtype=np.int32)
        if not hasattr(self, "_sh_mx") or self._sh_mx is None:
            self._sh_mx = np.empty(64, dtype=np.float32)
            self._sh_my = np.empty(64, dtype=np.float32)
            self._sh_er = np.empty(64, dtype=np.float32)
        self._last_shelter_sig = None
        self._sh_count = 0
        self._sh_synced = False
        self._food_csr_version = -1
        self._food_csr_count = -1
        self._food_csr_next_id = -1
        self._food_csr_gw = 0
        self._food_csr_gh = 0
        self._food_partial_eat_dirty = False
        if not hasattr(self, "_empty_2d_f64") or self._empty_2d_f64 is None:
            self._empty_2d_f64 = np.empty((0, 0), dtype=np.float64)
        if not hasattr(self, "_ix_pher_diss_buf") or self._ix_pher_diss_buf is None:
            self._ix_pher_diss_buf = np.zeros(1, dtype=np.float64)
        if not hasattr(self, "_inspector_modq_cache"):
            self._inspector_modq_cache = (-1, -999, 0.0)
        if not hasattr(self, "_pending_mating_rl") or self._pending_mating_rl is None:
            self._pending_mating_rl = {}
        if not hasattr(self, "_forage_carc_eaters") or self._forage_carc_eaters is None:
            bc = max(256, self.blob_soa.capacity if getattr(self, "blob_soa", None) is not None else 256)
            self._forage_carc_eaters = np.empty(bc, dtype=np.int32)
            self._forage_carc_eater_count = np.zeros(1, dtype=np.int32)
        if not hasattr(self, "_rock_creator_ids") or not hasattr(self, "_rock_is_nest"):
            # Legacy checkpoints predate rock metadata buffers: derive them non-destructively from _rock_objs
            # (never rebuild here: v4 states may lack _rock_hp_buf and are migrated later by checkpoint loader).
            n_r = len(getattr(self, "_rock_x1", ()))
            rock_objs = list(getattr(self, "_rock_objs", []) or [])
            cid_arr = np.zeros(n_r, dtype=np.int32)
            nest_arr = np.zeros(n_r, dtype=np.bool_)
            for r_i in range(min(n_r, len(rock_objs))):
                ob_r = rock_objs[r_i]
                cid_arr[r_i] = int(getattr(ob_r, "creator_id", 0))
                nest_arr[r_i] = bool(getattr(ob_r, "gate_kind", "") == "nest" or getattr(ob_r, "is_shelter", False))
            self._rock_creator_ids = cid_arr
            self._rock_is_nest = nest_arr
            self._rock_creator_ids_cap = cid_arr.copy()
            self._rock_is_nest_cap = nest_arr.copy()
        _rock_cap_attrs = (
            "_rock_x1_cap", "_rock_y1_cap", "_rock_dx_cap", "_rock_dy_cap",
            "_rock_inv_len_sq_cap", "_rock_r_cap", "_rock_feeler_r2_cap",
            "_rock_hp_cap", "_rock_e_cap", "_rock_m_cap",
            "_rock_creator_ids_cap", "_rock_is_nest_cap",
        )
        if all(getattr(self, a, None) is not None for a in _rock_cap_attrs):
            self._rock_cap = min(len(getattr(self, a)) for a in _rock_cap_attrs)
        else:
            self._rock_cap = 0
        self._pool_epoch = int(getattr(self, "_pool_epoch", 1)) + 1
        self._brain_stats_dirty = True
        self._brain_costs_tick = -999
        self._active_h_tick = -999

    def close(self) -> None:
        """Release BatchedBrainPool executor threads and scratch buffers cleanly (Audit Bug #2 fix)."""
        if getattr(self, "_brain_pool", None) is not None:
            self._brain_pool.close()
