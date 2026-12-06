"""Versioned, compressed checkpoint / resume for century-scale Open-Ended simulation state.

Schema v5 strips transient Numba/pool scratch buffers and rolled-over coupling matrices before
serializing with ``zstandard`` (level 3, header ``BLCKPT5Z``) or fallback ``zlib`` (level 3,
header ``BLCKPT5G``), keeping 100-year checkpoints compact. Transparently loads and
sequentially migrates legacy uncompressed ``v2 -> v3 -> v4 -> v5`` checkpoints using a
restricted allowlisted unpickler and bounded decompression to prevent RCE and zip-bomb OOM.
Writes are atomic (unique temp file + ``os.fsync`` + ``os.replace``) and rotated by day number.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
from pathlib import Path
import pickle
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid
import zlib

import numpy as np

_log = logging.getLogger(__name__)

try:  # Optional fast zstd backend (Spec §5.3); falls back cleanly to stdlib zlib
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:
    _zstd = None

SCHEMA_VERSION: int = 5
MAGIC: str = "blob-checkpoint"
COMPRESSED_MAGIC_ZSTD: bytes = b"BLCKPT5Z"
COMPRESSED_MAGIC_ZLIB: bytes = b"BLCKPT5G"
COMPRESSION_LEVEL: int = 3
MAX_DECOMPRESSED_BYTES: int = 512 * 1024 * 1024  # 512 MiB decompression-bomb cap

_DAY_RE = re.compile(r"(?:^|[_-])day(\d+)(?:\D|$)", re.IGNORECASE)

# Transient scratch buffers on SimulationWorld stripped before pickling & restored in finally:
_TRANSIENT_WORLD_ATTRS: Tuple[str, ...] = (
    "_brain_pool",
    "_obs_batch_cache",
    "_last_actions_batch",
    "_ws_pack_u8",
    "_ws_v2_u8",
    "_living_brains",
    "_world_cfg_dict_cache",
    "_net_cfg_dict_cache",
    "_prefs_dict_cache",
    "_obstacles_dict_cache",
    "_food_grid_head",
    "_food_grid_next",
    "_blob_grid_head",
    "_blob_grid_next",
    "_b_csr_offsets",
    "_b_csr_idx",
    "_b_csr_x",
    "_b_csr_y",
    "_b_csr_reach",
    "_f_csr_offsets",
    "_f_csr_idx",
    "_f_csr_x",
    "_f_csr_y",
    "_f_csr_kind",
    "_f_csr_energy",
    "_forage_seed_blob",
    "_forage_seed_food",
    "_forage_seed_e",
    "_forage_seed_m",
    "_step_food_dig",
    "_step_det_dx",
    "_step_det_dy",
    "_step_foul_bal",
    "_step_food_nutr",
    "_step_voluntary_e",
    "_step_voluntary_f",
    "_step_kin_bonus",
    "_step_peer_counts",
    "_step_cooldown_active",
    "_food_nutritions",
)

# Strict allowlist for RestrictedUnpickler (prevents arbitrary code execution via crafted .pkl)
_ALLOWED_BUILTINS = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "range",
        "set",
        "slice",
        "str",
        "tuple",
    }
)
_ALLOWED_COLLECTIONS = frozenset({"deque", "OrderedDict", "defaultdict"})
_ALLOWED_COPYREG = frozenset({"_reconstructor"})
_ALLOWED_CODECS = frozenset({"encode"})
_ALLOWED_PATHLIB = frozenset({"Path", "PosixPath", "WindowsPath", "PurePosixPath", "PureWindowsPath"})
_ALLOWED_TYPES = frozenset({"SimpleNamespace"})
_BLOCKED_ATTR_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "os",
        "sys",
        "subprocess",
        "shutil",
        "importlib",
        "pickle",
        "builtins",
        "__builtins__",
    }
)

# version -> function(payload) -> payload upgraded to version + 1
MIGRATIONS: Dict[int, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}


class _RestrictedUnpickler(pickle.Unpickler):
    """Allowlisted pickle loader permitting only Blob Sim, NumPy, and safe stdlib data types."""

    def find_class(self, module: str, name: str) -> Any:
        if name in _BLOCKED_ATTR_NAMES or "." in name:
            raise pickle.UnpicklingError(f"Disallowed checkpoint global: {module}.{name}")

        if module == "builtins" and name in _ALLOWED_BUILTINS:
            return super().find_class(module, name)
        if module == "collections" and name in _ALLOWED_COLLECTIONS:
            return super().find_class(module, name)
        if module == "copyreg" and name in _ALLOWED_COPYREG:
            return super().find_class(module, name)
        if module == "_codecs" and name in _ALLOWED_CODECS:
            return super().find_class(module, name)
        if module in ("pathlib", "pathlib._local") and name in _ALLOWED_PATHLIB:
            return super().find_class(module, name)
        if module == "types" and name in _ALLOWED_TYPES:
            return super().find_class(module, name)

        if module == "numpy" or module.startswith("numpy."):
            obj = super().find_class(module, name)
            obj_mod = getattr(obj, "__module__", "")
            if isinstance(obj, type) or callable(obj):
                if obj_mod and not (obj_mod == "numpy" or obj_mod.startswith("numpy.") or obj_mod == "builtins"):
                    raise pickle.UnpicklingError(f"Disallowed re-exported global: {module}.{name} ({obj_mod})")
                return obj
            raise pickle.UnpicklingError(f"Disallowed numpy non-type global: {module}.{name}")

        if module == "blob_sim" or module.startswith("blob_sim."):
            obj = super().find_class(module, name)
            obj_mod = getattr(obj, "__module__", "")
            if isinstance(obj, type) and (obj_mod == "blob_sim" or obj_mod.startswith("blob_sim.")):
                return obj
            raise pickle.UnpicklingError(f"Disallowed blob_sim global: {module}.{name} ({obj_mod})")

        raise pickle.UnpicklingError(f"Disallowed checkpoint module/class: {module}.{name}")


def _restricted_pickle_loads(raw_pickle: bytes) -> Any:
    return _RestrictedUnpickler(io.BytesIO(raw_pickle)).load()


def _all_world_blobs(world: Any) -> List[Any]:
    blobs_list = list(getattr(world, "blobs", []) or [])
    blobs_by_id = getattr(world, "_blobs_by_id", None) or {}
    return list({id(b): b for b in blobs_list + list(blobs_by_id.values())}.values())


def _upgrade_dataclass_defaults(obj: Any, default_factory: Callable[[], Any]) -> None:
    """Populate any newly added v5 dataclass attributes without overwriting existing values."""
    if obj is None:
        return
    defaults = default_factory()
    for k, v in defaults.__dict__.items():
        if not hasattr(obj, k):
            setattr(obj, k, v)


def _migrate_v2_to_v3(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Upgrade schema v2 checkpoints (21 inputs / 2-pool soil) to schema v3 (25 inputs / 3-pool soil)."""
    world = payload.get("world")
    if world is not None:
        all_blobs = _all_world_blobs(world)
        net_cfg = getattr(world, "net_cfg", None)
        for b in all_blobs:
            if getattr(b, "brain", None) is not None and net_cfg is not None:
                b.brain = b.brain.adapt_to_config(net_cfg)
            if not hasattr(b, "_disgust_cooldown"):
                b._disgust_cooldown = 0
        world._living_brains = [b.brain for b in getattr(world, "blobs", []) if getattr(b, "alive", True)]
        world._obs_batch_cache = None
        world._step_food_dig = np.empty(0, dtype=np.float32)
        world._step_det_dx = np.empty(0, dtype=np.float32)
        world._step_det_dy = np.empty(0, dtype=np.float32)
        world._step_foul_bal = np.empty(0, dtype=np.float32)
        world._food_dirty = True
        if getattr(world, "soil", None) is not None and hasattr(world.soil, "set_swamp_obstacles"):
            world.soil.set_swamp_obstacles(getattr(world, "obstacles", []))
    return payload


def _migrate_v3_to_v4(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Upgrade schema v3 checkpoints (25x9) to schema v4 (32x12, speciation, creator-locked stash)."""
    from .neural import OUTPUT_DIM

    world = payload.get("world")
    if world is not None:
        wcfg = getattr(world, "world_cfg", None)
        if wcfg is not None and not hasattr(wcfg, "speciation_kinship_min"):
            wcfg.speciation_kinship_min = 0.15
        if hasattr(world, "invalidate_config_caches"):
            world.invalidate_config_caches()

        net_cfg = getattr(world, "net_cfg", None)
        all_blobs = _all_world_blobs(world)
        for b in all_blobs:
            if getattr(b, "brain", None) is not None and net_cfg is not None:
                b.brain = b.brain.adapt_to_config(net_cfg)
            for attr in ("_nest_action", "_jaw_gate", "_mate_ready"):
                if not hasattr(b, attr):
                    setattr(b, attr, 0.0)
        world._living_brains = [b.brain for b in getattr(world, "blobs", []) if getattr(b, "alive", True)]

        if getattr(world, "_brain_pool", None) is not None:
            world._brain_pool.invalidate()

        legacy_foods = world.__dict__.get("foods")
        if isinstance(legacy_foods, list):
            for food in legacy_foods:
                if not hasattr(food, "creator_id"):
                    food.creator_id = 0
        world._food_dirty = True

        world._obs_batch_cache = None
        world._last_actions_batch = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        for f32_buf in (
            "_step_food_dig",
            "_step_det_dx",
            "_step_det_dy",
            "_step_foul_bal",
            "_step_food_nutr",
            "_step_voluntary_e",
            "_step_voluntary_f",
            "_step_kin_bonus",
            "_food_nutritions",
        ):
            setattr(world, f32_buf, np.empty(0, dtype=np.float32))
        world._step_peer_counts = np.empty(0, dtype=np.int32)
        world._step_cooldown_active = np.empty(0, dtype=np.bool_)
        for counter in (
            "sexual_births_today",
            "clonal_births_today",
            "total_sexual_births_all_time",
            "total_clonal_births_all_time",
        ):
            if not hasattr(world, counter):
                setattr(world, counter, 0)
    return payload


def _migrate_v4_to_v5(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Upgrade schema v4 checkpoints (32x12) to schema v5 (48x16 masked supernet + Pure-SoA P1-P8).

    - Upgrades all legacy brains via ``BlobBrain.from_legacy_32x12`` (pre-baking ``W_eff``).
    - Migrates legacy list-based ``foods`` and ``blobs`` into Pure-SoA ``FoodSoA`` + ``FoodListProxy``
      and ``BlobSoA`` with canonical v5 attribute names (``mineral_cap``, ``is_torpor``,
      ``infection_*``, ``symbiont_*``).
    - Seeds missing P1-P7 subsystems (``DualConservationLedger`` + ``ledger`` alias,
      ``PlanetaryClimateEngine`` synchronized to resumed tick/day, ``SeedBankSoA``,
      ``GutSeedBuffer``, ``PathogenPool``, ``MulticellularGraph``, v5 ``SoilGrid`` fields,
      ``Obstacle.mineral_store``) and rebases dual conservation so exact drift == 0.0 at resume.
    - Upgrades ``OEEMonitor`` to OEE v2 and ``SimulationTelemetryLogger`` to multi-resolution v5.
    """
    from .climate import PlanetaryClimateEngine
    from .config import NetworkConfig, WorldConfig
    from .entities import (
        FOOD_KIND_CODES,
        IMMUNE_MEM_SLOTS,
        LIFE_STAGE_ADULT,
        MHC_DIM,
        MHC_RADIUS,
        BlobSoA,
    )
    from .flora import (
        FOOD_KIND_FRUIT,
        FOOD_KIND_GOLDEN,
        FoodListProxy,
        FoodSoA,
        GutSeedBuffer,
        SeedBankSoA,
    )
    from .multicellular import MulticellularGraph
    from .neural import INPUT_DIM, OUTPUT_DIM, BlobBrain
    from .pathogens import PathogenPool
    from .thermodynamics import DualConservationLedger

    world = payload.get("world")
    if world is not None:
        wdict = world.__dict__
        # Extract legacy raw attributes that became @property descriptors in v5
        legacy_foods = wdict.pop("foods", None)
        legacy_next_food_id = wdict.pop("_next_food_id", None)
        wdict.pop("initial_system_energy", None)
        wdict.pop("cumulative_dissipation", None)
        wdict.pop("cumulative_external_energy_in", None)

        wcfg = getattr(world, "world_cfg", None)
        net_cfg = getattr(world, "net_cfg", None)
        _upgrade_dataclass_defaults(wcfg, WorldConfig)
        _upgrade_dataclass_defaults(net_cfg, NetworkConfig)
        if hasattr(world, "invalidate_config_caches"):
            world.invalidate_config_caches()

        # 1. Upgrade every BlobBrain (32x12 -> 48x16 masked supernet) and legacy Blob fields
        all_blobs = _all_world_blobs(world)
        for b in all_blobs:
            b._soa_ref = None
            b._soa_idx = -1
            b._kin_ref = None
            b._kin_idx = -1
            br = getattr(b, "brain", None)
            if br is not None:
                in_d = int(br.weights[0].shape[0]) if getattr(br, "weights", None) else 0
                out_d = int(br.weights[-1].shape[1]) if getattr(br, "weights", None) else 0
                rec_d = int(
                    getattr(br, "recurrent_dim", 0)
                    or getattr(getattr(br, "config", None), "recurrent_dim", 0)
                    or 0
                )
                needs_pad = (
                    (in_d < INPUT_DIM + rec_d)
                    or (out_d < OUTPUT_DIM + rec_d)
                    or (not hasattr(br, "_is_fully_dense"))
                )
                if needs_pad:
                    br_rng = getattr(br, "rng", None) or np.random.default_rng()
                    if isinstance(br, BlobBrain):
                        if not hasattr(br, "_pool_ref"):
                            br._pool_ref = None
                        b.brain = BlobBrain.from_legacy_32x12(br, config=net_cfg, rng=br_rng)
                    else:
                        b.brain = BlobBrain.from_legacy_32x12(
                            br.weights,
                            biases=getattr(br, "biases", None),
                            config=net_cfg,
                            innate_weights=getattr(br, "innate_weights", None),
                            innate_biases=getattr(br, "innate_biases", None),
                            hidden_state=getattr(br, "hidden_state", None),
                            rng=br_rng,
                        )
                elif net_cfg is not None:
                    b.brain = br.adapt_to_config(net_cfg)
                if hasattr(b.brain, "rebake_effective_weights"):
                    b.brain.rebake_effective_weights()

            # Ensure canonical v5 Genes and Blob backing fields exist cleanly
            g = getattr(b, "genes", None)
            if g is not None and hasattr(g, "__setstate__"):
                g.__setstate__(dict(g.__dict__))
            bd = b.__dict__
            m_cap = float(getattr(b, "mineral_cap", 1.5))
            if "_surplus_energy" not in bd:
                b._surplus_energy = 0.0
            if "_mineral" not in bd:
                b._mineral = min(m_cap, 0.55 * m_cap)
            if "_stomach_mineral" not in bd:
                b._stomach_mineral = 0.0
            if "_surplus_mineral" not in bd:
                b._surplus_mineral = 0.0
            if "_is_torpor" not in bd:
                b._is_torpor = False
            if "_tpc_mult" not in bd:
                b._tpc_mult = 1.0
            if "_life_stage" not in bd:
                b._life_stage = LIFE_STAGE_ADULT
            if "_imm_mem" not in bd:
                imm_mem = np.zeros((IMMUNE_MEM_SLOTS, MHC_DIM), dtype=np.float32)
                imm_mem[:, 0] = np.float32(MHC_RADIUS)
                b._imm_mem = imm_mem
            if "_imm_mem_w" not in bd:
                b._imm_mem_w = np.zeros(IMMUNE_MEM_SLOTS, dtype=np.float32)
            if "_infection_strain" not in bd:
                b._infection_strain = -1
            if "_infection_load" not in bd:
                b._infection_load = 0.0
            if "_infection_energy" not in bd:
                b._infection_energy = 0.0
            if "_infection_mineral" not in bd:
                b._infection_mineral = 0.0
            if "_symbiont_strain" not in bd:
                b._symbiont_strain = -1
            if "_symbiont_trait" not in bd:
                b._symbiont_trait = 0
            if "_symbiont_strength" not in bd:
                b._symbiont_strength = 0.0
            if "_lineage_id" not in bd:
                b._lineage_id = int(getattr(b, "id", 0))
            if "_parent_lineage_id" not in bd:
                b._parent_lineage_id = -1
            for act_attr in ("_torpor_drive", "_pheromone_emit", "_adhesion_drive", "_neuromodulator"):
                if act_attr not in bd:
                    setattr(b, act_attr, 0.0)

        living_blobs = [b for b in getattr(world, "blobs", []) if getattr(b, "alive", True)]
        world.blobs = living_blobs
        world._blobs_by_id = {int(b.id): b for b in living_blobs}
        world._living_brains = [b.brain for b in living_blobs]

        # 2. Ensure SoilGrid v5 mineral, toxin, Janzen-Connell & 3-ch pheromone layers exist
        soil = getattr(world, "soil", None)
        ny, nx = (60, 80)
        if soil is not None:
            if hasattr(soil, "__setstate__"):
                soil.__setstate__(dict(soil.__dict__))
            soil.nutrients = np.asarray(soil.nutrients, dtype=np.float64)
            ny, nx = int(soil.nutrients.shape[0]), int(soil.nutrients.shape[1])
            soil.humus = np.asarray(getattr(soil, "humus", np.zeros((ny, nx), dtype=np.float64)), dtype=np.float64)
            soil.detritus = np.asarray(getattr(soil, "detritus", np.zeros((ny, nx), dtype=np.float64)), dtype=np.float64)
            if getattr(soil, "mineral_inorg", None) is None:
                soil.mineral_inorg = np.full((ny, nx), 0.45, dtype=np.float64)
            if getattr(soil, "mineral_org", None) is None:
                soil.mineral_org = np.full((ny, nx), 0.15, dtype=np.float64)
            if getattr(soil, "chem_toxin_energy", None) is None:
                soil.chem_toxin_energy = np.zeros((ny, nx), dtype=np.float64)
            if getattr(soil, "chem_toxin_vec", None) is None:
                soil.chem_toxin_vec = np.zeros((ny, nx, 4), dtype=np.float32)
            if getattr(soil, "last_flora_vec", None) is None:
                soil.last_flora_vec = np.zeros((ny, nx, 4), dtype=np.float32)
            if getattr(soil, "jc_fouling", None) is None:
                soil.jc_fouling = np.zeros((ny, nx), dtype=np.float32)
            if getattr(soil, "pheromones", None) is None:
                soil.pheromones = np.zeros((3, ny, nx), dtype=np.float32)
            if getattr(soil, "shelter_buffer", None) is None:
                soil.shelter_buffer = np.zeros((ny, nx), dtype=np.float32)
            if getattr(soil, "canopy_biomass", None) is None:
                soil.canopy_biomass = np.zeros((ny, nx), dtype=np.float32)
            # Rebase soil cumulative solar/loss accumulators cleanly for v5 DualConservationLedger
            soil.cumulative_sun_absorbed = 0.0
            soil.cumulative_soil_loss = 0.0

        # 3. Ensure Obstacle.mineral_store exists while preserving exact obs.stored_energy
        obstacles = list(getattr(world, "obstacles", []) or [])
        for ob in obstacles:
            if not hasattr(ob, "mineral_store"):
                ob.mineral_store = 0.0

        # 4. Migrate FoodSoA + FoodListProxy, SeedBankSoA, GutSeedBuffer
        if not hasattr(world, "food_soa") or world.food_soa is None:
            n_legacy_foods = len(legacy_foods) if isinstance(legacy_foods, list) else 0
            fsoa = FoodSoA(initial_cap=max(2048, n_legacy_foods + 256))
            max_fid = int(legacy_next_food_id or 1)
            if isinstance(legacy_foods, list):
                for f in legacy_foods:
                    is_gold = bool(getattr(f, "golden", False))
                    kname = str(getattr(f, "kind", "fruit"))
                    kcode = FOOD_KIND_GOLDEN if is_gold else int(FOOD_KIND_CODES.get(kname, FOOD_KIND_FRUIT))
                    nutr = max(0.0, float(getattr(f, "nutrition", 1.0)))
                    max_e = max(nutr, float(getattr(f, "target_nutrition", nutr)))
                    m_val = float(getattr(f, "mineral", nutr * 0.22))
                    tr = getattr(f, "tile_row", None)
                    tc = getattr(f, "tile_col", None)
                    fid_raw = getattr(f, "id", None)
                    fid = int(fid_raw) if fid_raw is not None else None
                    if fid is not None and fid >= max_fid:
                        max_fid = fid + 1
                    fsoa.add_food(
                        x=float(getattr(f, "x", 0.0)),
                        y=float(getattr(f, "y", 0.0)),
                        energy=nutr,
                        mineral=m_val,
                        kind_code=kcode,
                        golden=is_gold,
                        tile_row=-1 if tr is None else int(tr),
                        tile_col=-1 if tc is None else int(tc),
                        age=int(getattr(f, "age_ticks", 0)),
                        max_energy=max_e,
                        on_soil_tile=bool(getattr(f, "on_soil_tile", False)),
                        creator_id=int(getattr(f, "creator_id", 0)),
                        food_id=fid,
                    )
            fsoa._next_id = max(int(fsoa._next_id), max_fid)
            world.food_soa = fsoa
        if not hasattr(world, "_foods_proxy") or world._foods_proxy is None:
            world._foods_proxy = FoodListProxy(world.food_soa)

        if not hasattr(world, "seed_bank") or world.seed_bank is None:
            sb_cap = max(512, int(getattr(wcfg, "seed_bank_capacity", 4096)))
            world.seed_bank = SeedBankSoA(ny=ny, nx=nx, cap=sb_cap)
        if not hasattr(world, "gut_seeds") or world.gut_seeds is None:
            world.gut_seeds = GutSeedBuffer(initial_cap=256)

        # 5. Initialize missing P2, P4, P7 subsystems and sync climate to resumed tick/day
        seed_val = int(getattr(world, "seed", 42) or 42)
        if not hasattr(world, "climate") or world.climate is None:
            if isinstance(wcfg, WorldConfig):
                clim_cfg = wcfg
            else:
                clim_cfg = WorldConfig()
                if wcfg is not None:
                    for k, v in getattr(wcfg, "__dict__", {}).items():
                        if hasattr(clim_cfg, k):
                            with contextlib.suppress(AttributeError):
                                setattr(clim_cfg, k, v)
            clim = PlanetaryClimateEngine(world_cfg=clim_cfg, seed=seed_val, ny=ny, nx=nx)
            resumed_tick = max(0, int(getattr(world, "tick_count", 0)))
            resumed_day = max(1, int(getattr(world, "day_number", 1)))
            clim._last_day_stepped = max(0, resumed_day - 1)
            clim._last_tectonic_year = max(0, (resumed_day - 1) // max(1, clim.days_per_year))
            clim.update_fields(tick=resumed_tick, step_stochastic=False)
            world.climate = clim

        if not hasattr(world, "pathogens") or world.pathogens is None:
            max_str = int(getattr(wcfg, "pathogen_max_strains", 512))
            world.pathogens = PathogenPool(max_strains=max_str, ny=ny, nx=nx)

        init_cap = max(512, len(living_blobs) + 128)
        if not hasattr(world, "multicell") or world.multicell is None:
            world.multicell = MulticellularGraph(capacity=max(512, len(all_blobs) * 2))

        # 6. Build BlobSoA and all required v5 Pure-SoA world scratch/CSR/rock buffers
        if not hasattr(world, "blob_soa") or world.blob_soa is None:
            world.blob_soa = BlobSoA(initial_cap=init_cap)
        world._next_flora_strain_id = int(getattr(world, "_next_flora_strain_id", 1))
        world._ws_food_bump_count = int(getattr(world, "_ws_food_bump_count", 0))
        if not hasattr(world, "_dummy_i32_1"):
            world._dummy_i32_1 = np.full(1, -1, dtype=np.int32)
        if not hasattr(world, "_dummy_i32_0"):
            world._dummy_i32_0 = np.empty(0, dtype=np.int32)
        if not hasattr(world, "_dummy_f32_0"):
            world._dummy_f32_0 = np.empty(0, dtype=np.float32)
        if not hasattr(world, "_food_extra_reaches_buf"):
            world._food_extra_reaches_buf = np.empty(max(2048, world.food_soa.capacity), dtype=np.float32)
        for rk_attr, dt in (
            ("_rock_hp_buf", np.float64),
            ("_rock_e_buf", np.float64),
            ("_rock_m_buf", np.float64),
            ("_rock_x1_cap", np.float32),
            ("_rock_y1_cap", np.float32),
            ("_rock_dx_cap", np.float32),
            ("_rock_dy_cap", np.float32),
            ("_rock_inv_len_sq_cap", np.float32),
            ("_rock_r_cap", np.float32),
            ("_rock_feeler_r2_cap", np.float32),
            ("_rock_hp_cap", np.float64),
            ("_rock_e_cap", np.float64),
            ("_rock_m_cap", np.float64),
        ):
            if not hasattr(world, rk_attr) or getattr(world, rk_attr) is None:
                setattr(world, rk_attr, np.empty(0, dtype=dt))
        world._rock_objs = []
        world._rock_x1 = np.empty(0, dtype=np.float32)
        world._rock_cap = 0
        world._multicell_dirty = True

        # Create DualConservationLedger (plus world.ledger alias) before binding/stepping
        tol = float(getattr(wcfg, "conservation_tolerance", 1e-9))
        if not hasattr(world, "dual_ledger") or world.dual_ledger is None:
            world.dual_ledger = DualConservationLedger(tolerance=tol)
        world.ledger = world.dual_ledger

        # Allocate step scratch, bind BlobSoA + kin aliases, rebuild obstacle CSR
        if hasattr(world, "_alloc_step_scratch"):
            world._alloc_step_scratch(init_cap, max(2048, world.food_soa.capacity))
        if hasattr(world, "_bind_kin_aliases"):
            world._bind_kin_aliases()
        if hasattr(world, "_sync_static_blob_kin_arrays"):
            world._sync_static_blob_kin_arrays(living_blobs)
        if hasattr(world, "_rebuild_obstacle_arrays"):
            world._rebuild_obstacle_arrays()

        # Rebase DualConservationLedger so both drift_error_exact and mineral_drift == 0.0 on resume
        if hasattr(world, "get_energy_ledger") and hasattr(world, "get_mineral_ledger"):
            try:
                exact_e = float(world.get_energy_ledger(round_display=False)["system_energy"])
                exact_m = float(world.get_mineral_ledger()["system_mineral"])
                world.dual_ledger.reset(initial_energy=exact_e, initial_mineral=exact_m)
            except Exception as exc:
                _log.warning("DualConservationLedger rebase failed during v4->v5 migration: %s", exc)

        # 7. Upgrade OEE monitor & Telemetry logger to v5 structures
        oee = getattr(world, "oee", None)
        if oee is not None and hasattr(oee, "ensure_v2_state"):
            oee.ensure_v2_state()
        telemetry = getattr(world, "telemetry", None)
        if telemetry is not None and hasattr(telemetry, "__setstate__"):
            telemetry.__setstate__(dict(telemetry.__dict__))

        if getattr(world, "_brain_pool", None) is not None:
            world._brain_pool.invalidate()
        world._obs_batch_cache = None
        world._last_actions_batch = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        world._food_dirty = True
        world._food_csr_version = -1

    mon = payload.get("monitor")
    world_oee = getattr(world, "oee", None) if world is not None else None
    if mon is not None and mon is not world_oee and hasattr(mon, "ensure_v2_state"):
        mon.ensure_v2_state()
    return payload


MIGRATIONS[2] = _migrate_v2_to_v3
MIGRATIONS[3] = _migrate_v3_to_v4
MIGRATIONS[4] = _migrate_v4_to_v5


def _sync_pool_into_brains(world: Any) -> None:
    """Flush batched RL + ABCD somatic updates from ``_brain_pool`` back into individual ``BlobBrain``s."""
    pool = getattr(world, "_brain_pool", None)
    if pool is None:
        return
    if hasattr(pool, "flush_all"):
        pool.flush_all()
    else:
        if getattr(pool, "_abcd_ptr", 0) > 0 and hasattr(pool, "flush_abcd_plasticity"):
            pool.flush_abcd_plasticity(fuse_pg=True, sync_logical=True)
        if hasattr(pool, "flush_weights"):
            pool.flush_weights()

    bound = getattr(pool, "_last_bound_brains", None) or []
    w_cap = getattr(pool, "_W_cap", None)
    if not w_cap:
        return
    n_slots = len(w_cap[0])
    b_cap = getattr(pool, "_B_cap", None)
    wi_cap = getattr(pool, "_W_innate_cap", None)
    bi_cap = getattr(pool, "_B_innate_cap", None)
    h_cap = getattr(pool, "_H_cap", None)
    nm_cap = getattr(pool, "_node_masks_cap", None)
    cm_cap = getattr(pool, "_conn_masks_cap", None)
    rm_cap = getattr(pool, "_rec_mask_cap", None)
    rb_cap = getattr(pool, "_reward_baseline_cap", None)
    rb_dense_cap = getattr(pool, "_reward_baseline_dense_cap", None)

    for slot, br in enumerate(bound):
        if slot >= n_slots:
            break
        n_lay = min(len(w_cap), len(br.weights))
        for lay in range(n_lay):
            src_w = w_cap[lay][slot]
            if br.weights[lay].shape == src_w.shape:
                np.copyto(br.weights[lay], src_w)
            else:
                br.weights[lay] = src_w.copy()
            if b_cap and lay < len(b_cap):
                src_b = b_cap[lay][slot]
                if br.biases[lay].shape == src_b.shape:
                    np.copyto(br.biases[lay], src_b)
                else:
                    br.biases[lay] = src_b.copy()
            if wi_cap and lay < len(wi_cap) and getattr(br, "innate_weights", None):
                src_wi = wi_cap[lay][slot]
                if br.innate_weights[lay].shape == src_wi.shape:
                    np.copyto(br.innate_weights[lay], src_wi)
                else:
                    br.innate_weights[lay] = src_wi.copy()
                if bi_cap and lay < len(bi_cap) and getattr(br, "innate_biases", None):
                    src_bi = bi_cap[lay][slot]
                    if br.innate_biases[lay].shape == src_bi.shape:
                        np.copyto(br.innate_biases[lay], src_bi)
                    else:
                        br.innate_biases[lay] = src_bi.copy()
            if cm_cap and lay < len(cm_cap) and getattr(br, "conn_masks", None) and lay < len(br.conn_masks):
                src_cm = cm_cap[lay][slot]
                if br.conn_masks[lay].shape == src_cm.shape:
                    np.copyto(br.conn_masks[lay], src_cm)
                else:
                    br.conn_masks[lay] = src_cm.copy()
            if nm_cap and lay < len(nm_cap) and getattr(br, "node_masks", None) and lay < len(br.node_masks):
                src_nm = nm_cap[lay][slot]
                if br.node_masks[lay].shape == src_nm.shape:
                    np.copyto(br.node_masks[lay], src_nm)
                else:
                    br.node_masks[lay] = src_nm.copy()
        if (
            getattr(pool, "_recurrent_dim", 0) > 0
            and getattr(br, "hidden_state", None) is not None
            and h_cap is not None
            and len(h_cap) > slot
        ):
            n_copy = min(len(br.hidden_state), h_cap.shape[1])
            br.hidden_state[:n_copy] = h_cap[slot, :n_copy]
        if rm_cap is not None and len(rm_cap) > slot and getattr(br, "rec_mask", None) is not None:
            n_copy = min(len(br.rec_mask), rm_cap.shape[1])
            br.rec_mask[:n_copy] = rm_cap[slot, :n_copy]
        val_ev = float(rb_cap[slot]) if (rb_cap is not None and slot < len(rb_cap)) else float(br.reward_baseline_event)
        val_de = float(rb_dense_cap[slot]) if (rb_dense_cap is not None and slot < len(rb_dense_cap)) else float(br.reward_baseline_dense)
        br._reward_baseline_event = val_ev
        br._reward_baseline_dense = val_de
        br._reward_baseline = val_ev + val_de


def _compress_payload(raw_bytes: bytes, prefer_zstd: bool = True) -> bytes:
    """Compress serialized pickle bytes with zstd (preferred) or zlib level 3 + 8-byte magic header."""
    if prefer_zstd and _zstd is not None:
        cctx = _zstd.ZstdCompressor(level=COMPRESSION_LEVEL)
        return COMPRESSED_MAGIC_ZSTD + cctx.compress(raw_bytes)
    return COMPRESSED_MAGIC_ZLIB + zlib.compress(raw_bytes, level=COMPRESSION_LEVEL)


def _decompress_payload(data: bytes, max_bytes: int = MAX_DECOMPRESSED_BYTES) -> bytes:
    """Auto-detect ``BLCKPT5Z``, ``BLCKPT5G``, or legacy uncompressed bytes with bomb protection."""
    if data.startswith(COMPRESSED_MAGIC_ZSTD):
        if _zstd is None:
            raise RuntimeError("Checkpoint is zstandard-compressed (BLCKPT5Z) but 'zstandard' is not installed")
        body = data[len(COMPRESSED_MAGIC_ZSTD) :]
        dctx = _zstd.ZstdDecompressor()
        chunks: List[bytes] = []
        total = 0
        try:
            with dctx.stream_reader(io.BytesIO(body)) as reader:
                while True:
                    chunk = reader.read(256 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Checkpoint exceeds max decompressed size ({max_bytes} bytes)")
                    chunks.append(chunk)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Corrupted zstd checkpoint stream: {exc}") from exc
        return b"".join(chunks)

    if data.startswith(COMPRESSED_MAGIC_ZLIB):
        body = data[len(COMPRESSED_MAGIC_ZLIB) :]
        try:
            dobj = zlib.decompressobj()
            out = dobj.decompress(body, max_bytes + 1)
            if len(out) > max_bytes or dobj.unconsumed_tail:
                raise ValueError(f"Checkpoint exceeds max decompressed size ({max_bytes} bytes)")
            tail = dobj.flush()
            if len(out) + len(tail) > max_bytes:
                raise ValueError(f"Checkpoint exceeds max decompressed size ({max_bytes} bytes)")
            if not dobj.eof:
                raise ValueError("Truncated zlib checkpoint stream")
            return out + tail
        except ValueError:
            raise
        except zlib.error as exc:
            raise ValueError(f"Corrupted zlib checkpoint stream: {exc}") from exc

    if len(data) > max_bytes:
        raise ValueError(f"Checkpoint exceeds max allowed size ({max_bytes} bytes)")
    return data


def inspect_checkpoint_compression(path: os.PathLike) -> str:
    """Return ``'zstd'``, ``'zlib'``, or ``'raw'`` for a checkpoint file on disk."""
    with Path(path).open("rb") as fh:
        hdr = fh.read(8)
    if hdr == COMPRESSED_MAGIC_ZSTD:
        return "zstd"
    if hdr == COMPRESSED_MAGIC_ZLIB:
        return "zlib"
    return "raw"


def _parse_day_from_filename(name: str) -> Optional[int]:
    m = _DAY_RE.search(name)
    if m is None:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def peek_checkpoint_metadata(path: os.PathLike) -> Dict[str, Any]:
    """Return lightweight checkpoint metadata from disk without deserializing pickle state."""
    p = Path(path)
    st = p.stat()
    comp = "raw"
    with contextlib.suppress(OSError):
        comp = inspect_checkpoint_compression(p)
    return {
        "name": p.name,
        "day": _parse_day_from_filename(p.name),
        "size_bytes": int(st.st_size),
        "mtime": float(st.st_mtime),
        "compression": comp,
    }


def save_checkpoint(
    world: Any,
    path: os.PathLike,
    monitor: Any = None,
    extra: Optional[Dict[str, Any]] = None,
    *,
    compress: bool = True,
) -> Path:
    """Atomically save a compact compressed Schema v5 checkpoint while keeping ``world`` live."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _sync_pool_into_brains(world)

    telemetry = getattr(world, "telemetry", None)
    if telemetry is not None and hasattr(telemetry, "strip_historical_coupling"):
        telemetry.strip_historical_coupling()

    # Detach transient scratch buffers and brain pool refs cleanly (restored in finally:)
    saved_attrs: Dict[str, Any] = {}
    for attr in _TRANSIENT_WORLD_ATTRS:
        if hasattr(world, attr):
            saved_attrs[attr] = getattr(world, attr)
            setattr(world, attr, None)

    all_blobs = _all_world_blobs(world)
    brains = [b.brain for b in all_blobs if getattr(b, "brain", None) is not None]
    refs = [getattr(br, "_pool_ref", None) for br in brains]
    for br in brains:
        br._pool_ref = None

    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        payload = {
            "magic": MAGIC,
            "schema": SCHEMA_VERSION,
            "saved_at": time.time(),
            "day": int(getattr(world, "day_number", 0)),
            "tick": int(getattr(world, "tick_count", 0)),
            "world": world,
            "np_random_state": np.random.get_state(),
            "monitor": monitor,
            "extra": extra or {},
        }
        raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        out_bytes = _compress_payload(raw) if compress else raw
        with tmp.open("wb") as fh:
            fh.write(out_bytes)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
        raise
    finally:
        for attr, val in saved_attrs.items():
            setattr(world, attr, val)
        for br, ref in zip(brains, refs, strict=False):
            br._pool_ref = ref
    return path


def load_checkpoint(path: os.PathLike) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load, decompress, validate, and sequentially migrate a checkpoint to Schema v5.

    Returns ``(world, monitor, extra)``.
    """
    from .neural import OUTPUT_DIM, BatchedBrainPool

    ckpt_path = Path(path)
    try:
        raw_file = ckpt_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read checkpoint {ckpt_path}: {exc}") from exc

    if not raw_file:
        raise ValueError(f"Checkpoint file is empty: {ckpt_path}")

    raw_pickle = _decompress_payload(raw_file)
    try:
        payload = _restricted_pickle_loads(raw_pickle)
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, TypeError, IndexError, KeyError) as exc:
        raise ValueError(f"Invalid or corrupted checkpoint {ckpt_path}: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("magic") != MAGIC:
        raise ValueError(f"{ckpt_path} is not a blob checkpoint")

    schema = payload.get("schema")
    if not isinstance(schema, int) or isinstance(schema, bool):
        raise ValueError(f"Invalid checkpoint schema version in {ckpt_path}: {schema!r}")

    migrated = False
    while schema < SCHEMA_VERSION:
        mig = MIGRATIONS.get(schema)
        if mig is None:
            raise ValueError(f"no migration from checkpoint schema {schema}")
        payload = mig(payload)
        schema += 1
        payload["schema"] = schema
        migrated = True
    if schema > SCHEMA_VERSION:
        raise ValueError("checkpoint was written by a newer code version")

    world = payload.get("world")
    if world is not None:
        soil = getattr(world, "soil", None)
        if soil is not None:
            soil.nutrients = np.asarray(soil.nutrients, dtype=np.float64)
            soil.humus = np.asarray(getattr(soil, "humus", np.zeros_like(soil.nutrients)), dtype=np.float64)
            soil.detritus = np.asarray(soil.detritus, dtype=np.float64)
            if getattr(soil, "_delta_buf", None) is not None:
                soil._delta_buf = np.asarray(soil._delta_buf, dtype=np.float64)
            for m_attr in ("mineral_inorg", "mineral_org", "chem_toxin_energy"):
                m_arr = getattr(soil, m_attr, None)
                if m_arr is not None:
                    setattr(soil, m_attr, np.asarray(m_arr, dtype=np.float64))

        for attr in ("_kin_energies", "_kin_foods_today", "_kin_surplus_foods"):
            arr = getattr(world, attr, None)
            if arr is not None:
                setattr(world, attr, np.asarray(arr, dtype=np.float64))

        # Re-initialize stripped transient buffers cleanly
        world._brain_pool = BatchedBrainPool()
        world._obs_batch_cache = None
        world._last_actions_batch = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        if getattr(world, "_ws_pack_u8", None) is None:
            world._ws_pack_u8 = np.empty(65536, dtype=np.uint8)
        if getattr(world, "_ws_v2_u8", None) is None:
            world._ws_v2_u8 = np.empty(131072, dtype=np.uint8)
        if getattr(world, "_food_grid_head", None) is None:
            world._food_grid_head = np.empty(0, dtype=np.int32)
            world._food_grid_next = np.empty(0, dtype=np.int32)
            world._blob_grid_head = np.empty(0, dtype=np.int32)
            world._blob_grid_next = np.empty(0, dtype=np.int32)
        if getattr(world, "_b_csr_offsets", None) is None:
            world._b_csr_offsets = np.empty(0, dtype=np.int32)
            world._f_csr_offsets = np.empty(0, dtype=np.int32)

        blob_cap = max(
            256,
            int(getattr(getattr(world, "blob_soa", None), "capacity", 0) or len(getattr(world, "blobs", []))),
        )
        food_cap = max(
            512,
            int(getattr(getattr(world, "food_soa", None), "capacity", 0) or 2048),
        )
        if hasattr(world, "_alloc_step_scratch"):
            world._alloc_step_scratch(blob_cap, food_cap)
        for f32_buf in (
            "_step_food_dig",
            "_step_det_dx",
            "_step_det_dy",
            "_step_foul_bal",
            "_step_food_nutr",
            "_step_voluntary_e",
            "_step_voluntary_f",
            "_step_kin_bonus",
            "_food_nutritions",
        ):
            if getattr(world, f32_buf, None) is None:
                setattr(world, f32_buf, np.empty(0, dtype=np.float32))
        if getattr(world, "_step_peer_counts", None) is None:
            world._step_peer_counts = np.empty(0, dtype=np.int32)
        if getattr(world, "_step_cooldown_active", None) is None:
            world._step_cooldown_active = np.empty(0, dtype=np.bool_)

        all_blobs = _all_world_blobs(world)
        for b in all_blobs:
            if getattr(b, "brain", None) is not None:
                b.brain._pool_ref = None
        world._living_brains = [b.brain for b in getattr(world, "blobs", []) if getattr(b, "alive", True)]

        # Preserve intact BlobSoA dynamic columns (disgust_pain, prev_food_prox, last_actions)
        # when SimulationWorld.__setstate__ already cleanly bound matching v5 SoA slots.
        soa = getattr(world, "blob_soa", None)
        blobs_list = getattr(world, "blobs", []) or []
        soa_clean = (
            not migrated
            and soa is not None
            and not getattr(world, "_has_dead_blobs", False)
            and getattr(world, "_kin_populated", False)
            and soa.count == len(blobs_list)
            and all(int(soa.id[i]) == int(blobs_list[i].id) for i in range(len(blobs_list)))
        )
        world._kin_static_dirty = not soa_clean
        world._food_dirty = True

    if "np_random_state" in payload and payload["np_random_state"] is not None:
        np.random.set_state(payload["np_random_state"])
    return world, payload.get("monitor"), payload.get("extra", {})


def _ckpt_sort_key(p: Path) -> Tuple[int, int, float, str]:
    day = _parse_day_from_filename(p.name)
    try:
        mt = p.stat().st_mtime
    except OSError:
        mt = 0.0
    # Files with parsed day number sort numerically by day; others fall back to mtime
    return (1 if day is not None else 0, day if day is not None else -1, mt, p.name)


def rotate_checkpoints(directory: os.PathLike, prefix: str = "ckpt_day", keep: int = 5) -> None:
    files = sorted(Path(directory).glob(f"{prefix}*.pkl"), key=_ckpt_sort_key)
    for old in files[:-keep] if keep > 0 else files:
        with contextlib.suppress(OSError):
            old.unlink()
