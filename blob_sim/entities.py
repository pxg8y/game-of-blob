"""Entities, Heritable Genomes, Obstacles, and Contiguous `BlobSoA` Store for Open-Ended ALife.

Provides:
- Exact v4 backward-compatible `FOOD_KIND_CODES (0..5)`, `TerrainObstacle` (aliased as
  `Obstacle`, preserving `stored_energy` + adding `mineral_store` and 1-year shelter support),
  `FoodItem`, `Genes`, and `Blob`.
- Extended `Genes` supporting all P1-P7 heritable traits (4D S^3 detox & venom, TPC
  `t_opt`/`t_breadth`, diploid S^5 R=1.6 MHC, Evo-Devo life-history & ABCD plasticity,
  body-plan organs, neutral-calibrated `0.50 + 1.50 * w_k == 1.000` sensory 3-simplex,
  social imitation, multicellular adhesion/vascular/epigenetic 3x5 switch, HGT prob)
  with strict `mutation_rate=0` invariance, `mutate()`, and `crossover()`.
- `BlobSoA`: High-performance contiguous columnar Structure-of-Arrays store with dynamic
  geometric resizing (`ensure_capacity`) and O(1) `swap_remove(idx)` backing ALL
  kinematics, metabolism, RL, and P1-P7 per-blob state directly in flat NumPy arrays
  for zero-descriptor Numba hot loops.
- Thin lazy `Blob` view seamlessly synchronized with either `BlobSoA` (`_soa_ref/_soa_idx`)
  or legacy `SimulationWorld._kin_*` buffers (`_kin_ref/_kin_idx`) as well as standalone use.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from numba import njit

from .neural import (
    BlobBrain,
    OUTPUT_DIM,
    STAGE_ADULT,
    STAGE_ELDER,
    STAGE_JUVENILE,
)
from .multicellular import (
    EPIGENETIC_IN_DIM,
    EPIGENETIC_OUT_DIM,
    MAX_HGT_PROB,
    crossover_epigenetic_mat,
    default_epigenetic_mat,
    mutate_epigenetic_mat,
)
from .pathogens import (
    ANTIGEN_DIM as MHC_DIM,
    HYPERSPHERE_RADIUS as MHC_RADIUS,
    IMMUNE_MEM_SLOTS,
    inherit_mhc_diploid,
    normalize_s5,
)
from .thermodynamics import ENERGY_PER_FOOD, blob_birth_mineral_requirement

CHEM_DIM: int = 4


def _normalize_s3(vec: np.ndarray) -> np.ndarray:
    """Normalize a 4D chemical vector strictly onto the unit hypersphere S^3 (idempotent)."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape != (CHEM_DIM,):
        flat = arr.ravel()
        out = np.zeros(CHEM_DIM, dtype=np.float32)
        n = min(CHEM_DIM, flat.size)
        if n > 0:
            out[:n] = flat[:n]
        arr = out
    nrm = float(np.linalg.norm(arr))
    if abs(nrm - 1.0) <= 1e-5:
        return arr.astype(np.float32, copy=True)
    if nrm > 1e-8:
        return (arr / np.float32(nrm)).astype(np.float32, copy=True)
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Canonical Constants (v4 Preserved + v5 P1-P7 Calibrations)
# ---------------------------------------------------------------------------
FOOD_KIND_CODES: Dict[str, int] = {
    "fruit": 0,   # Note: golden fruit encodes as 1 in binary WS food buffer & FoodSoA
    "sprout": 2,
    "carcass": 3,
    "fungus": 4,
    "stash": 5,
}

GUILD_FLAG_GENERALIST: int = 0
GUILD_FLAG_HERBIVORE: int = 64
GUILD_FLAG_SCAVENGER: int = 128
GUILD_FLAG_SAPROPHYTE: int = 256

# Neutral-calibrated sensory 3-simplex gain: 0.50 + 1.50 * (1/3) == 1.000
SENSORY_NEUTRAL_BIAS: float = 0.50
SENSORY_NEUTRAL_SCALE: float = 1.50
FEELER_BASE_LENGTH: float = 72.0

# Shelter / nest persistence constants (Spec §3.7)
SHELTER_HP_OPEN_ENDED: float = 240.0
SHELTER_HP_LEGACY: float = 85.0
SHELTER_DECAY_PER_DAY_OPEN_ENDED: float = 2.0
SHELTER_DECAY_PER_DAY_LEGACY: float = 6.0
SHELTER_STORED_ENERGY: float = 14.0

# Evo-Devo life-stage codes (aligned with neural.py Ch 45)
LIFE_STAGE_JUVENILE: int = STAGE_JUVENILE  # 0
LIFE_STAGE_ADULT: int = STAGE_ADULT        # 1
LIFE_STAGE_ELDER: int = STAGE_ELDER        # 2

# Default ABCD plasticity parameters (aligned with neural.py BlobBrain)
DEFAULT_ABCD_A: float = 0.18
DEFAULT_ABCD_B: float = 0.0
DEFAULT_ABCD_C: float = 0.0
DEFAULT_ABCD_D: float = 0.0
DEFAULT_ABCD_ETA: float = 0.025


# ---------------------------------------------------------------------------
# Pure Normalization & Color Utilities
# ---------------------------------------------------------------------------
def _normalize_3simplex(a: float, b: float, c: float, floor: float = 0.02) -> Tuple[float, float, float]:
    """Clamp weights >= `floor` and normalize onto the positive 3-simplex."""
    vals = [max(0.0, float(a)), max(0.0, float(b)), max(0.0, float(c))]
    s = sum(vals)
    if s <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    vals = [v / s for v in vals]
    for _ in range(3):
        fixed = [v < floor for v in vals]
        if not any(fixed):
            break
        n_fixed = sum(fixed)
        rem_target = 1.0 - floor * n_fixed
        rem_sum = sum(v for v, fx in zip(vals, fixed, strict=True) if not fx)
        if rem_sum <= 0.0:
            vals = [floor if fx else rem_target / (3 - n_fixed) for fx in fixed]
            break
        scale = rem_target / rem_sum
        vals = [floor if fx else v * scale for v, fx in zip(vals, fixed, strict=True)]
    return (vals[0], vals[1], vals[2])


def normalize_enzymes(flora: float, carrion: float, fungus: float) -> Tuple[float, float, float]:
    """Clamp enzyme weights >= 0.02 and normalize onto the positive 3-simplex."""
    return _normalize_3simplex(flora, carrion, fungus, floor=0.02)


def normalize_sensory_simplex(
    vision: float,
    chemo: float,
    mechano: float,
) -> Tuple[float, float, float]:
    """Normalize `(w_vision, w_chemo, w_mechano)` onto the positive 3-simplex (`>= 0.02`).

    Neutral `(1/3, 1/3, 1/3)` yields exact `0.50 + 1.50 * w_k == 1.000` across all 3 modalities.
    """
    return _normalize_3simplex(vision, chemo, mechano, floor=0.02)


def sensory_modality_gain(weight: float) -> float:
    """Neutral-calibrated sensory gain `0.50 + 1.50 * w_k` (exact `1.000` at `w_k = 1/3`)."""
    return SENSORY_NEUTRAL_BIAS + SENSORY_NEUTRAL_SCALE * float(weight)


def hex_to_rgb_int(hex_str: str) -> int:
    """Convert '#rrggbb' to packed 24-bit integer 0xRRGGBB."""
    h = hex_str.lstrip("#")
    if len(h) == 6:
        return int(h, 16)
    return 0x10B981


def hsl_to_hex_and_rgb(hue_deg: float, sat: float = 0.78, light: float = 0.56) -> Tuple[str, int]:
    """Convert HSL (hue 0..360, sat 0..1, light 0..1) to ('#rrggbb', 0xRRGGBB)."""
    r, g, b = colorsys.hls_to_rgb((hue_deg % 360.0) / 360.0, light, sat)
    ri = max(0, min(255, round(r * 255.0)))
    gi = max(0, min(255, round(g * 255.0)))
    bi = max(0, min(255, round(b * 255.0)))
    packed = (ri << 16) | (gi << 8) | bi
    return f"#{ri:02x}{gi:02x}{bi:02x}", packed


def _default_detox_vec() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _default_mhc_1() -> np.ndarray:
    v = np.zeros(MHC_DIM, dtype=np.float32)
    v[0] = np.float32(MHC_RADIUS)
    return v


def _default_mhc_2() -> np.ndarray:
    v = np.zeros(MHC_DIM, dtype=np.float32)
    v[1] = np.float32(MHC_RADIUS)
    return v


def _ensure_s3(vec: Any) -> np.ndarray:
    if vec is None:
        return _default_detox_vec()
    return _normalize_s3(np.asarray(vec, dtype=np.float32))


def _ensure_s5(vec: Any, fallback_axis: int = 0) -> np.ndarray:
    if vec is None:
        v = np.zeros(MHC_DIM, dtype=np.float32)
        v[fallback_axis % MHC_DIM] = np.float32(MHC_RADIUS)
        return v
    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape == (MHC_DIM,) and abs(float(np.linalg.norm(arr)) - MHC_RADIUS) <= 1e-5:
        return arr.copy()
    return normalize_s5(arr, radius=MHC_RADIUS)


def _ensure_epigenetic_mat(mat: Any) -> np.ndarray:
    if mat is None:
        return default_epigenetic_mat(np.float32)
    arr = np.asarray(mat, dtype=np.float32)
    if arr.shape != (EPIGENETIC_IN_DIM, EPIGENETIC_OUT_DIM):
        out = default_epigenetic_mat(np.float32)
        r = min(arr.shape[0], EPIGENETIC_IN_DIM) if arr.ndim >= 1 else 0
        c = min(arr.shape[1], EPIGENETIC_OUT_DIM) if arr.ndim >= 2 else 0
        if r > 0 and c > 0:
            out[:r, :c] = arr[:r, :c]
        return out
    return np.clip(arr, -3.5, 3.5).astype(np.float32, copy=True)


# ---------------------------------------------------------------------------
# TerrainObstacle / Obstacle (Preserves `stored_energy` + Adds `mineral_store` & `is_shelter`)
# ---------------------------------------------------------------------------
@dataclass
class TerrainObstacle:
    """
    A map feature on the 2D arena:
    - kind == 'rock': Impassable capsule wall, natural mineral vein, or blob-built shelter/nest.
    - kind == 'swamp': High-drag water/mud zone (x1, y1)-(x2, y2) with `radius`.

    Conserved reservoirs:
    - `stored_energy` (`float64`, in canonical `E_blob` units; exact v4 compatibility)
    - `mineral_store` (`float64`, in canonical `M_std` units for zero-loss rock mining/masonry)
    """

    id: int
    kind: str  # 'rock' or 'swamp'
    x1: float
    y1: float
    x2: float
    y2: float
    radius: float = 48.0
    gate_kind: str = ""
    hp: float = 100.0
    max_hp: float = 100.0
    stored_energy: float = 0.0
    creator_id: int = 0
    mineral_store: float = 0.0
    is_shelter: bool = False

    def __post_init__(self) -> None:
        self.stored_energy = float(self.stored_energy)
        self.mineral_store = float(self.mineral_store)
        self.hp = float(self.hp)
        self.max_hp = float(self.max_hp)
        if self.gate_kind == "nest":
            self.is_shelter = True

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if "mineral_store" not in self.__dict__:
            self.mineral_store = 0.0
        if "is_shelter" not in self.__dict__:
            self.is_shelter = bool(getattr(self, "gate_kind", "") == "nest")
        self.__post_init__()

    @staticmethod
    def shelter_decay_per_day(
        legacy_guild_scaffolding: bool = False,
        decay_open_ended: float = SHELTER_DECAY_PER_DAY_OPEN_ENDED,
    ) -> float:
        """Daily weathering HP loss for built shelters (`2.0/day` open-ended vs `6.0/day` legacy)."""
        return SHELTER_DECAY_PER_DAY_LEGACY if legacy_guild_scaffolding else max(0.0, float(decay_open_ended))

    @classmethod
    def create_shelter(
        cls,
        obstacle_id: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        radius: float = 16.0,
        creator_id: int = 0,
        stored_energy: float = SHELTER_STORED_ENERGY,
        mineral_store: float = 0.0,
        legacy_guild_scaffolding: bool = False,
        hp_open_ended: float = SHELTER_HP_OPEN_ENDED,
    ) -> "TerrainObstacle":
        """Create a blob-built nest/shelter with calibrated 1-year (`240 HP`) or legacy (`85 HP`) durability."""
        hp_val = SHELTER_HP_LEGACY if legacy_guild_scaffolding else max(1.0, float(hp_open_ended))
        return cls(
            id=int(obstacle_id),
            kind="rock",
            x1=float(x1),
            y1=float(y1),
            x2=float(x2),
            y2=float(y2),
            radius=float(radius),
            gate_kind="nest",
            hp=hp_val,
            max_hp=hp_val,
            stored_energy=float(stored_energy),
            creator_id=int(creator_id),
            mineral_store=float(mineral_store),
            is_shelter=True,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": int(self.id),
            "kind": self.kind,
            "x1": round(float(self.x1), 1),
            "y1": round(float(self.y1), 1),
            "x2": round(float(self.x2), 1),
            "y2": round(float(self.y2), 1),
            "radius": round(float(self.radius), 1),
            "gate_kind": self.gate_kind,
            "hp": round(float(self.hp), 1),
            "max_hp": round(float(self.max_hp), 1),
            "stored_energy": round(float(self.stored_energy), 1),
            "mineral_store": round(float(self.mineral_store), 4),
            "is_shelter": bool(self.is_shelter),
            "creator_id": int(getattr(self, "creator_id", 0)),
        }


# Canonical alias requested by Spec §1.2 & Wave 2C
Obstacle = TerrainObstacle


# ---------------------------------------------------------------------------
# Genes: Full P1-P7 Heritable Genome (100% Backward Compatible with v4)
# ---------------------------------------------------------------------------
@dataclass
class Genes:
    """Heritable physical, metabolic, immunological, sensory, social, and multicellular traits."""

    # --- Legacy v4 fields (exact order, names, and defaults preserved) ---
    speed: float = 1.0          # Base movement speed multiplier
    sense: float = 1.0          # Vision radius multiplier
    size: float = 1.0           # Body size, energy/mineral reserve & food carrying capacity
    metabolism: float = 1.0     # Efficiency modifier
    hue: float = 195.0          # Individual visual hue
    sigma_mut: float = 0.05     # Self-adaptive mutation standard deviation
    drive_energy: float = 1.0   # Homeostasis drive weight for energy
    drive_pain: float = 1.0     # Homeostasis drive weight for pain
    drive_social: float = 0.3   # Homeostasis drive weight for social affinity
    plasticity_lr: float = 1.0  # Somatic plasticity learning rate multiplier
    enz_flora: float = 0.42     # Simplex metabolic enzyme share for flora (sprouts & fruit)
    enz_carrion: float = 0.29   # Simplex metabolic enzyme share for carrion & predation
    enz_fungus: float = 0.29    # Simplex metabolic enzyme share for detritus-fungi & humus excretion

    # --- P1: 4D Chemical Detoxification (S^3 unit sphere) ---
    detox_vec: np.ndarray = field(default_factory=_default_detox_vec)
    detox_cap: float = 0.0      # g_detox in [0, 1]

    # --- P2: Asymmetric Thermal Performance Curve (TPC) ---
    t_opt: float = 20.0         # Thermal optimum in [0, 46] C
    t_breadth: float = 8.0      # sigma_t in [4, 16] C (8.0 -> P_max == 1.0)

    # --- P4: Diploid Innate MHC on S^5 (radius 1.6) & Immune Investment ---
    mhc_1: np.ndarray = field(default_factory=_default_mhc_1)
    mhc_2: np.ndarray = field(default_factory=_default_mhc_2)
    imm_invest: float = 0.25    # g_imm in [0, 1]

    # --- P5: Evo-Devo Life History & ABCD Neuromodulated Plasticity ---
    maturation_days: float = 2.0
    senescence_days: float = 18.0
    abcd_A: float = DEFAULT_ABCD_A
    abcd_B: float = DEFAULT_ABCD_B
    abcd_C: float = DEFAULT_ABCD_C
    abcd_D: float = DEFAULT_ABCD_D
    abcd_eta: float = DEFAULT_ABCD_ETA

    # --- P6: Evolvable Body Plan, Neutral Sensory 3-Simplex & Social Culture ---
    armor: float = 0.0          # g_armor in [0, 1]
    venom: float = 0.0          # g_venom in [0, 1]
    venom_vec: np.ndarray = field(default_factory=_default_detox_vec)
    insulation: float = 0.0     # g_insul in [0, 1]
    sense_vision: float = 1.0 / 3.0
    sense_chemo: float = 1.0 / 3.0
    sense_mechano: float = 1.0 / 3.0
    imitate_propensity: float = 0.20  # g_imitate in [0, 1]
    copy_bias: float = 0.50           # [0, 1]: 0=kin, 0.5=prestige, 1=elder

    # --- P7: Multicellular Adhesion, Vascular Transport, Epigenetics & HGT ---
    stay_attached_prob: float = 0.0   # g_stay_attached in [0, 1]
    bond_angle_pref: float = 0.0      # [-pi, pi]
    vasc_conductance: float = 0.25    # g_vasc in [0, 1]
    epigenetic_mat: np.ndarray = field(default_factory=default_epigenetic_mat)
    hgt_prob: float = 0.001           # p_hgt in [0, MAX_HGT_PROB=0.005]

    # --- Derived cached fields (init=False) ---
    _basal_cost: float = field(init=False, repr=False, default=0.06)
    _rgb_int: int = field(init=False, repr=False, default=0x38BDF8)
    _guild_flag: int = field(init=False, repr=False, default=0)

    def refresh_guild_flag(self) -> int:
        """Recompute normalized enzyme simplex and `_guild_flag` (e.g., after HGT splice)."""
        ef, ec, em = normalize_enzymes(self.enz_flora, self.enz_carrion, self.enz_fungus)
        self.enz_flora = ef
        self.enz_carrion = ec
        self.enz_fungus = em
        if ef >= 0.50 and ef >= ec and ef >= em:
            self._guild_flag = GUILD_FLAG_HERBIVORE
        elif ec >= 0.48 and ec >= ef and ec >= em:
            self._guild_flag = GUILD_FLAG_SCAVENGER
        elif em >= 0.50 and em >= ef and em >= ec:
            self._guild_flag = GUILD_FLAG_SAPROPHYTE
        else:
            self._guild_flag = GUILD_FLAG_GENERALIST
        return self._guild_flag

    def __post_init__(self) -> None:
        # 0. Sanitize core positive/finite scalars before fractional powers (prevents complex/NaN crash)
        def _safe_f(val: Any, default: float, lo: float, hi: float) -> float:
            try:
                v = float(val)
            except (TypeError, ValueError):
                return default
            if not math.isfinite(v):
                return default
            return lo if v < lo else (hi if v > hi else v)

        self.speed = _safe_f(self.speed, 1.0, 0.1, 10.0)
        self.sense = _safe_f(self.sense, 1.0, 0.1, 10.0)
        self.size = _safe_f(self.size, 1.0, 0.1, 10.0)
        self.metabolism = _safe_f(self.metabolism, 1.0, 0.1, 10.0)
        raw_hue = float(self.hue) if math.isfinite(float(self.hue)) else 195.0
        self.hue = float(raw_hue % 360.0)
        self.sigma_mut = _safe_f(self.sigma_mut, 0.05, 1e-4, 2.0)
        self.drive_energy = _safe_f(self.drive_energy, 1.0, -5.0, 10.0)
        self.drive_pain = _safe_f(self.drive_pain, 1.0, -5.0, 10.0)
        self.drive_social = _safe_f(self.drive_social, 0.3, -5.0, 10.0)
        self.plasticity_lr = _safe_f(self.plasticity_lr, 1.0, 0.0, 10.0)

        # 1. Enzyme 3-simplex & guild flags (exact v4 contract)
        self.refresh_guild_flag()

        # 2. Exact v4 basal metabolic cost formula (preserves 0.06 at default Genes!)
        eff = max(0.75, min(1.35, 0.85 + 0.15 * self.metabolism))
        thermo_pen = 0.050 * (((0.94 - self.size) / 0.94) ** 2) * eff if self.size < 0.94 else 0.0
        gigantism_pen = 0.045 * ((self.size - 1.25) ** 2) * eff if self.size > 1.25 else 0.0
        self._basal_cost = float(
            (0.048 * (self.size ** 0.75) * (self.speed ** 1.15) + 0.012 * (self.sense ** 2.15)) * eff
            + thermo_pen
            + gigantism_pen
        )
        _, self._rgb_int = hsl_to_hex_and_rgb(self.hue, sat=0.75, light=0.56)

        # 3. Normalize P1-P7 vectors, simplices & clamps
        self.detox_vec = _ensure_s3(self.detox_vec)
        self.detox_cap = float(np.clip(self.detox_cap, 0.0, 1.0))

        self.t_opt = float(np.clip(self.t_opt, 0.0, 46.0))
        self.t_breadth = float(np.clip(self.t_breadth, 4.0, 16.0))

        self.mhc_1 = _ensure_s5(self.mhc_1, fallback_axis=0)
        self.mhc_2 = _ensure_s5(self.mhc_2, fallback_axis=1)
        self.imm_invest = float(np.clip(self.imm_invest, 0.0, 1.0))

        self.maturation_days = float(np.clip(self.maturation_days, 0.5, 12.0))
        self.senescence_days = float(np.clip(self.senescence_days, max(self.maturation_days + 2.0, 6.0), 80.0))
        self.abcd_A = float(np.clip(self.abcd_A, -1.5, 1.5))
        self.abcd_B = float(np.clip(self.abcd_B, -1.5, 1.5))
        self.abcd_C = float(np.clip(self.abcd_C, -1.5, 1.5))
        self.abcd_D = float(np.clip(self.abcd_D, -1.5, 1.5))
        self.abcd_eta = float(np.clip(self.abcd_eta, 0.0, 0.20))

        self.armor = float(np.clip(self.armor, 0.0, 1.0))
        self.venom = float(np.clip(self.venom, 0.0, 1.0))
        self.venom_vec = _ensure_s3(self.venom_vec)
        self.insulation = float(np.clip(self.insulation, 0.0, 1.0))

        sv, sc, sm = normalize_sensory_simplex(self.sense_vision, self.sense_chemo, self.sense_mechano)
        self.sense_vision = sv
        self.sense_chemo = sc
        self.sense_mechano = sm

        self.imitate_propensity = float(np.clip(self.imitate_propensity, 0.0, 1.0))
        self.copy_bias = float(np.clip(self.copy_bias, 0.0, 1.0))

        self.stay_attached_prob = float(np.clip(self.stay_attached_prob, 0.0, 1.0))
        # Wrap bond angle preference to [-pi, pi]
        self.bond_angle_pref = float(((float(self.bond_angle_pref) + math.pi) % (2.0 * math.pi)) - math.pi)
        self.vasc_conductance = float(np.clip(self.vasc_conductance, 0.0, 1.0))
        self.epigenetic_mat = _ensure_epigenetic_mat(self.epigenetic_mat)
        self.hgt_prob = float(np.clip(self.hgt_prob, 0.0, MAX_HGT_PROB))

    # --- Spec alias properties ---
    @property
    def g_detox(self) -> float:
        return self.detox_cap

    @property
    def sigma_t(self) -> float:
        return self.t_breadth

    @property
    def mhc_a(self) -> np.ndarray:
        return self.mhc_1

    @property
    def mhc_b(self) -> np.ndarray:
        return self.mhc_2

    @property
    def g_imm(self) -> float:
        return self.imm_invest

    @property
    def g_armor(self) -> float:
        return self.armor

    @property
    def g_venom(self) -> float:
        return self.venom

    @property
    def g_insul(self) -> float:
        return self.insulation

    @property
    def w_vision(self) -> float:
        return self.sense_vision

    @property
    def w_chemo(self) -> float:
        return self.sense_chemo

    @property
    def w_mechano(self) -> float:
        return self.sense_mechano

    @property
    def g_imitate(self) -> float:
        return self.imitate_propensity

    @property
    def g_stay_attached(self) -> float:
        return self.stay_attached_prob

    @property
    def g_vasc(self) -> float:
        return self.vasc_conductance

    @property
    def p_hgt(self) -> float:
        return self.hgt_prob

    @property
    def vision_gain(self) -> float:
        """Neutral-calibrated vision multiplier: `0.50 + 1.50 * w_vision` (`1.000` at neutral)."""
        return sensory_modality_gain(self.sense_vision)

    @property
    def chemo_gain(self) -> float:
        """Neutral-calibrated chemoreception gain: `0.50 + 1.50 * w_chemo` (`1.000` at neutral)."""
        return sensory_modality_gain(self.sense_chemo)

    @property
    def mechano_gain(self) -> float:
        """Neutral-calibrated mechanoreception gain: `0.50 + 1.50 * w_mechano` (`1.000` at neutral)."""
        return sensory_modality_gain(self.sense_mechano)

    @property
    def mechano_range(self) -> float:
        """Feeler / mechanoreception reach: `72.0 * (0.50 + 1.50 * w_mechano)` (`72.0` at neutral)."""
        return FEELER_BASE_LENGTH * self.mechano_gain

    def guild_name(self) -> str:
        """Return categorical trophic guild label based on simplex enzyme specialization."""
        if self._guild_flag == GUILD_FLAG_HERBIVORE:
            return "herbivore"
        if self._guild_flag == GUILD_FLAG_SCAVENGER:
            return "scavenger"
        if self._guild_flag == GUILD_FLAG_SAPROPHYTE:
            return "saprophyte"
        return "generalist"

    def digestibility(self, kind: str = "fruit", golden: bool = False) -> float:
        """Compute assimilation efficiency in (0.05..0.92] for a given food category."""
        ef = self.enz_flora
        ec = self.enz_carrion
        em = self.enz_fungus
        if kind == "fruit":
            val = 0.06 + 0.86 * (ef ** 1.78)
            return min(0.92, val + 0.04) if golden else val
        if kind == "sprout":
            return 0.06 + 0.80 * (ef ** 2.15)
        if kind == "carcass":
            return 0.06 + 0.88 * (ec ** 1.65)
        if kind == "fungus":
            return 0.05 + 0.91 * (em ** 2.09)
        if kind == "stash":
            mx = ef if ef >= em else em
            return 0.10 + 0.78 * (mx ** 1.65)
        return 0.65

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        d = self.__dict__
        if "enz_flora" not in d:
            self.enz_flora = 0.42
        if "enz_carrion" not in d:
            self.enz_carrion = 0.29
        if "enz_fungus" not in d:
            self.enz_fungus = 0.29
        if "detox_vec" not in d:
            self.detox_vec = _default_detox_vec()
        if "detox_cap" not in d:
            self.detox_cap = 0.0
        if "t_opt" not in d:
            self.t_opt = 20.0
        if "t_breadth" not in d:
            self.t_breadth = 8.0
        if "mhc_1" not in d:
            self.mhc_1 = _default_mhc_1()
        if "mhc_2" not in d:
            self.mhc_2 = _default_mhc_2()
        if "imm_invest" not in d:
            self.imm_invest = 0.25
        if "maturation_days" not in d:
            self.maturation_days = 2.0
        if "senescence_days" not in d:
            self.senescence_days = 18.0
        if "abcd_A" not in d:
            self.abcd_A = DEFAULT_ABCD_A
        if "abcd_B" not in d:
            self.abcd_B = DEFAULT_ABCD_B
        if "abcd_C" not in d:
            self.abcd_C = DEFAULT_ABCD_C
        if "abcd_D" not in d:
            self.abcd_D = DEFAULT_ABCD_D
        if "abcd_eta" not in d:
            self.abcd_eta = DEFAULT_ABCD_ETA
        if "armor" not in d:
            self.armor = 0.0
        if "venom" not in d:
            self.venom = 0.0
        if "venom_vec" not in d:
            self.venom_vec = _default_detox_vec()
        if "insulation" not in d:
            self.insulation = 0.0
        if "sense_vision" not in d:
            self.sense_vision = 1.0 / 3.0
        if "sense_chemo" not in d:
            self.sense_chemo = 1.0 / 3.0
        if "sense_mechano" not in d:
            self.sense_mechano = 1.0 / 3.0
        if "imitate_propensity" not in d:
            self.imitate_propensity = 0.20
        if "copy_bias" not in d:
            self.copy_bias = 0.50
        if "stay_attached_prob" not in d:
            self.stay_attached_prob = 0.0
        if "bond_angle_pref" not in d:
            self.bond_angle_pref = 0.0
        if "vasc_conductance" not in d:
            self.vasc_conductance = 0.25
        if "epigenetic_mat" not in d:
            self.epigenetic_mat = default_epigenetic_mat()
        if "hgt_prob" not in d:
            self.hgt_prob = 0.001
        self.__post_init__()

    def basal_energy_cost(self) -> float:
        """Higher speed, size, and vision demand proportionally higher metabolic burn per tick."""
        return self._basal_cost

    def organ_energy_cost(self, detox_coeff: float = 0.005, venom_coeff: float = 0.003) -> float:
        """Additional per-tick blob-E maintenance for detox (`detox_coeff*g^2`) and venom (`venom_coeff*g`) glands."""
        return float(float(detox_coeff) * (self.detox_cap ** 2) + float(venom_coeff) * self.venom)

    def birth_mineral_requirement(self, n_act_neurons: int = 0, n_act_syn: int = 0) -> float:
        """Liebig structural mineral mass `M_need,birth` (in `M_std`, Spec §2.2)."""
        return float(
            blob_birth_mineral_requirement(
                self.size,
                self.armor,
                self.venom,
                self.imm_invest,
                int(n_act_neurons),
                int(n_act_syn),
            )
        )

    def kinship_with(self, other: "Genes") -> float:
        """Compute phenotypic kinship in (-1, +1] matching the spatial observation kernel."""
        raw_dhue = abs(float(self.hue) - float(other.hue)) % 360.0
        dhue = min(raw_dhue, 360.0 - raw_dhue)
        df = float(self.enz_flora) - float(other.enz_flora)
        dc = float(self.enz_carrion) - float(other.enz_carrion)
        dm = float(self.enz_fungus) - float(other.enz_fungus)
        dist_genes = (
            dhue / 180.0
            + abs(float(self.speed) - float(other.speed)) / 1.3
            + abs(float(self.sense) - float(other.sense)) / 1.3
            + abs(float(self.size) - float(other.size)) / 0.95
            + 1.2 * math.sqrt(df * df + dc * dc + dm * dm)
        )
        return float(2.0 * math.exp(-dist_genes) - 1.0)

    def clone(self) -> "Genes":
        """Exact bit-for-bit clone of all scalar, vector, and matrix genes."""
        return Genes(
            speed=self.speed,
            sense=self.sense,
            size=self.size,
            metabolism=self.metabolism,
            hue=self.hue,
            sigma_mut=self.sigma_mut,
            drive_energy=self.drive_energy,
            drive_pain=self.drive_pain,
            drive_social=self.drive_social,
            plasticity_lr=self.plasticity_lr,
            enz_flora=self.enz_flora,
            enz_carrion=self.enz_carrion,
            enz_fungus=self.enz_fungus,
            detox_vec=self.detox_vec.copy(),
            detox_cap=self.detox_cap,
            t_opt=self.t_opt,
            t_breadth=self.t_breadth,
            mhc_1=self.mhc_1.copy(),
            mhc_2=self.mhc_2.copy(),
            imm_invest=self.imm_invest,
            maturation_days=self.maturation_days,
            senescence_days=self.senescence_days,
            abcd_A=self.abcd_A,
            abcd_B=self.abcd_B,
            abcd_C=self.abcd_C,
            abcd_D=self.abcd_D,
            abcd_eta=self.abcd_eta,
            armor=self.armor,
            venom=self.venom,
            venom_vec=self.venom_vec.copy(),
            insulation=self.insulation,
            sense_vision=self.sense_vision,
            sense_chemo=self.sense_chemo,
            sense_mechano=self.sense_mechano,
            imitate_propensity=self.imitate_propensity,
            copy_bias=self.copy_bias,
            stay_attached_prob=self.stay_attached_prob,
            bond_angle_pref=self.bond_angle_pref,
            vasc_conductance=self.vasc_conductance,
            epigenetic_mat=self.epigenetic_mat.copy(),
            hgt_prob=self.hgt_prob,
        )

    def crossover(
        self,
        partner: "Genes",
        rng: np.random.Generator,
        mutation_rate: float = 0.0,
        mutation_strength: float = 0.0,
        bounds_scale: float = 1.0,
        parent_stressed: bool = False,
        germline_mut_mult: float = 1.0,
    ) -> "Genes":
        """Sexual recombination between `self` and `partner` (zero mutation when `mutation_rate=0`)."""
        return self.mutate(
            rng=rng,
            mutation_rate=mutation_rate,
            mutation_strength=mutation_strength,
            partner=partner,
            bounds_scale=bounds_scale,
            parent_stressed=parent_stressed,
            germline_mut_mult=germline_mut_mult,
        )

    def mutate(
        self,
        rng: np.random.Generator,
        mutation_rate: float,
        mutation_strength: float,
        partner: Optional["Genes"] = None,
        bounds_scale: float = 1.0,
        parent_stressed: bool = False,
        germline_mut_mult: float = 1.0,
    ) -> "Genes":
        """Mutate & optionally recombine heritable traits with strict `mutation_rate=0` invariance."""
        mr = max(0.0, float(mutation_rate))
        if partner is None and mr <= 0.0:
            return self.clone()

        bs = max(1.0, float(bounds_scale))
        g_mult = max(0.1, float(germline_mut_mult))

        def _pick(a: float, b: float) -> float:
            return a if partner is None or rng.random() < 0.5 else b

        speed = _pick(self.speed, partner.speed if partner is not None else self.speed)
        sense = _pick(self.sense, partner.sense if partner is not None else self.sense)
        size = _pick(self.size, partner.size if partner is not None else self.size)
        metabolism = (
            0.5 * (float(self.metabolism) + float(partner.metabolism)) if partner is not None else float(self.metabolism)
        )
        hue = _pick(self.hue, partner.hue if partner is not None else self.hue)
        drive_energy = _pick(self.drive_energy, partner.drive_energy if partner is not None else self.drive_energy)
        drive_pain = _pick(self.drive_pain, partner.drive_pain if partner is not None else self.drive_pain)
        drive_social = _pick(self.drive_social, partner.drive_social if partner is not None else self.drive_social)
        plasticity_lr = _pick(self.plasticity_lr, partner.plasticity_lr if partner is not None else self.plasticity_lr)

        detox_vec = (self.detox_vec if partner is None or rng.random() < 0.5 else partner.detox_vec).copy()
        detox_cap = _pick(self.detox_cap, partner.detox_cap if partner is not None else self.detox_cap)
        t_opt = _pick(self.t_opt, partner.t_opt if partner is not None else self.t_opt)
        t_breadth = _pick(self.t_breadth, partner.t_breadth if partner is not None else self.t_breadth)
        imm_invest = _pick(self.imm_invest, partner.imm_invest if partner is not None else self.imm_invest)

        maturation_days = _pick(
            self.maturation_days, partner.maturation_days if partner is not None else self.maturation_days
        )
        senescence_days = _pick(
            self.senescence_days, partner.senescence_days if partner is not None else self.senescence_days
        )
        abcd_A = _pick(self.abcd_A, partner.abcd_A if partner is not None else self.abcd_A)
        abcd_B = _pick(self.abcd_B, partner.abcd_B if partner is not None else self.abcd_B)
        abcd_C = _pick(self.abcd_C, partner.abcd_C if partner is not None else self.abcd_C)
        abcd_D = _pick(self.abcd_D, partner.abcd_D if partner is not None else self.abcd_D)
        abcd_eta = _pick(self.abcd_eta, partner.abcd_eta if partner is not None else self.abcd_eta)

        armor = _pick(self.armor, partner.armor if partner is not None else self.armor)
        venom = _pick(self.venom, partner.venom if partner is not None else self.venom)
        venom_vec = (self.venom_vec if partner is None or rng.random() < 0.5 else partner.venom_vec).copy()
        insulation = _pick(self.insulation, partner.insulation if partner is not None else self.insulation)
        imitate_propensity = _pick(
            self.imitate_propensity,
            partner.imitate_propensity if partner is not None else self.imitate_propensity,
        )
        copy_bias = _pick(self.copy_bias, partner.copy_bias if partner is not None else self.copy_bias)

        stay_attached_prob = _pick(
            self.stay_attached_prob,
            partner.stay_attached_prob if partner is not None else self.stay_attached_prob,
        )
        bond_angle_pref = _pick(
            self.bond_angle_pref,
            partner.bond_angle_pref if partner is not None else self.bond_angle_pref,
        )
        vasc_conductance = _pick(
            self.vasc_conductance,
            partner.vasc_conductance if partner is not None else self.vasc_conductance,
        )
        hgt_prob = _pick(self.hgt_prob, partner.hgt_prob if partner is not None else self.hgt_prob)

        # Sensory simplex recombination
        if partner is None:
            sv, sc, sm = self.sense_vision, self.sense_chemo, self.sense_mechano
        else:
            w_s = float(rng.uniform(0.25, 0.75))
            sv, sc, sm = normalize_sensory_simplex(
                w_s * self.sense_vision + (1.0 - w_s) * partner.sense_vision,
                w_s * self.sense_chemo + (1.0 - w_s) * partner.sense_chemo,
                w_s * self.sense_mechano + (1.0 - w_s) * partner.sense_mechano,
            )

        # Enzyme simplex recombination
        if partner is None:
            enz_f, enz_c, enz_m = self.enz_flora, self.enz_carrion, self.enz_fungus
        else:
            if rng.random() < 0.80:
                dom_self = bool(rng.random() < 0.5)
                w_mix = float(rng.uniform(0.90, 1.0)) if dom_self else float(rng.uniform(0.0, 0.10))
                hue = self.hue if dom_self else partner.hue
            else:
                w_mix = float(rng.uniform(0.25, 0.75))
            enz_f, enz_c, enz_m = normalize_enzymes(
                w_mix * self.enz_flora + (1.0 - w_mix) * partner.enz_flora,
                w_mix * self.enz_carrion + (1.0 - w_mix) * partner.enz_carrion,
                w_mix * self.enz_fungus + (1.0 - w_mix) * partner.enz_fungus,
            )

        # Epigenetic 3x5 crossover
        if partner is not None:
            epi_mat = crossover_epigenetic_mat(self.epigenetic_mat, partner.epigenetic_mat, rng=rng)
        else:
            epi_mat = self.epigenetic_mat.copy()

        parent_sigma = self.sigma_mut if partner is None else (0.65 * self.sigma_mut + 0.35 * partner.sigma_mut)

        # Pure sexual crossover with zero mutation
        if mr <= 0.0:
            mhc_1, mhc_2 = inherit_mhc_diploid(
                self.mhc_1,
                self.mhc_2,
                partner.mhc_1 if partner is not None else None,
                partner.mhc_2 if partner is not None else None,
                rng=rng,
                mut_sigma=0.0,
                mut_prob=0.0,
            )
            return Genes(
                speed=round(speed, 3),
                sense=round(sense, 3),
                size=round(size, 3),
                metabolism=round(metabolism, 3),
                hue=round(hue, 1),
                sigma_mut=round(parent_sigma, 4),
                drive_energy=round(drive_energy, 3),
                drive_pain=round(drive_pain, 3),
                drive_social=round(drive_social, 3),
                plasticity_lr=round(plasticity_lr, 3),
                enz_flora=round(enz_f, 4),
                enz_carrion=round(enz_c, 4),
                enz_fungus=round(enz_m, 4),
                detox_vec=detox_vec,
                detox_cap=round(detox_cap, 4),
                t_opt=round(t_opt, 3),
                t_breadth=round(t_breadth, 3),
                mhc_1=mhc_1,
                mhc_2=mhc_2,
                imm_invest=round(imm_invest, 4),
                maturation_days=round(maturation_days, 3),
                senescence_days=round(senescence_days, 3),
                abcd_A=round(abcd_A, 4),
                abcd_B=round(abcd_B, 4),
                abcd_C=round(abcd_C, 4),
                abcd_D=round(abcd_D, 4),
                abcd_eta=round(abcd_eta, 5),
                armor=round(armor, 4),
                venom=round(venom, 4),
                venom_vec=venom_vec,
                insulation=round(insulation, 4),
                sense_vision=sv,
                sense_chemo=sc,
                sense_mechano=sm,
                imitate_propensity=round(imitate_propensity, 4),
                copy_bias=round(copy_bias, 4),
                stay_attached_prob=round(stay_attached_prob, 4),
                bond_angle_pref=round(bond_angle_pref, 4),
                vasc_conductance=round(vasc_conductance, 4),
                epigenetic_mat=epi_mat,
                hgt_prob=round(hgt_prob, 6),
            )

        # Effective mutation rate & strength (modulated by P7 dirty-work germline multiplier)
        eff_mr = min(1.0, mr * g_mult)
        tau = 0.15
        sigma_floor = max(0.024, 0.030 / bs)
        drift = (0.040 if parent_sigma < 0.038 else 0.0) + (0.035 if parent_stressed else 0.0)
        sigma_child = float(
            np.clip(parent_sigma * np.exp(tau * rng.normal(0.0, 1.0) + drift), sigma_floor, 0.20 * bs)
        )
        effective_str = (
            sigma_child
            if mutation_strength <= 0.0
            else float(np.clip(sigma_child * (mutation_strength / 0.07), 0.008 / bs, 0.28 * bs))
        )
        if partner is None and eff_mr < 0.5:
            effective_str *= 1.25
        effective_str *= math.sqrt(g_mult)

        # Legacy scalar mutations
        if rng.random() < eff_mr:
            speed = float(np.clip(speed + rng.normal(0.0, effective_str * 0.8), 0.55 / bs, 1.85 * bs))
        if rng.random() < eff_mr:
            sense = float(np.clip(sense + rng.normal(0.0, effective_str * 0.8), 0.55 / bs, 1.85 * bs))
        if rng.random() < eff_mr:
            size = float(np.clip(size + rng.normal(0.0, effective_str * 0.85), 0.65 / bs, 1.65 * bs))
        # `metabolism` is inherited (crossover-picked) without an extra RNG draw so the
        # established mutation RNG stream (and its seeded statistical tests) stays bit-identical.
        if rng.random() < eff_mr:
            hue = float((hue + rng.normal(0.0, 14.0)) % 360.0)
        if rng.random() < eff_mr:
            drive_energy = float(np.clip(drive_energy + rng.normal(0.0, effective_str * 0.8), 0.2 / bs, 3.0 * bs))
        if rng.random() < eff_mr:
            drive_pain = float(np.clip(drive_pain + rng.normal(0.0, effective_str * 0.8), 0.2 / bs, 3.0 * bs))
        if rng.random() < eff_mr:
            drive_social = float(np.clip(drive_social + rng.normal(0.0, effective_str * 0.8), -1.0 * bs, 2.0 * bs))
        if rng.random() < eff_mr:
            plasticity_lr = float(np.clip(plasticity_lr + rng.normal(0.0, effective_str * 0.8), 0.1 / bs, 3.0 * bs))

        # Enzyme 3-simplex mutation in Aitchison log-ratio space
        logits = np.log(
            np.array(
                [max(0.02, float(enz_f)), max(0.02, float(enz_c)), max(0.02, float(enz_m))],
                dtype=np.float64,
            )
        )
        enz_sigma = 1.35 * effective_str
        mutated_enz = False
        for ch in range(3):
            if rng.random() < eff_mr:
                logits[ch] += float(rng.normal(0.0, enz_sigma))
                mutated_enz = True
        if parent_stressed and rng.random() < 0.075 * eff_mr:
            dom_idx = int(np.argmax(logits))
            other_dirs = [0, 1, 2]
            other_dirs.remove(dom_idx)
            shift_dir = int(rng.choice(other_dirs))
            old_dom = float(logits[dom_idx])
            old_shift = float(logits[shift_dir])
            logits[dom_idx] = 0.30 * old_dom + 0.70 * old_shift + float(rng.normal(0.0, 0.15))
            rem_max = float(np.max(logits))
            logits[shift_dir] = max(old_dom + float(rng.uniform(0.05, 0.35)), rem_max + 0.55)
            hue = float((hue + float(rng.choice([-120.0, 120.0])) + float(rng.normal(0.0, 8.0))) % 360.0)
            mutated_enz = True
        elif rng.random() < 0.12 * eff_mr:
            shift_dir = int(rng.integers(0, 3))
            logits[shift_dir] += float(rng.normal(0.0, 1.05))
            mutated_enz = True
        if mutated_enz:
            logits -= float(np.max(logits))
            probs = np.exp(logits)
            probs /= float(np.sum(probs))
            enz_f, enz_c, enz_m = normalize_enzymes(float(probs[0]), float(probs[1]), float(probs[2]))

        # P1 4D Detox on S^3
        if rng.random() < eff_mr:
            detox_vec = _normalize_s3(
                detox_vec + rng.normal(0.0, effective_str * 1.6, size=CHEM_DIM).astype(np.float32)
            )
        if rng.random() < eff_mr:
            detox_cap = float(np.clip(detox_cap + rng.normal(0.0, effective_str * 0.9), 0.0, 1.0))

        # P2 TPC thermal traits
        if rng.random() < eff_mr:
            t_opt = float(np.clip(t_opt + rng.normal(0.0, effective_str * 18.0), 0.0, 46.0))
        if rng.random() < eff_mr:
            t_breadth = float(np.clip(t_breadth + rng.normal(0.0, effective_str * 6.0), 4.0, 16.0))

        # P4 Diploid MHC on S^5 (radius 1.6) & immune investment
        mhc_1, mhc_2 = inherit_mhc_diploid(
            self.mhc_1,
            self.mhc_2,
            partner.mhc_1 if partner is not None else None,
            partner.mhc_2 if partner is not None else None,
            rng=rng,
            mut_sigma=effective_str * 1.5,
            mut_prob=eff_mr,
        )
        if rng.random() < eff_mr:
            imm_invest = float(np.clip(imm_invest + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))

        # P5 Evo-Devo life history & ABCD plasticity
        if rng.random() < eff_mr:
            maturation_days = float(np.clip(maturation_days + rng.normal(0.0, effective_str * 2.5), 0.5, 12.0))
        if rng.random() < eff_mr:
            senescence_days = float(
                np.clip(senescence_days + rng.normal(0.0, effective_str * 12.0), maturation_days + 2.0, 80.0)
            )
        if rng.random() < eff_mr:
            abcd_A = float(np.clip(abcd_A + rng.normal(0.0, effective_str * 0.6), -1.5, 1.5))
        if rng.random() < eff_mr:
            abcd_B = float(np.clip(abcd_B + rng.normal(0.0, effective_str * 0.5), -1.5, 1.5))
        if rng.random() < eff_mr:
            abcd_C = float(np.clip(abcd_C + rng.normal(0.0, effective_str * 0.5), -1.5, 1.5))
        if rng.random() < eff_mr:
            abcd_D = float(np.clip(abcd_D + rng.normal(0.0, effective_str * 0.4), -1.5, 1.5))
        if rng.random() < eff_mr:
            abcd_eta = float(np.clip(abcd_eta + rng.normal(0.0, effective_str * 0.04), 0.0, 0.20))

        # P6 Body plan, neutral sensory 3-simplex & social culture
        if rng.random() < eff_mr:
            armor = float(np.clip(armor + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))
        if rng.random() < eff_mr:
            venom = float(np.clip(venom + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))
        if rng.random() < eff_mr:
            venom_vec = _normalize_s3(
                venom_vec + rng.normal(0.0, effective_str * 1.6, size=CHEM_DIM).astype(np.float32)
            )
        if rng.random() < eff_mr:
            insulation = float(np.clip(insulation + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))

        s_logits = np.log(np.array([max(0.02, sv), max(0.02, sc), max(0.02, sm)], dtype=np.float64))
        mutated_sense = False
        for ch in range(3):
            if rng.random() < eff_mr:
                s_logits[ch] += float(rng.normal(0.0, effective_str * 0.9))
                mutated_sense = True
        if mutated_sense:
            s_logits -= float(np.max(s_logits))
            sp = np.exp(s_logits)
            sp /= float(np.sum(sp))
            sv, sc, sm = normalize_sensory_simplex(float(sp[0]), float(sp[1]), float(sp[2]))

        if rng.random() < eff_mr:
            imitate_propensity = float(np.clip(imitate_propensity + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))
        if rng.random() < eff_mr:
            copy_bias = float(np.clip(copy_bias + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))

        # P7 Multicellular, Epigenetics & HGT
        if rng.random() < eff_mr:
            stay_attached_prob = float(np.clip(stay_attached_prob + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))
        if rng.random() < eff_mr:
            bond_angle_pref = float(
                ((bond_angle_pref + float(rng.normal(0.0, effective_str * 1.5)) + math.pi) % (2.0 * math.pi))
                - math.pi
            )
        if rng.random() < eff_mr:
            vasc_conductance = float(np.clip(vasc_conductance + rng.normal(0.0, effective_str * 0.8), 0.0, 1.0))
        if rng.random() < eff_mr:
            epi_mat = mutate_epigenetic_mat(epi_mat, sigma=effective_str * 1.2, rng=rng)
        if rng.random() < eff_mr:
            hgt_prob = float(np.clip(hgt_prob + rng.normal(0.0, effective_str * 0.004), 0.0, MAX_HGT_PROB))

        return Genes(
            speed=round(speed, 3),
            sense=round(sense, 3),
            size=round(size, 3),
            metabolism=round(metabolism, 3),
            hue=round(hue, 1),
            sigma_mut=round(sigma_child, 4),
            drive_energy=round(drive_energy, 3),
            drive_pain=round(drive_pain, 3),
            drive_social=round(drive_social, 3),
            plasticity_lr=round(plasticity_lr, 3),
            enz_flora=round(enz_f, 4),
            enz_carrion=round(enz_c, 4),
            enz_fungus=round(enz_m, 4),
            detox_vec=detox_vec,
            detox_cap=round(detox_cap, 4),
            t_opt=round(t_opt, 3),
            t_breadth=round(t_breadth, 3),
            mhc_1=mhc_1,
            mhc_2=mhc_2,
            imm_invest=round(imm_invest, 4),
            maturation_days=round(maturation_days, 3),
            senescence_days=round(senescence_days, 3),
            abcd_A=round(abcd_A, 4),
            abcd_B=round(abcd_B, 4),
            abcd_C=round(abcd_C, 4),
            abcd_D=round(abcd_D, 4),
            abcd_eta=round(abcd_eta, 5),
            armor=round(armor, 4),
            venom=round(venom, 4),
            venom_vec=venom_vec,
            insulation=round(insulation, 4),
            sense_vision=sv,
            sense_chemo=sc,
            sense_mechano=sm,
            imitate_propensity=round(imitate_propensity, 4),
            copy_bias=round(copy_bias, 4),
            stay_attached_prob=round(stay_attached_prob, 4),
            bond_angle_pref=round(bond_angle_pref, 4),
            vasc_conductance=round(vasc_conductance, 4),
            epigenetic_mat=epi_mat,
            hgt_prob=round(hgt_prob, 6),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speed": self.speed,
            "sense": self.sense,
            "size": self.size,
            "metabolism": self.metabolism,
            "hue": self.hue,
            "sigma_mut": round(self.sigma_mut, 4),
            "drive_energy": round(self.drive_energy, 3),
            "drive_pain": round(self.drive_pain, 3),
            "drive_social": round(self.drive_social, 3),
            "plasticity_lr": round(self.plasticity_lr, 3),
            "enz_flora": round(self.enz_flora, 4),
            "enz_carrion": round(self.enz_carrion, 4),
            "enz_fungus": round(self.enz_fungus, 4),
            "guild": self.guild_name(),
            "detox_vec": [round(float(v), 4) for v in self.detox_vec],
            "detox_cap": round(self.detox_cap, 4),
            "t_opt": round(self.t_opt, 2),
            "t_breadth": round(self.t_breadth, 2),
            "mhc_1": [round(float(v), 4) for v in self.mhc_1],
            "mhc_2": [round(float(v), 4) for v in self.mhc_2],
            "imm_invest": round(self.imm_invest, 4),
            "maturation_days": round(self.maturation_days, 2),
            "senescence_days": round(self.senescence_days, 2),
            "abcd_A": round(self.abcd_A, 4),
            "abcd_B": round(self.abcd_B, 4),
            "abcd_C": round(self.abcd_C, 4),
            "abcd_D": round(self.abcd_D, 4),
            "abcd_eta": round(self.abcd_eta, 5),
            "armor": round(self.armor, 4),
            "venom": round(self.venom, 4),
            "venom_vec": [round(float(v), 4) for v in self.venom_vec],
            "insulation": round(self.insulation, 4),
            "sense_vision": round(self.sense_vision, 4),
            "sense_chemo": round(self.sense_chemo, 4),
            "sense_mechano": round(self.sense_mechano, 4),
            "imitate_propensity": round(self.imitate_propensity, 4),
            "copy_bias": round(self.copy_bias, 4),
            "stay_attached_prob": round(self.stay_attached_prob, 4),
            "bond_angle_pref": round(self.bond_angle_pref, 4),
            "vasc_conductance": round(self.vasc_conductance, 4),
            "epigenetic_mat": [[round(float(x), 4) for x in row] for row in self.epigenetic_mat],
            "hgt_prob": round(self.hgt_prob, 6),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Genes":
        """Reconstruct `Genes` from either v4 or v5 serialized dicts."""
        return cls(
            speed=float(data.get("speed", 1.0)),
            sense=float(data.get("sense", 1.0)),
            size=float(data.get("size", 1.0)),
            metabolism=float(data.get("metabolism", 1.0)),
            hue=float(data.get("hue", 195.0)),
            sigma_mut=float(data.get("sigma_mut", 0.05)),
            drive_energy=float(data.get("drive_energy", 1.0)),
            drive_pain=float(data.get("drive_pain", 1.0)),
            drive_social=float(data.get("drive_social", 0.3)),
            plasticity_lr=float(data.get("plasticity_lr", 1.0)),
            enz_flora=float(data.get("enz_flora", 0.42)),
            enz_carrion=float(data.get("enz_carrion", 0.29)),
            enz_fungus=float(data.get("enz_fungus", 0.29)),
            detox_vec=_ensure_s3(data.get("detox_vec")),
            detox_cap=float(data.get("detox_cap", 0.0)),
            t_opt=float(data.get("t_opt", 20.0)),
            t_breadth=float(data.get("t_breadth", 8.0)),
            mhc_1=_ensure_s5(data.get("mhc_1"), 0),
            mhc_2=_ensure_s5(data.get("mhc_2"), 1),
            imm_invest=float(data.get("imm_invest", 0.25)),
            maturation_days=float(data.get("maturation_days", 2.0)),
            senescence_days=float(data.get("senescence_days", 18.0)),
            abcd_A=float(data.get("abcd_A", DEFAULT_ABCD_A)),
            abcd_B=float(data.get("abcd_B", DEFAULT_ABCD_B)),
            abcd_C=float(data.get("abcd_C", DEFAULT_ABCD_C)),
            abcd_D=float(data.get("abcd_D", DEFAULT_ABCD_D)),
            abcd_eta=float(data.get("abcd_eta", DEFAULT_ABCD_ETA)),
            armor=float(data.get("armor", 0.0)),
            venom=float(data.get("venom", 0.0)),
            venom_vec=_ensure_s3(data.get("venom_vec")),
            insulation=float(data.get("insulation", 0.0)),
            sense_vision=float(data.get("sense_vision", 1.0 / 3.0)),
            sense_chemo=float(data.get("sense_chemo", 1.0 / 3.0)),
            sense_mechano=float(data.get("sense_mechano", 1.0 / 3.0)),
            imitate_propensity=float(data.get("imitate_propensity", 0.20)),
            copy_bias=float(data.get("copy_bias", 0.50)),
            stay_attached_prob=float(data.get("stay_attached_prob", 0.0)),
            bond_angle_pref=float(data.get("bond_angle_pref", 0.0)),
            vasc_conductance=float(data.get("vasc_conductance", 0.25)),
            epigenetic_mat=_ensure_epigenetic_mat(data.get("epigenetic_mat")),
            hgt_prob=float(data.get("hgt_prob", 0.001)),
        )


# ---------------------------------------------------------------------------
# FoodItem (Exact v4 Dataclass Preserved for Legacy Callers & Tests)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class FoodItem:
    id: int
    x: float
    y: float
    nutrition: float = 0.6  # Sprout, ripe fruit, carcass, fungus, or stashed ration
    golden: bool = False
    tile_row: Optional[int] = None
    tile_col: Optional[int] = None
    kind: str = "fruit"
    age_ticks: int = 0
    target_nutrition: float = 1.0
    on_soil_tile: bool = False
    creator_id: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": int(self.id),
            "x": round(float(self.x), 1),
            "y": round(float(self.y), 1),
            "nutrition": round(float(self.nutrition), 3),
            "golden": bool(self.golden),
            "kind": self.kind,
            "age_ticks": int(self.age_ticks),
            "creator_id": int(getattr(self, "creator_id", 0)),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FoodItem":
        return cls(
            id=int(data["id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            nutrition=float(data.get("nutrition", 0.6)),
            golden=bool(data.get("golden", False)),
            tile_row=data.get("tile_row"),
            tile_col=data.get("tile_col"),
            kind=str(data.get("kind", "fruit")),
            age_ticks=int(data.get("age_ticks", 0)),
            target_nutrition=float(data.get("target_nutrition", 1.0)),
            on_soil_tile=bool(data.get("on_soil_tile", False)),
            creator_id=int(data.get("creator_id", 0)),
        )


# ---------------------------------------------------------------------------
# BlobSoA: Contiguous Columnar Store for Zero-Descriptor Numba Hot Loops
# ---------------------------------------------------------------------------
class BlobSoA:
    """
    Contiguous, dynamically resizable (`ensure_capacity`, `swap_remove(idx)`)
    Structure-of-Arrays backing store holding ALL kinematics, metabolism, RL,
    and P1-P7 per-blob state & heritable genes directly as flat NumPy arrays.

    Zero `_KinProp` / `getattr` overhead inside hot Numba kernels; maintains
    optional O(1) slot bindings for thin lazy `Blob` view objects.
    """

    def __init__(self, initial_cap: int = 512) -> None:
        cap = max(64, int(initial_cap))
        self.capacity: int = cap
        self.count: int = 0
        self._id_to_idx: Dict[int, int] = {}
        self._blobs: List[Optional["Blob"]] = [None] * cap

        # --- Identity & Lifecycle ---
        self.id = np.zeros(cap, dtype=np.uint32)          # Exact uint32 for WS v2 (>16.78M IDs)
        self.parent_id = np.full(cap, -1, dtype=np.int32)
        self.generation = np.ones(cap, dtype=np.int32)
        self.alive = np.zeros(cap, dtype=np.bool_)

        # --- Kinematics & Spatial Physics ---
        self.x = np.zeros(cap, dtype=np.float64)
        self.y = np.zeros(cap, dtype=np.float64)
        self.vx = np.zeros(cap, dtype=np.float64)
        self.vy = np.zeros(cap, dtype=np.float64)
        self.heading = np.zeros(cap, dtype=np.float32)
        self.in_swamp = np.zeros(cap, dtype=np.bool_)
        self.hit_rock = np.zeros(cap, dtype=np.uint8)
        self.speed_norm = np.zeros(cap, dtype=np.float32)
        self.sprint = np.zeros(cap, dtype=np.float32)
        self.distance_traveled = np.zeros(cap, dtype=np.float64)

        # --- Derived Morphology & Core Gene Columns ---
        self.max_speed = np.full(cap, 4.2, dtype=np.float32)
        self.body_radius = np.full(cap, 7.5, dtype=np.float32)
        self.basal_cost = np.full(cap, 0.06, dtype=np.float32)
        self.vision_radius = np.full(cap, 215.0, dtype=np.float32)
        self.gene_rgb = np.full(cap, 0x38BDF8, dtype=np.uint32)
        self.size = np.ones(cap, dtype=np.float32)
        self.speed = np.ones(cap, dtype=np.float32)
        self.sense = np.ones(cap, dtype=np.float32)
        self.metabolism = np.ones(cap, dtype=np.float32)
        self.hue = np.full(cap, 195.0, dtype=np.float32)
        self.enz_flora = np.full(cap, 0.42, dtype=np.float32)
        self.enz_carrion = np.full(cap, 0.29, dtype=np.float32)
        self.enz_fungus = np.full(cap, 0.29, dtype=np.float32)
        self.guild_flag = np.zeros(cap, dtype=np.uint16)
        self.drive_energy = np.ones(cap, dtype=np.float32)
        self.drive_pain = np.ones(cap, dtype=np.float32)
        self.drive_social = np.full(cap, 0.3, dtype=np.float32)
        self.plasticity_lr = np.ones(cap, dtype=np.float32)

        # --- Energy, Food, Cooldowns, Spatial Memory & RL ---
        self.energy = np.zeros(cap, dtype=np.float64)            # blob-E
        self.max_energy = np.full(cap, 100.0, dtype=np.float64)  # blob-E
        self.surplus_energy = np.zeros(cap, dtype=np.float64)    # blob-E
        self.food_today = np.zeros(cap, dtype=np.float64)        # E_food
        self.surplus_food = np.zeros(cap, dtype=np.float64)      # E_food
        self.max_food_capacity = np.full(cap, 3.4, dtype=np.float64)
        self.signal = np.zeros(cap, dtype=np.float32)
        self.interaction_cooldown = np.zeros(cap, dtype=np.int32)
        self.env_cooldown = np.zeros(cap, dtype=np.int32)
        self.repro_cooldown = np.zeros(cap, dtype=np.int32)
        self.disgust_cooldown = np.zeros(cap, dtype=np.int32)
        self.disgust_pain = np.zeros(cap, dtype=np.float32)
        self.age_ticks = np.zeros(cap, dtype=np.int32)
        self.age_days = np.zeros(cap, dtype=np.int32)
        self.ticks_since_meal = np.zeros(cap, dtype=np.int32)
        self.memory_x = np.zeros(cap, dtype=np.float64)
        self.memory_y = np.zeros(cap, dtype=np.float64)
        self.memory_strength = np.zeros(cap, dtype=np.float64)
        self.prev_food_prox = np.zeros(cap, dtype=np.float32)
        self.cumulative_reward = np.zeros(cap, dtype=np.float64)
        self.last_reward = np.zeros(cap, dtype=np.float32)
        self.pending_rl_reward = np.zeros(cap, dtype=np.float32)
        self.last_actions = np.zeros((cap, OUTPUT_DIM), dtype=np.float32)

        # --- P1: Ecological Stoichiometry & 4D Chemical Detox ---
        self.mineral = np.zeros(cap, dtype=np.float64)           # M_std
        self.mineral_cap = np.full(cap, 0.80, dtype=np.float64)  # M_std
        self.stomach_mineral = np.zeros(cap, dtype=np.float64)   # M_std
        self.surplus_mineral = np.zeros(cap, dtype=np.float64)   # M_std
        self.detox_vec = np.zeros((cap, CHEM_DIM), dtype=np.float32)
        self.detox_vec[:, 0] = 1.0
        self.detox_cap = np.zeros(cap, dtype=np.float32)         # g_detox

        # --- P2: Thermal Performance Curve & Torpor ---
        self.t_opt = np.full(cap, 20.0, dtype=np.float32)
        self.t_breadth = np.full(cap, 8.0, dtype=np.float32)
        self.is_torpor = np.zeros(cap, dtype=np.bool_)
        self.tpc_mult = np.ones(cap, dtype=np.float32)

        # --- P4: Diploid S^5 MHC, 3-Slot Adaptive Memory, Infection & Endosymbiont ---
        self.mhc_1 = np.zeros((cap, MHC_DIM), dtype=np.float32)
        self.mhc_1[:, 0] = np.float32(MHC_RADIUS)
        self.mhc_2 = np.zeros((cap, MHC_DIM), dtype=np.float32)
        self.mhc_2[:, 1] = np.float32(MHC_RADIUS)
        self.imm_mem = np.zeros((cap, IMMUNE_MEM_SLOTS, MHC_DIM), dtype=np.float32)
        self.imm_mem[:, :, 0] = np.float32(MHC_RADIUS)
        self.imm_mem_w = np.zeros((cap, IMMUNE_MEM_SLOTS), dtype=np.float32)
        self.imm_invest = np.full(cap, 0.25, dtype=np.float32)
        self.infection_strain = np.full(cap, -1, dtype=np.int32)
        self.infection_load = np.zeros(cap, dtype=np.float32)
        self.infection_energy = np.zeros(cap, dtype=np.float64)   # blob-E
        self.infection_mineral = np.zeros(cap, dtype=np.float64)  # M_std
        self.symbiont_strain = np.full(cap, -1, dtype=np.int32)
        self.symbiont_trait = np.zeros(cap, dtype=np.int8)
        self.symbiont_strength = np.zeros(cap, dtype=np.float32)

        # --- P5: Evo-Devo Life Stages & ABCD Plasticity ---
        self.life_stage = np.full(cap, LIFE_STAGE_ADULT, dtype=np.int8)
        self.maturation_days = np.full(cap, 2.0, dtype=np.float32)
        self.senescence_days = np.full(cap, 18.0, dtype=np.float32)
        self.abcd_A = np.full(cap, DEFAULT_ABCD_A, dtype=np.float32)
        self.abcd_B = np.full(cap, DEFAULT_ABCD_B, dtype=np.float32)
        self.abcd_C = np.full(cap, DEFAULT_ABCD_C, dtype=np.float32)
        self.abcd_D = np.full(cap, DEFAULT_ABCD_D, dtype=np.float32)
        self.abcd_eta = np.full(cap, DEFAULT_ABCD_ETA, dtype=np.float32)

        # --- P6: Evolvable Body Plan, Neutral Sensory 3-Simplex & Culture ---
        self.armor = np.zeros(cap, dtype=np.float32)
        self.venom = np.zeros(cap, dtype=np.float32)
        self.venom_vec = np.zeros((cap, CHEM_DIM), dtype=np.float32)
        self.venom_vec[:, 0] = 1.0
        self.insulation = np.zeros(cap, dtype=np.float32)
        self.sense_vision = np.full(cap, 1.0 / 3.0, dtype=np.float32)
        self.sense_chemo = np.full(cap, 1.0 / 3.0, dtype=np.float32)
        self.sense_mechano = np.full(cap, 1.0 / 3.0, dtype=np.float32)
        self.imitate_propensity = np.full(cap, 0.20, dtype=np.float32)
        self.copy_bias = np.full(cap, 0.50, dtype=np.float32)

        # --- P7: Multicellular, Epigenetics, HGT & Phylogeny ---
        self.stay_attached_prob = np.zeros(cap, dtype=np.float32)
        self.bond_angle_pref = np.zeros(cap, dtype=np.float32)
        self.vasc_conductance = np.full(cap, 0.25, dtype=np.float32)
        self.epigenetic_mat = np.zeros((cap, EPIGENETIC_IN_DIM, EPIGENETIC_OUT_DIM), dtype=np.float32)
        self.hgt_prob = np.full(cap, 0.001, dtype=np.float32)
        self.lineage_id = np.zeros(cap, dtype=np.int32)
        self.parent_lineage_id = np.full(cap, -1, dtype=np.int32)
        self._dead_scratch = np.empty(cap, dtype=np.int32)

    # --- Zero-copy cross-module aliases (climate / flora / pathogens / multicell / world) ---
    @property
    def n(self) -> int:
        return self.count

    def __len__(self) -> int:
        return self.count

    @property
    def max_mineral(self) -> np.ndarray:
        return self.mineral_cap

    @property
    def g_detox(self) -> np.ndarray:
        return self.detox_cap

    @property
    def sigma_t(self) -> np.ndarray:
        return self.t_breadth

    @property
    def mhc_a(self) -> np.ndarray:
        return self.mhc_1

    @property
    def mhc_b(self) -> np.ndarray:
        return self.mhc_2

    @property
    def g_imm(self) -> np.ndarray:
        return self.imm_invest

    @property
    def inf_strain(self) -> np.ndarray:
        return self.infection_strain

    @property
    def inf_load(self) -> np.ndarray:
        return self.infection_load

    @property
    def inf_energy(self) -> np.ndarray:
        return self.infection_energy

    @property
    def inf_mineral(self) -> np.ndarray:
        return self.infection_mineral

    @property
    def symb_strain(self) -> np.ndarray:
        return self.symbiont_strain

    @property
    def symb_trait(self) -> np.ndarray:
        return self.symbiont_trait

    @property
    def symb_strength(self) -> np.ndarray:
        return self.symbiont_strength

    @property
    def g_armor(self) -> np.ndarray:
        return self.armor

    @property
    def g_venom(self) -> np.ndarray:
        return self.venom

    @property
    def g_insul(self) -> np.ndarray:
        return self.insulation

    @property
    def w_vision(self) -> np.ndarray:
        return self.sense_vision

    @property
    def w_chemo(self) -> np.ndarray:
        return self.sense_chemo

    @property
    def w_mechano(self) -> np.ndarray:
        return self.sense_mechano

    @property
    def g_imitate(self) -> np.ndarray:
        return self.imitate_propensity

    @property
    def g_stay_attached(self) -> np.ndarray:
        return self.stay_attached_prob

    @property
    def g_vasc(self) -> np.ndarray:
        return self.vasc_conductance

    @property
    def p_hgt(self) -> np.ndarray:
        return self.hgt_prob

    # --- Capacity Management ---
    def ensure_capacity(self, needed: int) -> None:
        """Geometrically grow all columnar arrays to hold at least `needed` blobs."""
        if needed <= self.capacity:
            return
        new_cap = self.capacity
        while new_cap < needed:
            new_cap *= 2
        old = self.count

        def _grow(arr: np.ndarray, fill: Any = 0) -> np.ndarray:
            out = np.full((new_cap,) + arr.shape[1:], fill, dtype=arr.dtype)
            if old > 0:
                out[:old] = arr[:old]
            return out

        self.id = _grow(self.id, 0)
        self.parent_id = _grow(self.parent_id, -1)
        self.generation = _grow(self.generation, 1)
        self.alive = _grow(self.alive, False)

        self.x = _grow(self.x, 0.0)
        self.y = _grow(self.y, 0.0)
        self.vx = _grow(self.vx, 0.0)
        self.vy = _grow(self.vy, 0.0)
        self.heading = _grow(self.heading, 0.0)
        self.in_swamp = _grow(self.in_swamp, False)
        self.hit_rock = _grow(self.hit_rock, 0)
        self.speed_norm = _grow(self.speed_norm, 0.0)
        self.sprint = _grow(self.sprint, 0.0)
        self.distance_traveled = _grow(self.distance_traveled, 0.0)

        self.max_speed = _grow(self.max_speed, 4.2)
        self.body_radius = _grow(self.body_radius, 7.5)
        self.basal_cost = _grow(self.basal_cost, 0.06)
        self.vision_radius = _grow(self.vision_radius, 215.0)
        self.gene_rgb = _grow(self.gene_rgb, 0x38BDF8)
        self.size = _grow(self.size, 1.0)
        self.speed = _grow(self.speed, 1.0)
        self.sense = _grow(self.sense, 1.0)
        self.metabolism = _grow(self.metabolism, 1.0)
        self.hue = _grow(self.hue, 195.0)
        self.enz_flora = _grow(self.enz_flora, 0.42)
        self.enz_carrion = _grow(self.enz_carrion, 0.29)
        self.enz_fungus = _grow(self.enz_fungus, 0.29)
        self.guild_flag = _grow(self.guild_flag, 0)
        self.drive_energy = _grow(self.drive_energy, 1.0)
        self.drive_pain = _grow(self.drive_pain, 1.0)
        self.drive_social = _grow(self.drive_social, 0.3)
        self.plasticity_lr = _grow(self.plasticity_lr, 1.0)

        self.energy = _grow(self.energy, 0.0)
        self.max_energy = _grow(self.max_energy, 100.0)
        self.surplus_energy = _grow(self.surplus_energy, 0.0)
        self.food_today = _grow(self.food_today, 0.0)
        self.surplus_food = _grow(self.surplus_food, 0.0)
        self.max_food_capacity = _grow(self.max_food_capacity, 3.4)
        self.signal = _grow(self.signal, 0.0)
        self.interaction_cooldown = _grow(self.interaction_cooldown, 0)
        self.env_cooldown = _grow(self.env_cooldown, 0)
        self.repro_cooldown = _grow(self.repro_cooldown, 0)
        self.disgust_cooldown = _grow(self.disgust_cooldown, 0)
        self.disgust_pain = _grow(self.disgust_pain, 0.0)
        self.age_ticks = _grow(self.age_ticks, 0)
        self.age_days = _grow(self.age_days, 0)
        self.ticks_since_meal = _grow(self.ticks_since_meal, 0)
        self.memory_x = _grow(self.memory_x, 0.0)
        self.memory_y = _grow(self.memory_y, 0.0)
        self.memory_strength = _grow(self.memory_strength, 0.0)
        self.prev_food_prox = _grow(self.prev_food_prox, 0.0)
        self.cumulative_reward = _grow(self.cumulative_reward, 0.0)
        self.last_reward = _grow(self.last_reward, 0.0)
        self.pending_rl_reward = _grow(self.pending_rl_reward, 0.0)
        self.last_actions = _grow(self.last_actions, 0.0)

        self.mineral = _grow(self.mineral, 0.0)
        self.mineral_cap = _grow(self.mineral_cap, 0.80)
        self.stomach_mineral = _grow(self.stomach_mineral, 0.0)
        self.surplus_mineral = _grow(self.surplus_mineral, 0.0)
        self.detox_vec = _grow(self.detox_vec, 0.0)
        self.detox_vec[old:, 0] = 1.0
        self.detox_cap = _grow(self.detox_cap, 0.0)

        self.t_opt = _grow(self.t_opt, 20.0)
        self.t_breadth = _grow(self.t_breadth, 8.0)
        self.is_torpor = _grow(self.is_torpor, False)
        self.tpc_mult = _grow(self.tpc_mult, 1.0)

        self.mhc_1 = _grow(self.mhc_1, 0.0)
        self.mhc_1[old:, 0] = np.float32(MHC_RADIUS)
        self.mhc_2 = _grow(self.mhc_2, 0.0)
        self.mhc_2[old:, 1] = np.float32(MHC_RADIUS)
        self.imm_mem = _grow(self.imm_mem, 0.0)
        self.imm_mem[old:, :, 0] = np.float32(MHC_RADIUS)
        self.imm_mem_w = _grow(self.imm_mem_w, 0.0)
        self.imm_invest = _grow(self.imm_invest, 0.25)
        self.infection_strain = _grow(self.infection_strain, -1)
        self.infection_load = _grow(self.infection_load, 0.0)
        self.infection_energy = _grow(self.infection_energy, 0.0)
        self.infection_mineral = _grow(self.infection_mineral, 0.0)
        self.symbiont_strain = _grow(self.symbiont_strain, -1)
        self.symbiont_trait = _grow(self.symbiont_trait, 0)
        self.symbiont_strength = _grow(self.symbiont_strength, 0.0)

        self.life_stage = _grow(self.life_stage, LIFE_STAGE_ADULT)
        self.maturation_days = _grow(self.maturation_days, 2.0)
        self.senescence_days = _grow(self.senescence_days, 18.0)
        self.abcd_A = _grow(self.abcd_A, DEFAULT_ABCD_A)
        self.abcd_B = _grow(self.abcd_B, DEFAULT_ABCD_B)
        self.abcd_C = _grow(self.abcd_C, DEFAULT_ABCD_C)
        self.abcd_D = _grow(self.abcd_D, DEFAULT_ABCD_D)
        self.abcd_eta = _grow(self.abcd_eta, DEFAULT_ABCD_ETA)

        self.armor = _grow(self.armor, 0.0)
        self.venom = _grow(self.venom, 0.0)
        self.venom_vec = _grow(self.venom_vec, 0.0)
        self.venom_vec[old:, 0] = 1.0
        self.insulation = _grow(self.insulation, 0.0)
        self.sense_vision = _grow(self.sense_vision, 1.0 / 3.0)
        self.sense_chemo = _grow(self.sense_chemo, 1.0 / 3.0)
        self.sense_mechano = _grow(self.sense_mechano, 1.0 / 3.0)
        self.imitate_propensity = _grow(self.imitate_propensity, 0.20)
        self.copy_bias = _grow(self.copy_bias, 0.50)

        self.stay_attached_prob = _grow(self.stay_attached_prob, 0.0)
        self.bond_angle_pref = _grow(self.bond_angle_pref, 0.0)
        self.vasc_conductance = _grow(self.vasc_conductance, 0.25)
        self.epigenetic_mat = _grow(self.epigenetic_mat, 0.0)
        self.hgt_prob = _grow(self.hgt_prob, 0.001)
        self.lineage_id = _grow(self.lineage_id, 0)
        self.parent_lineage_id = _grow(self.parent_lineage_id, -1)
        self._dead_scratch = np.empty(new_cap, dtype=np.int32)

        self._blobs.extend([None] * (new_cap - self.capacity))
        self.capacity = new_cap

    def index_of_id(self, blob_id: int) -> int:
        """O(1) slot lookup by `blob_id`, or `-1` if absent."""
        return self._id_to_idx.get(int(blob_id), -1)

    def sync_from_blob(self, blob: "Blob", idx: int) -> None:
        """Write a `Blob`'s current state and `Genes` into slot `idx` of this `BlobSoA`."""
        g = blob.genes
        bid = int(blob.id)
        self.id[idx] = np.uint32(bid)
        self.parent_id[idx] = np.int32(-1 if blob.parent_id is None else int(blob.parent_id))
        self.generation[idx] = np.int32(blob.generation)
        self.alive[idx] = bool(blob._alive)

        self.x[idx] = float(blob._x)
        self.y[idx] = float(blob._y)
        self.vx[idx] = float(blob._vx)
        self.vy[idx] = float(blob._vy)
        self.heading[idx] = np.float32(blob._heading)
        self.in_swamp[idx] = bool(blob._in_swamp)
        self.hit_rock[idx] = np.uint8(getattr(blob, "_hit_rock", 0))
        self.speed_norm[idx] = np.float32(getattr(blob, "_speed_norm", math.hypot(blob._vx, blob._vy)))
        self.sprint[idx] = np.float32(blob._sprint_level)
        self.distance_traveled[idx] = float(blob._distance_traveled)

        self.max_speed[idx] = np.float32(blob.max_speed)
        self.body_radius[idx] = np.float32(blob.body_radius)
        self.basal_cost[idx] = np.float32(g._basal_cost)
        self.vision_radius[idx] = np.float32(blob.vision_radius)
        self.gene_rgb[idx] = np.uint32(g._rgb_int)
        self.size[idx] = np.float32(g.size)
        self.speed[idx] = np.float32(g.speed)
        self.sense[idx] = np.float32(g.sense)
        self.metabolism[idx] = np.float32(g.metabolism)
        self.hue[idx] = np.float32(g.hue)
        self.enz_flora[idx] = np.float32(g.enz_flora)
        self.enz_carrion[idx] = np.float32(g.enz_carrion)
        self.enz_fungus[idx] = np.float32(g.enz_fungus)
        self.guild_flag[idx] = np.uint16(g._guild_flag)
        self.drive_energy[idx] = np.float32(g.drive_energy)
        self.drive_pain[idx] = np.float32(g.drive_pain)
        self.drive_social[idx] = np.float32(g.drive_social)
        self.plasticity_lr[idx] = np.float32(g.plasticity_lr)

        self.energy[idx] = float(blob._energy)
        self.max_energy[idx] = float(blob.max_energy)
        self.surplus_energy[idx] = float(blob._surplus_energy)
        self.food_today[idx] = float(blob._food_today)
        self.surplus_food[idx] = float(blob._surplus_food)
        self.max_food_capacity[idx] = float(blob.max_food_capacity)
        self.signal[idx] = np.float32(blob._signal_value)
        self.interaction_cooldown[idx] = np.int32(blob._interaction_cooldown)
        self.env_cooldown[idx] = np.int32(blob._env_cooldown)
        self.repro_cooldown[idx] = np.int32(blob._repro_cooldown)
        self.disgust_cooldown[idx] = np.int32(blob._disgust_cooldown)
        self.disgust_pain[idx] = np.float32(getattr(blob, "_disgust_pain", 0.0))
        self.age_ticks[idx] = np.int32(blob._age_ticks)
        self.age_days[idx] = np.int32(blob.age_days)
        self.ticks_since_meal[idx] = np.int32(blob._ticks_since_last_meal)
        self.memory_x[idx] = float(blob.memory_x)
        self.memory_y[idx] = float(blob.memory_y)
        self.memory_strength[idx] = float(blob.memory_strength)
        self.prev_food_prox[idx] = np.float32(getattr(blob, "_prev_food_prox", 0.0))
        self.cumulative_reward[idx] = float(blob._cumulative_reward)
        self.last_reward[idx] = np.float32(blob._last_reward)
        self.pending_rl_reward[idx] = np.float32(blob.pending_rl_reward)

        self.last_actions[idx].fill(0.0)
        self.last_actions[idx, 0] = np.float32(blob._act_move_x)
        self.last_actions[idx, 1] = np.float32(blob._act_move_y)
        self.last_actions[idx, 2] = np.float32(2.0 * float(blob._sprint_level) - 1.0)
        self.last_actions[idx, 3] = np.float32(blob._trophallaxis_desire)
        self.last_actions[idx, 4] = np.float32(blob._predation_desire)
        self.last_actions[idx, 5] = np.float32(blob._env_manip_desire)
        self.last_actions[idx, 6] = np.float32(blob._signal_value)
        self.last_actions[idx, 7] = np.float32(blob._mining_desire)
        self.last_actions[idx, 8] = np.float32(blob._crowd_shove_desire)
        self.last_actions[idx, 9] = np.float32(blob._nest_action)
        self.last_actions[idx, 10] = np.float32(blob._jaw_gate)
        self.last_actions[idx, 11] = np.float32(blob._mate_ready)
        if self.last_actions.shape[1] > 15:
            self.last_actions[idx, 12] = np.float32(getattr(blob, "_torpor_drive", 0.0))
            self.last_actions[idx, 13] = np.float32(getattr(blob, "_pheromone_emit", 0.0))
            self.last_actions[idx, 14] = np.float32(getattr(blob, "_adhesion_drive", 0.0))
            self.last_actions[idx, 15] = np.float32(getattr(blob, "_neuromodulator", 0.0))

        # P1-P7 columns
        self.mineral[idx] = float(blob._mineral)
        self.mineral_cap[idx] = float(blob.mineral_cap)
        self.stomach_mineral[idx] = float(blob._stomach_mineral)
        self.surplus_mineral[idx] = float(blob._surplus_mineral)
        self.detox_vec[idx] = g.detox_vec
        self.detox_cap[idx] = np.float32(g.detox_cap)

        self.t_opt[idx] = np.float32(g.t_opt)
        self.t_breadth[idx] = np.float32(g.t_breadth)
        self.is_torpor[idx] = bool(blob._is_torpor)
        self.tpc_mult[idx] = np.float32(blob._tpc_mult)

        self.mhc_1[idx] = g.mhc_1
        self.mhc_2[idx] = g.mhc_2
        self.imm_mem[idx] = blob._imm_mem
        self.imm_mem_w[idx] = blob._imm_mem_w
        self.imm_invest[idx] = np.float32(g.imm_invest)
        self.infection_strain[idx] = np.int32(blob._infection_strain)
        self.infection_load[idx] = np.float32(blob._infection_load)
        self.infection_energy[idx] = float(blob._infection_energy)
        self.infection_mineral[idx] = float(blob._infection_mineral)
        self.symbiont_strain[idx] = np.int32(blob._symbiont_strain)
        self.symbiont_trait[idx] = np.int8(blob._symbiont_trait)
        self.symbiont_strength[idx] = np.float32(blob._symbiont_strength)

        self.life_stage[idx] = np.int8(blob._life_stage)
        self.maturation_days[idx] = np.float32(g.maturation_days)
        self.senescence_days[idx] = np.float32(g.senescence_days)
        self.abcd_A[idx] = np.float32(g.abcd_A)
        self.abcd_B[idx] = np.float32(g.abcd_B)
        self.abcd_C[idx] = np.float32(g.abcd_C)
        self.abcd_D[idx] = np.float32(g.abcd_D)
        self.abcd_eta[idx] = np.float32(g.abcd_eta)

        self.armor[idx] = np.float32(g.armor)
        self.venom[idx] = np.float32(g.venom)
        self.venom_vec[idx] = g.venom_vec
        self.insulation[idx] = np.float32(g.insulation)
        self.sense_vision[idx] = np.float32(g.sense_vision)
        self.sense_chemo[idx] = np.float32(g.sense_chemo)
        self.sense_mechano[idx] = np.float32(g.sense_mechano)
        self.imitate_propensity[idx] = np.float32(g.imitate_propensity)
        self.copy_bias[idx] = np.float32(g.copy_bias)

        self.stay_attached_prob[idx] = np.float32(g.stay_attached_prob)
        self.bond_angle_pref[idx] = np.float32(g.bond_angle_pref)
        self.vasc_conductance[idx] = np.float32(g.vasc_conductance)
        self.epigenetic_mat[idx] = g.epigenetic_mat
        self.hgt_prob[idx] = np.float32(g.hgt_prob)
        self.lineage_id[idx] = np.int32(blob._lineage_id)
        self.parent_lineage_id[idx] = np.int32(blob._parent_lineage_id)

    def sync_to_blob(self, blob: "Blob", idx: int) -> None:
        """Snapshot dynamic slot `idx` arrays back onto `blob`'s local fallback fields (for detach/save)."""
        blob._alive = bool(self.alive[idx])
        blob._x = float(self.x[idx])
        blob._y = float(self.y[idx])
        blob._vx = float(self.vx[idx])
        blob._vy = float(self.vy[idx])
        blob._heading = float(self.heading[idx])
        blob._in_swamp = bool(self.in_swamp[idx])
        blob._hit_rock = int(self.hit_rock[idx])
        blob._speed_norm = float(self.speed_norm[idx])
        blob._sprint_level = float(self.sprint[idx])
        blob._distance_traveled = float(self.distance_traveled[idx])

        blob._energy = float(self.energy[idx])
        blob._surplus_energy = float(self.surplus_energy[idx])
        blob._food_today = float(self.food_today[idx])
        blob._surplus_food = float(self.surplus_food[idx])
        blob._signal_value = float(self.signal[idx])
        blob._interaction_cooldown = int(self.interaction_cooldown[idx])
        blob._env_cooldown = int(self.env_cooldown[idx])
        blob._repro_cooldown = int(self.repro_cooldown[idx])
        blob._disgust_cooldown = int(self.disgust_cooldown[idx])
        blob._disgust_pain = float(self.disgust_pain[idx])
        blob._age_ticks = int(self.age_ticks[idx])
        blob.age_days = int(self.age_days[idx])
        blob._ticks_since_last_meal = int(self.ticks_since_meal[idx])
        blob.memory_x = float(self.memory_x[idx])
        blob.memory_y = float(self.memory_y[idx])
        blob.memory_strength = float(self.memory_strength[idx])
        blob._prev_food_prox = float(self.prev_food_prox[idx])
        blob._cumulative_reward = float(self.cumulative_reward[idx])
        blob._last_reward = float(self.last_reward[idx])
        blob.pending_rl_reward = float(self.pending_rl_reward[idx])

        acts = self.last_actions[idx]
        blob._act_move_x = float(acts[0])
        blob._act_move_y = float(acts[1])
        blob._trophallaxis_desire = float(acts[3])
        blob._predation_desire = float(acts[4])
        blob._env_manip_desire = float(acts[5])
        blob._mining_desire = float(acts[7])
        blob._crowd_shove_desire = float(acts[8])
        blob._nest_action = float(acts[9])
        blob._jaw_gate = float(acts[10])
        blob._mate_ready = float(acts[11])
        if len(acts) > 15:
            blob._torpor_drive = float(acts[12])
            blob._pheromone_emit = float(acts[13])
            blob._adhesion_drive = float(acts[14])
            blob._neuromodulator = float(acts[15])

        blob._mineral = float(self.mineral[idx])
        blob._stomach_mineral = float(self.stomach_mineral[idx])
        blob._surplus_mineral = float(self.surplus_mineral[idx])
        blob._is_torpor = bool(self.is_torpor[idx])
        blob._tpc_mult = float(self.tpc_mult[idx])
        blob._imm_mem = self.imm_mem[idx].copy()
        blob._imm_mem_w = self.imm_mem_w[idx].copy()
        blob._infection_strain = int(self.infection_strain[idx])
        blob._infection_load = float(self.infection_load[idx])
        blob._infection_energy = float(self.infection_energy[idx])
        blob._infection_mineral = float(self.infection_mineral[idx])
        blob._symbiont_strain = int(self.symbiont_strain[idx])
        blob._symbiont_trait = int(self.symbiont_trait[idx])
        blob._symbiont_strength = float(self.symbiont_strength[idx])
        blob._life_stage = int(self.life_stage[idx])
        blob._lineage_id = int(self.lineage_id[idx])
        blob._parent_lineage_id = int(self.parent_lineage_id[idx])

        # Also reflect any HGT-mutated gene vectors back onto blob.genes & refresh guild flag
        g = blob.genes
        g.detox_vec = self.detox_vec[idx].copy()
        g.mhc_1 = self.mhc_1[idx].copy()
        g.mhc_2 = self.mhc_2[idx].copy()
        g.enz_flora = float(self.enz_flora[idx])
        g.enz_carrion = float(self.enz_carrion[idx])
        g.enz_fungus = float(self.enz_fungus[idx])
        self.guild_flag[idx] = np.uint16(g.refresh_guild_flag())

    def add_blob(self, blob: "Blob") -> int:
        """Append `blob` into `BlobSoA`, bind its lazy view to the new slot, and return slot `idx`."""
        self.ensure_capacity(self.count + 1)
        idx = self.count
        self.sync_from_blob(blob, idx)
        self._blobs[idx] = blob
        self._id_to_idx[int(blob.id)] = idx
        blob._soa_ref = self
        blob._soa_idx = idx
        self.count = idx + 1
        return idx

    def bind_blobs(self, blobs: List["Blob"]) -> None:
        """Bulk-populate and bind all `blobs` contiguously at slots `0..len(blobs)-1`."""
        n = len(blobs)
        self.clear()
        self.ensure_capacity(n)
        for idx, b in enumerate(blobs):
            self.sync_from_blob(b, idx)
            self._blobs[idx] = b
            self._id_to_idx[int(b.id)] = idx
            b._soa_ref = self
            b._soa_idx = idx
        self.count = n

    def scan_dead_into(self, out_buf: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
        """Zero-allocation scan of dead slot indices in ``0..self.count`` (ascending order)."""
        n = self.count
        buf = self._dead_scratch if out_buf is None else out_buf
        if len(buf) < n:
            buf = np.empty(max(n, self.capacity), dtype=np.int32)
            if out_buf is None:
                self._dead_scratch = buf
        cnt = int(scan_dead_indices_numba(self.alive, n, buf))
        return buf, cnt

    def find_dead_indices(self) -> np.ndarray:
        """Return compact ``int32`` view of dead slot indices in ascending order (for reverse O(k) compaction)."""
        buf, cnt = self.scan_dead_into()
        return buf[:cnt]

    def swap_remove_fast(
        self, idx: int, sync_removed: bool = True
    ) -> Tuple[int, int, Optional["Blob"], Optional["Blob"]]:
        """Compiled O(1) swap-remove returning ``(removed_id, last_idx, removed_blob, moved_blob)``.

        Copies all columnar arrays via Numba (strictly ``fastmath=False``) and zeroes conserved tail
        fields at ``last`` to guarantee zero ledger leakage.
        """
        n = self.count
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"BlobSoA index {idx} out of range (count={n})")

        removed_id = int(self.id[idx])
        self._id_to_idx.pop(removed_id, None)
        rem_blob = self._blobs[idx]
        if rem_blob is not None:
            if sync_removed:
                self.sync_to_blob(rem_blob, idx)
            else:
                rem_blob._alive = False
                rem_blob._energy = 0.0
                rem_blob._surplus_energy = 0.0
                rem_blob._food_today = 0.0
                rem_blob._surplus_food = 0.0
                rem_blob._mineral = 0.0
                rem_blob._stomach_mineral = 0.0
                rem_blob._surplus_mineral = 0.0
                rem_blob._infection_energy = 0.0
                rem_blob._infection_mineral = 0.0
            rem_blob._soa_ref = None
            rem_blob._soa_idx = -1

        last = n - 1
        moved_blob: Optional["Blob"] = None
        if idx != last:
            moved_id = int(self.id[last])
            moved_blob = self._blobs[last]
            self._blobs[idx] = moved_blob
            self._id_to_idx[moved_id] = idx
            if moved_blob is not None:
                moved_blob._soa_idx = idx

        _soa_swap_core_numba(
            idx, last,
            self.id, self.parent_id, self.generation, self.alive,
            self.x, self.y, self.vx, self.vy, self.heading,
            self.in_swamp, self.hit_rock, self.speed_norm, self.sprint, self.distance_traveled,
            self.max_speed, self.body_radius, self.basal_cost, self.vision_radius, self.gene_rgb,
            self.size, self.speed, self.sense, self.metabolism, self.hue,
            self.enz_flora, self.enz_carrion, self.enz_fungus, self.guild_flag,
            self.drive_energy, self.drive_pain, self.drive_social, self.plasticity_lr,
            self.energy, self.max_energy, self.surplus_energy, self.food_today, self.surplus_food,
            self.max_food_capacity, self.signal,
            self.interaction_cooldown, self.env_cooldown, self.repro_cooldown,
            self.disgust_cooldown, self.disgust_pain,
            self.age_ticks, self.age_days, self.ticks_since_meal,
            self.memory_x, self.memory_y, self.memory_strength, self.prev_food_prox,
            self.cumulative_reward, self.last_reward, self.pending_rl_reward, self.last_actions,
        )
        _soa_swap_bio_numba(
            idx, last,
            self.mineral, self.mineral_cap, self.stomach_mineral, self.surplus_mineral,
            self.detox_vec, self.detox_cap,
            self.t_opt, self.t_breadth, self.is_torpor, self.tpc_mult,
            self.mhc_1, self.mhc_2, self.imm_mem, self.imm_mem_w, self.imm_invest,
            self.infection_strain, self.infection_load, self.infection_energy, self.infection_mineral,
            self.symbiont_strain, self.symbiont_trait, self.symbiont_strength,
            self.life_stage, self.maturation_days, self.senescence_days,
            self.abcd_A, self.abcd_B, self.abcd_C, self.abcd_D, self.abcd_eta,
            self.armor, self.venom, self.venom_vec, self.insulation,
            self.sense_vision, self.sense_chemo, self.sense_mechano,
            self.imitate_propensity, self.copy_bias,
            self.stay_attached_prob, self.bond_angle_pref, self.vasc_conductance,
            self.epigenetic_mat, self.hgt_prob, self.lineage_id, self.parent_lineage_id,
        )

        self._blobs[last] = None
        self.count = last
        return removed_id, last, rem_blob, moved_blob

    def swap_remove(self, idx: int) -> int:
        """
        O(1) swap-remove of blob at slot `idx`.
        Updates `_id_to_idx` and the moved `Blob`'s `_soa_idx` in O(1), and zeroes
        conserved tail fields to guarantee zero stale-memory ledger leakage.
        Returns the removed `blob_id`.
        """
        removed_id, _, _, _ = self.swap_remove_fast(idx, sync_removed=True)
        return removed_id

    def clear(self) -> None:
        """Detach all bound blobs and reset active count to 0."""
        for i in range(self.count):
            b = self._blobs[i]
            if b is not None:
                b._soa_ref = None
                b._soa_idx = -1
                self._blobs[i] = None
        if self.count > 0:
            n = self.count
            self.alive[:n] = False
            self.energy[:n] = 0.0
            self.surplus_energy[:n] = 0.0
            self.food_today[:n] = 0.0
            self.surplus_food[:n] = 0.0
            self.mineral[:n] = 0.0
            self.stomach_mineral[:n] = 0.0
            self.surplus_mineral[:n] = 0.0
            self.infection_energy[:n] = 0.0
            self.infection_mineral[:n] = 0.0
        self.count = 0
        self._id_to_idx.clear()

    def total_energy_blob(self) -> float:
        """Total conserved living blob energy (`energy + surplus_energy + stomach*44`) in `E_blob`."""
        n = self.count
        if n == 0:
            return 0.0
        return float(
            np.sum(self.energy[:n], dtype=np.float64)
            + np.sum(self.surplus_energy[:n], dtype=np.float64)
            + (np.sum(self.food_today[:n], dtype=np.float64) + np.sum(self.surplus_food[:n], dtype=np.float64))
            * ENERGY_PER_FOOD
        )

    def total_mineral(self) -> float:
        """Total conserved living blob mineral (`mineral + stomach_mineral + surplus_mineral`) in `M_std`."""
        n = self.count
        if n == 0:
            return 0.0
        return float(
            np.sum(self.mineral[:n], dtype=np.float64)
            + np.sum(self.stomach_mineral[:n], dtype=np.float64)
            + np.sum(self.surplus_mineral[:n], dtype=np.float64)
        )

    def total_pathogen_energy_blob(self) -> float:
        n = self.count
        return float(np.sum(self.infection_energy[:n], dtype=np.float64)) if n > 0 else 0.0

    def total_pathogen_mineral(self) -> float:
        n = self.count
        return float(np.sum(self.infection_mineral[:n], dtype=np.float64)) if n > 0 else 0.0

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # Avoid circular serialization of Blob list; rebuilt lazily via bind_blobs on load
        state["_blobs"] = None
        state["_id_to_idx"] = None
        state["_dead_scratch"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._blobs = [None] * self.capacity
        self._id_to_idx = {int(self.id[i]): i for i in range(self.count)}
        self._dead_scratch = np.empty(self.capacity, dtype=np.int32)


@njit(nogil=True, cache=True)
def scan_dead_indices_numba(alive: np.ndarray, n: int, out_indices: np.ndarray) -> int:
    """Scan ``alive[:n]`` and write indices where ``not alive[i]`` in ascending order (zero alloc)."""
    cnt = 0
    for i in range(n):
        if not alive[i]:
            out_indices[cnt] = np.int32(i)
            cnt += 1
    return cnt


@njit(nogil=True, cache=True)
def _soa_swap_core_numba(
    idx: int,
    last: int,
    id_arr: np.ndarray,
    parent_id: np.ndarray,
    generation: np.ndarray,
    alive: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    heading: np.ndarray,
    in_swamp: np.ndarray,
    hit_rock: np.ndarray,
    speed_norm: np.ndarray,
    sprint: np.ndarray,
    distance_traveled: np.ndarray,
    max_speed: np.ndarray,
    body_radius: np.ndarray,
    basal_cost: np.ndarray,
    vision_radius: np.ndarray,
    gene_rgb: np.ndarray,
    size: np.ndarray,
    speed: np.ndarray,
    sense: np.ndarray,
    metabolism: np.ndarray,
    hue: np.ndarray,
    enz_flora: np.ndarray,
    enz_carrion: np.ndarray,
    enz_fungus: np.ndarray,
    guild_flag: np.ndarray,
    drive_energy: np.ndarray,
    drive_pain: np.ndarray,
    drive_social: np.ndarray,
    plasticity_lr: np.ndarray,
    energy: np.ndarray,
    max_energy: np.ndarray,
    surplus_energy: np.ndarray,
    food_today: np.ndarray,
    surplus_food: np.ndarray,
    max_food_capacity: np.ndarray,
    signal: np.ndarray,
    interaction_cooldown: np.ndarray,
    env_cooldown: np.ndarray,
    repro_cooldown: np.ndarray,
    disgust_cooldown: np.ndarray,
    disgust_pain: np.ndarray,
    age_ticks: np.ndarray,
    age_days: np.ndarray,
    ticks_since_meal: np.ndarray,
    memory_x: np.ndarray,
    memory_y: np.ndarray,
    memory_strength: np.ndarray,
    prev_food_prox: np.ndarray,
    cumulative_reward: np.ndarray,
    last_reward: np.ndarray,
    pending_rl_reward: np.ndarray,
    last_actions: np.ndarray,
) -> None:
    """Compiled O(1) swap-copy of core BlobSoA fields (strictly ``fastmath=False``)."""
    if idx != last:
        id_arr[idx] = id_arr[last]
        parent_id[idx] = parent_id[last]
        generation[idx] = generation[last]
        alive[idx] = alive[last]
        x[idx] = x[last]
        y[idx] = y[last]
        vx[idx] = vx[last]
        vy[idx] = vy[last]
        heading[idx] = heading[last]
        in_swamp[idx] = in_swamp[last]
        hit_rock[idx] = hit_rock[last]
        speed_norm[idx] = speed_norm[last]
        sprint[idx] = sprint[last]
        distance_traveled[idx] = distance_traveled[last]
        max_speed[idx] = max_speed[last]
        body_radius[idx] = body_radius[last]
        basal_cost[idx] = basal_cost[last]
        vision_radius[idx] = vision_radius[last]
        gene_rgb[idx] = gene_rgb[last]
        size[idx] = size[last]
        speed[idx] = speed[last]
        sense[idx] = sense[last]
        metabolism[idx] = metabolism[last]
        hue[idx] = hue[last]
        enz_flora[idx] = enz_flora[last]
        enz_carrion[idx] = enz_carrion[last]
        enz_fungus[idx] = enz_fungus[last]
        guild_flag[idx] = guild_flag[last]
        drive_energy[idx] = drive_energy[last]
        drive_pain[idx] = drive_pain[last]
        drive_social[idx] = drive_social[last]
        plasticity_lr[idx] = plasticity_lr[last]
        energy[idx] = energy[last]
        max_energy[idx] = max_energy[last]
        surplus_energy[idx] = surplus_energy[last]
        food_today[idx] = food_today[last]
        surplus_food[idx] = surplus_food[last]
        max_food_capacity[idx] = max_food_capacity[last]
        signal[idx] = signal[last]
        interaction_cooldown[idx] = interaction_cooldown[last]
        env_cooldown[idx] = env_cooldown[last]
        repro_cooldown[idx] = repro_cooldown[last]
        disgust_cooldown[idx] = disgust_cooldown[last]
        disgust_pain[idx] = disgust_pain[last]
        age_ticks[idx] = age_ticks[last]
        age_days[idx] = age_days[last]
        ticks_since_meal[idx] = ticks_since_meal[last]
        memory_x[idx] = memory_x[last]
        memory_y[idx] = memory_y[last]
        memory_strength[idx] = memory_strength[last]
        prev_food_prox[idx] = prev_food_prox[last]
        cumulative_reward[idx] = cumulative_reward[last]
        last_reward[idx] = last_reward[last]
        pending_rl_reward[idx] = pending_rl_reward[last]
        n_act = last_actions.shape[1]
        for k in range(n_act):
            last_actions[idx, k] = last_actions[last, k]

    # Zero conserved core tail fields
    id_arr[last] = np.uint32(0)
    alive[last] = False
    energy[last] = 0.0
    surplus_energy[last] = 0.0
    food_today[last] = 0.0
    surplus_food[last] = 0.0


@njit(nogil=True, cache=True)
def _soa_swap_bio_numba(
    idx: int,
    last: int,
    mineral: np.ndarray,
    mineral_cap: np.ndarray,
    stomach_mineral: np.ndarray,
    surplus_mineral: np.ndarray,
    detox_vec: np.ndarray,
    detox_cap: np.ndarray,
    t_opt: np.ndarray,
    t_breadth: np.ndarray,
    is_torpor: np.ndarray,
    tpc_mult: np.ndarray,
    mhc_1: np.ndarray,
    mhc_2: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_w: np.ndarray,
    imm_invest: np.ndarray,
    infection_strain: np.ndarray,
    infection_load: np.ndarray,
    infection_energy: np.ndarray,
    infection_mineral: np.ndarray,
    symbiont_strain: np.ndarray,
    symbiont_trait: np.ndarray,
    symbiont_strength: np.ndarray,
    life_stage: np.ndarray,
    maturation_days: np.ndarray,
    senescence_days: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    armor: np.ndarray,
    venom: np.ndarray,
    venom_vec: np.ndarray,
    insulation: np.ndarray,
    sense_vision: np.ndarray,
    sense_chemo: np.ndarray,
    sense_mechano: np.ndarray,
    imitate_propensity: np.ndarray,
    copy_bias: np.ndarray,
    stay_attached_prob: np.ndarray,
    bond_angle_pref: np.ndarray,
    vasc_conductance: np.ndarray,
    epigenetic_mat: np.ndarray,
    hgt_prob: np.ndarray,
    lineage_id: np.ndarray,
    parent_lineage_id: np.ndarray,
) -> None:
    """Compiled O(1) swap-copy of P1-P7 biological BlobSoA fields (strictly ``fastmath=False``)."""
    if idx != last:
        mineral[idx] = mineral[last]
        mineral_cap[idx] = mineral_cap[last]
        stomach_mineral[idx] = stomach_mineral[last]
        surplus_mineral[idx] = surplus_mineral[last]
        for k in range(detox_vec.shape[1]):
            detox_vec[idx, k] = detox_vec[last, k]
            venom_vec[idx, k] = venom_vec[last, k]
        detox_cap[idx] = detox_cap[last]
        t_opt[idx] = t_opt[last]
        t_breadth[idx] = t_breadth[last]
        is_torpor[idx] = is_torpor[last]
        tpc_mult[idx] = tpc_mult[last]
        for k in range(mhc_1.shape[1]):
            mhc_1[idx, k] = mhc_1[last, k]
            mhc_2[idx, k] = mhc_2[last, k]
        for s in range(imm_mem.shape[1]):
            imm_mem_w[idx, s] = imm_mem_w[last, s]
            for k in range(imm_mem.shape[2]):
                imm_mem[idx, s, k] = imm_mem[last, s, k]
        imm_invest[idx] = imm_invest[last]
        infection_strain[idx] = infection_strain[last]
        infection_load[idx] = infection_load[last]
        infection_energy[idx] = infection_energy[last]
        infection_mineral[idx] = infection_mineral[last]
        symbiont_strain[idx] = symbiont_strain[last]
        symbiont_trait[idx] = symbiont_trait[last]
        symbiont_strength[idx] = symbiont_strength[last]
        life_stage[idx] = life_stage[last]
        maturation_days[idx] = maturation_days[last]
        senescence_days[idx] = senescence_days[last]
        abcd_A[idx] = abcd_A[last]
        abcd_B[idx] = abcd_B[last]
        abcd_C[idx] = abcd_C[last]
        abcd_D[idx] = abcd_D[last]
        abcd_eta[idx] = abcd_eta[last]
        armor[idx] = armor[last]
        venom[idx] = venom[last]
        insulation[idx] = insulation[last]
        sense_vision[idx] = sense_vision[last]
        sense_chemo[idx] = sense_chemo[last]
        sense_mechano[idx] = sense_mechano[last]
        imitate_propensity[idx] = imitate_propensity[last]
        copy_bias[idx] = copy_bias[last]
        stay_attached_prob[idx] = stay_attached_prob[last]
        bond_angle_pref[idx] = bond_angle_pref[last]
        vasc_conductance[idx] = vasc_conductance[last]
        for r in range(epigenetic_mat.shape[1]):
            for c in range(epigenetic_mat.shape[2]):
                epigenetic_mat[idx, r, c] = epigenetic_mat[last, r, c]
        hgt_prob[idx] = hgt_prob[last]
        lineage_id[idx] = lineage_id[last]
        parent_lineage_id[idx] = parent_lineage_id[last]

    # Zero conserved bio tail fields
    mineral[last] = 0.0
    stomach_mineral[last] = 0.0
    surplus_mineral[last] = 0.0
    infection_strain[last] = np.int32(-1)
    infection_load[last] = np.float32(0.0)
    infection_energy[last] = 0.0
    infection_mineral[last] = 0.0
    symbiont_strain[last] = np.int32(-1)
    symbiont_trait[last] = np.int8(0)
    symbiont_strength[last] = np.float32(0.0)


# ---------------------------------------------------------------------------
# Thin Lazy Descriptors Supporting BOTH `BlobSoA` AND Legacy `world._kin_*`
# ---------------------------------------------------------------------------
class _KinProp:
    """Lazy view descriptor syncing a `Blob` scalar field with `BlobSoA` or legacy `_kin_*` buffers."""

    __slots__ = ("clamp", "conv", "kin_buf", "local_attr", "read_from_kin", "soa_attr")

    def __init__(
        self,
        kin_buf: str,
        local_attr: str,
        conv: Callable[[Any], Any] = float,
        read_from_kin: bool = True,
        clamp: Optional[Tuple[float, float]] = None,
        soa_attr: Optional[str] = None,
    ) -> None:
        self.kin_buf = kin_buf
        self.local_attr = local_attr
        self.conv = conv
        self.read_from_kin = read_from_kin
        self.clamp = clamp
        self.soa_attr = soa_attr

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        d = instance.__dict__
        if self.soa_attr is not None:
            soa = d.get("_soa_ref")
            if soa is not None:
                sidx = d.get("_soa_idx", -1)
                if sidx >= 0:
                    buf = getattr(soa, self.soa_attr, None)
                    if buf is not None and sidx < len(buf):
                        return self.conv(buf[sidx])
        if self.read_from_kin and self.kin_buf:
            ref = d.get("_kin_ref")
            if ref is not None:
                kidx = d.get("_kin_idx", -1)
                if kidx >= 0:
                    buf = getattr(ref, self.kin_buf, None)
                    if buf is not None and kidx < len(buf):
                        return self.conv(buf[kidx])
        return d.get(self.local_attr, self.conv(0))

    def __set__(self, instance: Any, val: Any) -> None:
        v = self.conv(val)
        if self.clamp is not None:
            lo, hi = self.clamp
            v = lo if v < lo else (hi if v > hi else v)
        d = instance.__dict__
        d[self.local_attr] = v
        if self.soa_attr is not None:
            soa = d.get("_soa_ref")
            if soa is not None:
                sidx = d.get("_soa_idx", -1)
                if sidx >= 0:
                    buf = getattr(soa, self.soa_attr, None)
                    if buf is not None and sidx < len(buf):
                        buf[sidx] = v
        if self.kin_buf:
            ref = d.get("_kin_ref")
            if ref is not None:
                kidx = d.get("_kin_idx", -1)
                if kidx >= 0:
                    buf = getattr(ref, self.kin_buf, None)
                    if buf is not None and kidx < len(buf):
                        buf[kidx] = v


class _AliveProp:
    """Descriptor tracking `Blob.alive` across `BlobSoA`, legacy `world`, and standalone state."""

    __slots__ = ()

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        d = instance.__dict__
        soa = d.get("_soa_ref")
        if soa is not None:
            sidx = d.get("_soa_idx", -1)
            if 0 <= sidx < len(soa.alive):
                return bool(soa.alive[sidx])
        if "_alive" in d:
            return d["_alive"]
        return bool(d.get("alive", True))

    def __set__(self, instance: Any, val: Any) -> None:
        bval = bool(val)
        d = instance.__dict__
        d["_alive"] = bval
        soa = d.get("_soa_ref")
        if soa is not None:
            sidx = d.get("_soa_idx", -1)
            if 0 <= sidx < len(soa.alive):
                soa.alive[sidx] = bval
        if not bval:
            ref = d.get("_kin_ref")
            if ref is not None:
                ref._has_dead_blobs = True


class _ActProp:
    """Descriptor reading motor outputs lazily from `BlobSoA.last_actions` or legacy `_last_actions_batch`."""

    __slots__ = ("col", "local_attr")

    def __init__(self, col: int, local_attr: str) -> None:
        self.col = col
        self.local_attr = local_attr

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        d = instance.__dict__
        soa = d.get("_soa_ref")
        if soa is not None:
            sidx = d.get("_soa_idx", -1)
            if 0 <= sidx < len(soa.last_actions) and self.col < soa.last_actions.shape[1]:
                return float(soa.last_actions[sidx, self.col])
        ref = d.get("_kin_ref")
        if ref is not None:
            kidx = d.get("_kin_idx", -1)
            if kidx >= 0:
                batch = getattr(ref, "_last_actions_batch", None)
                if batch is not None and kidx < len(batch) and self.col < batch.shape[1]:
                    return float(batch[kidx, self.col])
        if self.local_attr in d:
            return float(d[self.local_attr])
        return float(d.get(self.local_attr[1:], 0.0))

    def __set__(self, instance: Any, val: Any) -> None:
        v = float(val)
        d = instance.__dict__
        d[self.local_attr] = v
        soa = d.get("_soa_ref")
        if soa is not None:
            sidx = d.get("_soa_idx", -1)
            if 0 <= sidx < len(soa.last_actions) and self.col < soa.last_actions.shape[1]:
                soa.last_actions[sidx, self.col] = v
        ref = d.get("_kin_ref")
        if ref is not None:
            kidx = d.get("_kin_idx", -1)
            if kidx >= 0:
                batch = getattr(ref, "_last_actions_batch", None)
                if batch is not None and kidx < len(batch) and self.col < batch.shape[1]:
                    batch[kidx, self.col] = v


# ---------------------------------------------------------------------------
# Blob: Thin Lazy View + Standalone Organism (100% Backward Compatible)
# ---------------------------------------------------------------------------
class Blob:
    """Autonomous neural-network-controlled organism in the 2D Open-Ended ecosystem."""

    x = _KinProp("_kin_xs", "_x", float, soa_attr="x")
    y = _KinProp("_kin_ys", "_y", float, soa_attr="y")
    vx = _KinProp("_kin_vxs", "_vx", float, soa_attr="vx")
    vy = _KinProp("_kin_vys", "_vy", float, soa_attr="vy")
    heading = _KinProp("_kin_headings", "_heading", float, soa_attr="heading")
    energy = _KinProp("_kin_energies", "_energy", float, soa_attr="energy")
    surplus_energy = _KinProp("", "_surplus_energy", float, soa_attr="surplus_energy")
    in_swamp = _KinProp("_kin_in_swamps", "_in_swamp", bool, soa_attr="in_swamp")
    food_today = _KinProp("_kin_foods_today", "_food_today", float, read_from_kin=True, soa_attr="food_today")
    surplus_food = _KinProp("_kin_surplus_foods", "_surplus_food", float, read_from_kin=True, soa_attr="surplus_food")
    interaction_cooldown = _KinProp("_kin_icooldowns", "_interaction_cooldown", int, soa_attr="interaction_cooldown")
    env_cooldown = _KinProp("_kin_ecooldowns", "_env_cooldown", int, soa_attr="env_cooldown")
    repro_cooldown = _KinProp("_kin_rcooldowns", "_repro_cooldown", int, soa_attr="repro_cooldown")
    disgust_cooldown = _KinProp("_kin_dcooldowns", "_disgust_cooldown", int, soa_attr="disgust_cooldown")
    age_ticks = _KinProp("_kin_age_ticks", "_age_ticks", int, soa_attr="age_ticks")
    ticks_since_last_meal = _KinProp("_kin_ticks_since_meal", "_ticks_since_last_meal", int, soa_attr="ticks_since_meal")
    signal_value = _KinProp("_kin_signals", "_signal_value", float, clamp=(-1.0, 1.0), soa_attr="signal")
    sprint_level = _KinProp("_kin_sprints", "_sprint_level", float, soa_attr="sprint")
    distance_traveled = _KinProp("_kin_dist_traveled", "_distance_traveled", float, soa_attr="distance_traveled")
    cumulative_reward = _KinProp("_kin_cum_rewards", "_cumulative_reward", float, soa_attr="cumulative_reward")
    last_reward = _KinProp("_kin_last_rewards", "_last_reward", float, soa_attr="last_reward")

    # P1-P7 dynamic SoA-backed properties
    mineral = _KinProp("", "_mineral", float, soa_attr="mineral")
    stomach_mineral = _KinProp("", "_stomach_mineral", float, soa_attr="stomach_mineral")
    surplus_mineral = _KinProp("", "_surplus_mineral", float, soa_attr="surplus_mineral")
    is_torpor = _KinProp("", "_is_torpor", bool, soa_attr="is_torpor")
    tpc_mult = _KinProp("", "_tpc_mult", float, soa_attr="tpc_mult")
    life_stage = _KinProp("", "_life_stage", int, soa_attr="life_stage")
    infection_strain = _KinProp("", "_infection_strain", int, soa_attr="infection_strain")
    infection_load = _KinProp("", "_infection_load", float, soa_attr="infection_load")
    infection_energy = _KinProp("", "_infection_energy", float, soa_attr="infection_energy")
    infection_mineral = _KinProp("", "_infection_mineral", float, soa_attr="infection_mineral")
    symbiont_strain = _KinProp("", "_symbiont_strain", int, soa_attr="symbiont_strain")
    symbiont_trait = _KinProp("", "_symbiont_trait", int, soa_attr="symbiont_trait")
    symbiont_strength = _KinProp("", "_symbiont_strength", float, soa_attr="symbiont_strength")
    lineage_id = _KinProp("", "_lineage_id", int, soa_attr="lineage_id")
    parent_lineage_id = _KinProp("", "_parent_lineage_id", int, soa_attr="parent_lineage_id")

    # Motor action descriptors (12 legacy + 4 new P2/P5/P6/P7 outputs)
    act_move_x = _ActProp(0, "_act_move_x")
    act_move_y = _ActProp(1, "_act_move_y")
    trophallaxis_desire = _ActProp(3, "_trophallaxis_desire")
    predation_desire = _ActProp(4, "_predation_desire")
    env_manip_desire = _ActProp(5, "_env_manip_desire")
    mining_desire = _ActProp(7, "_mining_desire")
    crowd_shove_desire = _ActProp(8, "_crowd_shove_desire")
    nest_action = _ActProp(9, "_nest_action")
    jaw_gate = _ActProp(10, "_jaw_gate")
    mate_ready = _ActProp(11, "_mate_ready")
    torpor_drive = _ActProp(12, "_torpor_drive")
    pheromone_emit = _ActProp(13, "_pheromone_emit")
    adhesion_drive = _ActProp(14, "_adhesion_drive")
    neuromodulator = _ActProp(15, "_neuromodulator")

    alive = _AliveProp()

    def __init__(
        self,
        blob_id: int,
        x: float,
        y: float,
        brain: BlobBrain,
        genes: Genes,
        generation: int = 1,
        parent_id: Optional[int] = None,
        lineage_id: Optional[int] = None,
        parent_lineage_id: int = -1,
    ) -> None:
        self.id = int(blob_id)
        self.generation = int(generation)
        self.parent_id = parent_id
        self._kin_ref: Optional[Any] = None
        self._kin_idx: int = -1
        self._soa_ref: Optional[BlobSoA] = None
        self._soa_idx: int = -1
        self._sim_idx: int = -1
        self._x: float = float(x)
        self._y: float = float(y)
        self._vx: float = 0.0
        self._vy: float = 0.0
        self._heading: float = 0.0

        self.brain = brain
        self.genes = genes

        # Derived somatic morphology & neutral-calibrated sensory range (exact 1.000 at neutral!)
        self.vision_radius: float = (
            215.0 * self.genes.sense * (0.78 + 0.22 * min(1.35, self.genes.size)) * self.genes.vision_gain
        )
        self.max_speed: float = 4.2 * self.genes.speed
        self.body_radius: float = 7.5 * self.genes.size
        self.basal_cost: float = float(self.genes._basal_cost)

        # Survival & somatic energy states
        self._energy: float = min(self.max_energy, 85.0)
        self._surplus_energy: float = 0.0
        self._food_today: float = 0.0
        self._surplus_food: float = 0.0
        self._signal_value: float = 0.0
        self._ticks_since_last_meal: int = 0
        self._in_swamp: bool = False
        self._hit_rock: int = 0
        self._speed_norm: float = 0.0
        self._disgust_pain: float = 0.0
        self._prev_food_prox: float = 0.0
        self._killed_by_predation: bool = False

        # P1-P7 somatic states (standalone fallback & initial SoA seed)
        self._mineral: float = min(self.mineral_cap, 0.55 * self.mineral_cap)
        self._stomach_mineral: float = 0.0
        self._surplus_mineral: float = 0.0
        self._is_torpor: bool = False
        self._tpc_mult: float = 1.0
        self._life_stage: int = LIFE_STAGE_ADULT
        self._imm_mem: np.ndarray = np.zeros((IMMUNE_MEM_SLOTS, MHC_DIM), dtype=np.float32)
        self._imm_mem[:, 0] = np.float32(MHC_RADIUS)
        self._imm_mem_w: np.ndarray = np.zeros(IMMUNE_MEM_SLOTS, dtype=np.float32)
        self._infection_strain: int = -1
        self._infection_load: float = 0.0
        self._infection_energy: float = 0.0
        self._infection_mineral: float = 0.0
        self._symbiont_strain: int = -1
        self._symbiont_trait: int = 0
        self._symbiont_strength: float = 0.0
        self._lineage_id: int = int(blob_id if lineage_id is None else lineage_id)
        self._parent_lineage_id: int = int(parent_lineage_id)

        # Action state caches (16-output neural motor cortex)
        self._act_move_x: float = 0.0
        self._act_move_y: float = 0.0
        self._sprint_level: float = 0.0
        self._trophallaxis_desire: float = 0.0
        self._predation_desire: float = 0.0
        self._env_manip_desire: float = 0.0
        self._mining_desire: float = 0.0
        self._crowd_shove_desire: float = 0.0
        self._nest_action: float = 0.0
        self._jaw_gate: float = 0.0
        self._mate_ready: float = 0.0
        self._torpor_drive: float = 0.0
        self._pheromone_emit: float = 0.0
        self._adhesion_drive: float = 0.0
        self._neuromodulator: float = 0.0

        # Physical cooldowns
        self._interaction_cooldown: int = 0
        self._env_cooldown: int = 0
        self._repro_cooldown: int = 0
        self._disgust_cooldown: int = 0

        # Spatial Memory (anchors on salient resource / soil encounters)
        self.memory_x: float = float(x)
        self.memory_y: float = float(y)
        self.memory_strength: float = 0.0

        # Lifetime physical statistics
        self.age_days: int = 0
        self._age_ticks: int = 0
        self.children_count: int = 0
        self.trophallaxis_count: int = 0
        self.bites_won: int = 0
        self.foods_stashed: int = 0
        self.nests_built: int = 0
        self.rocks_mined: int = 0
        self.shoves_made: int = 0
        self.food_eaten_lifetime: float = 0.0
        self._distance_traveled: float = 0.0
        self._cumulative_reward: float = 0.0
        self._last_reward: float = 0.0
        self.pending_rl_reward: float = 0.0
        self._alive: bool = True
        self.cause_of_death: Optional[str] = None

    def bind_soa(self, soa: BlobSoA, idx: int, sync_from_blob: bool = False) -> None:
        """Bind this lazy `Blob` view to slot `idx` of `soa`."""
        if sync_from_blob:
            soa.sync_from_blob(self, idx)
        self._soa_ref = soa
        self._soa_idx = int(idx)
        soa._blobs[idx] = self
        soa._id_to_idx[int(self.id)] = idx

    def unbind_soa(self, snapshot: bool = True) -> None:
        """Detach this `Blob` view from its `BlobSoA`, optionally snapshotting latest state."""
        soa = self._soa_ref
        idx = self._soa_idx
        if soa is not None and 0 <= idx < soa.count:
            if snapshot:
                soa.sync_to_blob(self, idx)
            if soa._blobs[idx] is self:
                soa._blobs[idx] = None
        self._soa_ref = None
        self._soa_idx = -1

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        d = self.__dict__
        if "_soa_ref" not in d:
            self._soa_ref = None
        if "_soa_idx" not in d:
            self._soa_idx = -1
        if "_surplus_energy" not in d:
            self._surplus_energy = 0.0
        if "_mineral" not in d:
            self._mineral = min(self.mineral_cap, 0.55 * self.mineral_cap)
        if "_stomach_mineral" not in d:
            self._stomach_mineral = 0.0
        if "_surplus_mineral" not in d:
            self._surplus_mineral = 0.0
        if "_is_torpor" not in d:
            self._is_torpor = False
        if "_tpc_mult" not in d:
            self._tpc_mult = 1.0
        if "_life_stage" not in d:
            self._life_stage = LIFE_STAGE_ADULT
        if "_imm_mem" not in d:
            self._imm_mem = np.zeros((IMMUNE_MEM_SLOTS, MHC_DIM), dtype=np.float32)
            self._imm_mem[:, 0] = np.float32(MHC_RADIUS)
        if "_imm_mem_w" not in d:
            self._imm_mem_w = np.zeros(IMMUNE_MEM_SLOTS, dtype=np.float32)
        if "_infection_strain" not in d:
            self._infection_strain = -1
        if "_infection_load" not in d:
            self._infection_load = 0.0
        if "_infection_energy" not in d:
            self._infection_energy = 0.0
        if "_infection_mineral" not in d:
            self._infection_mineral = 0.0
        if "_symbiont_strain" not in d:
            self._symbiont_strain = -1
        if "_symbiont_trait" not in d:
            self._symbiont_trait = 0
        if "_symbiont_strength" not in d:
            self._symbiont_strength = 0.0
        if "_lineage_id" not in d:
            self._lineage_id = int(getattr(self, "id", 0))
        if "_parent_lineage_id" not in d:
            self._parent_lineage_id = -1
        for act_attr in ("_torpor_drive", "_pheromone_emit", "_adhesion_drive", "_neuromodulator"):
            if act_attr not in d:
                setattr(self, act_attr, 0.0)
        if "_hit_rock" not in d:
            self._hit_rock = 0
        if "_speed_norm" not in d:
            self._speed_norm = 0.0
        if "_disgust_pain" not in d:
            self._disgust_pain = 0.0
        if "_prev_food_prox" not in d:
            self._prev_food_prox = 0.0
        if "_killed_by_predation" not in d:
            self._killed_by_predation = False
        if getattr(self, "genes", None) is not None:
            self.basal_cost = float(self.genes._basal_cost)

    @property
    def max_energy(self) -> float:
        """Larger blobs hold a larger somatic energy reserve."""
        return 20.0 + 80.0 * self.genes.size

    @property
    def mineral_cap(self) -> float:
        """Somatic mineral storage capacity (in `M_std`) scaling with body size and organs."""
        g = self.genes
        return float(0.80 * (g.size ** 1.5) * (1.0 + 1.5 * g.armor + 0.4 * g.venom + 0.35 * g.imm_invest))

    @property
    def max_mineral(self) -> float:
        return self.mineral_cap

    @property
    def total_mineral(self) -> float:
        return self.mineral + self.stomach_mineral + self.surplus_mineral

    @property
    def max_food_capacity(self) -> float:
        """Larger blobs carry more un-digested food."""
        return 3.4 * self.genes.size

    @property
    def total_food(self) -> float:
        """Total carried food (primary stomach + surplus buffer)."""
        return self.food_today + self.surplus_food

    @property
    def total_food_eaten(self) -> float:
        """Total food eaten over lifetime."""
        return self.food_eaten_lifetime

    @property
    def chemo_gain(self) -> float:
        return self.genes.chemo_gain

    @property
    def mechano_range(self) -> float:
        return self.genes.mechano_range

    @property
    def imm_mem(self) -> np.ndarray:
        soa = self._soa_ref
        if soa is not None and 0 <= self._soa_idx < soa.count:
            return soa.imm_mem[self._soa_idx]
        return self._imm_mem

    @property
    def imm_mem_w(self) -> np.ndarray:
        soa = self._soa_ref
        if soa is not None and 0 <= self._soa_idx < soa.count:
            return soa.imm_mem_w[self._soa_idx]
        return self._imm_mem_w

    @property
    def combat_power(self) -> float:
        """Physical strength governed by size gene, somatic energy, jaw musculature, and armor."""
        e_ratio = max(0.15, min(1.0, self.energy / max(1.0, self.max_energy)))
        base = (self.genes.size ** 1.35) * (0.55 + 0.45 * e_ratio)
        jaw_mult = 1.0 + 0.45 * max(0.0, float(self.genes.enz_carrion) - 0.30)
        arm = max(0.0, min(1.0, float(self.genes.armor)))
        armor_mult = 1.0 + 0.65 * arm
        return float(base * jaw_mult * armor_mult)

    def deduct_food(self, amount: float) -> float:
        """Deduct `amount` of carried food (surplus first, then primary stomach). Returns primary amount deducted."""
        amt = max(0.0, float(amount))
        if amt <= 0.0:
            return 0.0
        cur_surp = float(self.surplus_food)
        from_surplus = min(cur_surp, amt)
        self.surplus_food = max(0.0, cur_surp - from_surplus)
        rem = max(0.0, amt - (cur_surp - float(self.surplus_food)))
        from_stomach = 0.0
        if rem > 0.0:
            cur_stom = float(self.food_today)
            from_stomach = min(cur_stom, rem)
            self.food_today = max(0.0, cur_stom - from_stomach)
            from_stomach = cur_stom - float(self.food_today)
        return from_stomach

    def add_acquired_food(self, amount: float, repro_need: float) -> float:
        """Add acquired food up to `max_food_capacity` with exact 1:1 mass conservation."""
        cur_food = float(self.food_today)
        cur_surp = float(self.surplus_food)
        old_total = cur_food + cur_surp
        free_cap = max(0.0, float(self.max_food_capacity) - old_total)
        added = min(max(0.0, float(amount)), free_cap)
        if added <= 0.0:
            return 0.0
        to_stomach = max(0.0, min(added, float(repro_need) - cur_food))
        self.food_today = cur_food + to_stomach
        actual_to_stomach = float(self.food_today) - cur_food
        to_surplus = max(0.0, added - actual_to_stomach)
        if to_surplus > 0.0:
            self.surplus_food = cur_surp + to_surplus
        return (float(self.food_today) + float(self.surplus_food)) - old_total

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": int(self.id),
            "gen": int(self.generation),
            "x": round(float(self.x), 1),
            "y": round(float(self.y), 1),
            "vx": round(float(self.vx), 2),
            "vy": round(float(self.vy), 2),
            "heading": round(float(self.heading), 2),
            "r": round(float(self.body_radius), 1),
            "energy": round(float(self.energy), 1),
            "max_energy": float(self.max_energy),
            "mineral": round(float(self.mineral), 3),
            "max_mineral": round(float(self.mineral_cap), 3),
            "food_today": round(float(self.food_today), 2),
            "surplus_food": round(float(self.surplus_food), 2),
            "max_food": float(self.max_food_capacity),
            "signal": round(float(self.signal_value), 2),
            "in_swamp": bool(self.in_swamp),
            "is_torpor": bool(self.is_torpor),
            "tpc_mult": round(float(self.tpc_mult), 3),
            "life_stage": int(self.life_stage),
            "inf_strain": int(self.infection_strain),
            "inf_load": round(float(self.infection_load), 3),
            "symb_strain": int(self.symbiont_strain),
            "symb_trait": int(self.symbiont_trait),
            "symb_strength": round(float(self.symbiont_strength), 3),
            "lineage_id": int(self.lineage_id),
            "mem_x": round(float(self.memory_x), 1),
            "mem_y": round(float(self.memory_y), 1),
            "mem_s": round(float(self.memory_strength), 2),
            "color": f"hsl({int(self.genes.hue)}, 75%, 56%)",
            "guild": self.genes.guild_name(),
            "age_days": int(self.age_days),
            "children": int(self.children_count),
            "trophallaxis": int(self.trophallaxis_count),
            "bites": int(self.bites_won),
            "stashes": int(self.foods_stashed),
            "nests": int(self.nests_built),
            "mined": int(self.rocks_mined),
            "shoves": int(self.shoves_made),
            "reward": round(float(self.cumulative_reward), 2),
            "genes": self.genes.to_dict(),
        }


__all__ = [
    "FOOD_KIND_CODES",
    "GUILD_FLAG_GENERALIST",
    "GUILD_FLAG_HERBIVORE",
    "GUILD_FLAG_SCAVENGER",
    "GUILD_FLAG_SAPROPHYTE",
    "SENSORY_NEUTRAL_BIAS",
    "SENSORY_NEUTRAL_SCALE",
    "FEELER_BASE_LENGTH",
    "SHELTER_HP_OPEN_ENDED",
    "SHELTER_HP_LEGACY",
    "SHELTER_DECAY_PER_DAY_OPEN_ENDED",
    "SHELTER_DECAY_PER_DAY_LEGACY",
    "SHELTER_STORED_ENERGY",
    "LIFE_STAGE_JUVENILE",
    "LIFE_STAGE_ADULT",
    "LIFE_STAGE_ELDER",
    "normalize_enzymes",
    "normalize_sensory_simplex",
    "sensory_modality_gain",
    "hex_to_rgb_int",
    "hsl_to_hex_and_rgb",
    "TerrainObstacle",
    "Obstacle",
    "Genes",
    "FoodItem",
    "BlobSoA",
    "Blob",
]
