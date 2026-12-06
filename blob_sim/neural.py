"""Configurable Neural Network Brain with Unbounded Masked Supernet Complexification,
Pre-Baked Effective Weights, Gated Recurrence, Neuromodulated ABCD Plasticity,
Clune Wiring Costs, Spectral Modularity Q, and Compiled Batched Execution (Pillar 5).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import zlib

from numba import njit, prange
import numpy as np

from .config import NetworkConfig
from .spatial import (
    mutate_neural_layer_numba,
    parallel_mlp_layer_forward,
)

try:
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except ImportError:
    _scipy_linear_sum_assignment = None


# ---------------------------------------------------------------------------
# Pillar 5 Named 48x16 AVX2-Aligned Sensory & Motor Channel Registry
# ---------------------------------------------------------------------------

LEGACY_INPUT_DIM: int = 32
LEGACY_OUTPUT_DIM: int = 12

# Canonical channel index constants (zero magic numbers for Wave 2/3 consumers)
CH_PEER_COMBAT: int = 28
CH_BODY_MINERAL: int = 32
CH_SOIL_MINERAL_GRAD_FWD: int = 33
CH_SOIL_MINERAL_GRAD_RIGHT: int = 34
CH_TEMP_VS_OPT: int = 35
CH_ELEVATION_UV: int = 36
CH_FOOD_RESIDUAL_TOXIN: int = 37
CH_SELF_INFECTION: int = 38
CH_PEER_HEALTH: int = 39
CH_PHEROMONE_0: int = 40
CH_PHEROMONE_1: int = 41
CH_PHEROMONE_2: int = 42
CH_PHEROMONE_GRAD_FWD: int = 43
CH_PHEROMONE_GRAD_RIGHT: int = 44
CH_LIFE_STAGE_TORPOR: int = 45
CH_COLONY_BOND_DEGREE: int = 46
CH_MORPHOGEN_U0: int = 47

OUT_THRUST: int = 0
OUT_YAW: int = 1
OUT_SPRINT: int = 2
OUT_TROPHALLAXIS: int = 3
OUT_BITE: int = 4
OUT_STASH: int = 5
OUT_SIGNAL: int = 6
OUT_MINE: int = 7
OUT_SHOVE: int = 8
OUT_NEST: int = 9
OUT_JAW_GATE: int = 10
OUT_MATE: int = 11
OUT_TORPOR: int = 12
OUT_PHEROMONE: int = 13
OUT_ADHESION: int = 14
OUT_NEUROMOD: int = 15

# Non-aliased Ch 45 life-stage & torpor encodings (Section 4.1)
STAGE_TORPOR_VAL: float = -1.0
STAGE_JUVENILE_VAL: float = -0.4
STAGE_ADULT_VAL: float = 0.15
STAGE_ELDER_VAL: float = 0.8

# Evo-Devo ontogenetic stages & plasticity/imitation multipliers (Section 3.6 & 3.7)
STAGE_JUVENILE: int = 0
STAGE_ADULT: int = 1
STAGE_ELDER: int = 2
ONTOGENETIC_LR_MULT: Tuple[float, float, float] = (2.0, 1.0, 0.35)
ONTOGENETIC_IMITATION_MULT: Tuple[float, float, float] = (1.8, 1.0, 0.50)

# Calibrated motor thresholds (Section 4.2)
MATE_THRESHOLD_V5: float = 0.15
MATE_THRESHOLD_LEGACY: float = -0.58
TORPOR_THRESHOLD: float = 0.45
PHEROMONE_CH0_MAX: float = -0.42
PHEROMONE_SILENT_MAX: float = 0.35
PHEROMONE_CH1_MAX: float = 0.72
ADHESION_BOND_MIN: float = 0.40
ADHESION_SEVER_MAX: float = -0.50

# Observable motor channels nudged by observational social imitation (Section 3.7)
OBSERVABLE_IMITATION_CHANNELS: Tuple[int, ...] = (0, 1, 2, 5, 6, 9, 10, 12, 13)

# Calibrated Clune et al. (2013) wiring & mineral build cost constants (Section 2.2 & 3.6)
CLUNE_NEURON_COST: float = 6.0e-5
CLUNE_SYNAPSE_L1_COST: float = 2.2e-6
CLUNE_RECURRENT_COST: float = 1.2e-4
BRAIN_BUILD_MINERAL_PER_NEURON: float = 0.012
BRAIN_BUILD_MINERAL_PER_SYNAPSE: float = 0.0003

# ABCD plasticity & saturation guard constants (Section 3.6)
ABCD_FLUSH_DECAY: float = 0.004
ABCD_DW_CAP: float = 2.5
ABCD_DW_CAP_SQ: float = ABCD_DW_CAP * ABCD_DW_CAP  # 6.25
ABCD_MOD_GAIN: float = 0.60
ABCD_RPE_GAIN: float = 0.40
ABCD_MEFF_CLIP: float = 1.5

# Gated recurrence bounds: g_r = sigmoid(gamma_r) in [0.02, 0.995]
REC_GATE_MIN: float = 0.02
REC_GATE_MAX: float = 0.995
REC_LOGIT_MIN: float = float(math.log(REC_GATE_MIN / (1.0 - REC_GATE_MIN)))  # ~-3.89182
REC_LOGIT_MAX: float = float(math.log(REC_GATE_MAX / (1.0 - REC_GATE_MAX)))  # ~+5.29330

# Serial/parallel dispatch threshold (Section 6.2)
_PARALLEL_N_THRESHOLD: int = 128

_ACT_CODE_MAP: Dict[str, int] = {"tanh": 0, "relu": 1, "gelu": 2, "silu": 3}


@dataclass(frozen=True)
class ChannelSpec:
    """Metadata descriptor for a single sensory input or motor/modulatory output channel."""
    index: int
    name: str
    label: str
    pillar: str
    value_range: Tuple[float, float]
    description: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _build_input_specs() -> Tuple[ChannelSpec, ...]:
    return (
        ChannelSpec(0, "food_forward", "Nahrung Vorne", "Base+P6", (-1.0, 1.0),
                    "Egocentric forward vector to nearest salient food (scaled by sensory simplex)"),
        ChannelSpec(1, "food_right", "Nahrung Rechts", "Base+P6", (-1.0, 1.0),
                    "Egocentric lateral vector to nearest salient food"),
        ChannelSpec(2, "food_proximity", "Nahrung Nähe", "Base+P6", (0.0, 1.0),
                    "Proximity to nearest salient food (0..1)"),
        ChannelSpec(3, "peer_forward", "Nachbar Vorne", "Base+P6", (-1.0, 1.0),
                    "Egocentric forward vector to nearest peer"),
        ChannelSpec(4, "peer_right", "Nachbar Rechts", "Base+P6", (-1.0, 1.0),
                    "Egocentric lateral vector to nearest peer"),
        ChannelSpec(5, "peer_proximity", "Nachbar Nähe", "Base+P6", (0.0, 1.0),
                    "Proximity to nearest peer (0..1)"),
        ChannelSpec(6, "peer_saturation", "Nachbar Sättigung", "Base+P6", (0.0, 1.0),
                    "Energy saturation of nearest peer (0..1)"),
        ChannelSpec(7, "peer_kinship", "Verwandtschaft (Kinship)", "Base+P6", (-1.0, 1.0),
                    "Genetic relatedness 2*exp(-d)-1 in [-1, 1]"),
        ChannelSpec(8, "stomach_fill", "Magen-Füllstand", "Base", (0.0, 1.5),
                    "food_today / repro_need"),
        ChannelSpec(9, "body_energy", "Körper-Energie", "Base", (-1.0, 1.0),
                    "(energy / max_energy) * 2 - 1"),
        ChannelSpec(10, "time_of_day", "Tageszeit (Tag/Nacht)", "Base+P2", (-1.0, 1.0),
                    "Diurnal day/night phase (-1..+1)"),
        ChannelSpec(11, "soil_grad_forward", "Boden-Gradient Vorne", "Base+P6", (-1.0, 1.0),
                    "Egocentric forward soil fertility gradient"),
        ChannelSpec(12, "soil_grad_right", "Boden-Gradient Rechts", "Base+P6", (-1.0, 1.0),
                    "Egocentric lateral soil fertility gradient"),
        ChannelSpec(13, "soil_fertility", "Lokale Boden-Fruchtbarkeit", "Base+P6", (0.0, 1.0),
                    "Local soil nutrient saturation (0..1)"),
        ChannelSpec(14, "spatial_mem_forward", "Raumgedächtnis Vorne", "Base", (-1.0, 1.0),
                    "Egocentric forward spatial memory vector"),
        ChannelSpec(15, "spatial_mem_right", "Raumgedächtnis Rechts", "Base", (-1.0, 1.0),
                    "Egocentric lateral spatial memory vector"),
        ChannelSpec(16, "feeler_left", "Fühler Links", "Base+P6", (-1.0, 1.0),
                    "Obstacle/swamp mechanoreceptor feeler -37/-45 deg"),
        ChannelSpec(17, "feeler_center", "Fühler Vorne", "Base+P6", (-1.0, 1.0),
                    "Obstacle/swamp mechanoreceptor feeler 0 deg"),
        ChannelSpec(18, "feeler_right", "Fühler Rechts", "Base+P6", (-1.0, 1.0),
                    "Obstacle/swamp mechanoreceptor feeler +37/+45 deg"),
        ChannelSpec(19, "peer_signal", "Nachbar Signal", "Base+P6", (-1.0, 1.0),
                    "Peer bioluminescent signal * proximity"),
        ChannelSpec(20, "self_signal", "Eigenes Signal", "Base", (-1.0, 1.0),
                    "Self bioluminescent signal"),
        ChannelSpec(21, "food_digestibility", "Nahrungs-Verdaulichkeit", "Base", (-1.0, 1.0),
                    "Signed enzyme digestibility of nearest salient food (-1..+1)"),
        ChannelSpec(22, "detritus_grad_forward", "Detritus-Gradient Vorne", "Base+P6", (-1.0, 1.0),
                    "Egocentric detritus chemotaxis gradient forward"),
        ChannelSpec(23, "detritus_grad_right", "Detritus-Gradient Rechts", "Base+P6", (-1.0, 1.0),
                    "Egocentric detritus chemotaxis gradient right"),
        ChannelSpec(24, "humus_fouling_balance", "Lokale Humus-/Fäulnis-Bilanz", "Base+P6", (-1.0, 1.0),
                    "Local fertile humus vs sour detritus fouling (-1..+1)"),
        ChannelSpec(25, "surplus_reserve", "Vorrat-Überschuss (Surplus)", "Base", (0.0, 1.0),
                    "Carried surplus food buffer (0..1)"),
        ChannelSpec(26, "food_nutrition", "Ziel-Futter Nährwert", "Base", (0.0, 1.0),
                    "Nutrition salience of nearest salient food (0..1)"),
        ChannelSpec(27, "local_crowd_density", "Lokale Nachbardichte (Crowd)", "Base", (0.0, 1.0),
                    "Local neighbor count within vision radius (0..1)"),
        ChannelSpec(28, "peer_combat_power", "Nachbar-Kampfkraft (Relativ)", "Base+P6+P7", (-1.0, 1.0),
                    "Relative combat power of nearest peer incorporating carnivore jaw "
                    "(1 + 0.45*max(0, ec-0.30)), g_armor, and logarithmic colony refuge",
                    metadata={"includes_jaw": True, "includes_armor": True, "includes_colony_refuge": True}),
        ChannelSpec(29, "self_enz_flora", "Eigenes Flora-Enzym", "Base", (-1.0, 1.0),
                    "Self enz_flora specialization (-1..+1)"),
        ChannelSpec(30, "self_enz_carrion_fungus_bal", "Eigene Aas/Pilz-Balance", "Base", (-1.0, 1.0),
                    "Self enz_carrion - enz_fungus balance (-1..+1)"),
        ChannelSpec(31, "swamp_cooldown_status", "Sumpf & Cooldown-Status", "Base", (-1.0, 1.0),
                    "Swamp immersion (+1) vs cooldown refractory (-0.6)"),
        # Pillar 1..7 new channels (32..47)
        ChannelSpec(32, "body_mineral", "Körper-Mineralien (M)", "P1", (-1.0, 1.0),
                    "(mineral / max_mineral) * 2 - 1"),
        ChannelSpec(33, "soil_mineral_grad_forward", "Boden-Mineral-Gradient Vorne", "P1", (-1.0, 1.0),
                    "Egocentric forward inorganic mineral gradient * chemo_gain"),
        ChannelSpec(34, "soil_mineral_grad_right", "Boden-Mineral-Gradient Rechts", "P1", (-1.0, 1.0),
                    "Egocentric right inorganic mineral gradient * chemo_gain"),
        ChannelSpec(35, "temp_vs_optimum", "Lokale Temperatur vs. Optimum", "P2", (-1.0, 1.0),
                    "tanh((T_local - T_opt) / max(3.0, sigma_T))"),
        ChannelSpec(36, "elevation_uv", "Höhe / UV-Belastung", "P2+P7", (-1.0, 1.0),
                    "elevation * 2 - 1 (alpine slope + UV mutagenesis cue)"),
        ChannelSpec(37, "food_residual_toxin", "Ziel-Futter Toxizität (Rest)", "P3", (-1.0, 1.0),
                    "residual_tox(nearest_food) * 2 - 1 scaled by chemo_gain"),
        ChannelSpec(38, "self_infection_load", "Eigene Infektionslast", "P4", (-1.0, 1.0),
                    "inf_load * 2 - 1"),
        ChannelSpec(39, "peer_health", "Nachbar-Gesundheit (Hamilton-Zuk)", "P4", (-1.0, 1.0),
                    "(1.0 - 1.2 * peer_inf_load) * 2 - 1"),
        ChannelSpec(40, "pheromone_ch0", "Pheromon Ch0 (Schnell/Alarm)", "P6", (0.0, 1.0),
                    "tanh(P_0 * 2.0) * chemo_gain"),
        ChannelSpec(41, "pheromone_ch1", "Pheromon Ch1 (Mittel/Futter)", "P6", (0.0, 1.0),
                    "tanh(P_1 * 2.0) * chemo_gain"),
        ChannelSpec(42, "pheromone_ch2", "Pheromon Ch2 (Langsam/Pfad)", "P6", (0.0, 1.0),
                    "tanh(P_2 * 2.0) * chemo_gain"),
        ChannelSpec(43, "pheromone_grad_forward", "Pheromon-Gradient Vorne", "P6", (-1.0, 1.0),
                    "Smooth softmax-weighted egocentric forward pheromone gradient (priority P_0 > P_1 > P_2)"),
        ChannelSpec(44, "pheromone_grad_right", "Pheromon-Gradient Rechts", "P6", (-1.0, 1.0),
                    "Smooth softmax-weighted egocentric right pheromone gradient (priority P_0 > P_1 > P_2)"),
        ChannelSpec(45, "life_stage_torpor", "Lebensphase & Torpor-Status", "P5+P2", (-1.0, 1.0),
                    "Non-aliased encoding: -1.0=Torpor, -0.4=Juvenile, +0.15=Adult, +0.8=Elder",
                    metadata={
                        "aliased": False,
                        "stage_values": {
                            "torpor": STAGE_TORPOR_VAL,
                            "juvenile": STAGE_JUVENILE_VAL,
                            "adult": STAGE_ADULT_VAL,
                            "elder": STAGE_ELDER_VAL,
                        },
                    }),
        ChannelSpec(46, "colony_bond_degree", "Kolonie-Bindungsgrad", "P7", (-1.0, 1.0),
                    "(bond_degree / 4.0) * 2 - 1 (-1 solitary, +1 core germ cell)"),
        ChannelSpec(47, "morphogen_u0", "Interzelluläres Morphogen U0", "P7", (-1.0, 1.0),
                    "Diffused intercellular morphogen signal u_0"),
    )


def _build_output_specs() -> Tuple[ChannelSpec, ...]:
    return (
        ChannelSpec(0, "thrust", "Vorwärtsschub", "Base", (-1.0, 1.0),
                    "Forward/reverse thrust (-1..+1)"),
        ChannelSpec(1, "yaw", "Drehimpuls (Yaw)", "Base", (-1.0, 1.0),
                    "Yaw angular velocity (-1..+1)"),
        ChannelSpec(2, "sprint", "Sprint / Tempo", "Base", (-1.0, 1.0),
                    "Sprint effort (-1..+1 -> 0..1)"),
        ChannelSpec(3, "trophallaxis", "Trophallaxis / Teilen", "Base", (-1.0, 1.0),
                    ">0.35 share carried food/energy with nearby peer",
                    metadata={"threshold": 0.35}),
        ChannelSpec(4, "bite", "Prädations-Biss", "Base+P6", (-1.0, 1.0),
                    ">0.35 bite/attack nearby peer (triggers auto-venom if g_venom > 0)",
                    metadata={"threshold": 0.35}),
        ChannelSpec(5, "stash", "Nahrung vergraben (Stash)", "Base", (-1.0, 1.0),
                    ">0.50 stash surplus ration",
                    metadata={"threshold": 0.50}),
        ChannelSpec(6, "signal", "Biolumineszenz-Signal", "Base+P7", (-1.0, 1.0),
                    "Emit bioluminescent signal (-1..+1); couples into intercellular morphogen u_0"),
        ChannelSpec(7, "mine", "Fels-Abbau / Mining", "Base", (-1.0, 1.0),
                    ">0.35 mine nearby rock obstacle",
                    metadata={"threshold": 0.35}),
        ChannelSpec(8, "shove", "Anti-Crowding / Schubs", "Base", (-1.0, 1.0),
                    ">0.25 physical shove impulse against crowded peers",
                    metadata={"threshold": 0.25}),
        ChannelSpec(9, "nest", "Nestbau (Schutzfelsen)", "Base", (-1.0, 1.0),
                    ">0.55 build protective nest rock",
                    metadata={"threshold": 0.55}),
        ChannelSpec(10, "jaw_gate", "Kiefer-Gate (Fress-Steuerung)", "Base", (-1.0, 1.0),
                    "<-0.35 inhibit foraging (selective jaw gate)",
                    metadata={"inhibit_threshold": -0.35}),
        ChannelSpec(11, "mate_ready", "Paarungs-Bereitschaft (Mate)", "Base+P4", (-1.0, 1.0),
                    ">+0.15 sexual mating willingness under v5 (>=-0.25 under legacy_guild_scaffolding)",
                    metadata={"threshold": MATE_THRESHOLD_V5, "legacy_threshold": MATE_THRESHOLD_LEGACY}),
        ChannelSpec(12, "torpor", "Torpor / Ruhemodus", "P2", (-1.0, 1.0),
                    ">+0.45 enter low-metabolism torpor (0.15x basal, 0.05x speed, -70% thermal stress)",
                    metadata={"threshold": TORPOR_THRESHOLD}),
        ChannelSpec(13, "pheromone_emit", "Pheromon-Sekretion", "P6", (-1.0, 1.0),
                    "Centered deadzone: <-0.42 Ch0 (fast); [-0.42,+0.35] silent; +0.35..+0.72 Ch1 (med); >+0.72 Ch2 (slow)",
                    metadata={
                        "ch0_max": PHEROMONE_CH0_MAX,
                        "silent_range": (PHEROMONE_CH0_MAX, PHEROMONE_SILENT_MAX),
                        "ch1_range": (PHEROMONE_SILENT_MAX, PHEROMONE_CH1_MAX),
                        "ch2_min": PHEROMONE_CH1_MAX,
                    }),
        ChannelSpec(14, "adhesion_drive", "Adhäsion / Zellbindung", "P7", (-1.0, 1.0),
                    ">+0.40 actively bond/stay attached; <-0.50 sever weak/non-kin bonds; else neutral",
                    metadata={"bond_min": ADHESION_BOND_MIN, "sever_max": ADHESION_SEVER_MAX}),
        ChannelSpec(15, "neuromodulator", "Neuromodulator (ABCD-Dopamin)", "P5", (-1.0, 1.0),
                    "Continuous [-1,+1] internal third-factor modulatory neuron driving ABCD plasticity",
                    metadata={"mod_gain": ABCD_MOD_GAIN, "rpe_gain": ABCD_RPE_GAIN}),
    )


def _build_pathway_definitions() -> List[Dict[str, Any]]:
    return [
        # 10 preserved v4 pathways
        {
            "id": "food_nav",
            "label": "Nahrungs-Navigation",
            "in_idx": [0, 1, 2],
            "out_idx": [0, 1, 2],
            "color": "#10b981",
            "desc": "Kopplung von Nahrungs-Vektor & Nähe (0..2) auf Schub, Drehimpuls & Sprint (0..2)",
        },
        {
            "id": "soil_chemotaxis",
            "label": "Boden-Chemotaxis",
            "in_idx": [11, 12, 13, 33, 34],
            "out_idx": [0, 1],
            "color": "#14b8a6",
            "desc": "Steuerung über lokalen Boden- & Mineral-Gradienten (11..13, 33..34) auf Kurs (0..1)",
        },
        {
            "id": "hazard_avoid",
            "label": "Hindernis-Reflex",
            "in_idx": [16, 17, 18],
            "out_idx": [0, 1, 2],
            "color": "#f59e0b",
            "desc": "Ausweichreaktion der 3 Strahl-Fühler (16..18) für Felsen und Sümpfe",
        },
        {
            "id": "memory_nav",
            "label": "Raumgedächtnis-Kurs",
            "in_idx": [14, 15],
            "out_idx": [0, 1],
            "color": "#a855f7",
            "desc": "Rückkehr zu gemerkten Ressourcen-Orten (14..15) auf Bewegung (0..1)",
        },
        {
            "id": "kin_trophallaxis",
            "label": "Verwandten-Trophallaxis",
            "in_idx": [3, 4, 5, 6, 7],
            "out_idx": [3],
            "color": "#38bdf8",
            "desc": "Einfluss von Nachbar-Zustand & Verwandtschaft (3..7) auf Energie-Teilen (Out 3)",
        },
        {
            "id": "predation_drive",
            "label": "Prädations-Kopplung",
            "in_idx": [5, 6, 7, 8, 9, 28],
            "out_idx": [4],
            "color": "#f43f5e",
            "desc": "Steuerung des physischen Bisses (Out 4) durch Energie, Magen, Verwandtschaft & Kampfkraft",
        },
        {
            "id": "niche_engineering",
            "label": "Nischen-Konstruktion",
            "in_idx": [8, 9, 25, 13, 17, 32],
            "out_idx": [5, 7, 9],
            "color": "#fbbf24",
            "desc": "Kopplung auf Vorrat-Ablegen (Out 5), Fels-Mining (Out 7) und Nestbau (Out 9)",
        },
        {
            "id": "signal_comm",
            "label": "Biolumineszenz-Kommunikation",
            "in_idx": [5, 7, 19, 20],
            "out_idx": [0, 1, 3, 4, 6],
            "color": "#c084fc",
            "desc": "Wechselwirkung von Nachbar-/Eigenschimmern (19..20) mit Signal & Verhalten",
        },
        {
            "id": "crowd_avoid",
            "label": "Anti-Crowding-Reflex",
            "in_idx": [3, 4, 5, 27],
            "out_idx": [8],
            "color": "#fb923c",
            "desc": "Abwehr-Schubs (Out 8) bei dichter Nachbar-Nähe (3..5, 27)",
        },
        {
            "id": "trophic_chemotaxis",
            "label": "Trophische Chemotaxis",
            "in_idx": [21, 22, 23, 24],
            "out_idx": [0, 1, 5],
            "color": "#a3e635",
            "desc": "Kopplung von Verdaulichkeit & Detritus-/Humus-Sensorik (21..24) auf Kurs & Depot",
        },
        {
            "id": "selective_foraging",
            "label": "Selektives Fress-Gate",
            "in_idx": [21, 26, 29, 30],
            "out_idx": [10],
            "color": "#22d3ee",
            "desc": "Steuerung des Kiefer-Gates (Out 10) durch Verdaulichkeit, Nährwert & Enzym-Profil",
        },
        {
            "id": "speciation_mating",
            "label": "Artbildungs-Paarung",
            "in_idx": [7, 19, 27, 28, 39],
            "out_idx": [6, 11],
            "color": "#f472b6",
            "desc": "Kopplung von Verwandtschaft, Signal, Gesundheit & Kampfkraft auf Paarung (Out 11)",
        },
        # 6 new Pillar 2..7 pathways
        {
            "id": "toxin_avoidance",
            "label": "Toxin-Meidung",
            "in_idx": [21, 37],
            "out_idx": [0, 1, 10],
            "color": "#84cc16",
            "desc": "Abwehr giftiger Flora über Rest-Toxizität (37) auf Ausweichen & Kiefer-Gate (10)",
        },
        {
            "id": "thermal_torpor",
            "label": "Thermoregulation & Torpor",
            "in_idx": [9, 10, 35, 36, 45],
            "out_idx": [0, 2, 12],
            "color": "#60a5fa",
            "desc": "Steuerung von Aktivität & Ruhemodus (Out 12) über Temperatur-Optimum & Lebensphase",
        },
        {
            "id": "behavioral_immunology",
            "label": "Verhaltens-Immunologie",
            "in_idx": [3, 4, 5, 38, 39],
            "out_idx": [0, 1, 8, 11, 14],
            "color": "#e879f9",
            "desc": "Krankheits-Meidung & Hamilton-Zuk Partnerwahl über Infektionslast (38..39)",
        },
        {
            "id": "pheromone_stigmergy",
            "label": "Pheromon-Stigmergie",
            "in_idx": [40, 41, 42, 43, 44],
            "out_idx": [0, 1, 13],
            "color": "#2dd4bf",
            "desc": "Spurfolge & 3-Kanal-Pheromon-Sekretion (40..44 -> Out 0, 1, 13)",
        },
        {
            "id": "multicellular_coordination",
            "label": "Multizelluläre Koordination",
            "in_idx": [7, 46, 47],
            "out_idx": [3, 6, 14],
            "color": "#fb7185",
            "desc": "Zellbindung & Morphogen-Antwort (46..47 -> Out 3, 6, 14)",
        },
        {
            "id": "abcd_metacognition",
            "label": "ABCD-Metaplastizität",
            "in_idx": [8, 9, 32, 35, 38, 45],
            "out_idx": [15],
            "color": "#818cf8",
            "desc": "Interozeptive Steuerung des dritten Faktors (Out 15 Neuromodulator)",
        },
    ]


class ChannelRegistry:
    """Named 48x16 AVX2-aligned sensory/motor channel registry with backward-compatible lookup."""

    def __init__(self) -> None:
        self.inputs: Tuple[ChannelSpec, ...] = _build_input_specs()
        self.outputs: Tuple[ChannelSpec, ...] = _build_output_specs()
        self.legacy_input_dim: int = LEGACY_INPUT_DIM
        self.legacy_output_dim: int = LEGACY_OUTPUT_DIM
        self.input_dim: int = len(self.inputs)
        self.output_dim: int = len(self.outputs)
        self.input_labels: List[str] = [spec.label for spec in self.inputs]
        self.output_labels: List[str] = [spec.label for spec in self.outputs]
        self.pathway_definitions: List[Dict[str, Any]] = _build_pathway_definitions()

        self._in_by_name: Dict[str, ChannelSpec] = {}
        for spec in self.inputs:
            self._in_by_name[spec.name] = spec
            self._in_by_name[spec.label] = spec

        self._out_by_name: Dict[str, ChannelSpec] = {}
        for spec in self.outputs:
            self._out_by_name[spec.name] = spec
            self._out_by_name[spec.label] = spec

    def input_index(self, name_or_label: str) -> int:
        if name_or_label in self._in_by_name:
            return self._in_by_name[name_or_label].index
        raise KeyError(f"Unknown sensory input channel: {name_or_label!r}")

    def output_index(self, name_or_label: str) -> int:
        if name_or_label in self._out_by_name:
            return self._out_by_name[name_or_label].index
        raise KeyError(f"Unknown motor output channel: {name_or_label!r}")

    def get_input(self, key: Union[int, str]) -> ChannelSpec:
        if isinstance(key, int):
            return self.inputs[key]
        return self._in_by_name[key]

    def get_output(self, key: Union[int, str]) -> ChannelSpec:
        if isinstance(key, int):
            return self.outputs[key]
        return self._out_by_name[key]

    @staticmethod
    def encode_life_stage_torpor(stage: int, in_torpor: bool) -> float:
        """Encode non-aliased Ch 45 scalar: -1.0=Torpor, -0.4=Juvenile, +0.15=Adult, +0.8=Elder."""
        if in_torpor:
            return STAGE_TORPOR_VAL
        if stage <= STAGE_JUVENILE:
            return STAGE_JUVENILE_VAL
        if stage == STAGE_ADULT:
            return STAGE_ADULT_VAL
        return STAGE_ELDER_VAL

    @staticmethod
    def decode_life_stage_torpor(val: float) -> str:
        """Decode Ch 45 scalar into canonical state without aliasing."""
        if val <= -0.70:
            return "torpor"
        if val <= -0.125:
            return "juvenile"
        if val <= 0.475:
            return "adult"
        return "elder"

    @staticmethod
    def decode_pheromone_output(o13: float) -> Tuple[int, float]:
        """Decode centered-deadzone o_13 -> (channel_id or -1 if silent, intensity in [0, 1])."""
        v = float(o13)
        if v < PHEROMONE_CH0_MAX:
            intensity = min(1.0, max(0.0, (PHEROMONE_CH0_MAX - v) / (1.0 + PHEROMONE_CH0_MAX)))
            return 0, intensity
        if v <= PHEROMONE_SILENT_MAX:
            return -1, 0.0
        if v <= PHEROMONE_CH1_MAX:
            intensity = min(1.0, max(0.0, (v - PHEROMONE_SILENT_MAX) / (PHEROMONE_CH1_MAX - PHEROMONE_SILENT_MAX)))
            return 1, intensity
        intensity = min(1.0, max(0.0, (v - PHEROMONE_CH1_MAX) / (1.0 - PHEROMONE_CH1_MAX)))
        return 2, intensity


CHANNEL_REGISTRY: ChannelRegistry = ChannelRegistry()
INPUT_LABELS: List[str] = list(CHANNEL_REGISTRY.input_labels)
OUTPUT_LABELS: List[str] = list(CHANNEL_REGISTRY.output_labels)
INPUT_DIM: int = CHANNEL_REGISTRY.input_dim
OUTPUT_DIM: int = CHANNEL_REGISTRY.output_dim
PATHWAY_DEFINITIONS: List[Dict[str, Any]] = list(CHANNEL_REGISTRY.pathway_definitions)


def get_input_channel(key: Union[int, str]) -> ChannelSpec:
    return CHANNEL_REGISTRY.get_input(key)


def get_output_channel(key: Union[int, str]) -> ChannelSpec:
    return CHANNEL_REGISTRY.get_output(key)


def get_ontogenetic_lr_mult(stage: int) -> float:
    """Return Evo-Devo ontogenetic plasticity multiplier (Juvenile 2.0x, Adult 1.0x, Elder 0.35x)."""
    if stage <= STAGE_JUVENILE:
        return ONTOGENETIC_LR_MULT[0]
    if stage == STAGE_ADULT:
        return ONTOGENETIC_LR_MULT[1]
    return ONTOGENETIC_LR_MULT[2]


def get_ontogenetic_imitation_mult(stage: int) -> float:
    """Return Evo-Devo observational social-imitation receptivity multiplier."""
    if stage <= STAGE_JUVENILE:
        return ONTOGENETIC_IMITATION_MULT[0]
    if stage == STAGE_ADULT:
        return ONTOGENETIC_IMITATION_MULT[1]
    return ONTOGENETIC_IMITATION_MULT[2]


def _copy_network_config(config: NetworkConfig) -> NetworkConfig:
    """Clone NetworkConfig preserving all P5 fields while staying resilient to legacy subclasses."""
    kwargs: Dict[str, Any] = {
        "depth": config.depth,
        "width": config.width,
        "custom_layers": list(config.custom_layers) if config.custom_layers else None,
        "activation": config.activation,
        "recurrent_dim": getattr(config, "recurrent_dim", 0),
        "baldwin_plasticity": getattr(config, "baldwin_plasticity", True),
    }
    optional_fields = (
        "complexification",
        "gated_recurrence",
        "abcd_plasticity",
        "wiring_cost_enabled",
        "evolution_max_hidden_ceiling",
        "initial_active_width",
        "initial_active_recurrent",
        "initial_connection_density",
        "ohno_duplication_prob",
        "silent_neuron_deletion_prob",
        "silent_neuron_l1_threshold",
        "min_active_hidden",
        "synapse_sprout_prob",
        "synapse_prune_prob",
        "synapse_prune_threshold",
        "promotion_utilization_threshold",
        "promotion_step",
        "clune_neuron_cost",
        "clune_synapse_cost",
        "clune_recurrent_cost",
        "abcd_flush_decay",
        "abcd_weight_cap",
        "abcd_modulator_gain",
        "abcd_rpe_gain",
    )
    annotations = getattr(NetworkConfig, "__dataclass_fields__", {})
    for fname in optional_fields:
        if fname in annotations and hasattr(config, fname):
            kwargs[fname] = getattr(config, fname)
    return NetworkConfig(**kwargs)


# ---------------------------------------------------------------------------
# Numeric Constants & Activation Helpers
# ---------------------------------------------------------------------------

_F32_ZERO = np.float32(0.0)
_F32_HALF = np.float32(0.5)
_F32_ONE = np.float32(1.0)
_F32_SQRT_2_PI = np.float32(0.7978845608028654)
_F32_GELU_COEF = np.float32(0.044715)
_F32_RELU_LEAK = np.float32(0.05)
_F32_TANH_FLOOR = np.float32(0.0)
_F32_SILU_CLIP_LO = np.float32(-15.0)
_F32_SILU_CLIP_HI = np.float32(15.0)
_F32_W_MIN = np.float32(-3.5)
_F32_W_MAX = np.float32(3.5)
_F32_B_MIN = np.float32(-2.5)
_F32_B_MAX = np.float32(2.5)

_TRACE_RANK = 13  # 1 carry-over slot + 12 trace steps per flush window (exact linear outer-product batching)
_FLUSH_CHUNK = 96  # L2-cache-resident batch chunk size
_umath_clip = getattr(getattr(np, "_core", getattr(np, "core", np)), "umath", np).clip
_EMPTY_I64 = np.empty((0,), dtype=np.int64)
_EMPTY_F32_1D = np.empty((0,), dtype=np.float32)
_EMPTY_F32_2D = np.empty((0, 0), dtype=np.float32)
_EMPTY_3D_F32 = np.empty((0, 0, 0), dtype=np.float32)
_EMPTY_3D_U8 = np.empty((0, 0, 0), dtype=np.uint8)
_EMPTY_I32_1D = np.empty((0,), dtype=np.int32)
_EMPTY_F64_1D = np.empty((0,), dtype=np.float64)


def _get_trace_rank_for_dims(dims: List[int]) -> int:
    """Adaptive rank: rank 13 for standard networks (width <= 512); rank 6 for 512 < width <= 4096; rank 2 for 10k networks."""
    if len(dims) == 0 or max(dims) <= 512:
        return _TRACE_RANK
    if max(dims) <= 4096:
        return 6
    return 2


def _default_rec_gate_logits(rec_dim: int) -> np.ndarray:
    """Deterministic log-spaced initial gate logits g_r = sigmoid(gamma_r) in [0.02, 0.995]."""
    if rec_dim <= 0:
        return np.empty((0,), dtype=np.float32)
    if rec_dim == 1:
        g = np.array([0.25], dtype=np.float32)
    else:
        g = np.geomspace(0.03, 0.80, rec_dim).astype(np.float32)
    return np.log(g / (np.float32(1.0) - g)).astype(np.float32)


def _sigmoid_rec_gates(logits: np.ndarray) -> np.ndarray:
    cl = _umath_clip(logits, np.float32(REC_LOGIT_MIN), np.float32(REC_LOGIT_MAX))
    return _umath_clip(
        _F32_ONE / (_F32_ONE + np.exp(-cl)),
        np.float32(REC_GATE_MIN),
        np.float32(REC_GATE_MAX),
    ).astype(np.float32, copy=False)


def apply_activation(x: np.ndarray, kind: str, out: Optional[np.ndarray] = None) -> np.ndarray:
    if kind == "relu":
        return np.maximum(_F32_ZERO, x, out=out)
    if kind == "gelu":
        x3 = x * x * x
        res = _F32_HALF * x * (_F32_ONE + np.tanh(_F32_SQRT_2_PI * (x + _F32_GELU_COEF * x3)))
        if out is not None:
            out[:] = res
            return out
        return res
    if kind == "silu":
        sig = _F32_ONE / (_F32_ONE + np.exp(-_umath_clip(x, _F32_SILU_CLIP_LO, _F32_SILU_CLIP_HI)))
        res = x * sig
        if out is not None:
            out[:] = res
            return out
        return res
    # default: tanh
    return np.tanh(x, out=out)


def activation_derivative(a: np.ndarray, kind: str) -> np.ndarray:
    """Approximate derivative w.r.t. pre-activation for credit propagation (strictly float32)."""
    if kind == "relu":
        return np.where(a > _F32_ZERO, _F32_ONE, _F32_RELU_LEAK)
    if kind in ("gelu", "silu"):
        a2 = a * a
        return _F32_ONE - _F32_HALF * (a2 / (_F32_ONE + a2))
    # default: tanh (a is already in [-1, 1], so 1 - a*a <= 1.0)
    return np.maximum(_F32_TANH_FLOOR, _F32_ONE - a * a)


# ---------------------------------------------------------------------------
# Compiled Numba Kernels: Alignment, Fused Forward+Trace, ABCD Flush, Clune, Q
# ---------------------------------------------------------------------------

@njit(inline="always", fastmath=True)
def _fast_tanh_f32(x: np.float32) -> np.float32:
    """Branchless AVX2-vectorizable Eigen float32 rational tanh (max abs error < 3.6e-7)."""
    if x < np.float32(-9.0):
        x = np.float32(-9.0)
    elif x > np.float32(9.0):
        x = np.float32(9.0)
    x2 = x * x
    p = x2 * np.float32(-2.76076847742355e-16) + np.float32(2.00018790482477e-13)
    p = x2 * p + np.float32(-8.60467152213735e-11)
    p = x2 * p + np.float32(5.12229709037114e-08)
    p = x2 * p + np.float32(1.48572235717979e-05)
    p = x2 * p + np.float32(6.37261928875436e-04)
    p = x2 * p + np.float32(4.89352455891786e-03)
    p = x * p
    q = x2 * np.float32(1.19825839466702e-06) + np.float32(1.18534705686654e-04)
    q = x2 * q + np.float32(2.26843463243900e-03)
    q = x2 * q + np.float32(4.89352518554385e-03)
    y = p / q
    if y < np.float32(-1.0):
        return np.float32(-1.0)
    if y > np.float32(1.0):
        return np.float32(1.0)
    return y


@njit(inline="always")
def _splitmix64_next(state: np.uint64) -> Tuple[np.uint64, np.uint64]:
    """Exact 64-bit SplitMix64 step (strict integer arithmetic, fastmath=False)."""
    st = np.uint64(state + np.uint64(0x9E3779B97F4A7C15))
    z = st
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    z = np.uint64(z ^ (z >> np.uint64(31)))
    return st, z


@njit(inline="always", fastmath=True)
def _fill_box_muller_row_f32(
    eps_row: np.ndarray,
    count: int,
    slot_idx: int,
    step_seed: np.uint64,
) -> None:
    """Fill `eps_row[:count]` with exact N(0, 1) float32 exploration noise via SplitMix64 + Box-Muller."""
    st = np.uint64(step_seed) ^ np.uint64(np.uint64(slot_idx + 1) * np.uint64(0x9E3779B97F4A7C15))
    inv_2p24 = np.float32(5.960464477539063e-08)
    two_pi = np.float32(6.283185307179586)
    j = 0
    while j < count:
        st, r1 = _splitmix64_next(st)
        st, r2 = _splitmix64_next(st)
        u1 = np.float32(np.uint64(r1 >> np.uint64(40))) * inv_2p24
        if u1 < np.float32(1e-7):
            u1 = np.float32(1e-7)
        u2 = np.float32(np.uint64(r2 >> np.uint64(40))) * inv_2p24
        rad = np.float32(math.sqrt(np.float32(-2.0) * np.float32(math.log(u1))))
        ang = two_pi * u2
        eps_row[j] = rad * np.float32(math.cos(ang))
        if j + 1 < count:
            eps_row[j + 1] = rad * np.float32(math.sin(ang))
        j += 2


@njit(inline="always", fastmath=True)
def _act_f32(val: np.float32, act_code: int) -> np.float32:
    if act_code == 1:  # relu
        return val if val > np.float32(0.0) else np.float32(0.0)
    if act_code == 2:  # gelu
        x3 = val * val * val
        return np.float32(0.5) * val * (
            np.float32(1.0)
            + _fast_tanh_f32(np.float32(0.7978845608028654) * (val + np.float32(0.044715) * x3))
        )
    if act_code == 3:  # silu
        cl = val
        if cl < np.float32(-15.0):
            cl = np.float32(-15.0)
        elif cl > np.float32(15.0):
            cl = np.float32(15.0)
        return val / (np.float32(1.0) + np.float32(math.exp(-cl)))
    return _fast_tanh_f32(val)


@njit(inline="always", fastmath=True)
def _act_deriv_exact_f32(a: np.float32, act_code: int) -> np.float32:
    if act_code == 1:
        return np.float32(1.0) if a > np.float32(0.0) else np.float32(0.05)
    if act_code == 2 or act_code == 3:
        a2 = a * a
        return np.float32(1.0) - np.float32(0.5) * (a2 / (np.float32(1.0) + a2))
    d = np.float32(1.0) - a * a
    return d if d > np.float32(0.0) else np.float32(0.0)


@njit(nogil=True, fastmath=True)
def _fused_blob_d2_body(
    i: int,
    obs_batch: np.ndarray,
    H_cap: np.ndarray,
    rec_alphas_cap: np.ndarray,
    rec_mask_cap: np.ndarray,
    W0: np.ndarray,
    B0: np.ndarray,
    W1: np.ndarray,
    B1: np.ndarray,
    W2: np.ndarray,
    B2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    has_masks: bool,
    act_code: int,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    live_r: int,
    has_noise: bool,
    explore_noise: np.float32,
    eps_batch: np.ndarray,
    use_kernel_rng: bool,
    step_seed: np.uint64,
    last_out: np.ndarray,
    update_traces: bool,
    ring_k: int,
    A0_hist: np.ndarray,
    D0_hist: np.ndarray,
    TB0: np.ndarray,
    A1_hist: np.ndarray,
    D1_hist: np.ndarray,
    TB1: np.ndarray,
    A2_hist: np.ndarray,
    D2_hist: np.ndarray,
    TB2: np.ndarray,
    Y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool,
    Z0: np.ndarray,
    Z1: np.ndarray,
    Z2: np.ndarray,
) -> None:
    """Zero-malloc L1-cache-resident forward + gated recurrence + backprop trace for 2-hidden-layer MLP."""
    in_dim = W0.shape[1]
    h0_max = W0.shape[2]
    h1_max = W1.shape[2]
    out_dim = W2.shape[2]
    eff_in = INPUT_DIM + live_r
    eff_out = OUTPUT_DIM + live_r
    c_rec_in = in_dim - INPUT_DIM

    w0_i = W0[i]
    w1_i = W1[i]
    w2_i = W2[i]
    b0_i = B0[i]
    b1_i = B1[i]
    b2_i = B2[i]
    eps_i = eps_batch[i]
    if has_noise and use_kernel_rng:
        _fill_box_muller_row_f32(eps_i, eff_out, i, step_seed)

    if update_traces:
        a0 = A0_hist[i, ring_k]
        a1 = A1_hist[i, ring_k]
        a2 = A2_hist[i, ring_k]
        yo = Y_out_hist[i, ring_k]
        obs_i = obs_batch[i]

        for p in range(INPUT_DIM):
            a0[p] = obs_i[p]
        if rec_dim > 0:
            h_i = H_cap[i]
            for r in range(live_r):
                a0[INPUT_DIM + r] = h_i[r]
            for r in range(live_r, c_rec_in):
                a0[INPUT_DIM + r] = np.float32(0.0)

        # Layer 0: a0 -> a1 (contiguous 1D row views for pure AVX2 vfmadd231ps)
        for j in range(live_h0):
            a1[j] = b0_i[j]
        for p in range(eff_in):
            ap = a0[p]
            if ap != np.float32(0.0):
                w_row = w0_i[p]
                for j in range(live_h0):
                    a1[j] += ap * w_row[j]
        if has_masks:
            nm0_i = nm0[i]
            for j in range(live_h0):
                if nm0_i[j] > np.float32(0.5):
                    a1[j] = _act_f32(a1[j], act_code)
                else:
                    a1[j] = np.float32(0.0)
        else:
            for j in range(live_h0):
                a1[j] = _act_f32(a1[j], act_code)
        for j in range(live_h0, h0_max):
            a1[j] = np.float32(0.0)

        # Layer 1: a1 -> a2
        for j in range(live_h1):
            a2[j] = b1_i[j]
        for p in range(live_h0):
            ap = a1[p]
            if ap != np.float32(0.0):
                w_row = w1_i[p]
                for j in range(live_h1):
                    a2[j] += ap * w_row[j]
        if has_masks:
            nm1_i = nm1[i]
            for j in range(live_h1):
                if nm1_i[j] > np.float32(0.5):
                    a2[j] = _act_f32(a2[j], act_code)
                else:
                    a2[j] = np.float32(0.0)
        else:
            for j in range(live_h1):
                a2[j] = _act_f32(a2[j], act_code)
        for j in range(live_h1, h1_max):
            a2[j] = np.float32(0.0)

        # Layer 2 (Output + Recurrent): a2 -> yo
        for j in range(eff_out):
            yo[j] = b2_i[j]
        for p in range(live_h1):
            ap = a2[p]
            if ap != np.float32(0.0):
                w_row = w2_i[p]
                for j in range(eff_out):
                    yo[j] += ap * w_row[j]

        if has_noise:
            rec_noise = np.float32(0.25) * explore_noise
            for j in range(OUTPUT_DIM):
                yo[j] = _fast_tanh_f32(yo[j] + eps_i[j] * explore_noise)
            for j in range(OUTPUT_DIM, eff_out):
                yo[j] = _fast_tanh_f32(yo[j] + eps_i[j] * rec_noise)
        else:
            for j in range(eff_out):
                yo[j] = _fast_tanh_f32(yo[j])
        for j in range(eff_out, out_dim):
            yo[j] = np.float32(0.0)

        lo_i = last_out[i]
        for j in range(OUTPUT_DIM):
            lo_i[j] = yo[j]

        # Learnable gated recurrence update: h_{t+1} = (1 - g_r) * h_t + g_r * tanh(z_rec)
        if rec_dim > 0:
            h_i = H_cap[i]
            ra_i = rec_alphas_cap[i]
            if has_masks:
                rm_i = rec_mask_cap[i]
                for r in range(live_r):
                    if rm_i[r] > np.float32(0.5):
                        g = ra_i[r]
                        h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * yo[OUTPUT_DIM + r]
                    else:
                        h_i[r] = np.float32(0.0)
                        yo[OUTPUT_DIM + r] = np.float32(0.0)
                for r in range(live_r, rec_dim):
                    h_i[r] = np.float32(0.0)
            else:
                for r in range(rec_dim):
                    g = ra_i[r]
                    h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * yo[OUTPUT_DIM + r]

        # Fused Ring-Buffer Trace Recording + Backprop (W2 and W1 still hot in L1!)
        decay = np.float32(0.98)
        omd = np.float32(0.02)
        tw_i = trace_weights[i]
        for s in range(ring_k):
            tw_i[s] *= decay
        tw_i[ring_k] = omd
        if use_carryover:
            res_scale[i] *= decay

        d2 = D2_hist[i, ring_k]
        tb2_i = TB2[i]
        for j in range(eff_out):
            aj = yo[j]
            sech2 = np.float32(1.0) - aj * aj
            if sech2 < np.float32(0.15):
                sech2 = np.float32(0.15)
            if has_noise:
                ej = eps_i[j]
                if ej < np.float32(-3.0):
                    ej = np.float32(-3.0)
                elif ej > np.float32(3.0):
                    ej = np.float32(3.0)
                dj = ej * sech2
            else:
                dj = aj * sech2
            if has_masks and j >= OUTPUT_DIM:
                if rec_mask_cap[i, j - OUTPUT_DIM] <= np.float32(0.5):
                    dj = np.float32(0.0)
            d2[j] = dj
            tb2_i[j] = tb2_i[j] * decay + omd * dj
        for j in range(eff_out, out_dim):
            d2[j] = np.float32(0.0)
            tb2_i[j] = np.float32(0.0)

        # Layer 2 -> Layer 1 backprop directly into D1_hist
        d1 = D1_hist[i, ring_k]
        tb1_i = TB1[i]
        for p in range(live_h1):
            if has_masks and nm1[i, p] <= np.float32(0.5):
                dp = np.float32(0.0)
            else:
                acc = np.float32(0.0)
                w_row = w2_i[p]
                for j in range(eff_out):
                    acc += w_row[j] * d2[j]
                dp = acc * _act_deriv_exact_f32(a2[p], act_code)
            d1[p] = dp
            tb1_i[p] = tb1_i[p] * decay + omd * dp
        for p in range(live_h1, h1_max):
            d1[p] = np.float32(0.0)
            tb1_i[p] = np.float32(0.0)

        # Layer 1 -> Layer 0 backprop directly into D0_hist
        d0 = D0_hist[i, ring_k]
        tb0_i = TB0[i]
        for p in range(live_h0):
            if has_masks and nm0[i, p] <= np.float32(0.5):
                dp = np.float32(0.0)
            else:
                acc = np.float32(0.0)
                w_row = w1_i[p]
                for j in range(live_h1):
                    acc += w_row[j] * d1[j]
                dp = acc * _act_deriv_exact_f32(a1[p], act_code)
            d0[p] = dp
            tb0_i[p] = tb0_i[p] * decay + omd * dp
        for p in range(live_h0, h0_max):
            d0[p] = np.float32(0.0)
            tb0_i[p] = np.float32(0.0)
        return

    # update_traces == False: zero-malloc forward directly in pre-allocated Z0/Z1/Z2
    z0 = Z0[i, 0]
    z1 = Z1[i, 0]
    z2 = Z2[i, 0]
    obs_i = obs_batch[i]
    for j in range(live_h0):
        z0[j] = b0_i[j]
    for p in range(INPUT_DIM):
        ap = obs_i[p]
        if ap != np.float32(0.0):
            w_row = w0_i[p]
            for j in range(live_h0):
                z0[j] += ap * w_row[j]
    if rec_dim > 0:
        h_i = H_cap[i]
        for r in range(live_r):
            ap = h_i[r]
            if ap != np.float32(0.0):
                w_row = w0_i[INPUT_DIM + r]
                for j in range(live_h0):
                    z0[j] += ap * w_row[j]
    if has_masks:
        nm0_i = nm0[i]
        for j in range(live_h0):
            if nm0_i[j] > np.float32(0.5):
                z0[j] = _act_f32(z0[j], act_code)
            else:
                z0[j] = np.float32(0.0)
    else:
        for j in range(live_h0):
            z0[j] = _act_f32(z0[j], act_code)

    for j in range(live_h1):
        z1[j] = b1_i[j]
    for p in range(live_h0):
        ap = z0[p]
        if ap != np.float32(0.0):
            w_row = w1_i[p]
            for j in range(live_h1):
                z1[j] += ap * w_row[j]
    if has_masks:
        nm1_i = nm1[i]
        for j in range(live_h1):
            if nm1_i[j] > np.float32(0.5):
                z1[j] = _act_f32(z1[j], act_code)
            else:
                z1[j] = np.float32(0.0)
    else:
        for j in range(live_h1):
            z1[j] = _act_f32(z1[j], act_code)

    for j in range(eff_out):
        z2[j] = b2_i[j]
    for p in range(live_h1):
        ap = z1[p]
        if ap != np.float32(0.0):
            w_row = w2_i[p]
            for j in range(eff_out):
                z2[j] += ap * w_row[j]

    lo_i = last_out[i]
    if has_noise:
        rec_noise = np.float32(0.25) * explore_noise
        for j in range(OUTPUT_DIM):
            v = _fast_tanh_f32(z2[j] + eps_i[j] * explore_noise)
            z2[j] = v
            lo_i[j] = v
        for j in range(OUTPUT_DIM, eff_out):
            z2[j] = _fast_tanh_f32(z2[j] + eps_i[j] * rec_noise)
    else:
        for j in range(OUTPUT_DIM):
            v = _fast_tanh_f32(z2[j])
            z2[j] = v
            lo_i[j] = v
        for j in range(OUTPUT_DIM, eff_out):
            z2[j] = _fast_tanh_f32(z2[j])

    if rec_dim > 0:
        h_i = H_cap[i]
        ra_i = rec_alphas_cap[i]
        if has_masks:
            rm_i = rec_mask_cap[i]
            for r in range(live_r):
                if rm_i[r] > np.float32(0.5):
                    g = ra_i[r]
                    h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * z2[OUTPUT_DIM + r]
                else:
                    h_i[r] = np.float32(0.0)
            for r in range(live_r, rec_dim):
                h_i[r] = np.float32(0.0)
        else:
            for r in range(rec_dim):
                g = ra_i[r]
                h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * z2[OUTPUT_DIM + r]


@njit(nogil=True, fastmath=True, cache=True)
def _fused_forward_trace_d2_serial(
    n: int,
    obs_batch: np.ndarray,
    H_cap: np.ndarray,
    rec_alphas_cap: np.ndarray,
    rec_mask_cap: np.ndarray,
    W0: np.ndarray,
    B0: np.ndarray,
    W1: np.ndarray,
    B1: np.ndarray,
    W2: np.ndarray,
    B2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    has_masks: bool,
    act_code: int,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    live_r: int,
    has_noise: bool,
    explore_noise: np.float32,
    eps_batch: np.ndarray,
    use_kernel_rng: bool,
    step_seed: np.uint64,
    last_out: np.ndarray,
    update_traces: bool,
    ring_k: int,
    A0_hist: np.ndarray,
    D0_hist: np.ndarray,
    TB0: np.ndarray,
    A1_hist: np.ndarray,
    D1_hist: np.ndarray,
    TB1: np.ndarray,
    A2_hist: np.ndarray,
    D2_hist: np.ndarray,
    TB2: np.ndarray,
    Y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool,
    Z0: np.ndarray,
    Z1: np.ndarray,
    Z2: np.ndarray,
) -> None:
    for i in range(n):
        _fused_blob_d2_body(
            i, obs_batch, H_cap, rec_alphas_cap, rec_mask_cap,
            W0, B0, W1, B1, W2, B2, nm0, nm1, has_masks,
            act_code, rec_dim, live_h0, live_h1, live_r,
            has_noise, explore_noise, eps_batch, use_kernel_rng, step_seed, last_out,
            update_traces, ring_k,
            A0_hist, D0_hist, TB0, A1_hist, D1_hist, TB1, A2_hist, D2_hist, TB2,
            Y_out_hist, trace_weights, res_scale, use_carryover, Z0, Z1, Z2,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _fused_forward_trace_d2_parallel(
    n: int,
    obs_batch: np.ndarray,
    H_cap: np.ndarray,
    rec_alphas_cap: np.ndarray,
    rec_mask_cap: np.ndarray,
    W0: np.ndarray,
    B0: np.ndarray,
    W1: np.ndarray,
    B1: np.ndarray,
    W2: np.ndarray,
    B2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    has_masks: bool,
    act_code: int,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    live_r: int,
    has_noise: bool,
    explore_noise: np.float32,
    eps_batch: np.ndarray,
    use_kernel_rng: bool,
    step_seed: np.uint64,
    last_out: np.ndarray,
    update_traces: bool,
    ring_k: int,
    A0_hist: np.ndarray,
    D0_hist: np.ndarray,
    TB0: np.ndarray,
    A1_hist: np.ndarray,
    D1_hist: np.ndarray,
    TB1: np.ndarray,
    A2_hist: np.ndarray,
    D2_hist: np.ndarray,
    TB2: np.ndarray,
    Y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool,
    Z0: np.ndarray,
    Z1: np.ndarray,
    Z2: np.ndarray,
) -> None:
    for i in prange(n):
        _fused_blob_d2_body(
            i, obs_batch, H_cap, rec_alphas_cap, rec_mask_cap,
            W0, B0, W1, B1, W2, B2, nm0, nm1, has_masks,
            act_code, rec_dim, live_h0, live_h1, live_r,
            has_noise, explore_noise, eps_batch, use_kernel_rng, step_seed, last_out,
            update_traces, ring_k,
            A0_hist, D0_hist, TB0, A1_hist, D1_hist, TB1, A2_hist, D2_hist, TB2,
            Y_out_hist, trace_weights, res_scale, use_carryover, Z0, Z1, Z2,
        )


@njit(nogil=True, fastmath=True)
def _fused_blob_d1_body(
    i: int,
    obs_batch: np.ndarray,
    H_cap: np.ndarray,
    rec_alphas_cap: np.ndarray,
    rec_mask_cap: np.ndarray,
    W0: np.ndarray,
    B0: np.ndarray,
    W1: np.ndarray,
    B1: np.ndarray,
    nm0: np.ndarray,
    has_masks: bool,
    act_code: int,
    rec_dim: int,
    live_h0: int,
    live_r: int,
    has_noise: bool,
    explore_noise: np.float32,
    eps_batch: np.ndarray,
    use_kernel_rng: bool,
    step_seed: np.uint64,
    last_out: np.ndarray,
    update_traces: bool,
    ring_k: int,
    A0_hist: np.ndarray,
    D0_hist: np.ndarray,
    TB0: np.ndarray,
    A1_hist: np.ndarray,
    D1_hist: np.ndarray,
    TB1: np.ndarray,
    Y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool,
    Z0: np.ndarray,
    Z1: np.ndarray,
) -> None:
    """Zero-malloc L1-cache-resident forward + gated recurrence + backprop trace for 1-hidden-layer MLP."""
    in_dim = W0.shape[1]
    h0_max = W0.shape[2]
    out_dim = W1.shape[2]
    eff_in = INPUT_DIM + live_r
    eff_out = OUTPUT_DIM + live_r
    c_rec_in = in_dim - INPUT_DIM

    w0_i = W0[i]
    w1_i = W1[i]
    b0_i = B0[i]
    b1_i = B1[i]
    eps_i = eps_batch[i]
    if has_noise and use_kernel_rng:
        _fill_box_muller_row_f32(eps_i, eff_out, i, step_seed)

    if update_traces:
        a0 = A0_hist[i, ring_k]
        a1 = A1_hist[i, ring_k]
        yo = Y_out_hist[i, ring_k]
        obs_i = obs_batch[i]

        for p in range(INPUT_DIM):
            a0[p] = obs_i[p]
        if rec_dim > 0:
            h_i = H_cap[i]
            for r in range(live_r):
                a0[INPUT_DIM + r] = h_i[r]
            for r in range(live_r, c_rec_in):
                a0[INPUT_DIM + r] = np.float32(0.0)

        for j in range(live_h0):
            a1[j] = b0_i[j]
        for p in range(eff_in):
            ap = a0[p]
            if ap != np.float32(0.0):
                w_row = w0_i[p]
                for j in range(live_h0):
                    a1[j] += ap * w_row[j]
        if has_masks:
            nm0_i = nm0[i]
            for j in range(live_h0):
                if nm0_i[j] > np.float32(0.5):
                    a1[j] = _act_f32(a1[j], act_code)
                else:
                    a1[j] = np.float32(0.0)
        else:
            for j in range(live_h0):
                a1[j] = _act_f32(a1[j], act_code)
        for j in range(live_h0, h0_max):
            a1[j] = np.float32(0.0)

        for j in range(eff_out):
            yo[j] = b1_i[j]
        for p in range(live_h0):
            ap = a1[p]
            if ap != np.float32(0.0):
                w_row = w1_i[p]
                for j in range(eff_out):
                    yo[j] += ap * w_row[j]

        if has_noise:
            rec_noise = np.float32(0.25) * explore_noise
            for j in range(OUTPUT_DIM):
                yo[j] = _fast_tanh_f32(yo[j] + eps_i[j] * explore_noise)
            for j in range(OUTPUT_DIM, eff_out):
                yo[j] = _fast_tanh_f32(yo[j] + eps_i[j] * rec_noise)
        else:
            for j in range(eff_out):
                yo[j] = _fast_tanh_f32(yo[j])
        for j in range(eff_out, out_dim):
            yo[j] = np.float32(0.0)

        lo_i = last_out[i]
        for j in range(OUTPUT_DIM):
            lo_i[j] = yo[j]

        if rec_dim > 0:
            h_i = H_cap[i]
            ra_i = rec_alphas_cap[i]
            if has_masks:
                rm_i = rec_mask_cap[i]
                for r in range(live_r):
                    if rm_i[r] > np.float32(0.5):
                        g = ra_i[r]
                        h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * yo[OUTPUT_DIM + r]
                    else:
                        h_i[r] = np.float32(0.0)
                        yo[OUTPUT_DIM + r] = np.float32(0.0)
                for r in range(live_r, rec_dim):
                    h_i[r] = np.float32(0.0)
            else:
                for r in range(rec_dim):
                    g = ra_i[r]
                    h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * yo[OUTPUT_DIM + r]

        decay = np.float32(0.98)
        omd = np.float32(0.02)
        tw_i = trace_weights[i]
        for s in range(ring_k):
            tw_i[s] *= decay
        tw_i[ring_k] = omd
        if use_carryover:
            res_scale[i] *= decay

        d1 = D1_hist[i, ring_k]
        tb1_i = TB1[i]
        for j in range(eff_out):
            aj = yo[j]
            sech2 = np.float32(1.0) - aj * aj
            if sech2 < np.float32(0.15):
                sech2 = np.float32(0.15)
            if has_noise:
                ej = eps_i[j]
                if ej < np.float32(-3.0):
                    ej = np.float32(-3.0)
                elif ej > np.float32(3.0):
                    ej = np.float32(3.0)
                dj = ej * sech2
            else:
                dj = aj * sech2
            if has_masks and j >= OUTPUT_DIM:
                if rec_mask_cap[i, j - OUTPUT_DIM] <= np.float32(0.5):
                    dj = np.float32(0.0)
            d1[j] = dj
            tb1_i[j] = tb1_i[j] * decay + omd * dj
        for j in range(eff_out, out_dim):
            d1[j] = np.float32(0.0)
            tb1_i[j] = np.float32(0.0)

        d0 = D0_hist[i, ring_k]
        tb0_i = TB0[i]
        for p in range(live_h0):
            if has_masks and nm0[i, p] <= np.float32(0.5):
                dp = np.float32(0.0)
            else:
                acc = np.float32(0.0)
                w_row = w1_i[p]
                for j in range(eff_out):
                    acc += w_row[j] * d1[j]
                dp = acc * _act_deriv_exact_f32(a1[p], act_code)
            d0[p] = dp
            tb0_i[p] = tb0_i[p] * decay + omd * dp
        for p in range(live_h0, h0_max):
            d0[p] = np.float32(0.0)
            tb0_i[p] = np.float32(0.0)
        return

    z0 = Z0[i, 0]
    z1 = Z1[i, 0]
    obs_i = obs_batch[i]
    for j in range(live_h0):
        z0[j] = b0_i[j]
    for p in range(INPUT_DIM):
        ap = obs_i[p]
        if ap != np.float32(0.0):
            w_row = w0_i[p]
            for j in range(live_h0):
                z0[j] += ap * w_row[j]
    if rec_dim > 0:
        h_i = H_cap[i]
        for r in range(live_r):
            ap = h_i[r]
            if ap != np.float32(0.0):
                w_row = w0_i[INPUT_DIM + r]
                for j in range(live_h0):
                    z0[j] += ap * w_row[j]
    if has_masks:
        nm0_i = nm0[i]
        for j in range(live_h0):
            if nm0_i[j] > np.float32(0.5):
                z0[j] = _act_f32(z0[j], act_code)
            else:
                z0[j] = np.float32(0.0)
    else:
        for j in range(live_h0):
            z0[j] = _act_f32(z0[j], act_code)

    for j in range(eff_out):
        z1[j] = b1_i[j]
    for p in range(live_h0):
        ap = z0[p]
        if ap != np.float32(0.0):
            w_row = w1_i[p]
            for j in range(eff_out):
                z1[j] += ap * w_row[j]

    lo_i = last_out[i]
    if has_noise:
        rec_noise = np.float32(0.25) * explore_noise
        for j in range(OUTPUT_DIM):
            v = _fast_tanh_f32(z1[j] + eps_i[j] * explore_noise)
            z1[j] = v
            lo_i[j] = v
        for j in range(OUTPUT_DIM, eff_out):
            z1[j] = _fast_tanh_f32(z1[j] + eps_i[j] * rec_noise)
    else:
        for j in range(OUTPUT_DIM):
            v = _fast_tanh_f32(z1[j])
            z1[j] = v
            lo_i[j] = v
        for j in range(OUTPUT_DIM, eff_out):
            z1[j] = _fast_tanh_f32(z1[j])

    if rec_dim > 0:
        h_i = H_cap[i]
        ra_i = rec_alphas_cap[i]
        if has_masks:
            rm_i = rec_mask_cap[i]
            for r in range(live_r):
                if rm_i[r] > np.float32(0.5):
                    g = ra_i[r]
                    h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * z1[OUTPUT_DIM + r]
                else:
                    h_i[r] = np.float32(0.0)
            for r in range(live_r, rec_dim):
                h_i[r] = np.float32(0.0)
        else:
            for r in range(rec_dim):
                g = ra_i[r]
                h_i[r] = (np.float32(1.0) - g) * h_i[r] + g * z1[OUTPUT_DIM + r]


@njit(nogil=True, fastmath=True, cache=True)
def _fused_forward_trace_d1_serial(
    n: int,
    obs_batch: np.ndarray,
    H_cap: np.ndarray,
    rec_alphas_cap: np.ndarray,
    rec_mask_cap: np.ndarray,
    W0: np.ndarray,
    B0: np.ndarray,
    W1: np.ndarray,
    B1: np.ndarray,
    nm0: np.ndarray,
    has_masks: bool,
    act_code: int,
    rec_dim: int,
    live_h0: int,
    live_r: int,
    has_noise: bool,
    explore_noise: np.float32,
    eps_batch: np.ndarray,
    use_kernel_rng: bool,
    step_seed: np.uint64,
    last_out: np.ndarray,
    update_traces: bool,
    ring_k: int,
    A0_hist: np.ndarray,
    D0_hist: np.ndarray,
    TB0: np.ndarray,
    A1_hist: np.ndarray,
    D1_hist: np.ndarray,
    TB1: np.ndarray,
    Y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool,
    Z0: np.ndarray,
    Z1: np.ndarray,
) -> None:
    for i in range(n):
        _fused_blob_d1_body(
            i, obs_batch, H_cap, rec_alphas_cap, rec_mask_cap,
            W0, B0, W1, B1, nm0, has_masks,
            act_code, rec_dim, live_h0, live_r,
            has_noise, explore_noise, eps_batch, use_kernel_rng, step_seed, last_out,
            update_traces, ring_k,
            A0_hist, D0_hist, TB0, A1_hist, D1_hist, TB1,
            Y_out_hist, trace_weights, res_scale, use_carryover, Z0, Z1,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _fused_forward_trace_d1_parallel(
    n: int,
    obs_batch: np.ndarray,
    H_cap: np.ndarray,
    rec_alphas_cap: np.ndarray,
    rec_mask_cap: np.ndarray,
    W0: np.ndarray,
    B0: np.ndarray,
    W1: np.ndarray,
    B1: np.ndarray,
    nm0: np.ndarray,
    has_masks: bool,
    act_code: int,
    rec_dim: int,
    live_h0: int,
    live_r: int,
    has_noise: bool,
    explore_noise: np.float32,
    eps_batch: np.ndarray,
    use_kernel_rng: bool,
    step_seed: np.uint64,
    last_out: np.ndarray,
    update_traces: bool,
    ring_k: int,
    A0_hist: np.ndarray,
    D0_hist: np.ndarray,
    TB0: np.ndarray,
    A1_hist: np.ndarray,
    D1_hist: np.ndarray,
    TB1: np.ndarray,
    Y_out_hist: np.ndarray,
    trace_weights: np.ndarray,
    res_scale: np.ndarray,
    use_carryover: bool,
    Z0: np.ndarray,
    Z1: np.ndarray,
) -> None:
    for i in prange(n):
        _fused_blob_d1_body(
            i, obs_batch, H_cap, rec_alphas_cap, rec_mask_cap,
            W0, B0, W1, B1, nm0, has_masks,
            act_code, rec_dim, live_h0, live_r,
            has_noise, explore_noise, eps_batch, use_kernel_rng, step_seed, last_out,
            update_traces, ring_k,
            A0_hist, D0_hist, TB0, A1_hist, D1_hist, TB1,
            Y_out_hist, trace_weights, res_scale, use_carryover, Z0, Z1,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def record_ring_traces_layer_numba(
    acts_lay: np.ndarray,
    delta_lay: np.ndarray,
    a_hist: np.ndarray,
    d_hist: np.ndarray,
    tb_batch: np.ndarray,
    ring_k: int,
    n: int,
    decay: np.float32,
    one_minus_decay: np.float32,
) -> None:
    """Compiled ring-buffer activation/delta trace recorder for arbitrary-depth networks."""
    fan_in = acts_lay.shape[1]
    fan_out = delta_lay.shape[1]
    for i in prange(n):
        for p in range(fan_in):
            a_hist[i, ring_k, p] = acts_lay[i, p]
        for q in range(fan_out):
            dq = delta_lay[i, q]
            d_hist[i, ring_k, q] = dq
            tb_batch[i, q] = tb_batch[i, q] * decay + one_minus_decay * dq


@njit(nogil=True, fastmath=True, cache=True)
def _record_ring_traces_layer_serial(
    acts_lay: np.ndarray,
    delta_lay: np.ndarray,
    a_hist: np.ndarray,
    d_hist: np.ndarray,
    tb_batch: np.ndarray,
    ring_k: int,
    n: int,
    decay: np.float32,
    one_minus_decay: np.float32,
) -> None:
    fan_in = acts_lay.shape[1]
    fan_out = delta_lay.shape[1]
    for i in range(n):
        for p in range(fan_in):
            a_hist[i, ring_k, p] = acts_lay[i, p]
        for q in range(fan_out):
            dq = delta_lay[i, q]
            d_hist[i, ring_k, q] = dq
            tb_batch[i, q] = tb_batch[i, q] * decay + one_minus_decay * dq


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _backprop_delta_masked_parallel(
    w_batch: np.ndarray,
    delta_in: np.ndarray,
    act_prev: np.ndarray,
    node_mask: np.ndarray,
    has_mask: bool,
    delta_out: np.ndarray,
    act_code: int,
) -> None:
    n, fan_in, fan_out = w_batch.shape
    for i in prange(n):
        for p in range(fan_in):
            if has_mask and node_mask[i, p] <= np.float32(0.5):
                delta_out[i, p] = np.float32(0.0)
            else:
                acc = np.float32(0.0)
                for q in range(fan_out):
                    acc += w_batch[i, p, q] * delta_in[i, q]
                delta_out[i, p] = acc * _act_deriv_exact_f32(act_prev[i, p], act_code)


@njit(nogil=True, fastmath=True, cache=True)
def _backprop_delta_masked_serial(
    w_batch: np.ndarray,
    delta_in: np.ndarray,
    act_prev: np.ndarray,
    node_mask: np.ndarray,
    has_mask: bool,
    delta_out: np.ndarray,
    act_code: int,
) -> None:
    n, fan_in, fan_out = w_batch.shape
    for i in range(n):
        for p in range(fan_in):
            if has_mask and node_mask[i, p] <= np.float32(0.5):
                delta_out[i, p] = np.float32(0.0)
            else:
                acc = np.float32(0.0)
                for q in range(fan_out):
                    acc += w_batch[i, p, q] * delta_in[i, q]
                delta_out[i, p] = acc * _act_deriv_exact_f32(act_prev[i, p], act_code)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _fold_ring_to_carryover_parallel(
    ew_lay: np.ndarray,
    res_scale: np.ndarray,
    a_lay: np.ndarray,
    d_lay: np.ndarray,
    tw: np.ndarray,
    n: int,
    last_k: int,
    live_rows: int,
    live_cols: int,
) -> None:
    rows = ew_lay.shape[1]
    cols = ew_lay.shape[2]
    r_lim = live_rows if live_rows < rows else rows
    c_lim = live_cols if live_cols < cols else cols
    for i in prange(n):
        rs = res_scale[i]
        for p in range(r_lim):
            for q in range(c_lim):
                ew_lay[i, p, q] *= rs
        for t in range(last_k):
            w_t = tw[i, t]
            if w_t != np.float32(0.0):
                for p in range(r_lim):
                    ap = a_lay[i, t, p] * w_t
                    if ap != np.float32(0.0):
                        for q in range(c_lim):
                            ew_lay[i, p, q] += ap * d_lay[i, t, q]
        for p in range(rows):
            a_lay[i, 0, p] = a_lay[i, last_k, p]
        for q in range(cols):
            d_lay[i, 0, q] = d_lay[i, last_k, q]


@njit(nogil=True, fastmath=True, cache=True)
def _fold_ring_to_carryover_serial(
    ew_lay: np.ndarray,
    res_scale: np.ndarray,
    a_lay: np.ndarray,
    d_lay: np.ndarray,
    tw: np.ndarray,
    n: int,
    last_k: int,
    live_rows: int,
    live_cols: int,
) -> None:
    rows = ew_lay.shape[1]
    cols = ew_lay.shape[2]
    r_lim = live_rows if live_rows < rows else rows
    c_lim = live_cols if live_cols < cols else cols
    for i in range(n):
        rs = res_scale[i]
        for p in range(r_lim):
            for q in range(c_lim):
                ew_lay[i, p, q] *= rs
        for t in range(last_k):
            w_t = tw[i, t]
            if w_t != np.float32(0.0):
                for p in range(r_lim):
                    ap = a_lay[i, t, p] * w_t
                    if ap != np.float32(0.0):
                        for q in range(c_lim):
                            ew_lay[i, p, q] += ap * d_lay[i, t, q]
        for p in range(rows):
            a_lay[i, 0, p] = a_lay[i, last_k, p]
        for q in range(cols):
            d_lay[i, 0, q] = d_lay[i, last_k, q]


_OBSERVABLE_IMITATION_CH_ARR: np.ndarray = np.asarray(OBSERVABLE_IMITATION_CHANNELS, dtype=np.int32)


@njit(nogil=True, fastmath=True)
def _flush_pg_slot_body(
    slot: int,
    w_lay: np.ndarray,
    w_in_lay: np.ndarray,
    conn_mask: np.ndarray,
    a_lay: np.ndarray,
    d_lay: np.ndarray,
    coef: np.ndarray,
    ew_lay: np.ndarray,
    res_coef: np.ndarray,
    active_k: int,
    has_innate: bool,
    has_conn_mask: bool,
    use_carryover: bool,
    r_lim: int,
    c_lim: int,
    dw_row_buf: np.ndarray,
) -> None:
    """Unit-stride q-innermost live-bounded AVX2 PG eligibility flush."""
    w_min = np.float32(-3.5)
    w_max = np.float32(3.5)
    keep = np.float32(0.9997)
    anchor = np.float32(0.0003)
    band = np.float32(1.5)
    rc = res_coef[slot] if use_carryover else np.float32(0.0)
    has_rc = use_carryover and rc != np.float32(0.0)
    dw_row = dw_row_buf[slot]
    coef_s = coef[slot]
    w_s = w_lay[slot]

    for p in range(r_lim):
        for q in range(c_lim):
            dw_row[q] = np.float32(0.0)
        for t in range(active_k):
            ct = coef_s[t]
            if ct != np.float32(0.0):
                ap = a_lay[slot, t, p] * ct
                if ap != np.float32(0.0):
                    d_row = d_lay[slot, t]
                    for q in range(c_lim):
                        dw_row[q] += ap * d_row[q]
        if has_rc:
            ew_row = ew_lay[slot, p]
            for q in range(c_lim):
                dw_row[q] += rc * ew_row[q]
        w_row = w_s[p]
        if has_conn_mask:
            cm_row = conn_mask[slot, p]
            if has_innate:
                win_row = w_in_lay[slot, p]
                for q in range(c_lim):
                    if cm_row[q] == 0:
                        w_row[q] = np.float32(0.0)
                    else:
                        w_in = win_row[q]
                        nv = (w_row[q] + dw_row[q]) * keep + anchor * w_in
                        lo = w_in - band
                        if lo < w_min:
                            lo = w_min
                        hi = w_in + band
                        if hi > w_max:
                            hi = w_max
                        if nv < lo:
                            nv = lo
                        elif nv > hi:
                            nv = hi
                        w_row[q] = nv
            else:
                for q in range(c_lim):
                    if cm_row[q] == 0:
                        w_row[q] = np.float32(0.0)
                    else:
                        nv = w_row[q] + dw_row[q]
                        if nv < w_min:
                            nv = w_min
                        elif nv > w_max:
                            nv = w_max
                        w_row[q] = nv
        else:
            if has_innate:
                win_row = w_in_lay[slot, p]
                for q in range(c_lim):
                    w_in = win_row[q]
                    nv = (w_row[q] + dw_row[q]) * keep + anchor * w_in
                    lo = w_in - band
                    if lo < w_min:
                        lo = w_min
                    hi = w_in + band
                    if hi > w_max:
                        hi = w_max
                    if nv < lo:
                        nv = lo
                    elif nv > hi:
                        nv = hi
                    w_row[q] = nv
            else:
                for q in range(c_lim):
                    nv = w_row[q] + dw_row[q]
                    if nv < w_min:
                        nv = w_min
                    elif nv > w_max:
                        nv = w_max
                    w_row[q] = nv


@njit(nogil=True, fastmath=True, cache=True)
def _flush_pg_layer_masked_serial(
    slots: np.ndarray,
    w_lay: np.ndarray,
    w_in_lay: np.ndarray,
    conn_mask: np.ndarray,
    a_lay: np.ndarray,
    d_lay: np.ndarray,
    coef: np.ndarray,
    ew_lay: np.ndarray,
    res_coef: np.ndarray,
    active_k: int,
    has_innate: bool,
    has_conn_mask: bool,
    use_carryover: bool,
    live_rows: int,
    live_cols: int,
    dw_row_buf: np.ndarray,
) -> None:
    rows = w_lay.shape[1]
    cols = w_lay.shape[2]
    r_lim = live_rows if live_rows < rows else rows
    c_lim = live_cols if live_cols < cols else cols
    for idx in range(len(slots)):
        _flush_pg_slot_body(
            int(slots[idx]), w_lay, w_in_lay, conn_mask, a_lay, d_lay,
            coef, ew_lay, res_coef, active_k, has_innate, has_conn_mask, use_carryover,
            r_lim, c_lim, dw_row_buf,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _flush_pg_layer_masked_parallel(
    slots: np.ndarray,
    w_lay: np.ndarray,
    w_in_lay: np.ndarray,
    conn_mask: np.ndarray,
    a_lay: np.ndarray,
    d_lay: np.ndarray,
    coef: np.ndarray,
    ew_lay: np.ndarray,
    res_coef: np.ndarray,
    active_k: int,
    has_innate: bool,
    has_conn_mask: bool,
    use_carryover: bool,
    live_rows: int,
    live_cols: int,
    dw_row_buf: np.ndarray,
) -> None:
    rows = w_lay.shape[1]
    cols = w_lay.shape[2]
    r_lim = live_rows if live_rows < rows else rows
    c_lim = live_cols if live_cols < cols else cols
    m = len(slots)
    for idx in prange(m):
        _flush_pg_slot_body(
            int(slots[idx]), w_lay, w_in_lay, conn_mask, a_lay, d_lay,
            coef, ew_lay, res_coef, active_k, has_innate, has_conn_mask, use_carryover,
            r_lim, c_lim, dw_row_buf,
        )


@njit(nogil=True, fastmath=True)
def _flush_pg_and_abcd_slot_body(
    i: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    d_hist: np.ndarray,
    coef: np.ndarray,
    ew_lay: np.ndarray,
    res_coef: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    active_k: int,
    t_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    use_carryover: bool,
    do_pg: bool,
    lambda_w: np.float32,
    dw_cap: np.float32,
    r_lim: int,
    c_lim: int,
    x_bar_buf: np.ndarray,
    y_bar_buf: np.ndarray,
    h_row_buf: np.ndarray,
    dw_row_buf: np.ndarray,
) -> None:
    """Single-pass fused PG eligibility + third-factor ABCD Baldwin flush (loads W/W_in/cm ONCE!)."""
    w_min = np.float32(-3.5)
    w_max = np.float32(3.5)
    b_min = np.float32(-2.5)
    b_max = np.float32(2.5)
    pg_keep = np.float32(0.9997)
    pg_anchor = np.float32(0.0003)
    pg_band = np.float32(1.5)

    inv_t = np.float32(1.0 / float(t_steps if t_steps > 0 else 1))
    keep_w = np.float32(1.0) - lambda_w
    keep_b = np.float32(1.0) - np.float32(0.5) * lambda_w
    inv_cap_sq = np.float32(1.0) / (dw_cap * dw_cap)
    b_cap = np.float32(1.5)
    inv_b_cap_sq = np.float32(1.0) / (b_cap * b_cap)

    rc = res_coef[i] if (do_pg and use_carryover) else np.float32(0.0)
    has_pg = False
    if do_pg:
        if rc != np.float32(0.0):
            has_pg = True
        else:
            for t in range(active_k):
                if coef[i, t] != np.float32(0.0):
                    has_pg = True
                    break

    A = abcd_A[i, lay_idx]
    B = abcd_B[i, lay_idx]
    C = abcd_C[i, lay_idx]
    D = abcd_D[i, lay_idx]
    eff_eta = abcd_eta[i, lay_idx] * stage_mults[i]

    xb = x_bar_buf[i]
    yb = y_bar_buf[i]
    hr = h_row_buf[i]
    dr = dw_row_buf[i]

    s_m = np.float32(0.0)
    for p in range(r_lim):
        xb[p] = np.float32(0.0)
    for q in range(c_lim):
        yb[q] = np.float32(0.0)

    for t in range(active_k):
        mt = m_eff_hist[i, t] * inv_t
        if mt != np.float32(0.0):
            s_m += mt
            x_row = x_hist[i, t]
            y_row = y_hist[i, t]
            for p in range(r_lim):
                xb[p] += mt * x_row[p]
            for q in range(c_lim):
                yb[q] += mt * y_row[q]

    d_term = D * s_m
    has_A = A != np.float32(0.0)
    has_rc = has_pg and use_carryover and rc != np.float32(0.0)
    coef_i = coef[i]
    m_i = m_eff_hist[i]
    w_i = w_eff[i]

    for p in range(r_lim):
        b_term = B * xb[p] + d_term
        if has_pg:
            for q in range(c_lim):
                dr[q] = np.float32(0.0)
            for t in range(active_k):
                ct = coef_i[t]
                if ct != np.float32(0.0):
                    ap = x_hist[i, t, p] * ct
                    if ap != np.float32(0.0):
                        d_row = d_hist[i, t]
                        for q in range(c_lim):
                            dr[q] += ap * d_row[q]
            if has_rc:
                ew_row = ew_lay[i, p]
                for q in range(c_lim):
                    dr[q] += rc * ew_row[q]
        if has_A:
            for q in range(c_lim):
                hr[q] = np.float32(0.0)
            for t in range(active_k):
                mt_raw = m_i[t]
                if mt_raw != np.float32(0.0):
                    m_xp = (mt_raw * inv_t) * x_hist[i, t, p]
                    if m_xp != np.float32(0.0):
                        y_row = y_hist[i, t]
                        for q in range(c_lim):
                            hr[q] += m_xp * y_row[q]

        # Branchless 1D-hoisted AVX2-vectorizable weight update loop (zero per-weight mask branch!)
        w_row = w_i[p]
        if has_innate:
            wb_row = w_base[i, p]
            if has_conn_mask:
                cm_row = conn_mask[i, p]
                for q in range(c_lim):
                    wb = wb_row[q]
                    we = w_row[q]
                    if has_pg:
                        nv = (we + dr[q]) * pg_keep + pg_anchor * wb
                        lo = wb - pg_band
                        if lo < w_min:
                            lo = w_min
                        hi = wb + pg_band
                        if hi > w_max:
                            hi = w_max
                        if nv < lo:
                            nv = lo
                        elif nv > hi:
                            nv = hi
                        we = nv
                    abcd_val = (A * hr[q] if has_A else np.float32(0.0)) + b_term + C * yb[q]
                    dw = we - wb
                    guard = np.float32(1.0) - (dw * dw) * inv_cap_sq
                    if guard < np.float32(0.0):
                        guard = np.float32(0.0)
                    dw_new = keep_w * dw + eff_eta * guard * abcd_val
                    if dw_new < -dw_cap:
                        dw_new = -dw_cap
                    elif dw_new > dw_cap:
                        dw_new = dw_cap
                    we = wb + dw_new
                    if we < w_min:
                        we = w_min
                    elif we > w_max:
                        we = w_max
                    w_row[q] = we * np.float32(cm_row[q])
            else:
                for q in range(c_lim):
                    wb = wb_row[q]
                    we = w_row[q]
                    if has_pg:
                        nv = (we + dr[q]) * pg_keep + pg_anchor * wb
                        lo = wb - pg_band
                        if lo < w_min:
                            lo = w_min
                        hi = wb + pg_band
                        if hi > w_max:
                            hi = w_max
                        if nv < lo:
                            nv = lo
                        elif nv > hi:
                            nv = hi
                        we = nv
                    abcd_val = (A * hr[q] if has_A else np.float32(0.0)) + b_term + C * yb[q]
                    dw = we - wb
                    guard = np.float32(1.0) - (dw * dw) * inv_cap_sq
                    if guard < np.float32(0.0):
                        guard = np.float32(0.0)
                    dw_new = keep_w * dw + eff_eta * guard * abcd_val
                    if dw_new < -dw_cap:
                        dw_new = -dw_cap
                    elif dw_new > dw_cap:
                        dw_new = dw_cap
                    we = wb + dw_new
                    if we < w_min:
                        we = w_min
                    elif we > w_max:
                        we = w_max
                    w_row[q] = we
        else:
            inv_w_max_sq = np.float32(1.0) / (w_max * w_max)
            if has_conn_mask:
                cm_row = conn_mask[i, p]
                for q in range(c_lim):
                    we = w_row[q]
                    if has_pg:
                        nv = we + dr[q]
                        if nv < w_min:
                            nv = w_min
                        elif nv > w_max:
                            nv = w_max
                        we = nv
                    abcd_val = (A * hr[q] if has_A else np.float32(0.0)) + b_term + C * yb[q]
                    guard = np.float32(1.0) - (we * we) * inv_w_max_sq
                    if guard < np.float32(0.0):
                        guard = np.float32(0.0)
                    we_new = we + eff_eta * guard * abcd_val
                    if we_new < w_min:
                        we_new = w_min
                    elif we_new > w_max:
                        we_new = w_max
                    w_row[q] = we_new * np.float32(cm_row[q])
            else:
                for q in range(c_lim):
                    we = w_row[q]
                    if has_pg:
                        nv = we + dr[q]
                        if nv < w_min:
                            nv = w_min
                        elif nv > w_max:
                            nv = w_max
                        we = nv
                    abcd_val = (A * hr[q] if has_A else np.float32(0.0)) + b_term + C * yb[q]
                    guard = np.float32(1.0) - (we * we) * inv_w_max_sq
                    if guard < np.float32(0.0):
                        guard = np.float32(0.0)
                    we_new = we + eff_eta * guard * abcd_val
                    if we_new < w_min:
                        we_new = w_min
                    elif we_new > w_max:
                        we_new = w_max
                    w_row[q] = we_new

    half_eta = np.float32(0.5) * eff_eta
    b_row = b_eff[i]
    if has_innate:
        for q in range(c_lim):
            bb = b_base[i, q]
            db = b_row[q] - bb
            b_guard = np.float32(1.0) - (db * db) * inv_b_cap_sq
            if b_guard < np.float32(0.0):
                b_guard = np.float32(0.0)
            db_new = keep_b * db + half_eta * b_guard * (C * yb[q] + d_term)
            if db_new < -b_cap:
                db_new = -b_cap
            elif db_new > b_cap:
                db_new = b_cap
            be = bb + db_new
            if be < b_min:
                be = b_min
            elif be > b_max:
                be = b_max
            b_row[q] = be
    else:
        inv_b_max_sq = np.float32(1.0) / (b_max * b_max)
        for q in range(c_lim):
            be = b_row[q]
            b_guard = np.float32(1.0) - (be * be) * inv_b_max_sq
            if b_guard < np.float32(0.0):
                b_guard = np.float32(0.0)
            be_new = be + half_eta * b_guard * (C * yb[q] + d_term)
            if be_new < b_min:
                be_new = b_min
            elif be_new > b_max:
                be_new = b_max
            b_row[q] = be_new


@njit(nogil=True, fastmath=True, cache=True)
def _flush_pg_and_abcd_layer_serial(
    n: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    d_hist: np.ndarray,
    coef: np.ndarray,
    ew_lay: np.ndarray,
    res_coef: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    active_k: int,
    t_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    use_carryover: bool,
    do_pg: bool,
    lambda_w: np.float32,
    dw_cap: np.float32,
    r_lim: int,
    c_lim: int,
    x_bar_buf: np.ndarray,
    y_bar_buf: np.ndarray,
    h_row_buf: np.ndarray,
    dw_row_buf: np.ndarray,
) -> None:
    for i in range(n):
        _flush_pg_and_abcd_slot_body(
            i, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, d_hist,
            coef, ew_lay, res_coef, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, active_k, t_steps, has_innate, has_conn_mask, use_carryover, do_pg,
            lambda_w, dw_cap, r_lim, c_lim, x_bar_buf, y_bar_buf, h_row_buf, dw_row_buf,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _flush_pg_and_abcd_layer_parallel(
    n: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    d_hist: np.ndarray,
    coef: np.ndarray,
    ew_lay: np.ndarray,
    res_coef: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    active_k: int,
    t_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    use_carryover: bool,
    do_pg: bool,
    lambda_w: np.float32,
    dw_cap: np.float32,
    r_lim: int,
    c_lim: int,
    x_bar_buf: np.ndarray,
    y_bar_buf: np.ndarray,
    h_row_buf: np.ndarray,
    dw_row_buf: np.ndarray,
) -> None:
    for i in prange(n):
        _flush_pg_and_abcd_slot_body(
            i, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, d_hist,
            coef, ew_lay, res_coef, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, active_k, t_steps, has_innate, has_conn_mask, use_carryover, do_pg,
            lambda_w, dw_cap, r_lim, c_lim, x_bar_buf, y_bar_buf, h_row_buf, dw_row_buf,
        )


@njit(nogil=True, fastmath=True)
def _flush_abcd_slot_body(
    i: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    active_k: int,
    denom_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    lambda_w: np.float32,
    dw_cap: np.float32,
    live_rows: int,
    live_cols: int,
    x_bar_buf: np.ndarray,
    y_bar_buf: np.ndarray,
    h_row_buf: np.ndarray,
) -> None:
    """
    Zero-malloc unit-stride AVX2 Soltoggio/Miconi third-factor neuromodulated ABCD update
    with flush decay (lambda_w=0.004), Oja-like soft saturation guard (1 - (dW / 2.5)^2),
    Baldwin separation, and pre-baked W_eff!
    """
    rows = w_eff.shape[1]
    cols = w_eff.shape[2]
    r_lim = live_rows if live_rows < rows else rows
    c_lim = live_cols if live_cols < cols else cols
    eff_denom = denom_steps if denom_steps > 0 else active_k
    inv_t = np.float32(1.0 / float(eff_denom))
    keep_w = np.float32(1.0) - lambda_w
    keep_b = np.float32(1.0) - np.float32(0.5) * lambda_w
    inv_cap_sq = np.float32(1.0) / (dw_cap * dw_cap)
    b_cap = np.float32(1.5)
    inv_b_cap_sq = np.float32(1.0) / (b_cap * b_cap)
    w_min = np.float32(-3.5)
    w_max = np.float32(3.5)
    inv_w_max_sq = np.float32(1.0) / (w_max * w_max)
    b_min = np.float32(-2.5)
    b_max = np.float32(2.5)
    inv_b_max_sq = np.float32(1.0) / (b_max * b_max)

    A = abcd_A[i, lay_idx]
    B = abcd_B[i, lay_idx]
    C = abcd_C[i, lay_idx]
    D = abcd_D[i, lay_idx]
    eff_eta = abcd_eta[i, lay_idx] * stage_mults[i]

    xb = x_bar_buf[i]
    yb = y_bar_buf[i]
    hr = h_row_buf[i]

    s_m = np.float32(0.0)
    for p in range(r_lim):
        xb[p] = np.float32(0.0)
    for q in range(c_lim):
        yb[q] = np.float32(0.0)

    for t in range(active_k):
        mt = m_eff_hist[i, t] * inv_t
        if mt != np.float32(0.0):
            s_m += mt
            x_row = x_hist[i, t]
            y_row = y_hist[i, t]
            for p in range(r_lim):
                xb[p] += mt * x_row[p]
            for q in range(c_lim):
                yb[q] += mt * y_row[q]

    d_term = D * s_m
    has_A = A != np.float32(0.0)
    w_i = w_eff[i]
    for p in range(r_lim):
        b_term = B * xb[p] + d_term
        if has_A:
            for q in range(c_lim):
                hr[q] = np.float32(0.0)
            for t in range(active_k):
                m_xp = (m_eff_hist[i, t] * inv_t) * x_hist[i, t, p]
                if m_xp != np.float32(0.0):
                    y_row = y_hist[i, t]
                    for q in range(c_lim):
                        hr[q] += m_xp * y_row[q]
        w_row = w_i[p]
        if has_innate:
            wb_row = w_base[i, p]
            for q in range(c_lim):
                if has_conn_mask and conn_mask[i, p, q] == 0:
                    w_row[q] = np.float32(0.0)
                    continue
                abcd_val = (A * hr[q] if has_A else np.float32(0.0)) + b_term + C * yb[q]
                wb = wb_row[q]
                dw = w_row[q] - wb
                guard = np.float32(1.0) - (dw * dw) * inv_cap_sq
                if guard < np.float32(0.0):
                    guard = np.float32(0.0)
                dw_new = keep_w * dw + eff_eta * guard * abcd_val
                if dw_new < -dw_cap:
                    dw_new = -dw_cap
                elif dw_new > dw_cap:
                    dw_new = dw_cap
                we = wb + dw_new
                if we < w_min:
                    we = w_min
                elif we > w_max:
                    we = w_max
                w_row[q] = we
        else:
            for q in range(c_lim):
                if has_conn_mask and conn_mask[i, p, q] == 0:
                    w_row[q] = np.float32(0.0)
                    continue
                abcd_val = (A * hr[q] if has_A else np.float32(0.0)) + b_term + C * yb[q]
                we = w_row[q]
                guard = np.float32(1.0) - (we * we) * inv_w_max_sq
                if guard < np.float32(0.0):
                    guard = np.float32(0.0)
                we_new = we + eff_eta * guard * abcd_val
                if we_new < w_min:
                    we_new = w_min
                elif we_new > w_max:
                    we_new = w_max
                w_row[q] = we_new

    half_eta = np.float32(0.5) * eff_eta
    b_row = b_eff[i]
    if has_innate:
        for q in range(c_lim):
            bb = b_base[i, q]
            db = b_row[q] - bb
            b_guard = np.float32(1.0) - (db * db) * inv_b_cap_sq
            if b_guard < np.float32(0.0):
                b_guard = np.float32(0.0)
            db_new = keep_b * db + half_eta * b_guard * (C * yb[q] + d_term)
            if db_new < -b_cap:
                db_new = -b_cap
            elif db_new > b_cap:
                db_new = b_cap
            be = bb + db_new
            if be < b_min:
                be = b_min
            elif be > b_max:
                be = b_max
            b_row[q] = be
    else:
        for q in range(c_lim):
            be = b_row[q]
            b_guard = np.float32(1.0) - (be * be) * inv_b_max_sq
            if b_guard < np.float32(0.0):
                b_guard = np.float32(0.0)
            be_new = be + half_eta * b_guard * (C * yb[q] + d_term)
            if be_new < b_min:
                be_new = b_min
            elif be_new > b_max:
                be_new = b_max
            b_row[q] = be_new


@njit(nogil=True, fastmath=True, cache=True)
def _flush_abcd_baldwin_serial(
    n: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    active_k: int,
    denom_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    lambda_w: np.float32,
    dw_cap: np.float32,
    live_rows: int,
    live_cols: int,
    x_bar_buf: np.ndarray,
    y_bar_buf: np.ndarray,
    h_row_buf: np.ndarray,
) -> None:
    for i in range(n):
        _flush_abcd_slot_body(
            i, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, active_k, denom_steps, has_innate, has_conn_mask, lambda_w, dw_cap,
            live_rows, live_cols, x_bar_buf, y_bar_buf, h_row_buf,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _flush_abcd_baldwin_parallel(
    n: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    active_k: int,
    denom_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    lambda_w: np.float32,
    dw_cap: np.float32,
    live_rows: int,
    live_cols: int,
    x_bar_buf: np.ndarray,
    y_bar_buf: np.ndarray,
    h_row_buf: np.ndarray,
) -> None:
    for i in prange(n):
        _flush_abcd_slot_body(
            i, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, active_k, denom_steps, has_innate, has_conn_mask, lambda_w, dw_cap,
            live_rows, live_cols, x_bar_buf, y_bar_buf, h_row_buf,
        )


def flush_abcd_baldwin_numba(
    n: int,
    w_eff: np.ndarray,
    w_base: np.ndarray,
    b_eff: np.ndarray,
    b_base: np.ndarray,
    conn_mask: np.ndarray,
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    m_eff_hist: np.ndarray,
    abcd_A: np.ndarray,
    abcd_B: np.ndarray,
    abcd_C: np.ndarray,
    abcd_D: np.ndarray,
    abcd_eta: np.ndarray,
    stage_mults: np.ndarray,
    lay_idx: int,
    t_steps: int,
    has_innate: bool,
    has_conn_mask: bool,
    lambda_w: float = ABCD_FLUSH_DECAY,
    dw_cap: float = ABCD_DW_CAP,
    live_rows: Optional[int] = None,
    live_cols: Optional[int] = None,
    x_bar_buf: Optional[np.ndarray] = None,
    y_bar_buf: Optional[np.ndarray] = None,
    h_row_buf: Optional[np.ndarray] = None,
    denom_steps: int = 0,
) -> None:
    """Dispatch third-factor neuromodulated ABCD Baldwin flush with n < 128 serial guard."""
    if n <= 0 or t_steps <= 0:
        return
    rows = int(w_eff.shape[1])
    cols = int(w_eff.shape[2])
    r_lim = rows if live_rows is None else min(rows, int(live_rows))
    c_lim = cols if live_cols is None else min(cols, int(live_cols))
    if x_bar_buf is None or x_bar_buf.shape[0] < n or x_bar_buf.shape[1] < r_lim:
        x_bar_buf = np.empty((n, r_lim), dtype=np.float32)
    if y_bar_buf is None or y_bar_buf.shape[0] < n or y_bar_buf.shape[1] < c_lim:
        y_bar_buf = np.empty((n, c_lim), dtype=np.float32)
    if h_row_buf is None or h_row_buf.shape[0] < n or h_row_buf.shape[1] < c_lim:
        h_row_buf = np.empty((n, c_lim), dtype=np.float32)
    lw = np.float32(lambda_w)
    dc = np.float32(dw_cap)
    d_steps = int(denom_steps) if int(denom_steps) > 0 else int(t_steps)
    if n < _PARALLEL_N_THRESHOLD:
        _flush_abcd_baldwin_serial(
            n, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, t_steps, d_steps, has_innate, has_conn_mask, lw, dc,
            r_lim, c_lim, x_bar_buf, y_bar_buf, h_row_buf,
        )
    else:
        _flush_abcd_baldwin_parallel(
            n, w_eff, w_base, b_eff, b_base, conn_mask, x_hist, y_hist, m_eff_hist,
            abcd_A, abcd_B, abcd_C, abcd_D, abcd_eta, stage_mults,
            lay_idx, t_steps, d_steps, has_innate, has_conn_mask, lw, dc,
            r_lim, c_lim, x_bar_buf, y_bar_buf, h_row_buf,
        )


@njit(nogil=True, fastmath=True, cache=True)
def _compute_layer_l1_and_syn_serial(
    w_eff: np.ndarray,
    conn_mask: np.ndarray,
    has_conn_mask: bool,
    n: int,
    out_l1: np.ndarray,
    out_syn: np.ndarray,
    live_rows: int = -1,
    live_cols: int = -1,
) -> None:
    rows = w_eff.shape[1] if (live_rows < 0 or live_rows > w_eff.shape[1]) else live_rows
    cols = w_eff.shape[2] if (live_cols < 0 or live_cols > w_eff.shape[2]) else live_cols
    for i in range(n):
        l1 = 0.0
        syn = 0
        if has_conn_mask:
            for p in range(rows):
                w_row = w_eff[i, p]
                cm_row = conn_mask[i, p]
                for q in range(cols):
                    if cm_row[q] != 0:
                        syn += 1
                        l1 += abs(float(w_row[q]))
        else:
            syn = rows * cols
            for p in range(rows):
                w_row = w_eff[i, p]
                for q in range(cols):
                    l1 += abs(float(w_row[q]))
        out_l1[i] += l1
        out_syn[i] += syn


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _compute_layer_l1_and_syn_parallel(
    w_eff: np.ndarray,
    conn_mask: np.ndarray,
    has_conn_mask: bool,
    n: int,
    out_l1: np.ndarray,
    out_syn: np.ndarray,
    live_rows: int = -1,
    live_cols: int = -1,
) -> None:
    rows = w_eff.shape[1] if (live_rows < 0 or live_rows > w_eff.shape[1]) else live_rows
    cols = w_eff.shape[2] if (live_cols < 0 or live_cols > w_eff.shape[2]) else live_cols
    for i in prange(n):
        l1 = 0.0
        syn = 0
        if has_conn_mask:
            for p in range(rows):
                w_row = w_eff[i, p]
                cm_row = conn_mask[i, p]
                for q in range(cols):
                    if cm_row[q] != 0:
                        syn += 1
                        l1 += abs(float(w_row[q]))
        else:
            syn = rows * cols
            for p in range(rows):
                w_row = w_eff[i, p]
                for q in range(cols):
                    l1 += abs(float(w_row[q]))
        out_l1[i] += l1
        out_syn[i] += syn


@njit(nogil=True, fastmath=True)
def _compute_complexity_d2_slot(
    i: int,
    W0: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    cm0: np.ndarray,
    cm1: np.ndarray,
    cm2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_cm: bool,
    rec_dim: int,
    r0: int,
    c0: int,
    c1: int,
    c2: int,
    live_r: int,
    neuron_cost: float,
    synapse_l1_cost: float,
    recurrent_cost: float,
    out_neurons: np.ndarray,
    out_syn: np.ndarray,
    out_rec: np.ndarray,
    out_l1: np.ndarray,
    out_meta: np.ndarray,
    out_min: np.ndarray,
) -> None:
    n_act = 0
    if has_cm:
        for q in range(c0):
            if nm0[i, q] > np.float32(0.5):
                n_act += 1
        for q in range(c1):
            if nm1[i, q] > np.float32(0.5):
                n_act += 1
    else:
        n_act = c0 + c1
    r_act = 0
    if rec_dim > 0:
        if has_cm:
            for r in range(live_r):
                if rec_mask[i, r] > np.float32(0.5):
                    r_act += 1
        else:
            r_act = rec_dim
    l1 = 0.0
    syn = 0
    if has_cm:
        for p in range(r0):
            w_r = W0[i, p]
            c_r = cm0[i, p]
            for q in range(c0):
                if c_r[q] != 0:
                    syn += 1
                    l1 += abs(float(w_r[q]))
        for p in range(c0):
            w_r = W1[i, p]
            c_r = cm1[i, p]
            for q in range(c1):
                if c_r[q] != 0:
                    syn += 1
                    l1 += abs(float(w_r[q]))
        for p in range(c1):
            w_r = W2[i, p]
            c_r = cm2[i, p]
            for q in range(c2):
                if c_r[q] != 0:
                    syn += 1
                    l1 += abs(float(w_r[q]))
    else:
        syn = r0 * c0 + c0 * c1 + c1 * c2
        for p in range(r0):
            w_r = W0[i, p]
            for q in range(c0):
                l1 += abs(float(w_r[q]))
        for p in range(c0):
            w_r = W1[i, p]
            for q in range(c1):
                l1 += abs(float(w_r[q]))
        for p in range(c1):
            w_r = W2[i, p]
            for q in range(c2):
                l1 += abs(float(w_r[q]))
    out_neurons[i] = np.int32(n_act)
    out_syn[i] = np.int32(syn)
    out_rec[i] = np.int32(r_act)
    out_l1[i] = l1
    out_meta[i] = neuron_cost * float(n_act) + synapse_l1_cost * l1 + recurrent_cost * float(r_act)
    out_min[i] = BRAIN_BUILD_MINERAL_PER_NEURON * float(n_act) + BRAIN_BUILD_MINERAL_PER_SYNAPSE * float(syn)


@njit(nogil=True, fastmath=True, cache=True)
def _compute_complexity_d2_serial(
    n: int,
    W0: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    cm0: np.ndarray,
    cm1: np.ndarray,
    cm2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_cm: bool,
    rec_dim: int,
    r0: int,
    c0: int,
    c1: int,
    c2: int,
    live_r: int,
    neuron_cost: float,
    synapse_l1_cost: float,
    recurrent_cost: float,
    out_neurons: np.ndarray,
    out_syn: np.ndarray,
    out_rec: np.ndarray,
    out_l1: np.ndarray,
    out_meta: np.ndarray,
    out_min: np.ndarray,
) -> None:
    for i in range(n):
        _compute_complexity_d2_slot(
            i, W0, W1, W2, cm0, cm1, cm2, nm0, nm1, rec_mask, has_cm, rec_dim,
            r0, c0, c1, c2, live_r, neuron_cost, synapse_l1_cost, recurrent_cost,
            out_neurons, out_syn, out_rec, out_l1, out_meta, out_min,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _compute_complexity_d2_parallel(
    n: int,
    W0: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    cm0: np.ndarray,
    cm1: np.ndarray,
    cm2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_cm: bool,
    rec_dim: int,
    r0: int,
    c0: int,
    c1: int,
    c2: int,
    live_r: int,
    neuron_cost: float,
    synapse_l1_cost: float,
    recurrent_cost: float,
    out_neurons: np.ndarray,
    out_syn: np.ndarray,
    out_rec: np.ndarray,
    out_l1: np.ndarray,
    out_meta: np.ndarray,
    out_min: np.ndarray,
) -> None:
    for i in prange(n):
        _compute_complexity_d2_slot(
            i, W0, W1, W2, cm0, cm1, cm2, nm0, nm1, rec_mask, has_cm, rec_dim,
            r0, c0, c1, c2, live_r, neuron_cost, synapse_l1_cost, recurrent_cost,
            out_neurons, out_syn, out_rec, out_l1, out_meta, out_min,
        )


@njit(nogil=True, fastmath=True, cache=True)
def _copy_3d_block_serial(src: np.ndarray, dst: np.ndarray, n: int, r_lim: int, c_lim: int) -> None:
    for i in range(n):
        for p in range(r_lim):
            s_row = src[i, p]
            d_row = dst[i, p]
            for q in range(c_lim):
                d_row[q] = s_row[q]


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _copy_3d_block_parallel(src: np.ndarray, dst: np.ndarray, n: int, r_lim: int, c_lim: int) -> None:
    for i in prange(n):
        for p in range(r_lim):
            s_row = src[i, p]
            d_row = dst[i, p]
            for q in range(c_lim):
                d_row[q] = s_row[q]


@njit(nogil=True, fastmath=True, cache=True)
def _copy_3d_block_u8_serial(src: np.ndarray, dst: np.ndarray, n: int, r_lim: int, c_lim: int) -> None:
    for i in range(n):
        for p in range(r_lim):
            s_row = src[i, p]
            d_row = dst[i, p]
            for q in range(c_lim):
                d_row[q] = s_row[q]


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _copy_3d_block_u8_parallel(src: np.ndarray, dst: np.ndarray, n: int, r_lim: int, c_lim: int) -> None:
    for i in prange(n):
        for p in range(r_lim):
            s_row = src[i, p]
            d_row = dst[i, p]
            for q in range(c_lim):
                d_row[q] = s_row[q]


@njit(nogil=True, fastmath=True, cache=True)
def _decay_baldwin_layer_serial(
    n: int,
    w_eff: np.ndarray,
    w_in: np.ndarray,
    b_eff: np.ndarray,
    b_in: np.ndarray,
    has_innate_b: bool,
    k_p: np.float32,
    k_g: np.float32,
    kb_p: np.float32,
    kb_g: np.float32,
    r_lim: int,
    c_lim: int,
) -> None:
    scale_g = k_g != np.float32(1.0)
    scale_bg = kb_g != np.float32(1.0)
    for i in range(n):
        for p in range(r_lim):
            we_r = w_eff[i, p]
            wi_r = w_in[i, p]
            if scale_g:
                for q in range(c_lim):
                    wi = wi_r[q]
                    delta = we_r[q] - wi
                    wi_new = wi * k_g
                    wi_r[q] = wi_new
                    we_r[q] = wi_new + k_p * delta
            else:
                for q in range(c_lim):
                    wi = wi_r[q]
                    we_r[q] = wi + k_p * (we_r[q] - wi)
        be_r = b_eff[i]
        if has_innate_b:
            bi_r = b_in[i]
            if scale_bg:
                for q in range(c_lim):
                    bi = bi_r[q]
                    db = be_r[q] - bi
                    bi_new = bi * kb_g
                    bi_r[q] = bi_new
                    be_r[q] = bi_new + kb_p * db
            else:
                for q in range(c_lim):
                    bi = bi_r[q]
                    be_r[q] = bi + kb_p * (be_r[q] - bi)
        else:
            for q in range(c_lim):
                be_r[q] *= kb_p


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _decay_baldwin_layer_parallel(
    n: int,
    w_eff: np.ndarray,
    w_in: np.ndarray,
    b_eff: np.ndarray,
    b_in: np.ndarray,
    has_innate_b: bool,
    k_p: np.float32,
    k_g: np.float32,
    kb_p: np.float32,
    kb_g: np.float32,
    r_lim: int,
    c_lim: int,
) -> None:
    scale_g = k_g != np.float32(1.0)
    scale_bg = kb_g != np.float32(1.0)
    for i in prange(n):
        for p in range(r_lim):
            we_r = w_eff[i, p]
            wi_r = w_in[i, p]
            if scale_g:
                for q in range(c_lim):
                    wi = wi_r[q]
                    delta = we_r[q] - wi
                    wi_new = wi * k_g
                    wi_r[q] = wi_new
                    we_r[q] = wi_new + k_p * delta
            else:
                for q in range(c_lim):
                    wi = wi_r[q]
                    we_r[q] = wi + k_p * (we_r[q] - wi)
        be_r = b_eff[i]
        if has_innate_b:
            bi_r = b_in[i]
            if scale_bg:
                for q in range(c_lim):
                    bi = bi_r[q]
                    db = be_r[q] - bi
                    bi_new = bi * kb_g
                    bi_r[q] = bi_new
                    be_r[q] = bi_new + kb_p * db
            else:
                for q in range(c_lim):
                    bi = bi_r[q]
                    be_r[q] = bi + kb_p * (be_r[q] - bi)
        else:
            for q in range(c_lim):
                be_r[q] *= kb_p


@njit(nogil=True, fastmath=True)
def _update_bias_row_rl(
    i: int,
    half_step: np.float32,
    B_arr: np.ndarray,
    Bi_arr: np.ndarray,
    TB_arr: np.ndarray,
    mask_arr: np.ndarray,
    has_innate_b: bool,
    has_mask: bool,
    is_out_layer: bool,
    rec_dim: int,
    c_lim: int,
) -> None:
    b_min = np.float32(-2.5)
    b_max = np.float32(2.5)
    b_band = np.float32(1.2)
    b_row = B_arr[i]
    tb_row = TB_arr[i]
    if has_innate_b:
        bi_row = Bi_arr[i]
        for q in range(c_lim):
            nv = b_row[q] + half_step * tb_row[q]
            bi = bi_row[q]
            lo = bi - b_band
            if lo < b_min:
                lo = b_min
            hi = bi + b_band
            if hi > b_max:
                hi = b_max
            if nv < lo:
                nv = lo
            elif nv > hi:
                nv = hi
            if has_mask:
                if is_out_layer:
                    if rec_dim > 0 and q >= OUTPUT_DIM and mask_arr[i, q - OUTPUT_DIM] <= np.float32(0.5):
                        nv = np.float32(0.0)
                else:
                    if mask_arr[i, q] <= np.float32(0.5):
                        nv = np.float32(0.0)
            b_row[q] = nv
    else:
        for q in range(c_lim):
            nv = b_row[q] + half_step * tb_row[q]
            if nv < b_min:
                nv = b_min
            elif nv > b_max:
                nv = b_max
            if has_mask:
                if is_out_layer:
                    if rec_dim > 0 and q >= OUTPUT_DIM and mask_arr[i, q - OUTPUT_DIM] <= np.float32(0.5):
                        nv = np.float32(0.0)
                else:
                    if mask_arr[i, q] <= np.float32(0.5):
                        nv = np.float32(0.0)
            b_row[q] = nv


@njit(nogil=True, fastmath=True)
def _apply_online_rl_slot_body(
    i: int,
    r: np.float32,
    lr_coeff: np.float32,
    lr_scale: np.float32,
    rb_ev: np.ndarray,
    rb_de: np.ndarray,
    active_k: int,
    trace_weights: np.ndarray,
    accum_coef: np.ndarray,
    use_carryover: bool,
    res_scale: np.ndarray,
    res_accum: np.ndarray,
    n_layers: int,
    update_biases: bool,
    B0: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    Bi0: np.ndarray,
    Bi1: np.ndarray,
    Bi2: np.ndarray,
    TB0: np.ndarray,
    TB1: np.ndarray,
    TB2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_innate_b: bool,
    has_masks: bool,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    eff_out: int,
    steps_out: np.ndarray,
    write_steps: bool,
) -> np.uint8:
    prev_ev = rb_ev[i]
    prev_de = rb_de[i]
    ar = r if r >= np.float32(0.0) else -r
    if ar < np.float32(1e-6):
        rb_ev[i] = np.float32(0.96) * prev_ev
        rb_de[i] = np.float32(0.98) * prev_de
        if write_steps:
            steps_out[i] = np.float32(0.0)
        return np.uint8(0)
    if ar <= np.float32(0.35):
        rb_ev[i] = np.float32(0.98) * prev_ev
        rb_de[i] = np.float32(0.95) * prev_de + np.float32(0.05) * r
        adv = r - prev_de
        if adv < np.float32(-2.5):
            adv = np.float32(-2.5)
        elif adv > np.float32(2.5):
            adv = np.float32(2.5)
    else:
        rb_ev[i] = np.float32(0.90) * prev_ev + np.float32(0.10) * r
        rb_de[i] = np.float32(0.98) * prev_de
        if r > np.float32(0.0):
            a1 = np.float32(0.75) * r
            a2 = r - prev_ev
            adv = a1 if a1 >= a2 else a2
            if adv < np.float32(0.0):
                adv = np.float32(0.0)
            elif adv > np.float32(2.5):
                adv = np.float32(2.5)
        else:
            a2 = r - prev_ev
            adv = r if r <= a2 else a2
            if adv < np.float32(-2.5):
                adv = np.float32(-2.5)
            elif adv > np.float32(0.0):
                adv = np.float32(0.0)

    step = (lr_coeff * adv) * lr_scale
    if write_steps:
        steps_out[i] = step

    pending = np.uint8(0)
    if active_k > 0:
        ac_row = accum_coef[i]
        tw_row = trace_weights[i]
        for t in range(active_k):
            ac_row[t] += step * tw_row[t]
        if use_carryover:
            res_accum[i] += step * res_scale[i]
        pending = np.uint8(1)

    if update_biases:
        half_step = np.float32(0.5) * step
        if n_layers == 3:
            _update_bias_row_rl(i, half_step, B0, Bi0, TB0, nm0, has_innate_b, has_masks, False, rec_dim, live_h0)
            _update_bias_row_rl(i, half_step, B1, Bi1, TB1, nm1, has_innate_b, has_masks, False, rec_dim, live_h1)
            _update_bias_row_rl(i, half_step, B2, Bi2, TB2, rec_mask, has_innate_b, has_masks, True, rec_dim, eff_out)
        elif n_layers == 2:
            _update_bias_row_rl(i, half_step, B0, Bi0, TB0, nm0, has_innate_b, has_masks, False, rec_dim, live_h0)
            _update_bias_row_rl(i, half_step, B1, Bi1, TB1, rec_mask, has_innate_b, has_masks, True, rec_dim, eff_out)
    return pending


@njit(nogil=True, fastmath=True, cache=True)
def _apply_online_rl_batch_serial(
    n: int,
    rewards: np.ndarray,
    lr_coeff: np.float32,
    lr_scales: np.ndarray,
    has_lr_scales: bool,
    rb_ev: np.ndarray,
    rb_de: np.ndarray,
    active_k: int,
    trace_weights: np.ndarray,
    accum_coef: np.ndarray,
    use_carryover: bool,
    res_scale: np.ndarray,
    res_accum: np.ndarray,
    n_layers: int,
    update_biases: bool,
    B0: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    Bi0: np.ndarray,
    Bi1: np.ndarray,
    Bi2: np.ndarray,
    TB0: np.ndarray,
    TB1: np.ndarray,
    TB2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_innate_b: bool,
    has_masks: bool,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    eff_out: int,
    steps_out: np.ndarray,
    write_steps: bool,
) -> bool:
    any_p = np.uint8(0)
    for i in range(n):
        sc = lr_scales[i] if has_lr_scales else np.float32(1.0)
        p = _apply_online_rl_slot_body(
            i, np.float32(rewards[i]), lr_coeff, sc, rb_ev, rb_de, active_k,
            trace_weights, accum_coef, use_carryover, res_scale, res_accum,
            n_layers, update_biases, B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2,
            nm0, nm1, rec_mask, has_innate_b, has_masks, rec_dim,
            live_h0, live_h1, eff_out, steps_out, write_steps,
        )
        any_p = any_p | p
    return any_p != np.uint8(0)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _apply_online_rl_batch_parallel(
    n: int,
    rewards: np.ndarray,
    lr_coeff: np.float32,
    lr_scales: np.ndarray,
    has_lr_scales: bool,
    rb_ev: np.ndarray,
    rb_de: np.ndarray,
    active_k: int,
    trace_weights: np.ndarray,
    accum_coef: np.ndarray,
    use_carryover: bool,
    res_scale: np.ndarray,
    res_accum: np.ndarray,
    n_layers: int,
    update_biases: bool,
    B0: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    Bi0: np.ndarray,
    Bi1: np.ndarray,
    Bi2: np.ndarray,
    TB0: np.ndarray,
    TB1: np.ndarray,
    TB2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_innate_b: bool,
    has_masks: bool,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    eff_out: int,
    steps_out: np.ndarray,
    write_steps: bool,
) -> bool:
    pending_cnt = 0
    for i in prange(n):
        sc = lr_scales[i] if has_lr_scales else np.float32(1.0)
        p = _apply_online_rl_slot_body(
            i, np.float32(rewards[i]), lr_coeff, sc, rb_ev, rb_de, active_k,
            trace_weights, accum_coef, use_carryover, res_scale, res_accum,
            n_layers, update_biases, B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2,
            nm0, nm1, rec_mask, has_innate_b, has_masks, rec_dim,
            live_h0, live_h1, eff_out, steps_out, write_steps,
        )
        pending_cnt += int(p)
    return pending_cnt > 0


@njit(nogil=True, fastmath=True, cache=True)
def _apply_online_rl_bias_layer_serial(
    n: int,
    steps: np.ndarray,
    B_arr: np.ndarray,
    Bi_arr: np.ndarray,
    TB_arr: np.ndarray,
    mask_arr: np.ndarray,
    has_innate_b: bool,
    has_mask: bool,
    is_out_layer: bool,
    rec_dim: int,
    c_lim: int,
) -> None:
    for i in range(n):
        st = steps[i]
        if st != np.float32(0.0):
            _update_bias_row_rl(
                i, np.float32(0.5) * st, B_arr, Bi_arr, TB_arr, mask_arr,
                has_innate_b, has_mask, is_out_layer, rec_dim, c_lim,
            )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _apply_online_rl_bias_layer_parallel(
    n: int,
    steps: np.ndarray,
    B_arr: np.ndarray,
    Bi_arr: np.ndarray,
    TB_arr: np.ndarray,
    mask_arr: np.ndarray,
    has_innate_b: bool,
    has_mask: bool,
    is_out_layer: bool,
    rec_dim: int,
    c_lim: int,
) -> None:
    for i in prange(n):
        st = steps[i]
        if st != np.float32(0.0):
            _update_bias_row_rl(
                i, np.float32(0.5) * st, B_arr, Bi_arr, TB_arr, mask_arr,
                has_innate_b, has_mask, is_out_layer, rec_dim, c_lim,
            )


@njit(nogil=True, fastmath=True, cache=True)
def _fused_rpe_abcd_rl_step_serial(
    n: int,
    energy: np.ndarray,
    max_energy: np.ndarray,
    mineral: np.ndarray,
    mineral_cap: np.ndarray,
    food_today: np.ndarray,
    surplus_food: np.ndarray,
    hit_rock: np.ndarray,
    disgust_pain: np.ndarray,
    drive_energy: np.ndarray,
    drive_pain: np.ndarray,
    drive_social: np.ndarray,
    has_drive_social: bool,
    plasticity_lr: np.ndarray,
    life_stage: np.ndarray,
    juv_mult: np.float32,
    eld_mult: np.float32,
    last_reward: np.ndarray,
    cumulative_reward: np.ndarray,
    tick_start_energy: np.ndarray,
    tick_start_mineral: np.ndarray,
    tick_start_food: np.ndarray,
    step_voluntary_e: np.ndarray,
    step_kin_bonus: np.ndarray,
    actions_batch: np.ndarray,
    energy_per_food: float,
    stoich_enabled: bool,
    learning_rate: float,
    abcd_enabled: bool,
    rl_enabled: bool,
    baldwin_plasticity: bool,
    mod_gain: np.float32,
    rpe_gain: np.float32,
    ring_ptr: int,
    m_eff_hist: np.ndarray,
    rb_ev: np.ndarray,
    rb_de: np.ndarray,
    trace_weights: np.ndarray,
    accum_coef: np.ndarray,
    use_carryover: bool,
    res_scale: np.ndarray,
    res_accum: np.ndarray,
    n_layers: int,
    update_biases: bool,
    B0: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    Bi0: np.ndarray,
    Bi1: np.ndarray,
    Bi2: np.ndarray,
    TB0: np.ndarray,
    TB1: np.ndarray,
    TB2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_innate_b: bool,
    has_masks: bool,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    eff_out: int,
    steps_out: np.ndarray,
    write_steps: bool,
) -> Tuple[float, bool]:
    """Fused Step-9 interoceptive RPE + ABCD M_eff recording + online RL (zero allocations!)."""
    do_lr = learning_rate > 0.0
    do_abcd_rec = abcd_enabled and ring_ptr > 0
    do_rl = do_lr and rl_enabled
    slot_t = ring_ptr - 1
    lr_coeff = np.float32(learning_rate * 0.18)
    somatic_gain = np.float32(4.5) if baldwin_plasticity else np.float32(1.0)
    m_clip = np.float32(ABCD_MEFF_CLIP)
    rew_sum = 0.0
    any_p = np.uint8(0)

    for i in range(n):
        me = float(max_energy[i])
        if me < 1.0:
            me = 1.0
        cur_f = float(food_today[i]) + float(surplus_food[i])
        stom_de = (cur_f - float(tick_start_food[i])) * energy_per_food
        de_raw = (float(energy[i]) - float(tick_start_energy[i])) + stom_de + float(step_voluntary_e[i])
        delta_e = np.float32(de_raw / me)
        if stoich_enabled:
            mm = float(mineral_cap[i])
            if mm < 0.1:
                mm = 0.1
            delta_m = np.float32((float(mineral[i]) - float(tick_start_mineral[i])) / mm)
        else:
            delta_m = np.float32(0.0)
        pain = (np.float32(0.08) if hit_rock[i] > 0 else np.float32(0.0)) + np.float32(disgust_pain[i])
        soc_mult = np.float32(drive_social[i]) if has_drive_social else np.float32(1.0)
        base_int = (
            np.float32(drive_energy[i]) * (delta_e + np.float32(0.35) * delta_m)
            - np.float32(drive_pain[i]) * pain
            + soc_mult * np.float32(step_kin_bonus[i])
        )
        last_reward[i] = base_int
        cumulative_reward[i] += base_int
        rew_sum += float(base_int)

        if do_abcd_rec:
            mv = mod_gain * actions_batch[i, OUT_NEUROMOD] + rpe_gain * _fast_tanh_f32(base_int)
            if mv < -m_clip:
                mv = -m_clip
            elif mv > m_clip:
                mv = m_clip
            m_eff_hist[i, slot_t] = mv
        if do_rl:
            stg = int(life_stage[i])
            st_m = juv_mult if stg == STAGE_JUVENILE else (eld_mult if stg == STAGE_ELDER else np.float32(1.0))
            p = _apply_online_rl_slot_body(
                i, base_int * np.float32(2.5), lr_coeff,
                np.float32(plasticity_lr[i]) * somatic_gain * st_m,
                rb_ev, rb_de, ring_ptr, trace_weights, accum_coef,
                use_carryover, res_scale, res_accum,
                n_layers, update_biases, B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2,
                nm0, nm1, rec_mask, has_innate_b, has_masks, rec_dim,
                live_h0, live_h1, eff_out, steps_out, write_steps,
            )
            any_p = any_p | p
    return (rew_sum / float(n) if n > 0 else 0.0), (any_p != np.uint8(0))


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _fused_rpe_abcd_rl_step_parallel(
    n: int,
    energy: np.ndarray,
    max_energy: np.ndarray,
    mineral: np.ndarray,
    mineral_cap: np.ndarray,
    food_today: np.ndarray,
    surplus_food: np.ndarray,
    hit_rock: np.ndarray,
    disgust_pain: np.ndarray,
    drive_energy: np.ndarray,
    drive_pain: np.ndarray,
    drive_social: np.ndarray,
    has_drive_social: bool,
    plasticity_lr: np.ndarray,
    life_stage: np.ndarray,
    juv_mult: np.float32,
    eld_mult: np.float32,
    last_reward: np.ndarray,
    cumulative_reward: np.ndarray,
    tick_start_energy: np.ndarray,
    tick_start_mineral: np.ndarray,
    tick_start_food: np.ndarray,
    step_voluntary_e: np.ndarray,
    step_kin_bonus: np.ndarray,
    actions_batch: np.ndarray,
    energy_per_food: float,
    stoich_enabled: bool,
    learning_rate: float,
    abcd_enabled: bool,
    rl_enabled: bool,
    baldwin_plasticity: bool,
    mod_gain: np.float32,
    rpe_gain: np.float32,
    ring_ptr: int,
    m_eff_hist: np.ndarray,
    rb_ev: np.ndarray,
    rb_de: np.ndarray,
    trace_weights: np.ndarray,
    accum_coef: np.ndarray,
    use_carryover: bool,
    res_scale: np.ndarray,
    res_accum: np.ndarray,
    n_layers: int,
    update_biases: bool,
    B0: np.ndarray,
    B1: np.ndarray,
    B2: np.ndarray,
    Bi0: np.ndarray,
    Bi1: np.ndarray,
    Bi2: np.ndarray,
    TB0: np.ndarray,
    TB1: np.ndarray,
    TB2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    rec_mask: np.ndarray,
    has_innate_b: bool,
    has_masks: bool,
    rec_dim: int,
    live_h0: int,
    live_h1: int,
    eff_out: int,
    steps_out: np.ndarray,
    write_steps: bool,
) -> Tuple[float, bool]:
    """Parallel fused Step-9 interoceptive RPE + ABCD M_eff recording + online RL (zero allocations!)."""
    do_lr = learning_rate > 0.0
    do_abcd_rec = abcd_enabled and ring_ptr > 0
    do_rl = do_lr and rl_enabled
    slot_t = ring_ptr - 1
    lr_coeff = np.float32(learning_rate * 0.18)
    somatic_gain = np.float32(4.5) if baldwin_plasticity else np.float32(1.0)
    m_clip = np.float32(ABCD_MEFF_CLIP)
    pending_cnt = 0

    for i in prange(n):
        me = float(max_energy[i])
        if me < 1.0:
            me = 1.0
        cur_f = float(food_today[i]) + float(surplus_food[i])
        stom_de = (cur_f - float(tick_start_food[i])) * energy_per_food
        de_raw = (float(energy[i]) - float(tick_start_energy[i])) + stom_de + float(step_voluntary_e[i])
        delta_e = np.float32(de_raw / me)
        if stoich_enabled:
            mm = float(mineral_cap[i])
            if mm < 0.1:
                mm = 0.1
            delta_m = np.float32((float(mineral[i]) - float(tick_start_mineral[i])) / mm)
        else:
            delta_m = np.float32(0.0)
        pain = (np.float32(0.08) if hit_rock[i] > 0 else np.float32(0.0)) + np.float32(disgust_pain[i])
        soc_mult = np.float32(drive_social[i]) if has_drive_social else np.float32(1.0)
        base_int = (
            np.float32(drive_energy[i]) * (delta_e + np.float32(0.35) * delta_m)
            - np.float32(drive_pain[i]) * pain
            + soc_mult * np.float32(step_kin_bonus[i])
        )
        last_reward[i] = base_int
        cumulative_reward[i] += base_int

        if do_abcd_rec:
            mv = mod_gain * actions_batch[i, OUT_NEUROMOD] + rpe_gain * _fast_tanh_f32(base_int)
            if mv < -m_clip:
                mv = -m_clip
            elif mv > m_clip:
                mv = m_clip
            m_eff_hist[i, slot_t] = mv
        if do_rl:
            stg = int(life_stage[i])
            st_m = juv_mult if stg == STAGE_JUVENILE else (eld_mult if stg == STAGE_ELDER else np.float32(1.0))
            p = _apply_online_rl_slot_body(
                i, base_int * np.float32(2.5), lr_coeff,
                np.float32(plasticity_lr[i]) * somatic_gain * st_m,
                rb_ev, rb_de, ring_ptr, trace_weights, accum_coef,
                use_carryover, res_scale, res_accum,
                n_layers, update_biases, B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2,
                nm0, nm1, rec_mask, has_innate_b, has_masks, rec_dim,
                live_h0, live_h1, eff_out, steps_out, write_steps,
            )
            pending_cnt += int(p)

    # Deterministic thread-order-invariant reduction over last_reward[0..n-1]
    rew_sum = 0.0
    for i in range(n):
        rew_sum += float(last_reward[i])
    return (rew_sum / float(n) if n > 0 else 0.0), (pending_cnt > 0)


@njit(nogil=True, fastmath=True, cache=True)
def _fill_abcd_stage_mults_numba(
    n: int,
    life_stage: np.ndarray,
    plasticity_lr: np.ndarray,
    juv_mult: np.float32,
    eld_mult: np.float32,
    lr_scale_ratio: np.float32,
    out_buf: np.ndarray,
) -> None:
    for i in range(n):
        stg = int(life_stage[i])
        sm = juv_mult if stg == STAGE_JUVENILE else (eld_mult if stg == STAGE_ELDER else np.float32(1.0))
        out_buf[i] = sm * lr_scale_ratio * np.float32(plasticity_lr[i])


@njit(nogil=True, cache=True)
def _social_imitation_phase1_energy_serial(
    n: int,
    energy: np.ndarray,
    imitate_propensity: np.ndarray,
    copy_bias: np.ndarray,
    is_torpor: np.ndarray,
    life_stage: np.ndarray,
    min_p_idxs: np.ndarray,
    min_p_dists: np.ndarray,
    base_lr: float,
    stride: float,
    cost_coeff: float,
    elder_prestige_mult: float,
    juvenile_social_mult: float,
    out_stu: np.ndarray,
    out_demo: np.ndarray,
    out_eff_lr: np.ndarray,
) -> Tuple[float, int]:
    """
    Phase 1 of social imitation: STRICT IEEE float64 (fastmath=False) learner filtering &
    exact Neumaier-compensated metabolic energy deduction!
    """
    tot_diss = 0.0
    comp_diss = 0.0
    m = 0
    for i in range(n):
        g_im = float(imitate_propensity[i])
        if g_im <= 0.15 or is_torpor[i]:
            continue
        old_e = float(energy[i])
        if old_e <= 20.0:
            continue
        di = int(min_p_idxs[i])
        if di < 0 or di >= n or di == i or float(min_p_dists[i]) >= 140.0:
            continue
        if is_torpor[di] or float(energy[di]) < 35.0:
            continue
        stage_s = int(life_stage[i])
        stage_d = int(life_stage[di])
        if stage_d < stage_s and float(copy_bias[i]) > 0.55:
            continue
        cost = cost_coeff * g_im * stride
        ded = cost if cost < old_e else old_e
        new_e = old_e - ded
        energy[i] = new_e
        actual = old_e - float(energy[i])
        if actual > 0.0:
            t_d = tot_diss + actual
            if abs(tot_diss) >= abs(actual):
                comp_diss += (tot_diss - t_d) + actual
            else:
                comp_diss += (actual - t_d) + tot_diss
            tot_diss = t_d
        prestige = elder_prestige_mult if stage_d == STAGE_ELDER else 1.0
        stage_mult = juvenile_social_mult if stage_s == STAGE_JUVENILE else (
            0.50 if stage_s == STAGE_ELDER else 1.0
        )
        out_stu[m] = np.int32(i)
        out_demo[m] = np.int32(di)
        out_eff_lr[m] = np.float32(base_lr * 0.35 * g_im * stage_mult * prestige)
        m += 1
    return tot_diss + comp_diss, m


@njit(nogil=True, fastmath=True)
def _social_imitation_phase2_slot(
    k: int,
    stu_slots: np.ndarray,
    demo_slots: np.ndarray,
    eff_lrs: np.ndarray,
    demo_actions: np.ndarray,
    demo_indexed_by_k: bool,
    h_hist: np.ndarray,
    y_hist: np.ndarray,
    last_k: int,
    w_out_all: np.ndarray,
    w_base_all: np.ndarray,
    b_out_all: np.ndarray,
    b_base_all: np.ndarray,
    cm_all: np.ndarray,
    has_innate: bool,
    has_cm: bool,
    r_lim: int,
    ch_arr: np.ndarray,
    compute_l2: bool,
    out_l2: np.ndarray,
) -> None:
    slot = int(stu_slots[k])
    lr = eff_lrs[k]
    if lr <= np.float32(0.0) or slot < 0:
        if compute_l2:
            out_l2[k] = 0.0
        return
    demo_row_idx = np.int64(k) if demo_indexed_by_k else np.int64(demo_slots[k])
    h_row = h_hist[slot, last_k]
    y_row = y_hist[slot, last_k]
    d_row = demo_actions[demo_row_idx]
    w_mat = w_out_all[slot]
    b_vec = b_out_all[slot]

    cap = np.float32(ABCD_DW_CAP)
    inv_cap_sq = np.float32(1.0 / (ABCD_DW_CAP * ABCD_DW_CAP))
    w_min = np.float32(-3.5)
    w_max = np.float32(3.5)
    b_cap = np.float32(1.5)
    inv_b_cap_sq = np.float32(1.0 / 2.25)
    b_min = np.float32(-2.5)
    b_max = np.float32(2.5)
    half_lr = np.float32(0.5) * lr
    n_ch = len(ch_arr)
    l2_sum = 0.0

    for ci in range(n_ch):
        ch = int(ch_arr[ci])
        y_own = y_row[ch]
        sech2 = np.float32(1.0) - y_own * y_own
        if sech2 < np.float32(0.15):
            sech2 = np.float32(0.15)
        grad_q = (np.float32(d_row[ch]) - y_own) * sech2
        lr_g = lr * grad_q

        col_sq = 0.0
        for p in range(r_lim):
            if has_cm and cm_all[slot, p, ch] == 0:
                w_mat[p, ch] = np.float32(0.0)
                continue
            wb = w_base_all[slot, p, ch] if has_innate else np.float32(0.0)
            w_old = w_mat[p, ch]
            dw = w_old - wb
            guard = np.float32(1.0) - (dw * dw) * inv_cap_sq
            if guard < np.float32(0.0):
                guard = np.float32(0.0)
            dw_new = dw + (lr_g * guard) * h_row[p]
            if dw_new < -cap:
                dw_new = -cap
            elif dw_new > cap:
                dw_new = cap
            w_new = wb + dw_new
            if w_new < w_min:
                w_new = w_min
            elif w_new > w_max:
                w_new = w_max
            w_mat[p, ch] = w_new
            if compute_l2:
                diff = float(w_new - w_old)
                col_sq += diff * diff
        if compute_l2:
            l2_sum += math.sqrt(col_sq)

        bb = b_base_all[slot, ch] if has_innate else np.float32(0.0)
        db = b_vec[ch] - bb
        b_guard = np.float32(1.0) - (db * db) * inv_b_cap_sq
        if b_guard < np.float32(0.0):
            b_guard = np.float32(0.0)
        db_new = db + half_lr * b_guard * grad_q
        if db_new < -b_cap:
            db_new = -b_cap
        elif db_new > b_cap:
            db_new = b_cap
        be = bb + db_new
        if be < b_min:
            be = b_min
        elif be > b_max:
            be = b_max
        b_vec[ch] = be

    if compute_l2:
        out_l2[k] = l2_sum


@njit(nogil=True, fastmath=True, cache=True)
def _social_imitation_phase2_weights_serial(
    m: int,
    stu_slots: np.ndarray,
    demo_slots: np.ndarray,
    eff_lrs: np.ndarray,
    demo_actions: np.ndarray,
    demo_indexed_by_k: bool,
    h_hist: np.ndarray,
    y_hist: np.ndarray,
    last_k: int,
    w_out_all: np.ndarray,
    w_base_all: np.ndarray,
    b_out_all: np.ndarray,
    b_base_all: np.ndarray,
    cm_all: np.ndarray,
    has_innate: bool,
    has_cm: bool,
    r_lim: int,
    ch_arr: np.ndarray,
    compute_l2: bool,
    out_l2: np.ndarray,
) -> None:
    for k in range(m):
        _social_imitation_phase2_slot(
            k, stu_slots, demo_slots, eff_lrs, demo_actions, demo_indexed_by_k,
            h_hist, y_hist, last_k, w_out_all, w_base_all, b_out_all, b_base_all,
            cm_all, has_innate, has_cm, r_lim, ch_arr, compute_l2, out_l2,
        )


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _social_imitation_phase2_weights_parallel(
    m: int,
    stu_slots: np.ndarray,
    demo_slots: np.ndarray,
    eff_lrs: np.ndarray,
    demo_actions: np.ndarray,
    demo_indexed_by_k: bool,
    h_hist: np.ndarray,
    y_hist: np.ndarray,
    last_k: int,
    w_out_all: np.ndarray,
    w_base_all: np.ndarray,
    b_out_all: np.ndarray,
    b_base_all: np.ndarray,
    cm_all: np.ndarray,
    has_innate: bool,
    has_cm: bool,
    r_lim: int,
    ch_arr: np.ndarray,
    compute_l2: bool,
    out_l2: np.ndarray,
) -> None:
    for k in prange(m):
        _social_imitation_phase2_slot(
            k, stu_slots, demo_slots, eff_lrs, demo_actions, demo_indexed_by_k,
            h_hist, y_hist, last_k, w_out_all, w_base_all, b_out_all, b_base_all,
            cm_all, has_innate, has_cm, r_lim, ch_arr, compute_l2, out_l2,
        )


def step_social_imitation_numba(
    n: int,
    energy: np.ndarray,
    imitate_propensity: np.ndarray,
    copy_bias: np.ndarray,
    is_torpor: np.ndarray,
    life_stage: np.ndarray,
    actions_batch: np.ndarray,
    min_p_idxs: np.ndarray,
    min_p_dists: np.ndarray,
    h_hist: np.ndarray,
    y_hist: np.ndarray,
    last_k: int,
    w_out_all: np.ndarray,
    w_base_all: np.ndarray,
    b_out_all: np.ndarray,
    b_base_all: np.ndarray,
    cm_all: np.ndarray,
    has_innate: bool,
    has_cm: bool,
    r_lim: int,
    base_lr: float,
    stride: float,
    cost_coeff: float,
    elder_prestige_mult: float,
    juvenile_social_mult: float,
    stu_buf: np.ndarray,
    demo_buf: np.ndarray,
    eff_lr_buf: np.ndarray,
) -> Tuple[float, int]:
    """Compiled zero-copy two-phase social imitation (strict f64 energy Phase 1 + in-place f32 weights Phase 2)."""
    if n <= 0:
        return 0.0, 0
    total_diss, m = _social_imitation_phase1_energy_serial(
        n, energy, imitate_propensity, copy_bias, is_torpor, life_stage,
        min_p_idxs, min_p_dists, float(base_lr), float(stride), float(cost_coeff),
        float(elder_prestige_mult), float(juvenile_social_mult),
        stu_buf, demo_buf, eff_lr_buf,
    )
    if m > 0 and last_k >= 0 and w_out_all.shape[0] >= n:
        r_eff = min(int(r_lim), int(w_out_all.shape[1]))
        if m >= _PARALLEL_N_THRESHOLD:
            _social_imitation_phase2_weights_parallel(
                m, stu_buf, demo_buf, eff_lr_buf, actions_batch, False,
                h_hist, y_hist, last_k, w_out_all, w_base_all, b_out_all, b_base_all,
                cm_all, has_innate, has_cm, r_eff, _OBSERVABLE_IMITATION_CH_ARR, False, _EMPTY_F64_1D,
            )
        else:
            _social_imitation_phase2_weights_serial(
                m, stu_buf, demo_buf, eff_lr_buf, actions_batch, False,
                h_hist, y_hist, last_k, w_out_all, w_base_all, b_out_all, b_base_all,
                cm_all, has_innate, has_cm, r_eff, _OBSERVABLE_IMITATION_CH_ARR, False, _EMPTY_F64_1D,
            )
    return float(total_diss), int(m)


@njit(nogil=True, fastmath=True, cache=True)
def _newman_bipartition_csr_numba(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    vals: np.ndarray,
    deg: np.ndarray,
    subset_indices: np.ndarray,
    in_sub_pos: np.ndarray,
    total_2m: np.float32,
) -> Tuple[np.ndarray, np.float32]:
    """
    Sparse CSR Newman (2006) spectral bipartition on a vertex subset using shifted power iteration
    (B_g + beta*I strictly PSD -> guaranteed leading POSITIVE eigenvalue) + 1-pass Kernighan-Lin refinement.
    """
    m_sub = len(subset_indices)
    signs = np.ones(m_sub, dtype=np.int8)
    if m_sub < 2 or total_2m <= np.float32(1e-8):
        return signs, np.float32(0.0)

    inv_2m = np.float32(1.0) / total_2m
    d_sub = np.empty(m_sub, dtype=np.float32)
    k_sub_sum = np.float32(0.0)
    for i in range(m_sub):
        gi = subset_indices[i]
        in_sub_pos[gi] = i
        di = deg[gi]
        d_sub[i] = di
        k_sub_sum += di

    b_row_sum = np.empty(m_sub, dtype=np.float32)
    beta = np.float32(0.0)
    k_sub_inv = k_sub_sum * inv_2m
    for i in range(m_sub):
        gi = subset_indices[i]
        row_a = np.float32(0.0)
        for e in range(row_ptr[gi], row_ptr[gi + 1]):
            if in_sub_pos[col_idx[e]] >= 0:
                row_a += vals[e]
        dk = d_sub[i] * k_sub_inv
        br = row_a - dk
        b_row_sum[i] = br
        gb = row_a + dk + abs(br)
        if gb > beta:
            beta = gb
    beta += np.float32(1e-4)

    vec = np.empty(m_sub, dtype=np.float32)
    mean_v = np.float32(0.0)
    for i in range(m_sub):
        val = np.float32(math.sin(1.6180339887 * (i + 1) + 0.37))
        vec[i] = val
        mean_v += val
    mean_v /= np.float32(m_sub)
    norm2 = np.float32(0.0)
    for i in range(m_sub):
        vi = vec[i] - mean_v
        vec[i] = vi
        norm2 += vi * vi
    if norm2 <= np.float32(1e-12):
        for i in range(m_sub):
            in_sub_pos[subset_indices[i]] = -1
        return signs, np.float32(0.0)
    inv_n = np.float32(1.0 / math.sqrt(float(norm2)))
    for i in range(m_sub):
        vec[i] *= inv_n

    w_vec = np.empty(m_sub, dtype=np.float32)
    for _it in range(14):
        kv = np.float32(0.0)
        for i in range(m_sub):
            kv += d_sub[i] * vec[i]
        kv_scaled = kv * inv_2m
        n2 = np.float32(0.0)
        for i in range(m_sub):
            gi = subset_indices[i]
            acc = (beta - b_row_sum[i]) * vec[i] - d_sub[i] * kv_scaled
            for e in range(row_ptr[gi], row_ptr[gi + 1]):
                lj = in_sub_pos[col_idx[e]]
                if lj >= 0:
                    acc += vals[e] * vec[lj]
            w_vec[i] = acc
            n2 += acc * acc
        if n2 <= np.float32(1e-18):
            break
        inv_w = np.float32(1.0 / math.sqrt(float(n2)))
        for i in range(m_sub):
            vec[i] = w_vec[i] * inv_w

    cand = np.empty(m_sub, dtype=np.int8)
    n_pos = 0
    for i in range(m_sub):
        if vec[i] >= np.float32(0.0):
            cand[i] = 1
            n_pos += 1
        else:
            cand[i] = -1

    best_dq = np.float32(0.0)
    if 0 < n_pos < m_sub:
        ks = np.float32(0.0)
        for i in range(m_sub):
            ks += d_sub[i] * np.float32(cand[i])
        for i in range(m_sub):
            gi = subset_indices[i]
            si = np.float32(cand[i])
            dot_a = np.float32(0.0)
            for e in range(row_ptr[gi], row_ptr[gi + 1]):
                lj = in_sub_pos[col_idx[e]]
                if lj >= 0 and lj != i:
                    dot_a += vals[e] * np.float32(cand[lj])
            ks_excl = ks - d_sub[i] * si
            gain = np.float32(-4.0) * si * (dot_a - d_sub[i] * ks_excl * inv_2m)
            if gain > np.float32(1e-6):
                cand[i] = -cand[i]
                ks -= np.float32(2.0) * d_sub[i] * si

        s_a_s = np.float32(0.0)
        ks_tot = np.float32(0.0)
        diag_corr = np.float32(0.0)
        for i in range(m_sub):
            gi = subset_indices[i]
            si = np.float32(cand[i])
            ks_tot += d_sub[i] * si
            diag_corr += b_row_sum[i]
            row_dot = np.float32(0.0)
            for e in range(row_ptr[gi], row_ptr[gi + 1]):
                lj = in_sub_pos[col_idx[e]]
                if lj >= 0:
                    row_dot += vals[e] * np.float32(cand[lj])
            s_a_s += si * row_dot
        dq = (s_a_s - (ks_tot * ks_tot) * inv_2m - diag_corr) * (np.float32(0.5) * inv_2m)
        if dq > np.float32(0.0):
            best_dq = dq
            for i in range(m_sub):
                signs[i] = cand[i]

    for i in range(m_sub):
        in_sub_pos[subset_indices[i]] = -1
    return signs, best_dq


@njit(nogil=True, fastmath=True, cache=True)
def _spectral_modularity_q_csr_numba(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    vals: np.ndarray,
    deg: np.ndarray,
    total_2m: np.float32,
    v_count: int,
) -> float:
    """2-level hierarchical Newman (2006) spectral modularity Q directly on sparse CSR graph."""
    if v_count < 4 or total_2m <= np.float32(1e-8):
        return 0.0

    in_sub_pos = np.full(v_count, -1, dtype=np.int32)
    all_idx = np.arange(v_count, dtype=np.int32)
    s0, dq0 = _newman_bipartition_csr_numba(row_ptr, col_idx, vals, deg, all_idx, in_sub_pos, total_2m)
    if dq0 <= np.float32(1e-5):
        return 0.0

    q_total = float(dq0)
    for target_sign in (1, -1):
        cnt = 0
        for i in range(v_count):
            if s0[i] == target_sign:
                cnt += 1
        if cnt >= 4:
            sub = np.empty(cnt, dtype=np.int32)
            pos = 0
            for i in range(v_count):
                if s0[i] == target_sign:
                    sub[pos] = i
                    pos += 1
            _, dq_sub = _newman_bipartition_csr_numba(row_ptr, col_idx, vals, deg, sub, in_sub_pos, total_2m)
            if dq_sub > np.float32(1e-5):
                q_total += float(dq_sub)

    if q_total > 1.0:
        q_total = 1.0
    elif q_total < -0.5:
        q_total = -0.5
    return q_total


@njit(nogil=True, fastmath=True, cache=True)
def _spectral_modularity_q_numba(adj: np.ndarray) -> float:
    """Convert dense symmetric nonnegative adjacency to CSR and evaluate Newman modularity Q."""
    v_count = adj.shape[0]
    if v_count < 4:
        return 0.0
    row_ptr = np.zeros(v_count + 1, dtype=np.int32)
    deg = np.zeros(v_count, dtype=np.float32)
    total_2m = np.float32(0.0)
    nnz = 0
    for i in range(v_count):
        s = np.float32(0.0)
        for j in range(v_count):
            v = np.float32(adj[i, j])
            if v > np.float32(1e-7):
                s += v
                nnz += 1
        deg[i] = s
        total_2m += s
        row_ptr[i + 1] = nnz
    if nnz == 0 or total_2m <= np.float32(1e-8):
        return 0.0
    col_idx = np.empty(nnz, dtype=np.int32)
    vals = np.empty(nnz, dtype=np.float32)
    pos = 0
    for i in range(v_count):
        for j in range(v_count):
            v = np.float32(adj[i, j])
            if v > np.float32(1e-7):
                col_idx[pos] = j
                vals[pos] = v
                pos += 1
    return _spectral_modularity_q_csr_numba(row_ptr, col_idx, vals, deg, total_2m, v_count)


@njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _batch_modularity_q_d2_slots_parallel(
    slots: np.ndarray,
    W0: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    nm0: np.ndarray,
    nm1: np.ndarray,
    out_q: np.ndarray,
) -> None:
    """
    Parallel CSR spectral modularity Q directly over indexed pool slots (zero np.stack copy!).
    Skips zero/dormant entries and runs across CPU cores (< 1 ms for 64-blob sample!).
    """
    m = len(slots)
    in_d = W0.shape[1]
    h0_d = W0.shape[2]
    h1_d = W1.shape[2]
    out_d = W2.shape[2]
    eps = np.float32(1e-6)

    for k in prange(m):
        b = int(slots[k])
        in_map = np.full(in_d, -1, dtype=np.int32)
        h0_map = np.full(h0_d, -1, dtype=np.int32)
        h1_map = np.full(h1_d, -1, dtype=np.int32)
        out_map = np.full(out_d, -1, dtype=np.int32)

        v_cnt = 0
        for p in range(in_d):
            has_e = False
            for q in range(h0_d):
                if nm0[b, q] > np.float32(0.5) and abs(W0[b, p, q]) > eps:
                    has_e = True
                    break
            if has_e:
                in_map[p] = v_cnt
                v_cnt += 1
        for q in range(h0_d):
            if nm0[b, q] > np.float32(0.5):
                h0_map[q] = v_cnt
                v_cnt += 1
        for q in range(h1_d):
            if nm1[b, q] > np.float32(0.5):
                h1_map[q] = v_cnt
                v_cnt += 1
        for q in range(out_d):
            has_e = False
            for p in range(h1_d):
                if nm1[b, p] > np.float32(0.5) and abs(W2[b, p, q]) > eps:
                    has_e = True
                    break
            if has_e:
                out_map[q] = v_cnt
                v_cnt += 1

        if v_cnt < 4:
            out_q[k] = 0.0
            continue

        counts = np.zeros(v_cnt, dtype=np.int32)
        for p in range(in_d):
            up = in_map[p]
            if up >= 0:
                for q in range(h0_d):
                    vq = h0_map[q]
                    if vq >= 0 and abs(W0[b, p, q]) > eps:
                        counts[up] += 1
                        counts[vq] += 1
        for p in range(h0_d):
            up = h0_map[p]
            if up >= 0:
                for q in range(h1_d):
                    vq = h1_map[q]
                    if vq >= 0 and abs(W1[b, p, q]) > eps:
                        counts[up] += 1
                        counts[vq] += 1
        for p in range(h1_d):
            up = h1_map[p]
            if up >= 0:
                for q in range(out_d):
                    vq = out_map[q]
                    if vq >= 0 and abs(W2[b, p, q]) > eps:
                        counts[up] += 1
                        counts[vq] += 1

        row_ptr = np.zeros(v_cnt + 1, dtype=np.int32)
        nnz = 0
        for v in range(v_cnt):
            nnz += counts[v]
            row_ptr[v + 1] = nnz
        if nnz == 0:
            out_q[k] = 0.0
            continue

        col_idx = np.empty(nnz, dtype=np.int32)
        vals = np.empty(nnz, dtype=np.float32)
        cur = row_ptr[:-1].copy()
        deg = np.zeros(v_cnt, dtype=np.float32)
        total_2m = np.float32(0.0)

        for p in range(in_d):
            up = in_map[p]
            if up >= 0:
                for q in range(h0_d):
                    vq = h0_map[q]
                    if vq >= 0:
                        w = abs(W0[b, p, q])
                        if w > eps:
                            c_u = cur[up]
                            col_idx[c_u] = vq
                            vals[c_u] = w
                            cur[up] = c_u + 1
                            c_v = cur[vq]
                            col_idx[c_v] = up
                            vals[c_v] = w
                            cur[vq] = c_v + 1
                            deg[up] += w
                            deg[vq] += w
                            total_2m += np.float32(2.0) * w

        for p in range(h0_d):
            up = h0_map[p]
            if up >= 0:
                for q in range(h1_d):
                    vq = h1_map[q]
                    if vq >= 0:
                        w = abs(W1[b, p, q])
                        if w > eps:
                            c_u = cur[up]
                            col_idx[c_u] = vq
                            vals[c_u] = w
                            cur[up] = c_u + 1
                            c_v = cur[vq]
                            col_idx[c_v] = up
                            vals[c_v] = w
                            cur[vq] = c_v + 1
                            deg[up] += w
                            deg[vq] += w
                            total_2m += np.float32(2.0) * w

        for p in range(h1_d):
            up = h1_map[p]
            if up >= 0:
                for q in range(out_d):
                    vq = out_map[q]
                    if vq >= 0:
                        w = abs(W2[b, p, q])
                        if w > eps:
                            c_u = cur[up]
                            col_idx[c_u] = vq
                            vals[c_u] = w
                            cur[up] = c_u + 1
                            c_v = cur[vq]
                            col_idx[c_v] = up
                            vals[c_v] = w
                            cur[vq] = c_v + 1
                            deg[up] += w
                            deg[vq] += w
                            total_2m += np.float32(2.0) * w

        out_q[k] = _spectral_modularity_q_csr_numba(row_ptr, col_idx, vals, deg, total_2m, v_cnt)


@njit(nogil=True, cache=True)
def _hungarian_lsa_numba(cost: np.ndarray) -> np.ndarray:
    """Exact O(H^3) Hungarian linear sum assignment solver for square float64 cost matrices."""
    n = cost.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)
    c_min = cost.min()
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int32)
    way = np.zeros(n + 1, dtype=np.int32)
    inf = 1e18

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=np.bool_)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = (cost[i0 - 1, j - 1] - c_min) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    perm = np.empty(n, dtype=np.int32)
    for j in range(1, n + 1):
        perm[p[j] - 1] = j - 1
    return perm


@njit(nogil=True, cache=True)
def _greedy_signed_match_numba(
    raw_sim: np.ndarray, is_tanh: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast O(H^2) greedy bilateral matching fallback for wide hidden layers (H > 256)."""
    h = raw_sim.shape[0]
    perm = np.empty(h, dtype=np.int32)
    signs = np.ones(h, dtype=np.float32)
    used = np.zeros(h, dtype=np.bool_)
    for j in range(h):
        best_k = 0
        best_score = -1e30
        best_val = np.float32(0.0)
        for k in range(h):
            if not used[k]:
                val = raw_sim[j, k]
                score = abs(float(val)) if is_tanh else float(val)
                if score > best_score:
                    best_score = score
                    best_k = k
                    best_val = val
        used[best_k] = True
        perm[j] = best_k
        if is_tanh and best_val < np.float32(0.0):
            signs[j] = np.float32(-1.0)
    return perm, signs


def _align_partner_layers(
    base_w: List[np.ndarray],
    base_b: List[np.ndarray],
    pw_aligned: List[np.ndarray],
    pb_aligned: List[np.ndarray],
    is_tanh: bool,
    base_node_masks: Optional[List[np.ndarray]] = None,
    partner_node_masks: Optional[List[np.ndarray]] = None,
    partner_conn_masks: Optional[List[np.ndarray]] = None,
) -> None:
    """
    Align partner hidden neurons to parent basis via signed bilateral Git Re-Basin matching.
    When sparse `node_masks` are present, performs Active-Only Hungarian LSA alignment so
    dormant supernet slots never corrupt active functional modules.
    """
    num_layers = len(base_w)
    if num_layers <= 1:
        return
    max_h = max(pb_aligned[lay].shape[0] for lay in range(num_layers - 1))
    num_sweeps = 2 if (num_layers > 2 and max_h <= 256) else 1
    eps_norm = np.float32(1e-8)

    for _sweep in range(num_sweeps):
        for lay in range(num_layers - 1):
            h = pb_aligned[lay].shape[0]
            mask_a = base_node_masks[lay] if (base_node_masks is not None and lay < len(base_node_masks)) else None
            mask_b = partner_node_masks[lay] if (partner_node_masks is not None and lay < len(partner_node_masks)) else None

            is_sparse_layer = (
                mask_a is not None
                and mask_b is not None
                and (not bool(np.all(mask_a > 0.5)) or not bool(np.all(mask_b > 0.5)))
            )

            if not is_sparse_layer:
                # Exact dense bilateral matching (preserves <1e-5 permutation invariance)
                in_a = np.vstack([base_w[lay], base_b[lay][None, :]])
                in_b = np.vstack([pw_aligned[lay], pb_aligned[lay][None, :]])
                in_na = np.linalg.norm(in_a, axis=0, keepdims=True) + eps_norm
                in_nb = np.linalg.norm(in_b, axis=0, keepdims=True) + eps_norm

                out_a = base_w[lay + 1].T
                out_b = pw_aligned[lay + 1].T
                out_na = np.linalg.norm(out_a, axis=0, keepdims=True) + eps_norm
                out_nb = np.linalg.norm(out_b, axis=0, keepdims=True) + eps_norm

                raw_sim = (
                    np.float32(0.5) * ((in_a / in_na).T @ (in_b / in_nb))
                    + np.float32(0.5) * ((out_a / out_na).T @ (out_b / out_nb))
                )

                if h <= 256:
                    cost = (-np.abs(raw_sim) if is_tanh else -raw_sim).astype(np.float64)
                    if _scipy_linear_sum_assignment is not None:
                        _, col_ind = _scipy_linear_sum_assignment(cost)
                        perm = col_ind.astype(np.int32, copy=False)
                    else:
                        perm = _hungarian_lsa_numba(cost)
                    if is_tanh:
                        signs = np.where(
                            raw_sim[np.arange(h), perm] >= _F32_ZERO,
                            _F32_ONE,
                            np.float32(-1.0),
                        )
                    else:
                        signs = np.ones((h,), dtype=np.float32)
                else:
                    perm, signs = _greedy_signed_match_numba(
                        raw_sim.astype(np.float32, copy=False), is_tanh
                    )
            else:
                # Active-Only Hungarian LSA Alignment on active hidden subspace
                act_a = np.flatnonzero(mask_a > 0.5)
                act_b = np.flatnonzero(mask_b > 0.5)
                na = len(act_a)
                nb = len(act_b)
                m = max(na, nb)
                if m == 0:
                    continue

                if na > 0 and nb > 0:
                    in_a = np.vstack([base_w[lay][:, act_a], base_b[lay][act_a][None, :]])
                    in_b = np.vstack([pw_aligned[lay][:, act_b], pb_aligned[lay][act_b][None, :]])
                    in_na = np.linalg.norm(in_a, axis=0, keepdims=True) + eps_norm
                    in_nb = np.linalg.norm(in_b, axis=0, keepdims=True) + eps_norm

                    out_a = base_w[lay + 1][act_a, :].T
                    out_b = pw_aligned[lay + 1][act_b, :].T
                    out_na = np.linalg.norm(out_a, axis=0, keepdims=True) + eps_norm
                    out_nb = np.linalg.norm(out_b, axis=0, keepdims=True) + eps_norm

                    raw_sim_sub = (
                        np.float32(0.5) * ((in_a / in_na).T @ (in_b / in_nb))
                        + np.float32(0.5) * ((out_a / out_na).T @ (out_b / out_nb))
                    )
                else:
                    raw_sim_sub = np.zeros((na, nb), dtype=np.float32)

                if m <= 256:
                    cost = np.ones((m, m), dtype=np.float64)
                    if na > 0 and nb > 0:
                        cost[:na, :nb] = (-np.abs(raw_sim_sub) if is_tanh else -raw_sim_sub).astype(np.float64)
                    sub_perm = _hungarian_lsa_numba(cost)
                else:
                    padded_sim = np.full((m, m), np.float32(-1.0), dtype=np.float32)
                    if na > 0 and nb > 0:
                        padded_sim[:na, :nb] = raw_sim_sub
                    sub_perm, _ = _greedy_signed_match_numba(padded_sim, is_tanh)

                # Construct full bijective slot permutation perm[target_slot] = source_partner_slot
                perm = np.full(h, -1, dtype=np.int32)
                signs = np.ones(h, dtype=np.float32)
                used_b = np.zeros(h, dtype=np.bool_)

                # 1. Assign matched active partner slots to parent A's active slots
                for ia in range(na):
                    jb = int(sub_perm[ia])
                    if jb < nb:
                        slot_a = int(act_a[ia])
                        slot_b = int(act_b[jb])
                        perm[slot_a] = slot_b
                        used_b[slot_b] = True
                        if is_tanh and raw_sim_sub[ia, jb] < _F32_ZERO:
                            signs[slot_a] = np.float32(-1.0)

                # 2. Place any surplus active partner slots into dormant slots of A
                dormant_a = [int(idx) for idx in range(h) if perm[idx] < 0 and mask_a[idx] <= 0.5]
                surplus_b = [int(act_b[jb]) for jb in range(nb) if not used_b[int(act_b[jb])]]
                d_ptr = 0
                for sb in surplus_b:
                    if d_ptr < len(dormant_a):
                        target = dormant_a[d_ptr]
                        d_ptr += 1
                    else:
                        # Fallback to any remaining unassigned slot
                        target = int(np.flatnonzero(perm < 0)[0])
                    perm[target] = sb
                    used_b[sb] = True

                # 3. Fill all remaining unassigned target slots with unused dormant partner slots
                rem_targets = np.flatnonzero(perm < 0)
                rem_sources = np.flatnonzero(~used_b)
                for tgt, src in zip(rem_targets, rem_sources, strict=True):
                    perm[int(tgt)] = int(src)

            pw_aligned[lay] = pw_aligned[lay][:, perm] * signs[None, :]
            pb_aligned[lay] = pb_aligned[lay][perm] * signs
            pw_aligned[lay + 1] = pw_aligned[lay + 1][perm, :] * signs[:, None]
            if partner_node_masks is not None and lay < len(partner_node_masks):
                partner_node_masks[lay] = partner_node_masks[lay][perm].copy()
            if partner_conn_masks is not None:
                if lay < len(partner_conn_masks):
                    partner_conn_masks[lay] = partner_conn_masks[lay][:, perm].copy()
                if lay + 1 < len(partner_conn_masks):
                    partner_conn_masks[lay + 1] = partner_conn_masks[lay + 1][perm, :].copy()


def _apply_baldwin_decay_step(
    arr: np.ndarray,
    innate_arr: Optional[np.ndarray],
    k_p: np.float32,
    k_g: np.float32,
) -> None:
    """Relax plastic drift ``arr - innate_arr`` by ``k_p`` while scaling ``innate_arr`` by ``k_g``."""
    if innate_arr is None:
        np.multiply(arr, k_p, out=arr)
        return
    delta = arr - innate_arr
    if k_g != _F32_ONE:
        innate_arr *= k_g
    np.add(innate_arr, k_p * delta, out=arr)


# ---------------------------------------------------------------------------
# Clune Metabolic / Mineral Cost & Spectral Modularity Q Helpers
# ---------------------------------------------------------------------------

def compute_brain_metabolic_cost(
    brain: "BlobBrain",
    neuron_cost: Optional[float] = None,
    synapse_l1_cost: Optional[float] = None,
    recurrent_cost: Optional[float] = None,
    *,
    readonly: bool = False,
) -> float:
    """
    Compute calibrated Clune et al. (2013) per-tick brain metabolic cost (in blob-E):
      E_brain = 6.0e-5 * N_act_neurons + 2.2e-6 * sum(|W_eff|_1) + 1.2e-4 * R_act
    """
    c_n = float(getattr(brain.config, "clune_neuron_cost", CLUNE_NEURON_COST)) if neuron_cost is None else float(neuron_cost)
    c_s = float(getattr(brain.config, "clune_synapse_cost", CLUNE_SYNAPSE_L1_COST)) if synapse_l1_cost is None else float(synapse_l1_cost)
    c_r = float(getattr(brain.config, "clune_recurrent_cost", CLUNE_RECURRENT_COST)) if recurrent_cost is None else float(recurrent_cost)
    n_act = brain.active_hidden_count
    r_act = brain.active_recurrent_dim
    if readonly:
        w_l1 = float(sum(float(np.abs(w).sum()) for w in brain._get_readonly_weights()))
    else:
        w_l1 = brain.active_weight_l1
    return float(c_n * n_act + c_s * w_l1 + c_r * r_act)


def compute_brain_mineral_overhead(brain: "BlobBrain") -> float:
    """Return dimensionless mineral overhead factor: 0.012 * N_act_neurons + 0.0003 * N_act_syn."""
    return float(
        BRAIN_BUILD_MINERAL_PER_NEURON * brain.active_hidden_count
        + BRAIN_BUILD_MINERAL_PER_SYNAPSE * brain.active_synapse_count
    )


def compute_brain_mineral_build_cost(brain: "BlobBrain", body_size: float = 1.0) -> float:
    """Return structural mineral mass (M_std) required to construct this brain at reproduction/maturation."""
    sz = max(0.2, float(body_size))
    return float(0.25 * (sz ** 1.5) * compute_brain_mineral_overhead(brain))


def compute_spectral_modularity_q(brain: "BlobBrain", *, readonly: bool = True) -> float:
    """
    Compute Newman (2006) spectral modularity Q on the active undirected layered adjacency
    graph constructed from pre-baked |W_eff|. Runs in ~0.01 ms per brain in Numba.
    Purely read-only by default so UI/telemetry inspection never mutates live pool weights.
    """
    if readonly:
        weights = brain._get_readonly_weights()
    else:
        brain._sync_from_pool()
        weights = brain.weights
    if not weights:
        return 0.0

    # Collect active node index arrays per layer so dormant supernet slots are excluded
    num_w = len(weights)
    layer_active_indices: List[np.ndarray] = []

    # Layer 0 (input + active recurrent): include nodes with nonzero outgoing weight
    w0_abs = np.abs(weights[0])
    in_deg = w0_abs.sum(axis=1)
    in_act = np.flatnonzero(in_deg > 1e-7)
    layer_active_indices.append(in_act)

    # Hidden layers 1 .. num_w - 1
    for l_idx in range(num_w - 1):
        nm = brain.node_masks[l_idx]
        h_act = np.flatnonzero(nm > 0.5)
        layer_active_indices.append(h_act)

    # Output layer
    w_last_abs = np.abs(weights[-1])
    out_deg = w_last_abs.sum(axis=0)
    out_act = np.flatnonzero(out_deg > 1e-7)
    layer_active_indices.append(out_act)

    offsets = [0]
    for arr in layer_active_indices:
        offsets.append(offsets[-1] + len(arr))
    total_v = offsets[-1]
    if total_v < 4:
        return 0.0

    # Cap extreme user-specified widths (e.g. width=10000) to avoid multi-GB dense adjacency
    if total_v > 512:
        # Subsample active hidden nodes evenly for safe O(1) diagnostic modularity
        capped_indices: List[np.ndarray] = []
        budget = 512 // max(1, len(layer_active_indices))
        for arr in layer_active_indices:
            if len(arr) > budget:
                step = max(1, len(arr) // budget)
                capped_indices.append(arr[::step][:budget])
            else:
                capped_indices.append(arr)
        layer_active_indices = capped_indices
        offsets = [0]
        for arr in layer_active_indices:
            offsets.append(offsets[-1] + len(arr))
        total_v = offsets[-1]
        if total_v < 4:
            return 0.0

    adj = np.zeros((total_v, total_v), dtype=np.float64)
    for lay in range(num_w):
        src_idx = layer_active_indices[lay]
        dst_idx = layer_active_indices[lay + 1]
        if len(src_idx) == 0 or len(dst_idx) == 0:
            continue
        sub = np.abs(weights[lay][np.ix_(src_idx, dst_idx)]).astype(np.float64)
        o_s = offsets[lay]
        o_d = offsets[lay + 1]
        ns = len(src_idx)
        nd = len(dst_idx)
        adj[o_s : o_s + ns, o_d : o_d + nd] = sub
        adj[o_d : o_d + nd, o_s : o_s + ns] = sub.T

    return float(_spectral_modularity_q_numba(adj))


def compute_batch_spectral_modularity_q(
    brains: Sequence["BlobBrain"],
    max_sample: int = 64,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, np.ndarray]:
    """Compute strided Newman spectral modularity Q over up to `max_sample` brains (< 1 ms/batch)."""
    n = len(brains)
    if n == 0:
        return 0.0, np.empty((0,), dtype=np.float64)
    if n <= max_sample:
        sample = list(brains)
    else:
        if rng is not None:
            idxs = rng.choice(n, size=max_sample, replace=False)
            sample = [brains[int(i)] for i in idxs]
        else:
            step = max(1, n // max_sample)
            sample = [brains[i] for i in range(0, n, step)][:max_sample]

    m = len(sample)
    ref_dims = sample[0].layer_dims
    if (
        len(sample[0].weights) == 3
        and max(ref_dims) <= 256
        and all(br.layer_dims == ref_dims for br in sample)
    ):
        # Fast zero-copy path when all sampled brains share a live BatchedBrainPool
        pool0 = sample[0]._pool_ref
        if pool0 is not None and len(pool0._W_cap) == 3:
            slot_map = pool0._slot_map
            slots_list = [slot_map.get(id(br)) for br in sample]
            if all(s is not None for s in slots_list):
                if pool0._has_pending_w_updates:
                    pool0._flush_weights_core(sync_logical=False)
                slots_arr = np.array(slots_list, dtype=np.int32)
                qs = np.empty((m,), dtype=np.float64)
                w_src = (
                    pool0._c_W
                    if (pool0._use_compact and pool0._compact_w_dirty and len(pool0._c_W) == 3)
                    else pool0._W_cap
                )
                _batch_modularity_q_d2_slots_parallel(
                    slots_arr,
                    w_src[0], w_src[1], w_src[2],
                    pool0._node_masks_cap[0], pool0._node_masks_cap[1],
                    qs,
                )
                return float(np.mean(qs)) if m > 0 else 0.0, qs

        for br in sample:
            br._sync_from_pool()
        W0 = np.stack([br.weights[0] for br in sample], axis=0)
        W1 = np.stack([br.weights[1] for br in sample], axis=0)
        W2 = np.stack([br.weights[2] for br in sample], axis=0)
        nm0 = np.stack([br.node_masks[0] for br in sample], axis=0)
        nm1 = np.stack([br.node_masks[1] for br in sample], axis=0)
        slots_arr = np.arange(m, dtype=np.int32)
        qs = np.empty((m,), dtype=np.float64)
        _batch_modularity_q_d2_slots_parallel(slots_arr, W0, W1, W2, nm0, nm1, qs)
        return float(np.mean(qs)) if m > 0 else 0.0, qs

    qs = np.array([compute_spectral_modularity_q(br) for br in sample], dtype=np.float64)
    return float(np.mean(qs)) if len(qs) > 0 else 0.0, qs


# ---------------------------------------------------------------------------
# BlobBrain: Masked Supernet with Pre-Baked W_eff, Ohno/Deletion, ABCD & Gated Rec
# ---------------------------------------------------------------------------

class BlobBrain:
    """
    Configurable MLP with Masked Supernet Complexification, pre-baked W_eff,
    function-preserving Ohno neuron duplication, silent-neuron deletion,
    learnable gated recurrence, Baldwin germline/somatic separation,
    third-factor neuromodulated ABCD plasticity, and observational social imitation.
    """

    def __init__(
        self,
        config: NetworkConfig,
        weights: Optional[List[np.ndarray]] = None,
        biases: Optional[List[np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None,
        _copy_arrays: bool = True,
        innate_weights: Optional[List[np.ndarray]] = None,
        innate_biases: Optional[List[np.ndarray]] = None,
        node_masks: Optional[List[np.ndarray]] = None,
        conn_masks: Optional[List[np.ndarray]] = None,
        rec_mask: Optional[np.ndarray] = None,
        rec_gate_logits: Optional[np.ndarray] = None,
        abcd_params: Optional[Dict[str, np.ndarray]] = None,
        open_ended_initial_active: bool = False,
        initial_active_width: Optional[int] = None,
        initial_active_recurrent: Optional[int] = None,
        initial_connection_density: Optional[float] = None,
    ) -> None:
        self.config = _copy_network_config(config)
        self.rng = rng or np.random.default_rng()
        self.recurrent_dim = self.config.get_recurrent_dim()
        hidden_dims = self.config.get_hidden_dims()
        in_dim = INPUT_DIM + self.recurrent_dim
        out_dim = OUTPUT_DIM + self.recurrent_dim
        self.layer_dims: List[int] = [in_dim, *hidden_dims, out_dim]
        n_layers = len(self.layer_dims) - 1

        if self.recurrent_dim > 0:
            self.hidden_state: Optional[np.ndarray] = np.zeros((self.recurrent_dim,), dtype=np.float32)
            if rec_gate_logits is not None and len(rec_gate_logits) == self.recurrent_dim:
                self.rec_gate_logits: Optional[np.ndarray] = (
                    np.asarray(rec_gate_logits, dtype=np.float32).copy()
                    if _copy_arrays
                    else np.asarray(rec_gate_logits, dtype=np.float32)
                )
            else:
                self.rec_gate_logits = _default_rec_gate_logits(self.recurrent_dim)
            self._mem_alphas: Optional[np.ndarray] = _sigmoid_rec_gates(self.rec_gate_logits)
        else:
            self.hidden_state = None
            self.rec_gate_logits = None
            self._mem_alphas = None

        shapes_match = (
            weights is not None
            and biases is not None
            and len(weights) == n_layers
            and all(
                w.shape == (self.layer_dims[i], self.layer_dims[i + 1])
                for i, w in enumerate(weights)
            )
            and all(b.shape == (self.layer_dims[i + 1],) for i, b in enumerate(biases))
        )
        if shapes_match and weights is not None and biases is not None:
            if _copy_arrays:
                self.weights = [w.astype(np.float32, copy=True) for w in weights]
                self.biases = [b.astype(np.float32, copy=True) for b in biases]
            else:
                self.weights = weights
                self.biases = biases
        else:
            self.weights = []
            self.biases = []
            if self.config.activation == "tanh":
                h_gain = min(0.98, 0.72 + 0.065 * max(0, n_layers - 3))
            else:
                h_gain = 1.25
            for i in range(n_layers):
                fan_in = self.layer_dims[i]
                fan_out = self.layer_dims[i + 1]
                eff_fan_in = fan_in - (
                    self.recurrent_dim
                    if (i == 0 and self.recurrent_dim > 0 and fan_in > self.recurrent_dim)
                    else 0
                )
                glorot = np.sqrt(2.0 / (eff_fan_in + fan_out))
                if i < n_layers - 1:
                    scale = np.float32(h_gain * glorot)
                    w = self.rng.standard_normal((fan_in, fan_out), dtype=np.float32) * scale
                    b = np.zeros((fan_out,), dtype=np.float32)
                else:
                    w = self.rng.standard_normal((fan_in, fan_out), dtype=np.float32)
                    loco_end = min(3, fan_out)
                    gate_end = min(OUTPUT_DIM, fan_out)
                    w[:, :loco_end] *= np.float32(1.32 * glorot)
                    if gate_end > loco_end:
                        w[:, loco_end:gate_end] *= np.float32(0.55 * glorot)
                    if 4 < gate_end:
                        w[:, 4] *= np.float32(1.50 / 0.55)
                    if 7 < gate_end:
                        w[:, 7] *= np.float32(1.10 / 0.55)
                    if 9 < gate_end:
                        w[:, 9] *= np.float32(1.55 / 0.55)
                    if fan_out > gate_end:
                        w[:, gate_end:] *= np.float32(1.00 * glorot)
                    b = np.zeros((fan_out,), dtype=np.float32)
                    # Gentle resting threshold priors curb random costly action spam
                    # while keeping gated behaviors reachable via online RL and evolution.
                    for ch, prior in (
                        (3, -0.25),   # trophallaxis (>0.35)
                        (4, -0.28),   # predation (>0.35)
                        (5, -0.22),   # stash (>0.50)
                        (7, -0.45),   # mining (>0.35 / 0.58)
                        (8, -0.40),   # shove (>0.25)
                        (9, -0.42),   # nest (>0.55 / 0.68)
                        (10, 0.25),   # jaw gate inhibit (<-0.35)
                        (11, 0.08),   # mate readiness (>+0.15 v5 / >=-0.25 legacy)
                        (12, -0.35),  # torpor (>+0.45)
                        (13, -0.04),  # pheromone centered deadzone [-0.42, +0.35]
                        (14, 0.0),    # adhesion neutral
                        (15, 0.0),    # neuromodulator neutral
                    ):
                        if ch < fan_out:
                            b[ch] = np.float32(prior)
                self.weights.append(w)
                self.biases.append(b)

            # Copy overlapping sub-matrices if weights with differing dims were provided
            if weights is not None and biases is not None:
                inferred_src_rec = self._infer_src_recurrent_dim(weights, biases)
                is_legacy_dim_pad = (
                    len(weights) > 0
                    and (weights[0].shape[0] - inferred_src_rec) < INPUT_DIM
                )
                if is_legacy_dim_pad:
                    for w in self.weights:
                        w.fill(_F32_ZERO)
                    for b in self.biases:
                        b.fill(_F32_ZERO)
                self._copy_overlapping_layers(
                    src_weights=weights,
                    src_biases=biases,
                    dst_weights=self.weights,
                    dst_biases=self.biases,
                    src_rec_dim=inferred_src_rec,
                    dst_rec_dim=self.recurrent_dim,
                )

        # Initialize Baldwin germline (innate) weights & biases
        if self.config.baldwin_plasticity:
            innate_match = (
                innate_weights is not None
                and innate_biases is not None
                and len(innate_weights) == len(self.weights)
                and all(
                    iw.shape == w.shape
                    for iw, w in zip(innate_weights, self.weights, strict=True)
                )
                and all(
                    ib.shape == b.shape
                    for ib, b in zip(innate_biases, self.biases, strict=True)
                )
            )
            if innate_match and innate_weights is not None and innate_biases is not None:
                if _copy_arrays:
                    self.innate_weights: List[np.ndarray] = [w.astype(np.float32, copy=True) for w in innate_weights]
                    self.innate_biases: List[np.ndarray] = [b.astype(np.float32, copy=True) for b in innate_biases]
                else:
                    self.innate_weights = innate_weights
                    self.innate_biases = innate_biases
            elif innate_weights is not None and innate_biases is not None:
                self.innate_weights = [np.zeros_like(w) for w in self.weights]
                self.innate_biases = [np.zeros_like(b) for b in self.biases]
                inferred_in_rec = self._infer_src_recurrent_dim(innate_weights, innate_biases)
                self._copy_overlapping_layers(
                    src_weights=innate_weights,
                    src_biases=innate_biases,
                    dst_weights=self.innate_weights,
                    dst_biases=self.innate_biases,
                    src_rec_dim=inferred_in_rec,
                    dst_rec_dim=self.recurrent_dim,
                )
            else:
                self.innate_weights = [w.copy() for w in self.weights]
                self.innate_biases = [b.copy() for b in self.biases]
        else:
            self.innate_weights = []
            self.innate_biases = []

        # Initialize Masked Supernet masks (standalone defaults to FULL all-ones masks!)
        if (
            node_masks is not None
            and len(node_masks) == len(hidden_dims)
            and all(m.shape == (h,) for m, h in zip(node_masks, hidden_dims, strict=True))
        ):
            self.node_masks: List[np.ndarray] = [
                np.asarray(m, dtype=np.float32).copy() if _copy_arrays else np.asarray(m, dtype=np.float32)
                for m in node_masks
            ]
        else:
            self.node_masks = [np.ones((h,), dtype=np.float32) for h in hidden_dims]

        if self.recurrent_dim > 0:
            if rec_mask is not None and len(rec_mask) == self.recurrent_dim:
                self.rec_mask: Optional[np.ndarray] = (
                    np.asarray(rec_mask, dtype=np.float32).copy()
                    if _copy_arrays
                    else np.asarray(rec_mask, dtype=np.float32)
                )
            else:
                self.rec_mask = np.ones((self.recurrent_dim,), dtype=np.float32)
        else:
            self.rec_mask = None

        if (
            conn_masks is not None
            and len(conn_masks) == n_layers
            and all(
                cm.shape == (self.layer_dims[i], self.layer_dims[i + 1])
                for i, cm in enumerate(conn_masks)
            )
        ):
            self.conn_masks: List[np.ndarray] = [
                (np.asarray(cm) > 0).astype(np.uint8, copy=_copy_arrays)
                for cm in conn_masks
            ]
        else:
            self.conn_masks = [np.ones(w.shape, dtype=np.uint8) for w in self.weights]

        # Open-ended minimal sparse initialization (opt-in for World tabula-rasa primordial blobs)
        if open_ended_initial_active and weights is None and node_masks is None and conn_masks is None:
            self._init_open_ended_minimal_masks(
                initial_active_width=initial_active_width,
                initial_active_recurrent=initial_active_recurrent,
                initial_connection_density=initial_connection_density,
            )

        # Third-factor neuromodulated ABCD heritable parameters (per layer)
        if abcd_params is not None:
            def _as_abcd_layer_vec(val: Any, default_v: float, lo: float, hi: float) -> np.ndarray:
                arr = np.asarray(val, dtype=np.float32)
                if arr.ndim == 0:
                    out = np.full((n_layers,), float(arr), dtype=np.float32)
                else:
                    flat = arr.reshape(-1)
                    out = np.full((n_layers,), default_v, dtype=np.float32)
                    k = min(len(flat), n_layers)
                    if k > 0:
                        out[:k] = flat[:k]
                return np.clip(out, np.float32(lo), np.float32(hi)).astype(np.float32, copy=False)

            self.abcd_A = _as_abcd_layer_vec(abcd_params.get("A", 0.18), 0.18, -1.5, 1.5)
            self.abcd_B = _as_abcd_layer_vec(abcd_params.get("B", 0.0), 0.0, -1.5, 1.5)
            self.abcd_C = _as_abcd_layer_vec(abcd_params.get("C", 0.0), 0.0, -1.5, 1.5)
            self.abcd_D = _as_abcd_layer_vec(abcd_params.get("D", 0.0), 0.0, -1.5, 1.5)
            self.abcd_eta = _as_abcd_layer_vec(abcd_params.get("eta", 0.025), 0.025, 0.001, 0.15)
        else:
            self.abcd_A = np.full((n_layers,), 0.18, dtype=np.float32)
            self.abcd_B = np.zeros((n_layers,), dtype=np.float32)
            self.abcd_C = np.zeros((n_layers,), dtype=np.float32)
            self.abcd_D = np.zeros((n_layers,), dtype=np.float32)
            self.abcd_eta = np.full((n_layers,), 0.025, dtype=np.float32)

        self._abcd_x_buf: List[List[np.ndarray]] = []
        self._abcd_y_buf: List[List[np.ndarray]] = []
        self._abcd_m_buf: List[float] = []

        self._cached_mask_stats: Optional[Tuple[Tuple[int, ...], int, int, int]] = None
        self._is_fully_dense: bool = self._check_fully_dense()
        if not self._is_fully_dense:
            self.rebake_effective_weights()

        self._param_count: int = sum(
            int(w.size + b.size) for w, b in zip(self.weights, self.biases, strict=True)
        )
        # Lazy eligibility traces for single-brain fallback (BatchedBrainPool uses low-rank ring buffers)
        self._traces_w: Optional[List[np.ndarray]] = None
        self._traces_b: Optional[List[np.ndarray]] = None
        self._pool_ref: Optional["BatchedBrainPool"] = None
        self.last_activations: List[np.ndarray] = [
            np.zeros((dim,), dtype=np.float32) for dim in self.layer_dims
        ]
        self._reward_baseline_event: float = 0.0
        self._reward_baseline_dense: float = 0.0
        self._reward_baseline: float = 0.0

    @staticmethod
    def _infer_src_recurrent_dim(weights: List[np.ndarray], biases: List[np.ndarray]) -> int:
        if not weights:
            return 0
        in0 = int(weights[0].shape[0])
        out_last = int(weights[-1].shape[1])
        # Check exact 48x16 match first, then legacy 32x12 match, then legacy 25x9/21x9
        for base_in, base_out in ((INPUT_DIM, OUTPUT_DIM), (LEGACY_INPUT_DIM, LEGACY_OUTPUT_DIM), (25, 12), (21, 9)):
            if in0 >= base_in and out_last >= base_out and (in0 - base_in) == (out_last - base_out):
                return in0 - base_in
        return max(0, in0 - INPUT_DIM)

    def _resize_abcd_params(self, n_layers: int) -> None:
        for attr, default_val in (
            ("abcd_A", 0.18),
            ("abcd_B", 0.0),
            ("abcd_C", 0.0),
            ("abcd_D", 0.0),
            ("abcd_eta", 0.025),
        ):
            old = getattr(self, attr)
            arr = np.full((n_layers,), default_val, dtype=np.float32)
            k = min(len(old), n_layers)
            if k > 0:
                arr[:k] = old[:k]
            setattr(self, attr, arr)

    def _init_open_ended_minimal_masks(
        self,
        initial_active_width: Optional[int] = None,
        initial_active_recurrent: Optional[int] = None,
        initial_connection_density: Optional[float] = None,
    ) -> None:
        """Initialize minimal sparse active subnetwork inside supernet capacity for open-ended growth."""
        init_w = int(
            initial_active_width
            if initial_active_width is not None
            else getattr(self.config, "initial_active_width", 16)
        )
        init_r = int(
            initial_active_recurrent
            if initial_active_recurrent is not None
            else getattr(self.config, "initial_active_recurrent", 4)
        )
        density = float(
            initial_connection_density
            if initial_connection_density is not None
            else getattr(self.config, "initial_connection_density", 0.55)
        )
        density = max(0.15, min(1.0, density))
        min_h = int(getattr(self.config, "min_active_hidden", 6))

        for nm in self.node_masks:
            h_max = len(nm)
            h_act = min(h_max, max(min(min_h, h_max), init_w))
            nm.fill(_F32_ZERO)
            nm[:h_act] = _F32_ONE

        if self.rec_mask is not None:
            r_max = len(self.rec_mask)
            r_act = min(r_max, max(1, init_r))
            self.rec_mask.fill(_F32_ZERO)
            self.rec_mask[:r_act] = _F32_ONE

        # Build sparse connection masks restricted to active endpoints, ensuring connectivity
        n_layers = len(self.weights)
        for lay in range(n_layers):
            rows, cols = self.weights[lay].shape
            src_active = self._layer_input_active_mask(lay)
            dst_active = self._layer_output_active_mask(lay)
            cm = (self.rng.random((rows, cols)) < density).astype(np.uint8)
            cm *= src_active[:, None]
            cm *= dst_active[None, :]

            # Guarantee every active destination node has >=1 incoming edge and every active source >=1 outgoing
            active_src_idx = np.flatnonzero(src_active)
            active_dst_idx = np.flatnonzero(dst_active)
            if len(active_src_idx) > 0 and len(active_dst_idx) > 0:
                for q in active_dst_idx:
                    if not np.any(cm[:, q]):
                        p = int(active_src_idx[int(self.rng.integers(0, len(active_src_idx)))])
                        cm[p, q] = 1
                if lay > 0:
                    for p in active_src_idx:
                        if not np.any(cm[p, :]):
                            q = int(active_dst_idx[int(self.rng.integers(0, len(active_dst_idx)))])
                            cm[p, q] = 1

            self.conn_masks[lay] = cm
            # Zero dormant/inactive weights cleanly in both innate and somatic tensors
            self.weights[lay] *= cm
            if self.innate_weights:
                self.innate_weights[lay] *= cm

        # Zero dormant hidden biases
        for l_idx, nm in enumerate(self.node_masks):
            self.biases[l_idx] *= nm
            if self.innate_biases:
                self.innate_biases[l_idx] *= nm
        if self.rec_mask is not None:
            self.biases[-1][OUTPUT_DIM:] *= self.rec_mask
            if self.innate_biases:
                self.innate_biases[-1][OUTPUT_DIM:] *= self.rec_mask

    def _layer_input_active_mask(self, lay: int) -> np.ndarray:
        if lay == 0:
            m = np.ones((self.layer_dims[0],), dtype=np.uint8)
            if self.rec_mask is not None:
                m[INPUT_DIM:] = (self.rec_mask > 0.5).astype(np.uint8)
            return m
        return (self.node_masks[lay - 1] > 0.5).astype(np.uint8)

    def _layer_output_active_mask(self, lay: int) -> np.ndarray:
        if lay == len(self.weights) - 1:
            m = np.ones((self.layer_dims[-1],), dtype=np.uint8)
            if self.rec_mask is not None:
                m[OUTPUT_DIM:] = (self.rec_mask > 0.5).astype(np.uint8)
            return m
        return (self.node_masks[lay] > 0.5).astype(np.uint8)

    def _check_fully_dense(self) -> bool:
        for nm in self.node_masks:
            if not bool(np.all(nm > 0.5)):
                return False
        if self.rec_mask is not None and not bool(np.all(self.rec_mask > 0.5)):
            return False
        for cm in self.conn_masks:
            if not bool(np.all(cm != 0)):
                return False
        return True

    @property
    def is_fully_dense(self) -> bool:
        return self._is_fully_dense

    @property
    def rec_decay(self) -> Optional[np.ndarray]:
        """Per-unit gated recurrent update rates g_r = sigmoid(rec_gate_logits) in [0.02, 0.995]."""
        if self.recurrent_dim <= 0 or self.rec_gate_logits is None:
            return None
        self._mem_alphas = _sigmoid_rec_gates(self.rec_gate_logits)
        return self._mem_alphas

    def _get_mask_stats(self) -> Tuple[Tuple[int, ...], int, int, int]:
        cached = getattr(self, "_cached_mask_stats", None)
        if cached is not None:
            return cached
        h_counts = tuple(int(np.count_nonzero(m > 0.5)) for m in self.node_masks)
        h_sum = sum(h_counts)
        syn_sum = sum(int(np.count_nonzero(cm != 0)) for cm in self.conn_masks)
        rec_sum = 0 if self.rec_mask is None else int(np.count_nonzero(self.rec_mask > 0.5))
        cached = (h_counts, h_sum, syn_sum, rec_sum)
        self._cached_mask_stats = cached
        return cached

    @property
    def active_hidden_counts(self) -> List[int]:
        return list(self._get_mask_stats()[0])

    @property
    def active_hidden_count(self) -> int:
        return self._get_mask_stats()[1]

    @property
    def active_synapse_count(self) -> int:
        return self._get_mask_stats()[2]

    @property
    def active_recurrent_dim(self) -> int:
        return self._get_mask_stats()[3]

    @property
    def active_weight_l1(self) -> float:
        self._sync_from_pool()
        return float(sum(float(np.abs(w).sum()) for w in self.weights))

    @property
    def delta_weights(self) -> List[np.ndarray]:
        """Realized somatic plastic weight deltas (W_eff - W_base) * conn_mask."""
        self._sync_from_pool()
        if self.config.baldwin_plasticity and self.innate_weights:
            return [
                ((w - iw) * cm).astype(np.float32, copy=False)
                for w, iw, cm in zip(self.weights, self.innate_weights, self.conn_masks, strict=True)
            ]
        return [(w * cm).astype(np.float32, copy=True) for w, cm in zip(self.weights, self.conn_masks, strict=True)]

    @delta_weights.setter
    def delta_weights(self, value: List[np.ndarray]) -> None:
        self._sync_from_pool()
        if self.config.baldwin_plasticity and self.innate_weights:
            for idx, dw in enumerate(value):
                nv = _umath_clip(self.innate_weights[idx] + np.asarray(dw, dtype=np.float32), _F32_W_MIN, _F32_W_MAX)
                self.weights[idx][:] = nv * self.conn_masks[idx]
        else:
            for idx, dw in enumerate(value):
                nv = _umath_clip(np.asarray(dw, dtype=np.float32), _F32_W_MIN, _F32_W_MAX)
                self.weights[idx][:] = nv * self.conn_masks[idx]

    @property
    def abcd_params(self) -> Dict[str, np.ndarray]:
        return {
            "A": self.abcd_A,
            "B": self.abcd_B,
            "C": self.abcd_C,
            "D": self.abcd_D,
            "eta": self.abcd_eta,
        }

    def set_abcd_params(
        self,
        A: Union[float, Sequence[float], np.ndarray],
        B: Union[float, Sequence[float], np.ndarray],
        C: Union[float, Sequence[float], np.ndarray],
        D: Union[float, Sequence[float], np.ndarray],
        eta: Union[float, Sequence[float], np.ndarray],
    ) -> None:
        """Set per-layer ABCD parameters (accepts scalars or vectors) and sync into any bound pool."""
        n_layers = len(self.weights)
        for attr, val, lo, hi in (
            ("abcd_A", A, -1.5, 1.5),
            ("abcd_B", B, -1.5, 1.5),
            ("abcd_C", C, -1.5, 1.5),
            ("abcd_D", D, -1.5, 1.5),
            ("abcd_eta", eta, 0.001, 0.15),
        ):
            arr = np.asarray(val, dtype=np.float32)
            if arr.ndim == 0:
                vec = np.full((n_layers,), float(arr), dtype=np.float32)
            else:
                flat = arr.reshape(-1)
                vec = getattr(self, attr).copy()
                if len(vec) != n_layers:
                    vec = np.full((n_layers,), float(flat[0]) if len(flat) > 0 else 0.0, dtype=np.float32)
                k = min(len(flat), n_layers)
                if k > 0:
                    vec[:k] = flat[:k]
            np.clip(vec, np.float32(lo), np.float32(hi), out=vec)
            setattr(self, attr, vec)
        pool = getattr(self, "_pool_ref", None)
        if pool is not None:
            slot = pool._slot_map.get(id(self))
            if slot is not None and slot < len(pool._abcd_A_cap):
                pool._abcd_A_cap[slot] = self.abcd_A
                pool._abcd_B_cap[slot] = self.abcd_B
                pool._abcd_C_cap[slot] = self.abcd_C
                pool._abcd_D_cap[slot] = self.abcd_D
                pool._abcd_eta_cap[slot] = self.abcd_eta

    def get_abcd_summary(self) -> Tuple[float, float, float, float, float]:
        """Return layer-averaged scalar (A, B, C, D, eta) for Genes / BlobSoA telemetry parity."""
        return (
            float(np.mean(self.abcd_A)) if len(self.abcd_A) > 0 else 0.18,
            float(np.mean(self.abcd_B)) if len(self.abcd_B) > 0 else 0.0,
            float(np.mean(self.abcd_C)) if len(self.abcd_C) > 0 else 0.0,
            float(np.mean(self.abcd_D)) if len(self.abcd_D) > 0 else 0.0,
            float(np.mean(self.abcd_eta)) if len(self.abcd_eta) > 0 else 0.025,
        )

    def sync_abcd_to_genes(self, genes: Any) -> None:
        """Write this brain's canonical ABCD summary onto a duck-typed `Genes` instance."""
        a, b, c, d, eta = self.get_abcd_summary()
        genes.abcd_A = a
        genes.abcd_B = b
        genes.abcd_C = c
        genes.abcd_D = d
        genes.abcd_eta = eta

    def sync_abcd_from_genes(self, genes: Any) -> None:
        """Initialize/overwrite this brain's ABCD parameters from a duck-typed `Genes` instance."""
        self.set_abcd_params(
            float(getattr(genes, "abcd_A", 0.18)),
            float(getattr(genes, "abcd_B", 0.0)),
            float(getattr(genes, "abcd_C", 0.0)),
            float(getattr(genes, "abcd_D", 0.0)),
            float(getattr(genes, "abcd_eta", 0.025)),
        )

    def rebake_effective_weights(self) -> None:
        """
        Pre-bake W_eff = clip(W_eff, -3.5, 3.5) * conn_mask (and zero dormant node endpoints).
        Called ONLY at birth, structural mutation, checkpoint load, and 12-tick flush!
        """
        if getattr(self, "_pool_ref", None) is not None:
            self._sync_from_pool()
        n_layers = len(self.weights)
        for lay in range(n_layers):
            src_act = self._layer_input_active_mask(lay)
            dst_act = self._layer_output_active_mask(lay)
            cm = self.conn_masks[lay]
            cm *= src_act[:, None]
            cm *= dst_act[None, :]
            self.weights[lay][:] = _umath_clip(self.weights[lay], _F32_W_MIN, _F32_W_MAX) * cm
            if self.innate_weights and lay < len(self.innate_weights):
                self.innate_weights[lay][:] = _umath_clip(self.innate_weights[lay], _F32_W_MIN, _F32_W_MAX) * cm
        for l_idx, nm in enumerate(self.node_masks):
            self.biases[l_idx][:] *= nm
            if self.innate_biases and l_idx < len(self.innate_biases):
                self.innate_biases[l_idx][:] *= nm
        if self.rec_mask is not None:
            self.biases[-1][OUTPUT_DIM:] *= self.rec_mask
            if self.innate_biases:
                self.innate_biases[-1][OUTPUT_DIM:] *= self.rec_mask
            if self.hidden_state is not None:
                self.hidden_state[:] *= self.rec_mask
        self._is_fully_dense = self._check_fully_dense()
        self._notify_pool_masks_changed()

    def _notify_pool_masks_changed(self) -> None:
        self._cached_mask_stats = None
        pool = getattr(self, "_pool_ref", None)
        if pool is not None:
            pool._on_brain_masks_changed(self)

    def metabolic_cost(self, *, readonly: bool = False) -> float:
        """Calibrated Clune et al. (2013) per-tick metabolic cost in blob-E."""
        return compute_brain_metabolic_cost(self, readonly=readonly)

    def mineral_build_cost(self, body_size: float = 1.0) -> float:
        """Calibrated structural mineral build cost in M_std."""
        return compute_brain_mineral_build_cost(self, body_size=body_size)

    def spectral_modularity_q(self, *, readonly: bool = True) -> float:
        """Newman (2006) spectral modularity Q over active |W_eff| (non-mutating by default)."""
        return compute_spectral_modularity_q(self, readonly=readonly)

    # ------------------------------------------------------------------
    # Structural Complexification Primitives (Ohno, Deletion, Sprout, Prune)
    # ------------------------------------------------------------------

    def ohno_duplicate_neuron(
        self,
        layer_idx: Optional[int] = None,
        source_idx: Optional[int] = None,
        noise_std: float = 0.02,
        antithetic: bool = True,
    ) -> bool:
        """
        Function-preserving Ohno neuron duplication:
        Picks an active hidden neuron `j` and activates a dormant slot `k`, copying incoming
        weights with symmetry-breaking noise (antithetic +-eps cancels first-order O(eps) error
        so behavioral jump at birth is < 1e-3!) and halving outgoing weights W_out[j] = W_out[k] = 0.5 * W_out[j].
        """
        self._sync_from_pool()
        n_hidden = len(self.node_masks)
        if n_hidden == 0:
            return False

        if layer_idx is None:
            cand_layers = [
                lay for lay in range(n_hidden)
                if np.any(self.node_masks[lay] > 0.5) and np.any(self.node_masks[lay] <= 0.5)
            ]
            if not cand_layers:
                return False
            layer_idx = int(cand_layers[int(self.rng.integers(0, len(cand_layers)))])
        else:
            if not (0 <= layer_idx < n_hidden):
                return False

        nm = self.node_masks[layer_idx]
        active_slots = np.flatnonzero(nm > 0.5)
        dormant_slots = np.flatnonzero(nm <= 0.5)
        if len(active_slots) == 0 or len(dormant_slots) == 0:
            return False

        j = int(source_idx) if (source_idx is not None and nm[source_idx] > 0.5) else int(
            active_slots[int(self.rng.integers(0, len(active_slots)))]
        )
        # Activate lowest dormant slot k so active indices stay prefix-packed for live_max_h slicing!
        k = int(dormant_slots[0])

        nm[k] = _F32_ONE
        cm_in = self.conn_masks[layer_idx]
        cm_out = self.conn_masks[layer_idx + 1]
        cm_in[:, k] = cm_in[:, j].copy()
        cm_out[k, :] = cm_out[j, :].copy()

        active_in_cnt = max(1, int(np.count_nonzero(cm_in[:, k])))
        eff_std = float(noise_std) / math.sqrt(float(active_in_cnt)) if noise_std > 0.0 else 0.0
        if eff_std > 0.0:
            eps_in = (
                self.rng.standard_normal((cm_in.shape[0],), dtype=np.float32)
                * np.float32(eff_std)
                * cm_in[:, k]
            )
        else:
            eps_in = np.zeros((cm_in.shape[0],), dtype=np.float32)

        def _dup_pair(w_in: np.ndarray, b_in: np.ndarray, w_out: np.ndarray) -> None:
            base_col = w_in[:, j].copy()
            if antithetic and eff_std > 0.0:
                w_in[:, k] = _umath_clip(base_col + eps_in, _F32_W_MIN, _F32_W_MAX) * cm_in[:, k]
                w_in[:, j] = _umath_clip(base_col - eps_in, _F32_W_MIN, _F32_W_MAX) * cm_in[:, j]
            else:
                w_in[:, k] = _umath_clip(base_col + eps_in, _F32_W_MIN, _F32_W_MAX) * cm_in[:, k]
            b_in[k] = b_in[j]
            half_out = (_F32_HALF * w_out[j, :]).astype(np.float32)
            w_out[j, :] = half_out
            w_out[k, :] = half_out.copy()

        _dup_pair(self.weights[layer_idx], self.biases[layer_idx], self.weights[layer_idx + 1])
        if self.config.baldwin_plasticity and self.innate_weights:
            _dup_pair(
                self.innate_weights[layer_idx],
                self.innate_biases[layer_idx],
                self.innate_weights[layer_idx + 1],
            )
        self._is_fully_dense = self._check_fully_dense()
        self._notify_pool_masks_changed()
        return True

    def prune_silent_neuron(
        self,
        layer_idx: Optional[int] = None,
        l1_threshold: Optional[float] = None,
        min_active: Optional[int] = None,
    ) -> bool:
        """
        Silent-neuron deletion (p_del = 0.04 in reproduction):
        Deactivates an active hidden neuron whose outgoing L1 norm < 0.15 (when H_act > 6)
        and zeroes all incident weights and mask entries.
        """
        self._sync_from_pool()
        thresh = float(
            getattr(self.config, "silent_neuron_l1_threshold", 0.15)
            if l1_threshold is None
            else l1_threshold
        )
        min_act = int(
            getattr(self.config, "min_active_hidden", 6)
            if min_active is None
            else min_active
        )
        n_hidden = len(self.node_masks)
        if n_hidden == 0:
            return False

        layers_to_check = [layer_idx] if layer_idx is not None else list(range(n_hidden))
        candidates: List[Tuple[int, int, float]] = []
        for l_idx in layers_to_check:
            if not (0 <= l_idx < n_hidden):
                continue
            nm = self.node_masks[l_idx]
            active_slots = np.flatnonzero(nm > 0.5)
            if len(active_slots) <= min_act:
                continue
            out_l1 = np.abs(self.weights[l_idx + 1][active_slots, :]).sum(axis=1)
            for slot, l1_val in zip(active_slots, out_l1, strict=True):
                if float(l1_val) < thresh:
                    candidates.append((l_idx, int(slot), float(l1_val)))

        if not candidates:
            return False

        # Prefer deleting the quietest silent neuron
        candidates.sort(key=lambda item: item[2])
        del_lay, del_slot, _ = candidates[0]

        self.node_masks[del_lay][del_slot] = _F32_ZERO
        self.conn_masks[del_lay][:, del_slot] = 0
        self.conn_masks[del_lay + 1][del_slot, :] = 0
        self.weights[del_lay][:, del_slot] = _F32_ZERO
        self.weights[del_lay + 1][del_slot, :] = _F32_ZERO
        self.biases[del_lay][del_slot] = _F32_ZERO
        if self.config.baldwin_plasticity and self.innate_weights:
            self.innate_weights[del_lay][:, del_slot] = _F32_ZERO
            self.innate_weights[del_lay + 1][del_slot, :] = _F32_ZERO
            self.innate_biases[del_lay][del_slot] = _F32_ZERO
        self._is_fully_dense = False
        self._notify_pool_masks_changed()
        return True

    def sprout_synapse(self, layer_idx: Optional[int] = None, init_std: float = 0.05) -> bool:
        """Activate one dormant synapse between active endpoints with small Gaussian initial weight."""
        self._sync_from_pool()
        n_layers = len(self.weights)
        cand_layers = [layer_idx] if layer_idx is not None else list(range(n_layers))
        self.rng.shuffle(cand_layers)
        for lay in cand_layers:
            if not (0 <= lay < n_layers):
                continue
            src_act = self._layer_input_active_mask(lay)
            dst_act = self._layer_output_active_mask(lay)
            eligible = (self.conn_masks[lay] == 0) & (src_act[:, None] != 0) & (dst_act[None, :] != 0)
            coords = np.argwhere(eligible)
            if len(coords) == 0:
                continue
            pick = coords[int(self.rng.integers(0, len(coords)))]
            p, q = int(pick[0]), int(pick[1])
            self.conn_masks[lay][p, q] = 1
            val = np.float32(self.rng.normal(0.0, init_std))
            val = np.float32(max(-3.5, min(3.5, float(val))))
            self.weights[lay][p, q] = val
            if self.config.baldwin_plasticity and self.innate_weights:
                self.innate_weights[lay][p, q] = val
            self._is_fully_dense = self._check_fully_dense()
            self._notify_pool_masks_changed()
            return True
        return False

    def prune_weak_synapse(
        self,
        layer_idx: Optional[int] = None,
        weight_threshold: Optional[float] = None,
    ) -> bool:
        """Prune one weak active synapse (|w| < 0.04) without disconnecting active neurons."""
        self._sync_from_pool()
        thresh = float(
            getattr(self.config, "synapse_prune_threshold", 0.04)
            if weight_threshold is None
            else weight_threshold
        )
        n_layers = len(self.weights)
        cand_layers = [layer_idx] if layer_idx is not None else list(range(n_layers))
        self.rng.shuffle(cand_layers)
        for lay in cand_layers:
            if not (0 <= lay < n_layers):
                continue
            cm = self.conn_masks[lay]
            weak = (cm != 0) & (np.abs(self.weights[lay]) < thresh)
            coords = np.argwhere(weak)
            if len(coords) == 0:
                continue
            # Preserve at least 1 incoming connection per active destination
            in_deg = cm.sum(axis=0)
            pick_idx = int(self.rng.integers(0, len(coords)))
            for offset in range(min(16, len(coords))):
                p, q = coords[(pick_idx + offset) % len(coords)]
                pi, qi = int(p), int(q)
                if in_deg[qi] > 1:
                    cm[pi, qi] = 0
                    self.weights[lay][pi, qi] = _F32_ZERO
                    if self.config.baldwin_plasticity and self.innate_weights:
                        self.innate_weights[lay][pi, qi] = _F32_ZERO
                    self._is_fully_dense = False
                    self._notify_pool_masks_changed()
                    return True
        return False

    def activate_recurrent_unit(self, init_std: float = 0.04) -> bool:
        """Activate the lowest dormant recurrent slot inside `rec_mask` with sparse active edges."""
        self._sync_from_pool()
        if self.rec_mask is None or self.recurrent_dim <= 0:
            return False
        dormant = np.flatnonzero(self.rec_mask <= 0.5)
        if len(dormant) == 0:
            return False
        r = int(dormant[0])
        self.rec_mask[r] = _F32_ONE
        if self.hidden_state is not None:
            self.hidden_state[r] = _F32_ZERO

        # Connect recurrent input row (INPUT_DIM + r) to active layer-0 hidden units
        dst0 = self._layer_output_active_mask(0)
        act_d0 = np.flatnonzero(dst0)
        if len(act_d0) > 0:
            n_pick = max(1, math.ceil(0.5 * len(act_d0)))
            chosen = self.rng.choice(act_d0, size=n_pick, replace=False)
            for q in chosen:
                qi = int(q)
                self.conn_masks[0][INPUT_DIM + r, qi] = 1
                v = np.float32(self.rng.normal(0.0, init_std))
                self.weights[0][INPUT_DIM + r, qi] = v
                if self.innate_weights:
                    self.innate_weights[0][INPUT_DIM + r, qi] = v

        # Connect active last-hidden units to recurrent output col (OUTPUT_DIM + r)
        src_last = self._layer_input_active_mask(len(self.weights) - 1)
        act_sl = np.flatnonzero(src_last)
        if len(act_sl) > 0:
            n_pick = max(1, math.ceil(0.5 * len(act_sl)))
            chosen = self.rng.choice(act_sl, size=n_pick, replace=False)
            for p in chosen:
                pi = int(p)
                self.conn_masks[-1][pi, OUTPUT_DIM + r] = 1
                v = np.float32(self.rng.normal(0.0, init_std))
                self.weights[-1][pi, OUTPUT_DIM + r] = v
                if self.innate_weights:
                    self.innate_weights[-1][pi, OUTPUT_DIM + r] = v

        self._is_fully_dense = self._check_fully_dense()
        self._notify_pool_masks_changed()
        return True

    def expand_hidden_layers(self, new_hidden_dims: Sequence[int]) -> None:
        """
        Expand supernet hidden capacities in-place (zero-padding dormant slots) with
        EXACT 0.0 behavioral jump! Used by BatchedBrainPool dynamic ceiling promotion (>85%).
        """
        self._sync_from_pool()
        old_hidden = self.layer_dims[1:-1]
        if len(new_hidden_dims) != len(old_hidden):
            raise ValueError("new_hidden_dims length must match existing hidden depth")
        new_h = [max(int(oh), int(nh)) for oh, nh in zip(old_hidden, new_hidden_dims, strict=True)]
        if new_h == old_hidden:
            return

        new_layer_dims = [self.layer_dims[0], *new_h, self.layer_dims[-1]]
        n_layers = len(self.weights)
        new_weights: List[np.ndarray] = []
        new_biases: List[np.ndarray] = []
        new_innate_w: List[np.ndarray] = []
        new_innate_b: List[np.ndarray] = []
        new_conn_masks: List[np.ndarray] = []

        for lay in range(n_layers):
            r_old, c_old = self.weights[lay].shape
            r_new, c_new = new_layer_dims[lay], new_layer_dims[lay + 1]
            w_n = np.zeros((r_new, c_new), dtype=np.float32)
            w_n[:r_old, :c_old] = self.weights[lay]
            b_n = np.zeros((c_new,), dtype=np.float32)
            b_n[:c_old] = self.biases[lay]
            cm_n = np.zeros((r_new, c_new), dtype=np.uint8)
            cm_n[:r_old, :c_old] = self.conn_masks[lay]
            new_weights.append(w_n)
            new_biases.append(b_n)
            new_conn_masks.append(cm_n)

            if self.config.baldwin_plasticity and self.innate_weights:
                iw_n = np.zeros((r_new, c_new), dtype=np.float32)
                iw_n[:r_old, :c_old] = self.innate_weights[lay]
                ib_n = np.zeros((c_new,), dtype=np.float32)
                ib_n[:c_old] = self.innate_biases[lay]
                new_innate_w.append(iw_n)
                new_innate_b.append(ib_n)

        new_node_masks: List[np.ndarray] = []
        for l_idx, h_n in enumerate(new_h):
            nm_old = self.node_masks[l_idx]
            nm_n = np.zeros((h_n,), dtype=np.float32)
            nm_n[: len(nm_old)] = nm_old
            new_node_masks.append(nm_n)

        self.weights = new_weights
        self.biases = new_biases
        self.conn_masks = new_conn_masks
        self.node_masks = new_node_masks
        if self.config.baldwin_plasticity and self.innate_weights:
            self.innate_weights = new_innate_w
            self.innate_biases = new_innate_b
        self.layer_dims = new_layer_dims
        if len(set(new_h)) == 1 and not self.config.custom_layers:
            self.config.width = new_h[0]
        else:
            self.config.custom_layers = list(new_h)
            self.config.width = max(new_h)
        self._param_count = sum(int(w.size + b.size) for w, b in zip(self.weights, self.biases, strict=True))
        self._traces_w = None
        self._traces_b = None
        self._abcd_x_buf.clear()
        self._abcd_y_buf.clear()
        self._abcd_m_buf.clear()
        self.last_activations = [np.zeros((dim,), dtype=np.float32) for dim in self.layer_dims]
        self._is_fully_dense = False
        self._cached_mask_stats = None

    # ------------------------------------------------------------------
    # Reward Baseline Properties & Pool Sync
    # ------------------------------------------------------------------

    @property
    def reward_baseline_event(self) -> float:
        pool = self._pool_ref
        if pool is not None:
            slot = pool._slot_map.get(id(self))
            if slot is not None and slot < len(pool._reward_baseline_cap):
                return float(pool._reward_baseline_cap[slot])
        d = self.__dict__
        if "_reward_baseline_event" in d:
            return float(d["_reward_baseline_event"])
        return float(d.get("reward_baseline_event", 0.0))

    @reward_baseline_event.setter
    def reward_baseline_event(self, value: float) -> None:
        val = float(value)
        self._reward_baseline_event = val
        pool = self._pool_ref
        if pool is not None:
            slot = pool._slot_map.get(id(self))
            if slot is not None and slot < len(pool._reward_baseline_cap):
                pool._reward_baseline_cap[slot] = np.float32(val)

    @property
    def reward_baseline_dense(self) -> float:
        pool = self._pool_ref
        if pool is not None:
            slot = pool._slot_map.get(id(self))
            if slot is not None and slot < len(pool._reward_baseline_dense_cap):
                return float(pool._reward_baseline_dense_cap[slot])
        d = self.__dict__
        if "_reward_baseline_dense" in d:
            return float(d["_reward_baseline_dense"])
        return float(d.get("reward_baseline_dense", 0.0))

    @reward_baseline_dense.setter
    def reward_baseline_dense(self, value: float) -> None:
        val = float(value)
        self._reward_baseline_dense = val
        pool = self._pool_ref
        if pool is not None:
            slot = pool._slot_map.get(id(self))
            if slot is not None and slot < len(pool._reward_baseline_dense_cap):
                pool._reward_baseline_dense_cap[slot] = np.float32(val)

    @property
    def reward_baseline(self) -> float:
        return self.reward_baseline_event + self.reward_baseline_dense

    @reward_baseline.setter
    def reward_baseline(self, value: float) -> None:
        val = float(value)
        self._reward_baseline = val
        self.reward_baseline_event = val - self.reward_baseline_dense

    def _get_readonly_weights(self) -> List[np.ndarray]:
        """Return live effective weight views/copies without flushing or mutating BatchedBrainPool."""
        pool = self._pool_ref
        if pool is not None:
            return pool.get_readonly_weights(self)
        return self.weights

    def _get_readonly_innate_weights(self) -> Optional[List[np.ndarray]]:
        """Return live innate weight views/copies without flushing or mutating BatchedBrainPool."""
        if not self.innate_weights:
            return None
        pool = self._pool_ref
        if pool is not None:
            return pool.get_readonly_innate_weights(self)
        return self.innate_weights

    def _get_readonly_biases(self) -> List[np.ndarray]:
        pool = self._pool_ref
        if pool is not None:
            return pool.get_readonly_biases(self)
        return self.biases

    def _get_readonly_hidden_state(self) -> Optional[np.ndarray]:
        if self.hidden_state is None:
            return None
        pool = self._pool_ref
        if pool is not None:
            return pool.get_readonly_hidden_state(self)
        return self.hidden_state

    def _sync_from_pool(self) -> None:
        pool = self._pool_ref
        if pool is not None:
            pool.flush_single_brain(self)
            slot = pool._slot_map.get(id(self))
            if slot is not None:
                if slot < len(pool._reward_baseline_cap):
                    self._reward_baseline_event = float(pool._reward_baseline_cap[slot])
                if slot < len(pool._reward_baseline_dense_cap):
                    self._reward_baseline_dense = float(pool._reward_baseline_dense_cap[slot])
                self._reward_baseline = self._reward_baseline_event + self._reward_baseline_dense

    @property
    def traces_w(self) -> List[np.ndarray]:
        if self._traces_w is None:
            self._traces_w = [np.zeros_like(w) for w in self.weights]
        return self._traces_w

    @traces_w.setter
    def traces_w(self, value: List[np.ndarray]) -> None:
        self._traces_w = value

    @property
    def traces_b(self) -> List[np.ndarray]:
        if self._traces_b is None:
            self._traces_b = [np.zeros_like(b) for b in self.biases]
        return self._traces_b

    @traces_b.setter
    def traces_b(self, value: List[np.ndarray]) -> None:
        self._traces_b = value

    # ------------------------------------------------------------------
    # Forward Pass (Pre-Baked W_eff + Post-Activation node_mask + Gated Rec)
    # ------------------------------------------------------------------

    def forward(self, obs: np.ndarray, explore_noise: float = 0.05) -> np.ndarray:
        """Compute 16 action outputs from 48 sensory inputs using pre-baked W_eff and update traces."""
        obs_arr = np.asarray(obs, dtype=np.float32)
        if obs_arr.shape[0] < INPUT_DIM:
            padded = np.zeros((INPUT_DIM,), dtype=np.float32)
            padded[: obs_arr.shape[0]] = obs_arr
            obs_arr = padded
        elif obs_arr.shape[0] > INPUT_DIM:
            obs_arr = obs_arr[:INPUT_DIM]

        if self.recurrent_dim > 0:
            if self.hidden_state is None:
                self.hidden_state = np.zeros((self.recurrent_dim,), dtype=np.float32)
            a = np.concatenate([obs_arr, self.hidden_state])
        else:
            a = obs_arr
        self.last_activations = [a]

        eps: Optional[np.ndarray] = None
        num_layers = len(self.weights)
        use_masks = not self._is_fully_dense

        for idx in range(num_layers):
            # Pre-baked W_eff: NEVER multiply conn_mask during forward!
            z = a @ self.weights[idx] + self.biases[idx]
            if idx < num_layers - 1:
                a = apply_activation(z, self.config.activation)
                if use_masks:
                    a = a * self.node_masks[idx]
            else:
                if explore_noise > 1e-6:
                    out_dim = z.shape[0]
                    eps = self.rng.standard_normal((out_dim,), dtype=np.float32)
                    z[:OUTPUT_DIM] = z[:OUTPUT_DIM] + eps[:OUTPUT_DIM] * np.float32(explore_noise)
                    if out_dim > OUTPUT_DIM:
                        z[OUTPUT_DIM:] = (
                            z[OUTPUT_DIM:] + eps[OUTPUT_DIM:] * np.float32(0.25 * explore_noise)
                        )
                a = np.tanh(z)
                if use_masks and self.rec_mask is not None:
                    a[OUTPUT_DIM:] *= self.rec_mask
            self.last_activations.append(a)

        out_act = self.last_activations[-1]
        if self.recurrent_dim > 0:
            alphas = self.rec_decay
            if alphas is None or self.hidden_state is None:
                raise ValueError("Recurrent BlobBrain is missing rec_decay or hidden_state")
            next_h = (_F32_ONE - alphas) * self.hidden_state + alphas * out_act[OUTPUT_DIM:]
            if use_masks and self.rec_mask is not None:
                next_h *= self.rec_mask
            self.hidden_state[:] = next_h

        # Backpropagate output sensitivity delta across layers (unbiased Node-Perturbation PG)
        decay = np.float32(0.98)
        one_minus_decay = np.float32(0.02)
        sech2 = np.maximum(np.float32(0.15), _F32_ONE - out_act * out_act)
        if eps is not None:
            delta = _umath_clip(eps, np.float32(-3.0), np.float32(3.0)) * sech2
        else:
            delta = out_act * sech2
        if use_masks and self.rec_mask is not None:
            delta[OUTPUT_DIM:] *= self.rec_mask

        tw_list = self.traces_w
        tb_list = self.traces_b
        for idx in range(num_layers - 1, -1, -1):
            pre = self.last_activations[idx][:, None]
            post_delta = delta[None, :]
            tw_list[idx] *= decay
            tw_list[idx] += one_minus_decay * (pre @ post_delta)
            tb_list[idx] *= decay
            tb_list[idx] += one_minus_decay * delta
            if idx > 0:
                hidden_act = self.last_activations[idx]
                deriv = activation_derivative(hidden_act, self.config.activation)
                delta = (delta @ self.weights[idx].T) * deriv
                if use_masks:
                    delta *= self.node_masks[idx - 1]

        return out_act[:OUTPUT_DIM]

    # ------------------------------------------------------------------
    # Online PG RL, Neuromodulated ABCD Plasticity & Social Imitation
    # ------------------------------------------------------------------

    def apply_online_learning(self, reward: float, learning_rate: float) -> None:
        """
        Update weights online during the blob's lifetime based on reward signal
        (reward-modulated backpropagated eligibility trace update).
        """
        if learning_rate <= 0.0:
            return
        if self._pool_ref is not None and id(self) in self._pool_ref._slot_map:
            self._pool_ref.apply_single_brain_learning(self, reward, learning_rate)
            return

        r = float(reward)
        is_dense = abs(r) <= 0.35
        if abs(r) < 1e-6:
            self.reward_baseline_event *= 0.96
            self.reward_baseline_dense *= 0.98
            self._reward_baseline = self.reward_baseline_event + self.reward_baseline_dense
            return
        elif is_dense:
            prev_b_dense = self.reward_baseline_dense
            self.reward_baseline_dense = 0.95 * prev_b_dense + 0.05 * r
            self.reward_baseline_event *= 0.98
            cur_baseline = prev_b_dense
        else:
            prev_b = self.reward_baseline_event
            self.reward_baseline_event = 0.90 * prev_b + 0.10 * r
            self.reward_baseline_dense *= 0.98
            cur_baseline = prev_b
        self._reward_baseline = self.reward_baseline_event + self.reward_baseline_dense

        if is_dense:
            advantage = min(2.5, max(-2.5, r - cur_baseline))
        else:
            if r > 0.0:
                raw_adv = max(0.75 * r, r - cur_baseline)
                advantage = min(2.5, max(0.0, raw_adv))
            else:
                raw_adv = min(r, r - cur_baseline)
                advantage = max(-2.5, min(0.0, raw_adv))

        step = np.float32(learning_rate * advantage * 0.18)
        half_step = np.float32(step * 0.5)
        tw_list = self.traces_w
        tb_list = self.traces_b
        use_masks = not self._is_fully_dense

        use_baldwin = self.config.baldwin_plasticity and bool(self.innate_weights)
        for idx in range(len(self.weights)):
            w = self.weights[idx]
            w += step * tw_list[idx]
            if use_baldwin:
                w_in = self.innate_weights[idx]
                w_lower = np.maximum(_F32_W_MIN, w_in - np.float32(1.5))
                w_upper = np.minimum(_F32_W_MAX, w_in + np.float32(1.5))
                np.clip(w, w_lower, w_upper, out=w)
            else:
                _umath_clip(w, _F32_W_MIN, _F32_W_MAX, out=w)
            if use_masks:
                w *= self.conn_masks[idx]

            b = self.biases[idx]
            b += half_step * tb_list[idx]
            if use_baldwin:
                b_in = self.innate_biases[idx]
                b_lower = np.maximum(_F32_B_MIN, b_in - np.float32(1.2))
                b_upper = np.minimum(_F32_B_MAX, b_in + np.float32(1.2))
                np.clip(b, b_lower, b_upper, out=b)
            else:
                _umath_clip(b, _F32_B_MIN, _F32_B_MAX, out=b)
            if use_masks:
                if idx < len(self.node_masks):
                    b *= self.node_masks[idx]
                elif self.rec_mask is not None:
                    b[OUTPUT_DIM:] *= self.rec_mask

    def record_abcd_step(
        self,
        homeo_rpe: float,
        neuromod_out: Optional[float] = None,
        auto_flush_window: int = 12,
        stage_lr_mult: float = 1.0,
    ) -> float:
        """
        Record one tick of third-factor modulatory drive M_eff(t) and layer activations
        for Soltoggio/Miconi ABCD plasticity. Automatically flushes if window reaches `auto_flush_window`.
        """
        if neuromod_out is None:
            o15 = float(self.last_activations[-1][OUT_NEUROMOD]) if len(self.last_activations[-1]) > OUT_NEUROMOD else 0.0
        else:
            o15 = float(neuromod_out)
        mod_gain = float(getattr(self.config, "abcd_modulator_gain", ABCD_MOD_GAIN))
        rpe_gain = float(getattr(self.config, "abcd_rpe_gain", ABCD_RPE_GAIN))
        m_eff = max(-ABCD_MEFF_CLIP, min(ABCD_MEFF_CLIP, mod_gain * o15 + rpe_gain * math.tanh(float(homeo_rpe))))

        n_layers = len(self.weights)
        if len(self._abcd_x_buf) != n_layers:
            self._abcd_x_buf = [[] for _ in range(n_layers)]
            self._abcd_y_buf = [[] for _ in range(n_layers)]
            self._abcd_m_buf = []

        for lay in range(n_layers):
            self._abcd_x_buf[lay].append(self.last_activations[lay].copy())
            self._abcd_y_buf[lay].append(self.last_activations[lay + 1].copy())
        self._abcd_m_buf.append(m_eff)

        if auto_flush_window > 0 and len(self._abcd_m_buf) >= auto_flush_window:
            self.flush_abcd_plasticity(stage_lr_mult=stage_lr_mult)
        return m_eff

    def flush_abcd_plasticity(
        self,
        stage_lr_mult: float = 1.0,
        lambda_w: Optional[float] = None,
        dw_cap: Optional[float] = None,
    ) -> None:
        """
        Apply Soltoggio/Miconi third-factor neuromodulated ABCD plasticity over the recorded window
        with flush decay lambda_w=0.004, Oja-like soft saturation guard (1 - (dW / 2.5)^2),
        strict Baldwin germline/somatic separation, and immediate W_eff re-bake.
        """
        t_steps = len(self._abcd_m_buf)
        if t_steps == 0:
            return
        self._sync_from_pool()

        lw = np.float32(getattr(self.config, "abcd_flush_decay", ABCD_FLUSH_DECAY) if lambda_w is None else lambda_w)
        cap = np.float32(getattr(self.config, "abcd_weight_cap", ABCD_DW_CAP) if dw_cap is None else dw_cap)
        keep_w = _F32_ONE - lw
        keep_b = _F32_ONE - _F32_HALF * lw
        inv_cap_sq = _F32_ONE / (cap * cap)
        b_cap = np.float32(1.5)
        inv_b_cap_sq = _F32_ONE / (b_cap * b_cap)

        m_arr = np.asarray(self._abcd_m_buf, dtype=np.float32)  # (T,)
        inv_t = np.float32(1.0 / float(t_steps))
        s_m = np.float32(float(np.sum(m_arr)) * float(inv_t))
        m_scaled = (m_arr * inv_t)[:, None]  # (T, 1)

        use_baldwin = self.config.baldwin_plasticity and bool(self.innate_weights)
        use_masks = not self._is_fully_dense
        st_mult = np.float32(stage_lr_mult)

        for lay in range(len(self.weights)):
            X = np.stack(self._abcd_x_buf[lay], axis=0)  # (T, rows)
            Y = np.stack(self._abcd_y_buf[lay], axis=0)  # (T, cols)
            x_bar = np.sum(m_scaled * X, axis=0)         # (rows,)
            y_bar = np.sum(m_scaled * Y, axis=0)         # (cols,)
            A = self.abcd_A[lay]
            B = self.abcd_B[lay]
            C = self.abcd_C[lay]
            D = self.abcd_D[lay]
            eff_eta = self.abcd_eta[lay] * st_mult

            if A != _F32_ZERO:
                H_mat = (m_scaled * X).T @ Y             # (rows, cols)
                abcd_mat = A * H_mat + B * x_bar[:, None] + C * y_bar[None, :] + D * s_m
            else:
                abcd_mat = B * x_bar[:, None] + C * y_bar[None, :] + D * s_m

            w_eff = self.weights[lay]
            if use_baldwin:
                w_base = self.innate_weights[lay]
                dw = w_eff - w_base
                guard = np.maximum(_F32_ZERO, _F32_ONE - (dw * dw) * inv_cap_sq)
                dw_new = _umath_clip(keep_w * dw + eff_eta * guard * abcd_mat, -cap, cap)
                w_new = _umath_clip(w_base + dw_new, _F32_W_MIN, _F32_W_MAX)
            else:
                inv_w_max_sq = _F32_ONE / (_F32_W_MAX * _F32_W_MAX)
                guard = np.maximum(_F32_ZERO, _F32_ONE - (w_eff * w_eff) * inv_w_max_sq)
                w_new = _umath_clip(w_eff + eff_eta * guard * abcd_mat, _F32_W_MIN, _F32_W_MAX)
            if use_masks:
                w_new *= self.conn_masks[lay]
            w_eff[:] = w_new

            b_eff = self.biases[lay]
            if use_baldwin:
                b_base = self.innate_biases[lay]
                db = b_eff - b_base
                b_guard = np.maximum(_F32_ZERO, _F32_ONE - (db * db) * inv_b_cap_sq)
                db_new = _umath_clip(keep_b * db + _F32_HALF * eff_eta * b_guard * (C * y_bar + D * s_m), -b_cap, b_cap)
                b_new = _umath_clip(b_base + db_new, _F32_B_MIN, _F32_B_MAX)
            else:
                inv_b_max_sq = _F32_ONE / (_F32_B_MAX * _F32_B_MAX)
                b_guard = np.maximum(_F32_ZERO, _F32_ONE - (b_eff * b_eff) * inv_b_max_sq)
                b_new = _umath_clip(
                    b_eff + _F32_HALF * eff_eta * b_guard * (C * y_bar + D * s_m),
                    _F32_B_MIN,
                    _F32_B_MAX,
                )
            if use_masks:
                if lay < len(self.node_masks):
                    b_new *= self.node_masks[lay]
                elif self.rec_mask is not None:
                    b_new[OUTPUT_DIM:] *= self.rec_mask
            b_eff[:] = b_new

        for lst in self._abcd_x_buf:
            lst.clear()
        for lst in self._abcd_y_buf:
            lst.clear()
        self._abcd_m_buf.clear()

    def apply_social_imitation_step(
        self,
        demo_actions: np.ndarray,
        imitation_lr: float,
        stage: int = STAGE_ADULT,
        channels: Sequence[int] = OBSERVABLE_IMITATION_CHANNELS,
    ) -> float:
        """
        Observational social imitation (Section 3.7):
        Nudges ONLY output-layer somatic weights/biases (leaving germline `innate_weights`
        strictly untouched!) toward a nearby demonstrator's observable motor outputs,
        with soft saturation guard and Evo-Devo stage receptivity scaling.
        Returns L2 norm of applied somatic delta.
        """
        if imitation_lr <= 0.0:
            return 0.0
        self._sync_from_pool()
        if len(self.last_activations) < 2:
            return 0.0

        h_last = self.last_activations[-2]
        own_out = self.last_activations[-1]
        demo = np.asarray(demo_actions, dtype=np.float32).ravel()
        eff_lr = np.float32(float(imitation_lr) * get_ontogenetic_imitation_mult(stage))
        if eff_lr <= _F32_ZERO:
            return 0.0

        use_baldwin = self.config.baldwin_plasticity and bool(self.innate_weights)
        use_masks = not self._is_fully_dense
        cap = np.float32(getattr(self.config, "abcd_weight_cap", ABCD_DW_CAP))
        inv_cap_sq = _F32_ONE / (cap * cap)

        w_out = self.weights[-1]
        b_out = self.biases[-1]
        w_base = self.innate_weights[-1] if use_baldwin else None
        b_base = self.innate_biases[-1] if use_baldwin else None
        cm_out = self.conn_masks[-1]

        delta_sq_sum = 0.0
        for ch in channels:
            ci = int(ch)
            if ci < 0 or ci >= OUTPUT_DIM or ci >= len(demo) or ci >= len(own_out):
                continue
            y_own = float(own_out[ci])
            err = float(demo[ci]) - y_own
            sech2 = max(0.15, 1.0 - y_own * y_own)
            grad_q = np.float32(err * sech2)

            wb_col = w_base[:, ci] if w_base is not None else _F32_ZERO
            dw_col = w_out[:, ci] - wb_col
            guard = np.maximum(_F32_ZERO, _F32_ONE - (dw_col * dw_col) * inv_cap_sq)
            step_col = eff_lr * guard * grad_q * h_last
            if use_masks:
                step_col *= cm_out[:, ci]
            dw_new = _umath_clip(dw_col + step_col, -cap, cap)
            w_new = _umath_clip(wb_col + dw_new, _F32_W_MIN, _F32_W_MAX)
            if use_masks:
                w_new *= cm_out[:, ci]
            diff = w_new - w_out[:, ci]
            delta_sq_sum += float(np.dot(diff, diff))
            w_out[:, ci] = w_new

            bb_val = float(b_base[ci]) if b_base is not None else 0.0
            db_val = float(b_out[ci]) - bb_val
            b_guard = max(0.0, 1.0 - (db_val * db_val) / 2.25)
            db_new = max(-1.5, min(1.5, db_val + 0.5 * float(eff_lr) * b_guard * float(grad_q)))
            b_out[ci] = np.float32(max(-2.5, min(2.5, bb_val + db_new)))

        return math.sqrt(delta_sq_sum)

    def decay_baldwin_plastic(
        self, plastic_keep: float, germline_keep: float = 1.0
    ) -> None:
        """Relax plastic RL drift toward innate weights while gently stabilizing the germline."""
        if not (0.0 < plastic_keep <= 1.0) or not (0.0 < germline_keep <= 1.0):
            return
        self._sync_from_pool()
        use_baldwin = self.config.baldwin_plasticity and bool(self.innate_weights)
        k_p = np.float32(plastic_keep)
        kb_p = np.float32(1.0 - 0.5 * (1.0 - float(plastic_keep)))
        if not use_baldwin:
            if 0.0 < plastic_keep < 1.0:
                for w in self.weights:
                    np.multiply(w, k_p, out=w)
                for b in self.biases:
                    np.multiply(b, kb_p, out=b)
            return
        k_g = np.float32(germline_keep)
        kb_g = np.float32(1.0 - 0.5 * (1.0 - float(germline_keep)))
        for idx in range(len(self.weights)):
            w_in = self.innate_weights[idx] if idx < len(self.innate_weights) else None
            _apply_baldwin_decay_step(self.weights[idx], w_in, k_p, k_g)
            b_in = (
                self.innate_biases[idx]
                if (self.innate_biases and idx < len(self.innate_biases))
                else None
            )
            _apply_baldwin_decay_step(self.biases[idx], b_in, kb_p, kb_g)

    # ------------------------------------------------------------------
    # Reproduction: Active-Only Hungarian Crossover, Mutation & Complexification
    # ------------------------------------------------------------------

    def clone_and_mutate(
        self,
        mutation_rate: float,
        mutation_strength: float,
        partner: Optional["BlobBrain"] = None,
        assimilation_rate: float = 0.0,
        structural_mutation: Optional[bool] = None,
    ) -> "BlobBrain":
        """
        Create an offspring brain with active-only Hungarian LSA crossover alignment,
        Gaussian weight mutation, heritable gated-recurrence & ABCD meta-parameter evolution,
        and reversible structural complexification (Ohno duplication + silent-neuron deletion
        + synapse sprout/prune). Strictly invariant when mutation_rate == 0.0!
        """
        self._sync_from_pool()
        if partner is not None:
            partner._sync_from_pool()

        can_crossover = (
            partner is not None
            and partner.layer_dims == self.layer_dims
        )
        mut_rate = float(mutation_rate)
        mut_str = float(mutation_strength)
        num_layers = len(self.weights)

        use_baldwin = self.config.baldwin_plasticity and bool(self.innate_weights)
        do_assimilate = use_baldwin and float(assimilation_rate) > 0.0
        if do_assimilate:
            a_rate = np.float32(min(0.25, max(0.0, float(assimilation_rate))))
            base_w = [
                np.clip(iw + a_rate * (w - iw), _F32_W_MIN, _F32_W_MAX)
                for w, iw in zip(self.weights, self.innate_weights, strict=False)
            ]
            base_b = (
                [
                    np.clip(ib + a_rate * (b - ib), _F32_B_MIN, _F32_B_MAX)
                    for b, ib in zip(self.biases, self.innate_biases, strict=False)
                ]
                if self.innate_biases
                else self.biases
            )
        else:
            a_rate = _F32_ZERO
            base_w = self.innate_weights if use_baldwin else self.weights
            base_b = self.innate_biases if use_baldwin else self.biases

        child_node_masks = [m.copy() for m in self.node_masks]
        child_conn_masks = [cm.copy() for cm in self.conn_masks]
        child_rec_mask = self.rec_mask.copy() if self.rec_mask is not None else None

        # Clone & align partner arrays (active-only Hungarian LSA when sparse)
        p_cm_aligned: Optional[List[np.ndarray]] = None
        if can_crossover and partner is not None:
            if do_assimilate and partner.innate_weights:
                partner_base_w = [
                    np.clip(iw + a_rate * (w - iw), _F32_W_MIN, _F32_W_MAX)
                    for w, iw in zip(partner.weights, partner.innate_weights, strict=False)
                ]
            else:
                partner_base_w = (
                    partner.innate_weights if (use_baldwin and partner.innate_weights) else partner.weights
                )
            if do_assimilate and partner.innate_biases:
                partner_base_b = [
                    np.clip(ib + a_rate * (b - ib), _F32_B_MIN, _F32_B_MAX)
                    for b, ib in zip(partner.biases, partner.innate_biases, strict=False)
                ]
            else:
                partner_base_b = (
                    partner.innate_biases if (use_baldwin and partner.innate_biases) else partner.biases
                )
            pw_aligned = [w.copy() for w in partner_base_w]
            pb_aligned = [b.copy() for b in partner_base_b]
            p_nm_aligned = [m.copy() for m in partner.node_masks]
            p_cm_aligned = [cm.copy() for cm in partner.conn_masks]

            if num_layers > 1:
                _align_partner_layers(
                    base_w,
                    base_b,
                    pw_aligned,
                    pb_aligned,
                    is_tanh=(self.config.activation == "tanh"),
                    base_node_masks=self.node_masks,
                    partner_node_masks=p_nm_aligned,
                    partner_conn_masks=p_cm_aligned,
                )

            # Combine hidden masks (disjoint active neurons inherited at 50% without zero-averaging)
            for l_idx in range(len(child_node_masks)):
                ma = self.node_masks[l_idx] > 0.5
                mb = p_nm_aligned[l_idx] > 0.5
                both = ma & mb
                only_a = ma & (~mb)
                only_b = (~ma) & mb
                if np.any(only_a) or np.any(only_b):
                    keep_a = only_a & (self.rng.random(len(ma)) < 0.5)
                    keep_b = only_b & (self.rng.random(len(ma)) < 0.5)
                    new_m = (both | keep_a | keep_b).astype(np.float32)
                    # Guarantee at least 1 active neuron
                    if not np.any(new_m > 0.5):
                        new_m = ma.astype(np.float32)
                    child_node_masks[l_idx] = new_m

            if child_rec_mask is not None and partner.rec_mask is not None:
                ra = self.rec_mask > 0.5
                rb = partner.rec_mask > 0.5
                if not np.array_equal(ra, rb):
                    disj = (ra ^ rb) & (self.rng.random(len(ra)) < 0.5)
                    child_rec_mask = ((ra & rb) | disj).astype(np.float32)

            # Density-conserving Mendelian synapse inheritance (avoids monotonic | inflation & ghost zeros)
            for lay in range(num_layers):
                cm_a = child_conn_masks[lay] != 0
                cm_b = p_cm_aligned[lay] != 0
                if np.array_equal(cm_a, cm_b):
                    continue
                if lay == 0:
                    src_a = np.ones((self.layer_dims[0],), dtype=np.bool_)
                    src_b = np.ones((self.layer_dims[0],), dtype=np.bool_)
                    if self.rec_mask is not None and partner.rec_mask is not None:
                        src_a[INPUT_DIM:] = self.rec_mask > 0.5
                        src_b[INPUT_DIM:] = partner.rec_mask > 0.5
                else:
                    src_a = self.node_masks[lay - 1] > 0.5
                    src_b = p_nm_aligned[lay - 1] > 0.5
                if lay == num_layers - 1:
                    dst_a = np.ones((self.layer_dims[-1],), dtype=np.bool_)
                    dst_b = np.ones((self.layer_dims[-1],), dtype=np.bool_)
                    if self.rec_mask is not None and partner.rec_mask is not None:
                        dst_a[OUTPUT_DIM:] = self.rec_mask > 0.5
                        dst_b[OUTPUT_DIM:] = partner.rec_mask > 0.5
                else:
                    dst_a = self.node_masks[lay] > 0.5
                    dst_b = p_nm_aligned[lay] > 0.5

                shared_endpoints = (src_a & src_b)[:, None] & (dst_a & dst_b)[None, :]
                disj_a_ep = (src_a[:, None] & dst_a[None, :]) & (~shared_endpoints)
                disj_b_ep = (src_b[:, None] & dst_b[None, :]) & (~shared_endpoints)
                xor_shared = (cm_a ^ cm_b) & shared_endpoints
                keep_xor = xor_shared & (self.rng.random(cm_a.shape) < 0.5)
                child_cm = (cm_a & cm_b) | keep_xor | (cm_a & disj_a_ep) | (cm_b & disj_b_ep)
                child_conn_masks[lay] = child_cm.astype(np.uint8)
        else:
            pw_aligned = base_w
            pb_aligned = base_b
            p_nm_aligned = self.node_masks

        # Enforce child active endpoint masks on child_conn_masks
        child_is_sparse = any(not bool(np.all(m > 0.5)) for m in child_node_masks) or (
            child_rec_mask is not None and not bool(np.all(child_rec_mask > 0.5))
        ) or any(not bool(np.all(cm != 0)) for cm in child_conn_masks)

        if child_is_sparse:
            for lay in range(num_layers):
                if lay == 0:
                    src_act = np.ones((self.layer_dims[0],), dtype=np.uint8)
                    if child_rec_mask is not None:
                        src_act[INPUT_DIM:] = (child_rec_mask > 0.5).astype(np.uint8)
                else:
                    src_act = (child_node_masks[lay - 1] > 0.5).astype(np.uint8)
                if lay == num_layers - 1:
                    dst_act = np.ones((self.layer_dims[-1],), dtype=np.uint8)
                    if child_rec_mask is not None:
                        dst_act[OUTPUT_DIM:] = (child_rec_mask > 0.5).astype(np.uint8)
                else:
                    dst_act = (child_node_masks[lay] > 0.5).astype(np.uint8)
                child_conn_masks[lay] &= src_act[:, None]
                child_conn_masks[lay] &= dst_act[None, :]

        new_weights: List[np.ndarray] = []
        new_biases: List[np.ndarray] = []

        for idx in range(num_layers):
            w = base_w[idx]
            b = base_b[idx]
            pw = pw_aligned[idx]
            pb = pb_aligned[idx]

            # Preserve incoming columns, outgoing rows, and single-parent sparse synapses from zero-dilution
            if can_crossover and child_is_sparse:
                copied = False

                def _ensure_copies() -> None:
                    nonlocal w, b, pw, pb, copied
                    if not copied:
                        w = w.copy()
                        b = b.copy()
                        pw = pw.copy()
                        pb = pb.copy()
                        copied = True

                # Outgoing rows of disjoint active hidden neurons in previous layer
                if idx > 0:
                    prev_ma = self.node_masks[idx - 1] > 0.5
                    prev_mb = p_nm_aligned[idx - 1] > 0.5
                    prev_only_a = prev_ma & (~prev_mb)
                    prev_only_b = (~prev_ma) & prev_mb
                    if np.any(prev_only_a) or np.any(prev_only_b):
                        _ensure_copies()
                        if np.any(prev_only_a):
                            pw[prev_only_a, :] = w[prev_only_a, :]
                        if np.any(prev_only_b):
                            w[prev_only_b, :] = pw[prev_only_b, :]
                elif self.rec_mask is not None and partner is not None and partner.rec_mask is not None:
                    ra = self.rec_mask > 0.5
                    rb = partner.rec_mask > 0.5
                    ra_only = ra & (~rb)
                    rb_only = (~ra) & rb
                    if np.any(ra_only) or np.any(rb_only):
                        _ensure_copies()
                        if np.any(ra_only):
                            pw[INPUT_DIM:, :][ra_only, :] = w[INPUT_DIM:, :][ra_only, :]
                        if np.any(rb_only):
                            w[INPUT_DIM:, :][rb_only, :] = pw[INPUT_DIM:, :][rb_only, :]

                # Incoming columns & biases of disjoint active hidden (or recurrent output) neurons
                if idx < num_layers - 1:
                    ma = self.node_masks[idx] > 0.5
                    mb = p_nm_aligned[idx] > 0.5
                    only_a = ma & (~mb)
                    only_b = (~ma) & mb
                    if np.any(only_a) or np.any(only_b):
                        _ensure_copies()
                        if np.any(only_a):
                            pw[:, only_a] = w[:, only_a]
                            pb[only_a] = b[only_a]
                        if np.any(only_b):
                            w[:, only_b] = pw[:, only_b]
                            b[only_b] = pb[only_b]
                elif self.rec_mask is not None and partner is not None and partner.rec_mask is not None:
                    ra = self.rec_mask > 0.5
                    rb = partner.rec_mask > 0.5
                    ra_only = ra & (~rb)
                    rb_only = (~ra) & rb
                    if np.any(ra_only) or np.any(rb_only):
                        _ensure_copies()
                        if np.any(ra_only):
                            pw[:, OUTPUT_DIM:][:, ra_only] = w[:, OUTPUT_DIM:][:, ra_only]
                            pb[OUTPUT_DIM:][ra_only] = b[OUTPUT_DIM:][ra_only]
                        if np.any(rb_only):
                            w[:, OUTPUT_DIM:][:, rb_only] = pw[:, OUTPUT_DIM:][:, rb_only]
                            b[OUTPUT_DIM:][rb_only] = pb[OUTPUT_DIM:][rb_only]

                # Single-parent sparse synapses kept by Mendelian crossover: avoid diluting with partner's 0
                if p_cm_aligned is not None:
                    c_cm = child_conn_masks[idx] != 0
                    cm_a_l = self.conn_masks[idx] != 0
                    cm_b_l = p_cm_aligned[idx] != 0
                    syn_only_a = c_cm & cm_a_l & (~cm_b_l)
                    syn_only_b = c_cm & (~cm_a_l) & cm_b_l
                    if np.any(syn_only_a) or np.any(syn_only_b):
                        _ensure_copies()
                        if np.any(syn_only_a):
                            pw[syn_only_a] = w[syn_only_a]
                        if np.any(syn_only_b):
                            w[syn_only_b] = pw[syn_only_b]

            fan_in = max(1.0, float(w.shape[0]))
            eff_mut_rate = mut_rate * min(1.0, math.sqrt(32.0 / fan_in))
            eff_mut_str = mut_str * min(1.0, math.sqrt(24.0 / fan_in))

            layer_seed = int(self.rng.integers(0, 2**31 - 1))
            new_w, new_b = mutate_neural_layer_numba(
                w, b, pw, pb, can_crossover, eff_mut_rate, eff_mut_str, layer_seed
            )

            if child_is_sparse:
                new_w *= child_conn_masks[idx]
                if can_crossover:
                    child_conn_masks[idx] &= (new_w != _F32_ZERO).astype(np.uint8)
                if idx < len(child_node_masks):
                    new_b *= child_node_masks[idx]
                elif child_rec_mask is not None:
                    new_b[OUTPUT_DIM:] *= child_rec_mask

            if new_w.size > 0:
                if child_is_sparse:
                    n_act = int(np.count_nonzero(child_conn_masks[idx]))
                    rms = float(np.sqrt(np.sum(new_w * new_w) / max(1, n_act))) if n_act > 0 else 0.0
                else:
                    rms = float(np.sqrt(np.mean(new_w * new_w)))
                if rms > 1.35:
                    new_w *= np.float32(1.35 / rms)
            _umath_clip(new_w, _F32_W_MIN, _F32_W_MAX, out=new_w)
            new_weights.append(new_w)
            new_biases.append(new_b)

        # Crossover & mutate heritable gated recurrence logits
        child_rec_logits: Optional[np.ndarray] = None
        if self.recurrent_dim > 0 and self.rec_gate_logits is not None:
            if can_crossover and partner is not None and partner.rec_gate_logits is not None:
                pick_p = self.rng.random(self.recurrent_dim) < 0.5
                child_rec_logits = np.where(pick_p, partner.rec_gate_logits, self.rec_gate_logits).astype(np.float32)
            else:
                child_rec_logits = self.rec_gate_logits.copy()
            if mut_rate > 0.0 and mut_str > 0.0 and bool(getattr(self.config, "gated_recurrence", True)):
                m_mask = self.rng.random(self.recurrent_dim) < min(0.5, mut_rate)
                if np.any(m_mask):
                    noise = self.rng.standard_normal(self.recurrent_dim, dtype=np.float32) * np.float32(mut_str * 1.5)
                    child_rec_logits = _umath_clip(
                        child_rec_logits + m_mask.astype(np.float32) * noise,
                        np.float32(REC_LOGIT_MIN),
                        np.float32(REC_LOGIT_MAX),
                    )

        # Crossover & mutate heritable ABCD plasticity parameters
        child_abcd: Dict[str, np.ndarray] = {}
        for key, attr, lo, hi in (
            ("A", "abcd_A", -1.5, 1.5),
            ("B", "abcd_B", -1.5, 1.5),
            ("C", "abcd_C", -1.5, 1.5),
            ("D", "abcd_D", -1.5, 1.5),
            ("eta", "abcd_eta", 0.001, 0.15),
        ):
            arr_self = getattr(self, attr)
            if can_crossover and partner is not None and hasattr(partner, attr):
                arr_p = getattr(partner, attr)
                if len(arr_p) == len(arr_self):
                    arr_c = (_F32_HALF * (arr_self + arr_p)).astype(np.float32)
                else:
                    arr_c = arr_self.copy()
            else:
                arr_c = arr_self.copy()
            if mut_rate > 0.0 and mut_str > 0.0 and bool(getattr(self.config, "abcd_plasticity", True)):
                m_mask = self.rng.random(len(arr_c)) < min(0.5, mut_rate)
                if np.any(m_mask):
                    scale = 0.08 * mut_str if key == "eta" else 0.5 * mut_str
                    noise = self.rng.standard_normal(len(arr_c), dtype=np.float32) * np.float32(scale)
                    arr_c = _umath_clip(arr_c + m_mask.astype(np.float32) * noise, np.float32(lo), np.float32(hi))
            child_abcd[key] = arr_c

        if use_baldwin:
            child_weights = [w.copy() for w in new_weights]
            child_biases = [b.copy() for b in new_biases]
            child = BlobBrain(
                config=self.config,
                weights=child_weights,
                biases=child_biases,
                rng=self.rng,
                _copy_arrays=False,
                innate_weights=new_weights,
                innate_biases=new_biases,
                node_masks=child_node_masks,
                conn_masks=child_conn_masks,
                rec_mask=child_rec_mask,
                rec_gate_logits=child_rec_logits,
                abcd_params=child_abcd,
            )
        else:
            child = BlobBrain(
                config=self.config,
                weights=new_weights,
                biases=new_biases,
                rng=self.rng,
                _copy_arrays=False,
                node_masks=child_node_masks,
                conn_masks=child_conn_masks,
                rec_mask=child_rec_mask,
                rec_gate_logits=child_rec_logits,
                abcd_params=child_abcd,
            )

        # Reversible structural evolution (STRICTLY skipped when mutation_rate == 0.0!)
        do_structural = (
            mut_rate > 0.0
            and (
                structural_mutation is True
                or (
                    structural_mutation is None
                    and bool(getattr(self.config, "complexification", True))
                    and max(self.layer_dims[1:-1], default=0) <= 512
                )
            )
        )
        if do_structural:
            p_dup = float(getattr(self.config, "ohno_duplication_prob", 0.045))
            p_del = float(getattr(self.config, "silent_neuron_deletion_prob", 0.04))
            p_sprout = float(getattr(self.config, "synapse_sprout_prob", 0.06))
            p_prune = float(getattr(self.config, "synapse_prune_prob", 0.06))
            if self.rng.random() < p_dup:
                child.ohno_duplicate_neuron(noise_std=0.02, antithetic=True)
            if self.rng.random() < p_del:
                child.prune_silent_neuron()
            if self.rng.random() < p_sprout:
                child.sprout_synapse()
            if self.rng.random() < p_prune:
                child.prune_weak_synapse()
            if child.recurrent_dim > 0 and child.rec_mask is not None and not bool(np.all(child.rec_mask > 0.5)):
                if self.rng.random() < 0.025:
                    child.activate_recurrent_unit()
            if not child._is_fully_dense:
                child.rebake_effective_weights()

        if self.recurrent_dim > 0 and self.hidden_state is not None:
            child.hidden_state = np.zeros((self.recurrent_dim,), dtype=np.float32)
        if partner is not None:
            child.reward_baseline_event = float(0.65 * self.reward_baseline_event + 0.35 * partner.reward_baseline_event)
        else:
            child.reward_baseline_event = float(self.reward_baseline_event)
        child.reward_baseline_dense = 0.0
        child._reward_baseline = float(child.reward_baseline_event)
        return child

    # ------------------------------------------------------------------
    # Legacy 32x12 -> 48x16 Upgrade & Config Adaptation
    # ------------------------------------------------------------------

    @classmethod
    def from_legacy_32x12(
        cls,
        legacy_source: Union["BlobBrain", Dict[str, Any], Sequence[np.ndarray]],
        biases: Optional[List[np.ndarray]] = None,
        config: Optional[NetworkConfig] = None,
        innate_weights: Optional[List[np.ndarray]] = None,
        innate_biases: Optional[List[np.ndarray]] = None,
        hidden_state: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> "BlobBrain":
        """
        Upgrade a v4 32x12 (or earlier) BlobBrain / weight list / snapshot dict cleanly into
        a 48x16 Pillar-5 BlobBrain with exact zero-padding on new inputs (32..47) and new
        outputs (12..15) while preserving recurrent input/output blocks and exact v4 behavior!
        """
        if isinstance(legacy_source, BlobBrain):
            legacy_source._sync_from_pool()
            src_w = [w.copy() for w in legacy_source.weights]
            src_b = [b.copy() for b in legacy_source.biases]
            src_iw = [w.copy() for w in legacy_source.innate_weights] if legacy_source.innate_weights else None
            src_ib = [b.copy() for b in legacy_source.innate_biases] if legacy_source.innate_biases else None
            src_cfg = config if config is not None else legacy_source.config
            src_hs = legacy_source.hidden_state.copy() if legacy_source.hidden_state is not None else hidden_state
            src_rec = legacy_source.recurrent_dim
            src_rng = rng if rng is not None else legacy_source.rng
            src_rb_ev = float(legacy_source.reward_baseline_event)
            src_rb_de = float(legacy_source.reward_baseline_dense)
        elif isinstance(legacy_source, dict):
            src_w = [np.asarray(w, dtype=np.float32) for w in legacy_source.get("weights", [])]
            src_b = [np.asarray(b, dtype=np.float32) for b in legacy_source.get("biases", [])]
            src_iw = (
                [np.asarray(w, dtype=np.float32) for w in legacy_source["innate_weights"]]
                if "innate_weights" in legacy_source
                else innate_weights
            )
            src_ib = (
                [np.asarray(b, dtype=np.float32) for b in legacy_source["innate_biases"]]
                if "innate_biases" in legacy_source
                else innate_biases
            )
            cfg_d = legacy_source.get("config", {})
            src_cfg = config if config is not None else NetworkConfig(
                depth=cfg_d.get("depth", max(1, len(src_w) - 1)),
                width=cfg_d.get("width", int(src_w[0].shape[1]) if src_w else 24),
                custom_layers=cfg_d.get("custom_layers"),
                activation=cfg_d.get("activation", "tanh"),
                recurrent_dim=cfg_d.get("recurrent_dim", cls._infer_src_recurrent_dim(src_w, src_b)),
                baldwin_plasticity=cfg_d.get("baldwin_plasticity", bool(src_iw)),
            )
            src_rec = src_cfg.get_recurrent_dim()
            src_hs = (
                np.asarray(legacy_source["hidden_state"], dtype=np.float32)
                if "hidden_state" in legacy_source
                else hidden_state
            )
            src_rng = rng
            src_rb_ev = 0.0
            src_rb_de = 0.0
        else:
            src_w = [np.asarray(w, dtype=np.float32) for w in legacy_source]
            if biases is None:
                raise ValueError("biases must be provided when passing raw weight arrays to from_legacy_32x12")
            src_b = [np.asarray(b, dtype=np.float32) for b in biases]
            src_iw = [np.asarray(w, dtype=np.float32) for w in innate_weights] if innate_weights is not None else None
            src_ib = [np.asarray(b, dtype=np.float32) for b in innate_biases] if innate_biases is not None else None
            src_rec = cls._infer_src_recurrent_dim(src_w, src_b)
            hidden_from_w = [int(w.shape[1]) for w in src_w[:-1]]
            if config is not None:
                src_cfg = config
            else:
                if len(set(hidden_from_w)) == 1:
                    src_cfg = NetworkConfig(
                        depth=len(hidden_from_w),
                        width=hidden_from_w[0],
                        recurrent_dim=src_rec,
                        baldwin_plasticity=bool(src_iw),
                    )
                else:
                    src_cfg = NetworkConfig(
                        custom_layers=hidden_from_w,
                        recurrent_dim=src_rec,
                        baldwin_plasticity=bool(src_iw),
                    )
            src_hs = hidden_state
            src_rng = rng
            src_rb_ev = 0.0
            src_rb_de = 0.0

        dst_cfg = _copy_network_config(src_cfg)
        dst_rec = dst_cfg.get_recurrent_dim()
        hidden_dims = dst_cfg.get_hidden_dims()
        dst_layer_dims = [INPUT_DIM + dst_rec, *hidden_dims, OUTPUT_DIM + dst_rec]

        dst_w = [np.zeros((dst_layer_dims[i], dst_layer_dims[i + 1]), dtype=np.float32) for i in range(len(dst_layer_dims) - 1)]
        dst_b = [np.zeros((dst_layer_dims[i + 1],), dtype=np.float32) for i in range(len(dst_layer_dims) - 1)]
        cls._copy_overlapping_layers_static(src_w, src_b, dst_w, dst_b, src_rec, dst_rec)

        dst_iw: Optional[List[np.ndarray]] = None
        dst_ib: Optional[List[np.ndarray]] = None
        if dst_cfg.baldwin_plasticity:
            if src_iw is not None and src_ib is not None:
                dst_iw = [np.zeros_like(w) for w in dst_w]
                dst_ib = [np.zeros_like(b) for b in dst_b]
                cls._copy_overlapping_layers_static(src_iw, src_ib, dst_iw, dst_ib, src_rec, dst_rec)
            else:
                dst_iw = [w.copy() for w in dst_w]
                dst_ib = [b.copy() for b in dst_b]

        brain = cls(
            config=dst_cfg,
            weights=dst_w,
            biases=dst_b,
            rng=src_rng,
            _copy_arrays=False,
            innate_weights=dst_iw,
            innate_biases=dst_ib,
        )
        if brain.recurrent_dim > 0 and src_hs is not None:
            r_cp = min(brain.recurrent_dim, len(src_hs))
            brain.hidden_state[:r_cp] = np.asarray(src_hs, dtype=np.float32)[:r_cp]
        brain.reward_baseline_event = src_rb_ev
        brain.reward_baseline_dense = src_rb_de
        brain._reward_baseline = src_rb_ev + src_rb_de
        return brain

    @staticmethod
    def _copy_overlapping_layers_static(
        src_weights: List[np.ndarray],
        src_biases: List[np.ndarray],
        dst_weights: List[np.ndarray],
        dst_biases: List[np.ndarray],
        src_rec_dim: int,
        dst_rec_dim: int,
    ) -> None:
        """Copy overlapping weight/bias blocks while cleanly separating sensor/motor vs recurrent slices."""
        num_old = len(src_weights)
        num_new = len(dst_weights)
        min_layers = min(num_old, num_new)

        for i in range(min_layers):
            old_w = src_weights[i]
            new_w = dst_weights[i]
            old_b = src_biases[i]
            new_b = dst_biases[i]

            is_first = (i == 0)
            is_last = (i == min_layers - 1) and (num_old == num_new)

            if is_first:
                old_sensor_rows = max(0, old_w.shape[0] - src_rec_dim)
                r_in = min(INPUT_DIM, old_sensor_rows, new_w.shape[0])
                c_h = min(old_w.shape[1], new_w.shape[1])
                new_w[:r_in, :c_h] = old_w[:r_in, :c_h]
                if src_rec_dim > 0 and dst_rec_dim > 0:
                    r_rec = min(src_rec_dim, dst_rec_dim)
                    new_w[INPUT_DIM : INPUT_DIM + r_rec, :c_h] = old_w[
                        old_sensor_rows : old_sensor_rows + r_rec, :c_h
                    ]
                new_b[:c_h] = old_b[:c_h]
            elif is_last:
                r_h = min(old_w.shape[0], new_w.shape[0])
                old_motor_cols = max(0, old_w.shape[1] - src_rec_dim)
                c_out = min(OUTPUT_DIM, old_motor_cols)
                new_w[:r_h, :c_out] = old_w[:r_h, :c_out]
                new_b[:c_out] = old_b[:c_out]
                if src_rec_dim > 0 and dst_rec_dim > 0:
                    c_rec = min(src_rec_dim, dst_rec_dim)
                    new_w[:r_h, OUTPUT_DIM : OUTPUT_DIM + c_rec] = old_w[
                        :r_h, old_motor_cols : old_motor_cols + c_rec
                    ]
                    new_b[OUTPUT_DIM : OUTPUT_DIM + c_rec] = old_b[
                        old_motor_cols : old_motor_cols + c_rec
                    ]
            else:
                r = min(old_w.shape[0], new_w.shape[0])
                c = min(old_w.shape[1], new_w.shape[1])
                new_w[:r, :c] = old_w[:r, :c]
                new_b[:c] = old_b[:c]

        if num_old != num_new and num_old > 0 and num_new > 0:
            old_last_w = src_weights[-1]
            new_last_w = dst_weights[-1]
            old_last_b = src_biases[-1]
            new_last_b = dst_biases[-1]
            r = min(old_last_w.shape[0], new_last_w.shape[0])
            old_motor_cols = max(0, old_last_w.shape[1] - src_rec_dim)
            c_out = min(OUTPUT_DIM, old_motor_cols)
            new_last_w[:r, :c_out] = old_last_w[:r, :c_out]
            new_last_b[:c_out] = old_last_b[:c_out]
            if src_rec_dim > 0 and dst_rec_dim > 0:
                c_rec = min(src_rec_dim, dst_rec_dim)
                new_last_w[:r, OUTPUT_DIM : OUTPUT_DIM + c_rec] = old_last_w[
                    :r, old_motor_cols : old_motor_cols + c_rec
                ]
                new_last_b[OUTPUT_DIM : OUTPUT_DIM + c_rec] = old_last_b[
                    old_motor_cols : old_motor_cols + c_rec
                ]

    def _copy_overlapping_layers(
        self,
        src_weights: List[np.ndarray],
        src_biases: List[np.ndarray],
        dst_weights: List[np.ndarray],
        dst_biases: List[np.ndarray],
        src_rec_dim: int,
        dst_rec_dim: int,
    ) -> None:
        self._copy_overlapping_layers_static(
            src_weights, src_biases, dst_weights, dst_biases, src_rec_dim, dst_rec_dim
        )

    @staticmethod
    def _copy_overlapping_conn_masks_static(
        src_masks: List[np.ndarray],
        dst_masks: List[np.ndarray],
        src_rec_dim: int,
        dst_rec_dim: int,
    ) -> None:
        """Copy overlapping sparse connection mask blocks aligned with `_copy_overlapping_layers_static`."""
        num_old = len(src_masks)
        num_new = len(dst_masks)
        if num_old == 0 or num_new == 0:
            return
        min_layers = min(num_old, num_new)
        copy_limit = min_layers if num_old == num_new else max(0, min_layers - 1)

        for i in range(copy_limit):
            old_m = src_masks[i]
            new_m = dst_masks[i]
            new_m.fill(0)
            is_first = (i == 0)
            is_last = (i == min_layers - 1) and (num_old == num_new)

            if is_first:
                old_sensor_rows = max(0, old_m.shape[0] - src_rec_dim)
                r_in = min(INPUT_DIM, old_sensor_rows, new_m.shape[0])
                c_h = min(old_m.shape[1], new_m.shape[1])
                new_m[:r_in, :c_h] = old_m[:r_in, :c_h]
                if src_rec_dim > 0 and dst_rec_dim > 0:
                    r_rec = min(src_rec_dim, dst_rec_dim)
                    new_m[INPUT_DIM : INPUT_DIM + r_rec, :c_h] = old_m[
                        old_sensor_rows : old_sensor_rows + r_rec, :c_h
                    ]
            elif is_last:
                r_h = min(old_m.shape[0], new_m.shape[0])
                old_motor_cols = max(0, old_m.shape[1] - src_rec_dim)
                c_out = min(OUTPUT_DIM, old_motor_cols)
                new_m[:r_h, :c_out] = old_m[:r_h, :c_out]
                if src_rec_dim > 0 and dst_rec_dim > 0:
                    c_rec = min(src_rec_dim, dst_rec_dim)
                    new_m[:r_h, OUTPUT_DIM : OUTPUT_DIM + c_rec] = old_m[
                        :r_h, old_motor_cols : old_motor_cols + c_rec
                    ]
            else:
                r = min(old_m.shape[0], new_m.shape[0])
                c = min(old_m.shape[1], new_m.shape[1])
                new_m[:r, :c] = old_m[:r, :c]

        if num_old != num_new:
            old_last = src_masks[-1]
            new_last = dst_masks[-1]
            new_last.fill(0)
            r = min(old_last.shape[0], new_last.shape[0])
            old_motor_cols = max(0, old_last.shape[1] - src_rec_dim)
            c_out = min(OUTPUT_DIM, old_motor_cols)
            new_last[:r, :c_out] = old_last[:r, :c_out]
            if src_rec_dim > 0 and dst_rec_dim > 0:
                c_rec = min(src_rec_dim, dst_rec_dim)
                new_last[:r, OUTPUT_DIM : OUTPUT_DIM + c_rec] = old_last[
                    :r, old_motor_cols : old_motor_cols + c_rec
                ]

    def adapt_to_config(self, new_config: NetworkConfig) -> "BlobBrain":
        """
        Adapt this brain to a new user-defined depth/width configuration,
        preserving overlapping sub-matrices of weights, sparse masks, recurrent gates, and ABCD params,
        and initializing expanded supernet neurons dormant (0.0) instead of active random weights.
        """
        self._sync_from_pool()
        adapted = BlobBrain(config=new_config, rng=self.rng)

        self._copy_overlapping_layers(
            src_weights=self.weights,
            src_biases=self.biases,
            dst_weights=adapted.weights,
            dst_biases=adapted.biases,
            src_rec_dim=self.recurrent_dim,
            dst_rec_dim=adapted.recurrent_dim,
        )

        if adapted.config.baldwin_plasticity:
            if self.config.baldwin_plasticity and self.innate_weights:
                self._copy_overlapping_layers(
                    src_weights=self.innate_weights,
                    src_biases=self.innate_biases,
                    dst_weights=adapted.innate_weights,
                    dst_biases=adapted.innate_biases,
                    src_rec_dim=self.recurrent_dim,
                    dst_rec_dim=adapted.recurrent_dim,
                )
            else:
                adapted.innate_weights = [w.copy() for w in adapted.weights]
                adapted.innate_biases = [b.copy() for b in adapted.biases]

        expanded_hidden = any(
            l_idx < len(self.node_masks) and len(adapted.node_masks[l_idx]) > len(self.node_masks[l_idx])
            for l_idx in range(len(adapted.node_masks))
        )
        expanded_rec = (
            self.rec_mask is not None
            and adapted.rec_mask is not None
            and len(adapted.rec_mask) > len(self.rec_mask)
        )
        if (not self._is_fully_dense) or (
            bool(getattr(new_config, "complexification", True)) and (expanded_hidden or expanded_rec)
        ):
            fallback_layers: set[int] = set()
            for l_idx in range(len(adapted.node_masks)):
                adapted.node_masks[l_idx].fill(_F32_ZERO)
                if l_idx < len(self.node_masks):
                    k = min(len(self.node_masks[l_idx]), len(adapted.node_masks[l_idx]))
                    adapted.node_masks[l_idx][:k] = self.node_masks[l_idx][:k]
                if not np.any(adapted.node_masks[l_idx] > 0.5):
                    init_act = min(
                        len(adapted.node_masks[l_idx]),
                        max(1, int(getattr(new_config, "initial_active_width", 16))),
                    )
                    adapted.node_masks[l_idx][:init_act] = _F32_ONE
                    fallback_layers.add(l_idx)
            if adapted.rec_mask is not None:
                adapted.rec_mask.fill(_F32_ZERO)
                if self.rec_mask is not None:
                    kr = min(len(self.rec_mask), len(adapted.rec_mask))
                    adapted.rec_mask[:kr] = self.rec_mask[:kr]
                else:
                    init_r = min(
                        len(adapted.rec_mask),
                        max(1, int(getattr(new_config, "initial_active_recurrent", 4))),
                    )
                    adapted.rec_mask[:init_r] = _F32_ONE
            if not self._is_fully_dense:
                self._copy_overlapping_conn_masks_static(
                    src_masks=self.conn_masks,
                    dst_masks=adapted.conn_masks,
                    src_rec_dim=self.recurrent_dim,
                    dst_rec_dim=adapted.recurrent_dim,
                )
                for l_idx in fallback_layers:
                    if l_idx < len(adapted.conn_masks):
                        adapted.conn_masks[l_idx].fill(1)
                    if l_idx + 1 < len(adapted.conn_masks):
                        adapted.conn_masks[l_idx + 1].fill(1)
            adapted._is_fully_dense = adapted._check_fully_dense()
            if not adapted._is_fully_dense:
                adapted.rebake_effective_weights()

        if adapted.recurrent_dim > 0 and self.recurrent_dim > 0:
            min_rec = min(self.recurrent_dim, adapted.recurrent_dim)
            if self.hidden_state is not None and adapted.hidden_state is not None:
                adapted.hidden_state[:min_rec] = self.hidden_state[:min_rec]
            if self.rec_gate_logits is not None and adapted.rec_gate_logits is not None:
                adapted.rec_gate_logits[:min_rec] = self.rec_gate_logits[:min_rec]
                adapted._mem_alphas = _sigmoid_rec_gates(adapted.rec_gate_logits)

        for attr in ("abcd_A", "abcd_B", "abcd_C", "abcd_D", "abcd_eta"):
            src_a = getattr(self, attr)
            dst_a = getattr(adapted, attr)
            k = min(len(src_a), len(dst_a))
            dst_a[:k] = src_a[:k]

        adapted.reward_baseline_event = float(self.reward_baseline_event)
        adapted.reward_baseline_dense = float(self.reward_baseline_dense)
        adapted._reward_baseline = adapted.reward_baseline_event + adapted.reward_baseline_dense
        return adapted

    def parameter_count(self) -> int:
        return self._param_count

    def to_inspector_payload(self, max_nodes_per_layer: int = INPUT_DIM) -> Dict[str, Any]:
        """Serialize activations, downsampled weights, and P5 cognitive telemetry for live UI.

        Strictly read-only: reads live pool buffers without flushing pending RL updates or
        applying Baldwin decay so WebSocket / REST inspection has zero observer effect across speeds.
        """
        ro_weights = self._get_readonly_weights()
        num_layers = len(self.last_activations)
        layers_act = []
        for l_idx, a in enumerate(self.last_activations):
            if l_idx == 0:
                cap = min(INPUT_DIM, max_nodes_per_layer)
            elif l_idx == num_layers - 1:
                cap = min(OUTPUT_DIM, max_nodes_per_layer)
            else:
                cap = max_nodes_per_layer
            layers_act.append(np.round(a[:cap].astype(np.float64), 3).tolist())

        weights_viz = []
        num_w = len(ro_weights)
        for w_idx, w in enumerate(ro_weights):
            if w_idx == 0:
                r = min(INPUT_DIM, max_nodes_per_layer)
                c = min(w.shape[1], max_nodes_per_layer)
            elif w_idx == num_w - 1:
                r = min(w.shape[0], max_nodes_per_layer)
                c = min(OUTPUT_DIM, max_nodes_per_layer)
            else:
                r = min(w.shape[0], max_nodes_per_layer)
                c = min(w.shape[1], max_nodes_per_layer)
            weights_viz.append(np.round(w[:r, :c].astype(np.float64), 2).tolist())

        disp_dims = [
            min(INPUT_DIM, self.layer_dims[0]),
            *self.layer_dims[1:-1],
            min(OUTPUT_DIM, self.layer_dims[-1]),
        ]

        return {
            "layer_dims": disp_dims,
            "activation": self.config.activation,
            "param_count": self._param_count,
            "activations": layers_act,
            "weights": weights_viz,
            "input_labels": INPUT_LABELS,
            "output_labels": OUTPUT_LABELS,
            "active_hidden_counts": self.active_hidden_counts,
            "active_hidden_count": self.active_hidden_count,
            "active_synapse_count": self.active_synapse_count,
            "active_recurrent_dim": self.active_recurrent_dim,
            "recurrent_dim": self.recurrent_dim,
            "clune_metabolic_cost": round(self.metabolic_cost(readonly=True), 6),
            "modularity_q": round(self.spectral_modularity_q(readonly=True), 4),
            "abcd_params": {
                "A": np.round(self.abcd_A.astype(np.float64), 3).tolist(),
                "B": np.round(self.abcd_B.astype(np.float64), 3).tolist(),
                "C": np.round(self.abcd_C.astype(np.float64), 3).tolist(),
                "D": np.round(self.abcd_D.astype(np.float64), 3).tolist(),
                "eta": np.round(self.abcd_eta.astype(np.float64), 4).tolist(),
            },
        }

    def __getstate__(self) -> Dict[str, Any]:
        if getattr(self, "_pool_ref", None) is not None:
            self._sync_from_pool()
        state = self.__dict__.copy()
        state["_pool_ref"] = None
        state["_cached_mask_stats"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._pool_ref = None
        self._cached_mask_stats = None
        if "_reward_baseline_event" not in self.__dict__:
            self._reward_baseline_event = float(self.__dict__.get("reward_baseline_event", 0.0))
        if "_reward_baseline_dense" not in self.__dict__:
            self._reward_baseline_dense = float(self.__dict__.get("reward_baseline_dense", 0.0))
        if "_reward_baseline" not in self.__dict__:
            self._reward_baseline = self._reward_baseline_event + self._reward_baseline_dense

    def to_snapshot_dict(self) -> Dict[str, Any]:
        """Fast in-memory snapshot preserving float32/uint8 NumPy arrays without Python boxing."""
        self._sync_from_pool()
        res: Dict[str, Any] = {
            "config": self.config.to_dict(),
            "layer_dims": list(self.layer_dims),
            "weights": [w.copy() for w in self.weights],
            "biases": [b.copy() for b in self.biases],
            "abcd_params": {
                "A": self.abcd_A.copy(),
                "B": self.abcd_B.copy(),
                "C": self.abcd_C.copy(),
                "D": self.abcd_D.copy(),
                "eta": self.abcd_eta.copy(),
            },
            "reward_baseline_event": float(self.reward_baseline_event),
            "reward_baseline_dense": float(self.reward_baseline_dense),
        }
        if not self._is_fully_dense:
            res["node_masks"] = [m.copy() for m in self.node_masks]
            res["conn_masks"] = [cm.copy() for cm in self.conn_masks]
            if self.rec_mask is not None:
                res["rec_mask"] = self.rec_mask.copy()
        if self.config.baldwin_plasticity and self.innate_weights:
            res["innate_weights"] = [w.copy() for w in self.innate_weights]
            res["innate_biases"] = [b.copy() for b in self.innate_biases]
        if self.recurrent_dim > 0:
            if self.hidden_state is not None:
                res["hidden_state"] = self.hidden_state.copy()
            if self.rec_gate_logits is not None:
                res["rec_gate_logits"] = self.rec_gate_logits.copy()
        return res

    def to_dict(self, *, readonly: bool = False, compact: bool = False) -> Dict[str, Any]:
        if readonly:
            weights = self._get_readonly_weights()
            biases = self._get_readonly_biases()
            innate_weights = self._get_readonly_innate_weights()
            hidden_state = self._get_readonly_hidden_state()
        else:
            self._sync_from_pool()
            weights = self.weights
            biases = self.biases
            innate_weights = self.innate_weights
            hidden_state = self.hidden_state

        def _ser_small(arr: np.ndarray, decimals: int = 5) -> Any:
            if not compact:
                return arr.tolist()
            rounded = np.round(arr.astype(np.float64), decimals)
            return [0 if v == 0.0 else v for v in rounded.tolist()]

        def _ser_f(arr: np.ndarray) -> Any:
            return _encode_compact_array(arr, kind="f16") if compact else arr.tolist()

        def _ser_mask_f(arr: np.ndarray) -> Any:
            return _encode_compact_array(arr > 0.5, kind="u1") if compact else arr.tolist()

        def _ser_mask_u8(arr: np.ndarray) -> Any:
            return _encode_compact_array(arr, kind="u1") if compact else arr.tolist()

        rb_ev = float(self.reward_baseline_event)
        rb_de = float(self.reward_baseline_dense)
        res: Dict[str, Any] = {
            "config": self.config.to_dict(),
            "layer_dims": list(self.layer_dims),
            "weights": [_ser_f(w) for w in weights],
            "biases": [_ser_f(b) for b in biases],
            "abcd_params": {
                "A": _ser_small(self.abcd_A, 4),
                "B": _ser_small(self.abcd_B, 4),
                "C": _ser_small(self.abcd_C, 4),
                "D": _ser_small(self.abcd_D, 4),
                "eta": _ser_small(self.abcd_eta, 5),
            },
            "reward_baseline_event": round(rb_ev, 6) if compact else rb_ev,
            "reward_baseline_dense": round(rb_de, 6) if compact else rb_de,
        }
        if not self._is_fully_dense:
            res["node_masks"] = [_ser_mask_f(m) for m in self.node_masks]
            res["conn_masks"] = [_ser_mask_u8(cm) for cm in self.conn_masks]
            if self.rec_mask is not None:
                res["rec_mask"] = _ser_mask_f(self.rec_mask)
        if self.config.baldwin_plasticity and innate_weights:
            res["innate_weights"] = [_ser_f(w) for w in innate_weights]
            res["innate_biases"] = [_ser_f(b) for b in self.innate_biases]
        if self.recurrent_dim > 0:
            if hidden_state is not None:
                res["hidden_state"] = _ser_f(hidden_state)
            if self.rec_gate_logits is not None:
                res["rec_gate_logits"] = _ser_f(self.rec_gate_logits)
        return res

    @classmethod
    def from_dict(cls, data: Dict[str, Any], rng: Optional[np.random.Generator] = None) -> "BlobBrain":
        cfg_data = data.get("config", {})
        if not isinstance(cfg_data, dict):
            cfg_data = {}
        cfg_fields = getattr(NetworkConfig, "__dataclass_fields__", {})
        cfg_kwargs: Dict[str, Any] = {}
        default_cfg = NetworkConfig()
        for fname in cfg_fields:
            if fname not in cfg_data:
                continue
            raw_v = cfg_data[fname]
            if fname == "custom_layers":
                cfg_kwargs[fname] = [int(x) for x in raw_v] if isinstance(raw_v, (list, tuple)) else None
            else:
                def_v = getattr(default_cfg, fname)
                if isinstance(def_v, bool):
                    cfg_kwargs[fname] = bool(raw_v)
                elif isinstance(def_v, int):
                    cfg_kwargs[fname] = int(raw_v)
                elif isinstance(def_v, float):
                    cfg_kwargs[fname] = float(raw_v)
                elif isinstance(def_v, str):
                    cfg_kwargs[fname] = str(raw_v)
                else:
                    cfg_kwargs[fname] = raw_v
        cfg = NetworkConfig(**cfg_kwargs)

        weights = [_decode_array(w, np.float32) for w in data.get("weights", [])]
        biases = [_decode_array(b, np.float32) for b in data.get("biases", [])]
        innate_w = [_decode_array(w, np.float32) for w in data["innate_weights"]] if "innate_weights" in data else None
        innate_b = [_decode_array(b, np.float32) for b in data["innate_biases"]] if "innate_biases" in data else None

        # Automatically upgrade legacy 32x12 snapshots via exact zero-padding!
        if weights and (weights[0].shape[0] - cfg.get_recurrent_dim()) < INPUT_DIM:
            upgraded = cls.from_legacy_32x12(
                weights,
                biases=biases,
                config=cfg,
                innate_weights=innate_w,
                innate_biases=innate_b,
                hidden_state=_decode_array(data["hidden_state"], np.float32) if "hidden_state" in data else None,
                rng=rng,
            )
            if "reward_baseline_event" in data:
                upgraded.reward_baseline_event = float(data["reward_baseline_event"])
            if "reward_baseline_dense" in data:
                upgraded.reward_baseline_dense = float(data["reward_baseline_dense"])
            return upgraded

        node_masks = [_decode_array(m, np.float32) for m in data["node_masks"]] if "node_masks" in data else None
        conn_masks = [_decode_array(cm, np.uint8) for cm in data["conn_masks"]] if "conn_masks" in data else None
        rec_mask = _decode_array(data["rec_mask"], np.float32) if "rec_mask" in data else None
        rec_gate_logits = _decode_array(data["rec_gate_logits"], np.float32) if "rec_gate_logits" in data else None
        abcd_raw = data.get("abcd_params")
        abcd_params = (
            {k: _decode_array(v, np.float32) for k, v in abcd_raw.items()}
            if isinstance(abcd_raw, dict)
            else None
        )

        brain = cls(
            config=cfg,
            weights=weights,
            biases=biases,
            rng=rng,
            _copy_arrays=True,
            innate_weights=innate_w,
            innate_biases=innate_b,
            node_masks=node_masks,
            conn_masks=conn_masks,
            rec_mask=rec_mask,
            rec_gate_logits=rec_gate_logits,
            abcd_params=abcd_params,
        )
        if brain.recurrent_dim > 0 and "hidden_state" in data and brain.hidden_state is not None:
            hs = _decode_array(data["hidden_state"], np.float32)
            if hs.shape == (brain.recurrent_dim,):
                brain.hidden_state[:] = hs
        if "reward_baseline_event" in data:
            brain.reward_baseline_event = float(data["reward_baseline_event"])
        if "reward_baseline_dense" in data:
            brain.reward_baseline_dense = float(data["reward_baseline_dense"])
        return brain


# ---------------------------------------------------------------------------
# BatchedBrainPool: Pre-Baked W_eff, Fused Numba Forward+Trace, ABCD & Promotion
# ---------------------------------------------------------------------------

_COMPACT_MAX_DECOMPRESSED_BYTES: int = 16 * 1024 * 1024
_COMPACT_MAX_ELEMENTS: int = 4_000_000


def _encode_compact_array(arr: np.ndarray, *, kind: str = "f16") -> Dict[str, Any]:
    """Encode a NumPy tensor as a compact tagged base64 (+zlib when smaller) JSON object."""
    shape = [int(d) for d in arr.shape]
    if kind == "u1":
        raw = np.packbits((arr != 0).astype(np.uint8, copy=False).ravel()).tobytes()
        comp = zlib.compress(raw, level=6)
        if len(comp) < len(raw):
            tag, payload = "u1z", comp
        else:
            tag, payload = "u1", raw
    elif kind == "f32":
        raw = np.ascontiguousarray(arr, dtype=np.dtype("<f4")).tobytes()
        comp = zlib.compress(raw, level=6)
        if len(comp) < len(raw):
            tag, payload = "f32z", comp
        else:
            tag, payload = "f32", raw
    else:
        raw = np.ascontiguousarray(arr, dtype=np.dtype("<f2")).tobytes()
        comp = zlib.compress(raw, level=6)
        if len(comp) < len(raw):
            tag, payload = "f16z", comp
        else:
            tag, payload = "f16", raw
    return {
        "dtype": tag,
        "shape": shape,
        "b64": base64.b64encode(payload).decode("ascii"),
    }


def _decode_array(obj: Any, dtype: Any) -> np.ndarray:
    """Decode either a compact tagged base64 tensor dict or a legacy nested JSON list."""
    if isinstance(obj, dict) and "b64" in obj and "dtype" in obj and "shape" in obj:
        tag = str(obj["dtype"])
        raw_shape = obj["shape"]
        if not isinstance(raw_shape, (list, tuple)) or len(raw_shape) > 4:
            raise ValueError("Invalid compact array shape")
        shape = tuple(int(d) for d in raw_shape)
        if any(d < 0 for d in shape):
            raise ValueError("Negative compact array dimension")
        n_elem = 1
        for d in shape:
            n_elem *= d
            if n_elem > _COMPACT_MAX_ELEMENTS:
                raise ValueError("Compact array exceeds element cap")
        b64_val = obj["b64"]
        if not isinstance(b64_val, str):
            raise ValueError("Compact array b64 field must be a string")
        raw = base64.b64decode(b64_val.encode("ascii"), validate=True)
        if tag.endswith("z"):
            decomp = zlib.decompressobj()
            buf = decomp.decompress(raw, _COMPACT_MAX_DECOMPRESSED_BYTES + 1)
            if len(buf) > _COMPACT_MAX_DECOMPRESSED_BYTES or not decomp.eof:
                raise ValueError("Compact array decompressed payload exceeds limit or is truncated")
            base_tag = tag[:-1]
        else:
            buf = raw
            base_tag = tag

        if base_tag == "u1":
            need_bytes = (n_elem + 7) // 8
            if len(buf) < need_bytes:
                raise ValueError("Compact bitpacked array buffer too short")
            unpacked = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), count=n_elem)
            return unpacked.reshape(shape).astype(dtype, copy=True)
        if base_tag == "f16":
            if len(buf) != n_elem * 2:
                raise ValueError("Compact f16 array byte length mismatch")
            return np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(shape).astype(dtype, copy=True)
        if base_tag == "f32":
            if len(buf) != n_elem * 4:
                raise ValueError("Compact f32 array byte length mismatch")
            return np.frombuffer(buf, dtype=np.dtype("<f4")).reshape(shape).astype(dtype, copy=True)
        if base_tag == "u8":
            if len(buf) != n_elem:
                raise ValueError("Compact u8 array byte length mismatch")
            return np.frombuffer(buf, dtype=np.uint8).reshape(shape).astype(dtype, copy=True)
        raise ValueError(f"Unsupported compact array dtype: {tag!r}")
    return np.asarray(obj, dtype=dtype)


class BatchedBrainPool:
    """
    Zero-copy vectorized batch executor for all living BlobBrains sharing a supernet topology.
    Maintains pre-baked W_eff (_W_cap) so per-tick forward NEVER multiplies conn_mask,
    runs L1-cache-resident fused Numba forward + gated recurrence + ring-buffer trace recording,
    supports third-factor neuromodulated ABCD plasticity, vectorized Clune wiring costs,
    and unbounded dynamic hidden-layer ceiling promotion (>85% utilization).
    """

    def __init__(self) -> None:
        self._bound_ids: List[int] = []
        self._slot_map: Dict[int, int] = {}
        self._layer_dims: List[int] = []
        self._capacity: int = 0
        self._ring_ptr: int = 0
        self._abcd_ptr: int = 0
        self._current_trace_rank: int = _TRACE_RANK
        self._has_pending_w_updates: bool = False
        self._recurrent_dim: int = 0
        self._mem_alphas: np.ndarray = np.empty((0,), dtype=np.float32)
        self._rec_alphas_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._rec_mask_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._H_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._in_buf_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)

        self._W_cap: List[np.ndarray] = []
        self._B_cap: List[np.ndarray] = []
        self._TB_cap: List[np.ndarray] = []
        self._W_innate_cap: List[np.ndarray] = []
        self._B_innate_cap: List[np.ndarray] = []
        self._node_masks_cap: List[np.ndarray] = []
        self._conn_masks_cap: List[np.ndarray] = []
        self._A_hist_cap: List[np.ndarray] = []
        self._D_hist_cap: List[np.ndarray] = []
        self._Y_out_hist_cap: np.ndarray = np.empty((0, 0, 0), dtype=np.float32)
        self._M_eff_hist_cap: np.ndarray = np.empty((0, _TRACE_RANK), dtype=np.float32)
        self._abcd_A_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._abcd_B_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._abcd_C_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._abcd_D_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._abcd_eta_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._Z_cap: List[np.ndarray] = []
        self._D_back_cap: List[np.ndarray] = []
        self._EW_res_cap: List[np.ndarray] = []
        self._res_scale_cap: np.ndarray = np.empty((0,), dtype=np.float32)
        self._res_accum_cap: np.ndarray = np.empty((0,), dtype=np.float32)
        self._trace_weights_cap: np.ndarray = np.empty((0, _TRACE_RANK), dtype=np.float32)
        self._accum_coef_cap: np.ndarray = np.empty((0, _TRACE_RANK), dtype=np.float32)
        self._last_out_cap: np.ndarray = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        self._out_valid_cap: np.ndarray = np.empty((0,), dtype=np.bool_)
        self._noise_buf_cap: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._eps_buf_cap: np.ndarray = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        self._reward_baseline_cap: np.ndarray = np.empty((0,), dtype=np.float32)
        self._reward_baseline_dense_cap: np.ndarray = np.empty((0,), dtype=np.float32)
        self._matmul_buf: List[np.ndarray] = []
        self._a_scaled_buf: List[np.ndarray] = []
        self._live_max_h: List[int] = []
        self._live_max_r: int = 0
        self._all_dense: bool = True
        self._masks_dirty: bool = False
        self._compact_w_dirty: bool = False
        self._innate_compact_dirty: bool = False
        self._last_abcd_lambda_w: float = ABCD_FLUSH_DECAY
        self._last_abcd_dw_cap: float = ABCD_DW_CAP
        self._last_abcd_has_stage_mults: bool = False
        self._last_bound_brains: Optional[List[BlobBrain]] = None
        self._last_epoch: int = -1

        # Dynamic compact L3-resident backing tensors (pad8(live_h) when sparse; alias logical when dense)
        self._use_compact: bool = False
        self._c_dims: List[int] = []
        self._c_W: List[np.ndarray] = []
        self._c_W_in: List[np.ndarray] = []
        self._c_cm: List[np.ndarray] = []
        self._c_EW: List[np.ndarray] = []
        self._c_A_hist: List[np.ndarray] = []
        self._c_D_hist: List[np.ndarray] = []
        self._c_Y_hist: np.ndarray = _EMPTY_3D_F32
        self._c_Z: List[np.ndarray] = []

        # Pre-allocated zero-malloc scratch buffers for flush / RL / imitation / complexity kernels
        self._flush_dw_row_buf: np.ndarray = _EMPTY_F32_2D
        self._abcd_x_bar_buf: np.ndarray = _EMPTY_F32_2D
        self._abcd_y_bar_buf: np.ndarray = _EMPTY_F32_2D
        self._abcd_h_row_buf: np.ndarray = _EMPTY_F32_2D
        self._abcd_stage_mult_buf: np.ndarray = _EMPTY_F32_1D
        self._rl_steps_buf: np.ndarray = _EMPTY_F32_1D
        self._im_stu_buf: np.ndarray = _EMPTY_I32_1D
        self._im_demo_buf: np.ndarray = _EMPTY_I32_1D
        self._im_lr_buf: np.ndarray = _EMPTY_F32_1D
        self._comp_neurons_buf: np.ndarray = _EMPTY_I32_1D
        self._comp_syn_buf: np.ndarray = _EMPTY_I32_1D
        self._comp_rec_buf: np.ndarray = _EMPTY_I32_1D
        self._comp_l1_buf: np.ndarray = _EMPTY_F64_1D
        self._comp_meta_buf: np.ndarray = _EMPTY_F64_1D
        self._comp_min_buf: np.ndarray = _EMPTY_F64_1D

        self.W_batch: List[np.ndarray] = []
        self.B_batch: List[np.ndarray] = []
        self.TB_batch: List[np.ndarray] = []

    def __getstate__(self) -> Dict[str, Any]:
        """Flush all pending PG/ABCD/compact weights and baselines before pickling; never serialize raw id(br) maps."""
        if self._bound_ids:
            self.flush_all()
        return {}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__init__()

    def _sync_reward_baselines_to_brains(self) -> None:
        """Copy live pooled reward baselines back onto bound BlobBrain instances."""
        brains = getattr(self, "_last_bound_brains", None)
        if not brains:
            return
        rb_cap = getattr(self, "_reward_baseline_cap", None)
        rb_dense_cap = getattr(self, "_reward_baseline_dense_cap", None)
        if rb_cap is None or len(rb_cap) == 0:
            return
        slot_map = self._slot_map
        rb_len = len(rb_cap)
        rb_d_len = len(rb_dense_cap) if rb_dense_cap is not None else 0
        for b in brains:
            sl = slot_map.get(id(b))
            if sl is not None and sl < rb_len:
                val_ev = float(rb_cap[sl])
                val_de = float(rb_dense_cap[sl]) if (rb_dense_cap is not None and sl < rb_d_len) else float(b._reward_baseline_dense)
                b._reward_baseline_event = val_ev
                b._reward_baseline_dense = val_de
                b._reward_baseline = val_ev + val_de

    def _on_brain_masks_changed(self, brain: BlobBrain) -> None:
        """Patch a single mutated brain's logical weights/masks into compact backing without clobbering peers."""
        self._masks_dirty = True
        if not self._use_compact or not self._c_W:
            return
        slot = self._slot_map.get(id(brain))
        if slot is None:
            return
        has_in = bool(self._W_innate_cap) and bool(self._c_W_in)
        has_cm = bool(self._conn_masks_cap) and bool(self._c_cm)
        for lay in range(len(self._c_W)):
            cr, cc = self._c_dims[lay], self._c_dims[lay + 1]
            self._c_W[lay][slot] = self._W_cap[lay][slot, :cr, :cc]
            if has_in:
                self._c_W_in[lay][slot] = self._W_innate_cap[lay][slot, :cr, :cc]
            if has_cm:
                self._c_cm[lay][slot] = self._conn_masks_cap[lay][slot, :cr, :cc]

    def _sync_compact_to_logical(self, n: int, sync_innate: bool = False) -> None:
        """Copy compact L3 backing weights back into full logical `_W_cap` (only on flush/sync/checkpoint)."""
        if not self._use_compact or n <= 0 or not self._c_W:
            return
        use_par = n >= _PARALLEL_N_THRESHOLD
        has_in = (sync_innate or self._innate_compact_dirty) and bool(self._W_innate_cap) and bool(self._c_W_in)
        for lay in range(len(self._c_W)):
            cr = self._c_dims[lay]
            cc = self._c_dims[lay + 1]
            if use_par:
                _copy_3d_block_parallel(self._c_W[lay], self._W_cap[lay], n, cr, cc)
                if has_in:
                    _copy_3d_block_parallel(self._c_W_in[lay], self._W_innate_cap[lay], n, cr, cc)
            else:
                _copy_3d_block_serial(self._c_W[lay], self._W_cap[lay], n, cr, cc)
                if has_in:
                    _copy_3d_block_serial(self._c_W_in[lay], self._W_innate_cap[lay], n, cr, cc)
        if has_in:
            self._innate_compact_dirty = False
        self._compact_w_dirty = False

    def _sync_conn_masks_logical_to_compact(self, n: int) -> None:
        """Copy only `_conn_masks_cap` into `_c_cm` without overwriting live compact somatic `_c_W`."""
        if not self._use_compact or n <= 0 or not self._c_cm or not self._conn_masks_cap:
            return
        use_par = n >= _PARALLEL_N_THRESHOLD
        for lay in range(len(self._c_cm)):
            cr = self._c_dims[lay]
            cc = self._c_dims[lay + 1]
            if use_par:
                _copy_3d_block_u8_parallel(self._conn_masks_cap[lay], self._c_cm[lay], n, cr, cc)
            else:
                _copy_3d_block_u8_serial(self._conn_masks_cap[lay], self._c_cm[lay], n, cr, cc)

    def _sync_logical_to_compact(self, n: int) -> None:
        """Copy logical `_W_cap`/`_W_innate_cap`/`_conn_masks_cap` into compact L3 backing buffers."""
        if not self._use_compact or n <= 0 or not self._c_W:
            return
        use_par = n >= _PARALLEL_N_THRESHOLD
        has_in = bool(self._W_innate_cap) and bool(self._c_W_in)
        has_cm = bool(self._conn_masks_cap) and bool(self._c_cm)
        for lay in range(len(self._c_W)):
            cr = self._c_dims[lay]
            cc = self._c_dims[lay + 1]
            if use_par:
                _copy_3d_block_parallel(self._W_cap[lay], self._c_W[lay], n, cr, cc)
                if has_in:
                    _copy_3d_block_parallel(self._W_innate_cap[lay], self._c_W_in[lay], n, cr, cc)
                if has_cm:
                    _copy_3d_block_u8_parallel(self._conn_masks_cap[lay], self._c_cm[lay], n, cr, cc)
            else:
                _copy_3d_block_serial(self._W_cap[lay], self._c_W[lay], n, cr, cc)
                if has_in:
                    _copy_3d_block_serial(self._W_innate_cap[lay], self._c_W_in[lay], n, cr, cc)
                if has_cm:
                    _copy_3d_block_u8_serial(self._conn_masks_cap[lay], self._c_cm[lay], n, cr, cc)
        self._compact_w_dirty = False
        self._innate_compact_dirty = False

    def _sync_compact_layout(self, n: int) -> None:
        """Ensure compact backing stride `pad8(live_h)` is allocated and up-to-date (zero behavioral jump)."""
        dims = self._layer_dims
        if not dims:
            return
        num_layers = len(dims) - 1
        if self._all_dense or max(dims) > 512 or len(dims) not in (3, 4):
            target_dims = list(dims)
        else:
            c_r = (
                min(self._recurrent_dim, max(8, ((self._live_max_r + 7) // 8) * 8))
                if self._recurrent_dim > 0
                else 0
            )
            c_h = [
                min(dims[l_idx + 1], max(16, ((self._live_max_h[l_idx] + 7) // 8) * 8))
                for l_idx in range(len(self._live_max_h))
            ]
            target_dims = [INPUT_DIM + c_r, *c_h, OUTPUT_DIM + c_r]

        # Monotonic backing growth within the same topology prevents thrashing
        if (
            self._use_compact
            and len(self._c_dims) == len(target_dims)
            and len(self._c_W) == num_layers
            and self._c_W[0].shape[0] == self._capacity
        ):
            target_dims = [
                min(dims[k], max(self._c_dims[k], target_dims[k]))
                for k in range(len(target_dims))
            ]
            if target_dims == self._c_dims:
                return

        if target_dims == dims:
            if self._use_compact and n > 0 and self._c_W:
                self._sync_compact_to_logical(n, sync_innate=self._innate_compact_dirty)
                for lay in range(num_layers):
                    cr, cc = self._c_dims[lay], self._c_dims[lay + 1]
                    self._A_hist_cap[lay][:n, :, :cr] = self._c_A_hist[lay][:n]
                    self._D_hist_cap[lay][:n, :, :cc] = self._c_D_hist[lay][:n]
                    if self._EW_res_cap and self._c_EW:
                        self._EW_res_cap[lay][:n, :cr, :cc] = self._c_EW[lay][:n]
                self._Y_out_hist_cap[:n, :, : self._c_dims[-1]] = self._c_Y_hist[:n]
            self._use_compact = False
            self._innate_compact_dirty = False
            self._c_dims = list(dims)
            self._c_W = self._W_cap
            self._c_W_in = self._W_innate_cap
            self._c_cm = self._conn_masks_cap
            self._c_EW = self._EW_res_cap
            self._c_A_hist = self._A_hist_cap
            self._c_D_hist = self._D_hist_cap
            self._c_Y_hist = self._Y_out_hist_cap
            self._c_Z = self._Z_cap
            return

        # Allocate compact L3-resident backing tensors
        cap = self._capacity
        tr = self._current_trace_rank
        use_carry = bool(self._EW_res_cap)
        has_in = bool(self._W_innate_cap)
        was_compact = self._use_compact and len(self._c_W) == num_layers and len(self._c_dims) == len(target_dims)
        old_c_dims = list(self._c_dims) if was_compact else []
        old_c_W = self._c_W
        old_c_W_in = self._c_W_in
        old_c_EW = self._c_EW
        old_c_A = self._c_A_hist
        old_c_D = self._c_D_hist
        old_c_Y = self._c_Y_hist

        new_c_W: List[np.ndarray] = []
        new_c_W_in: List[np.ndarray] = []
        new_c_cm: List[np.ndarray] = []
        new_c_EW: List[np.ndarray] = []
        new_c_A: List[np.ndarray] = []
        new_c_D: List[np.ndarray] = []
        new_c_Z: List[np.ndarray] = []
        cohort_cap = len(self._Z_cap[0]) if self._Z_cap else cap

        for lay in range(num_layers):
            cr, cc = target_dims[lay], target_dims[lay + 1]
            cw = np.zeros((cap, cr, cc), dtype=np.float32)
            ccm = np.zeros((cap, cr, cc), dtype=np.uint8)
            ca = np.zeros((cap, tr, cr), dtype=np.float32)
            cd = np.zeros((cap, tr, cc), dtype=np.float32)
            cz = np.empty((cohort_cap, 1, cc), dtype=np.float32)
            cew = np.zeros((cap, cr, cc), dtype=np.float32) if use_carry else None
            cwi = np.zeros((cap, cr, cc), dtype=np.float32) if has_in else None

            if n > 0:
                cw[:n] = self._W_cap[lay][:n, :cr, :cc]
                ccm[:n] = self._conn_masks_cap[lay][:n, :cr, :cc]
                if has_in and cwi is not None:
                    cwi[:n] = self._W_innate_cap[lay][:n, :cr, :cc]
                if was_compact:
                    ocr = min(cr, old_c_dims[lay])
                    occ = min(cc, old_c_dims[lay + 1])
                    cw[:n, :ocr, :occ] = old_c_W[lay][:n, :ocr, :occ]
                    if has_in and cwi is not None and old_c_W_in:
                        cwi[:n, :ocr, :occ] = old_c_W_in[lay][:n, :ocr, :occ]
                    ca[:n, :, :ocr] = old_c_A[lay][:n, :, :ocr]
                    cd[:n, :, :occ] = old_c_D[lay][:n, :, :occ]
                    if use_carry and cew is not None and old_c_EW:
                        cew[:n, :ocr, :occ] = old_c_EW[lay][:n, :ocr, :occ]
                else:
                    ca[:n] = self._A_hist_cap[lay][:n, :, :cr]
                    cd[:n] = self._D_hist_cap[lay][:n, :, :cc]
                    if use_carry and cew is not None:
                        cew[:n] = self._EW_res_cap[lay][:n, :cr, :cc]
            new_c_W.append(cw)
            new_c_cm.append(ccm)
            new_c_A.append(ca)
            new_c_D.append(cd)
            new_c_Z.append(cz)
            if use_carry and cew is not None:
                new_c_EW.append(cew)
            if has_in and cwi is not None:
                new_c_W_in.append(cwi)

        new_c_Y = np.zeros((cap, tr, target_dims[-1]), dtype=np.float32)
        if n > 0:
            if was_compact:
                oc_out = min(target_dims[-1], old_c_dims[-1])
                new_c_Y[:n, :, :oc_out] = old_c_Y[:n, :, :oc_out]
            else:
                new_c_Y[:n] = self._Y_out_hist_cap[:n, :, : target_dims[-1]]

        self._c_W = new_c_W
        self._c_W_in = new_c_W_in
        self._c_cm = new_c_cm
        self._c_EW = new_c_EW
        self._c_A_hist = new_c_A
        self._c_D_hist = new_c_D
        self._c_Y_hist = new_c_Y
        self._c_Z = new_c_Z
        self._c_dims = target_dims
        self._use_compact = True

    def invalidate(self) -> None:
        if self._bound_ids:
            if self._has_pending_w_updates:
                self.flush_weights()
            else:
                if self._use_compact:
                    self._sync_compact_to_logical(len(self._bound_ids))
                self._sync_reward_baselines_to_brains()
        self._bound_ids = []
        self._slot_map.clear()
        self._ring_ptr = 0
        self._abcd_ptr = 0
        self._has_pending_w_updates = False
        self._last_bound_brains = None
        self._last_epoch = -1
        self._use_compact = False
        self._compact_w_dirty = False
        self._innate_compact_dirty = False
        self._last_abcd_has_stage_mults = False
        self._c_dims = []
        if len(self._res_accum_cap) > 0:
            self._res_accum_cap.fill(_F32_ZERO)
        if len(self._res_scale_cap) > 0:
            self._res_scale_cap.fill(_F32_ONE)

    def close(self) -> None:
        """Release all allocated weight tensors and break references to bound brains."""
        if getattr(self, "_last_bound_brains", None) is not None:
            rb_cap = getattr(self, "_reward_baseline_cap", None)
            rb_dense_cap = getattr(self, "_reward_baseline_dense_cap", None)
            slot_map = self._slot_map
            for b in self._last_bound_brains:
                if getattr(b, "_pool_ref", None) is self:
                    sl = slot_map.get(id(b))
                    if sl is not None:
                        val_ev = float(rb_cap[sl]) if (rb_cap is not None and sl < len(rb_cap)) else float(b._reward_baseline_event)
                        val_de = float(rb_dense_cap[sl]) if (rb_dense_cap is not None and sl < len(rb_dense_cap)) else float(b._reward_baseline_dense)
                        b._reward_baseline_event = val_ev
                        b._reward_baseline_dense = val_de
                        b._reward_baseline = val_ev + val_de
                    b._pool_ref = None
            self._last_bound_brains = None
        self.invalidate()
        self._slot_map.clear()
        self._layer_dims = []
        self._bound_ids = []
        self._W_cap.clear()
        self._B_cap.clear()
        self._TB_cap.clear()
        self._W_innate_cap.clear()
        self._B_innate_cap.clear()
        self._node_masks_cap.clear()
        self._conn_masks_cap.clear()
        self._A_hist_cap.clear()
        self._D_hist_cap.clear()
        self._Z_cap.clear()
        self._D_back_cap.clear()
        self._EW_res_cap.clear()
        self._c_W = []
        self._c_W_in = []
        self._c_cm = []
        self._c_EW = []
        self._c_A_hist = []
        self._c_D_hist = []
        self._c_Y_hist = _EMPTY_3D_F32
        self._c_Z = []
        self._c_dims = []
        self._use_compact = False
        self._matmul_buf.clear()
        self._a_scaled_buf.clear()
        self.W_batch.clear()
        self.B_batch.clear()
        self.TB_batch.clear()
        self._live_max_h.clear()
        self._live_max_r = 0
        self._all_dense = True
        self._last_epoch = -1
        self._Y_out_hist_cap = np.empty((0, 0, 0), dtype=np.float32)
        self._M_eff_hist_cap = np.empty((0, _TRACE_RANK), dtype=np.float32)
        self._abcd_A_cap = np.empty((0, 0), dtype=np.float32)
        self._abcd_B_cap = np.empty((0, 0), dtype=np.float32)
        self._abcd_C_cap = np.empty((0, 0), dtype=np.float32)
        self._abcd_D_cap = np.empty((0, 0), dtype=np.float32)
        self._abcd_eta_cap = np.empty((0, 0), dtype=np.float32)
        self._res_scale_cap = np.empty((0,), dtype=np.float32)
        self._res_accum_cap = np.empty((0,), dtype=np.float32)
        self._trace_weights_cap = np.empty((0, _TRACE_RANK), dtype=np.float32)
        self._accum_coef_cap = np.empty((0, _TRACE_RANK), dtype=np.float32)
        self._last_out_cap = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        self._out_valid_cap = np.empty((0,), dtype=np.bool_)
        self._noise_buf_cap = np.empty((0, 0), dtype=np.float32)
        self._eps_buf_cap = np.empty((0, OUTPUT_DIM), dtype=np.float32)
        self._reward_baseline_cap = np.empty((0,), dtype=np.float32)
        self._reward_baseline_dense_cap = np.empty((0,), dtype=np.float32)
        self._recurrent_dim = 0
        self._mem_alphas = np.empty((0,), dtype=np.float32)
        self._rec_alphas_cap = np.empty((0, 0), dtype=np.float32)
        self._rec_mask_cap = np.empty((0, 0), dtype=np.float32)
        self._H_cap = np.empty((0, 0), dtype=np.float32)
        self._in_buf_cap = np.empty((0, 0), dtype=np.float32)
        self._capacity = 0
        self._last_bound_brains = None

    def get_readonly_weights(self, brain: BlobBrain) -> List[np.ndarray]:
        """Return live logical-shape effective weights for `brain` without flushing or mutating pool state."""
        slot = self._slot_map.get(id(brain))
        if slot is None or not self._c_W:
            return brain.weights
        if not self._use_compact or not self._compact_w_dirty:
            return brain.weights
        out: List[np.ndarray] = []
        for idx in range(len(self._c_W)):
            w = brain.weights[idx].copy()
            cr, cc = self._c_dims[idx], self._c_dims[idx + 1]
            w[:cr, :cc] = self._c_W[idx][slot]
            out.append(w)
        return out

    def get_readonly_innate_weights(self, brain: BlobBrain) -> Optional[List[np.ndarray]]:
        """Return live logical-shape innate weights for `brain` without mutating pool state."""
        if not brain.innate_weights:
            return None
        slot = self._slot_map.get(id(brain))
        if slot is None or not self._c_W_in:
            return brain.innate_weights
        if not self._use_compact or not self._innate_compact_dirty:
            return brain.innate_weights
        out: List[np.ndarray] = []
        for idx in range(len(self._c_W_in)):
            w = brain.innate_weights[idx].copy()
            cr, cc = self._c_dims[idx], self._c_dims[idx + 1]
            w[:cr, :cc] = self._c_W_in[idx][slot]
            out.append(w)
        return out

    def get_readonly_biases(self, brain: BlobBrain) -> List[np.ndarray]:
        slot = self._slot_map.get(id(brain))
        if slot is None or not self._B_cap:
            return brain.biases
        return [self._B_cap[idx][slot].copy() for idx in range(len(self._B_cap))]

    def get_readonly_hidden_state(self, brain: BlobBrain) -> Optional[np.ndarray]:
        if brain.hidden_state is None:
            return None
        slot = self._slot_map.get(id(brain))
        if slot is None or slot >= len(self._H_cap):
            return brain.hidden_state
        return self._H_cap[slot].copy()

    def flush_single_brain(self, brain: BlobBrain) -> None:
        """Flush pending low-rank weight updates for a single brain and sync compact slot to logical."""
        slot = self._slot_map.get(id(brain))
        if slot is None:
            return
        use_carryover = bool(self._c_EW)
        active_k = self._ring_ptr
        flushed_pg = False
        if self._has_pending_w_updates and (active_k > 0 or use_carryover):
            coef = self._accum_coef_cap[slot, :active_k] if active_k > 0 else np.empty((0,), dtype=np.float32)
            r_coef = self._res_accum_cap[slot] if (use_carryover and slot < len(self._res_accum_cap)) else _F32_ZERO
            if np.any(coef != _F32_ZERO) or r_coef != _F32_ZERO:
                flushed_pg = True
                has_innate = bool(self._c_W_in)
                has_cm = (not self._all_dense) and bool(self._c_cm)
                for idx in range(len(self._c_W)):
                    w = self._c_W[idx][slot]
                    if active_k > 0:
                        a_s = self._c_A_hist[idx][slot, :active_k, :] * coef[:, None]
                        d_s = self._c_D_hist[idx][slot, :active_k, :]
                        w += a_s.T @ d_s
                    if use_carryover and r_coef != _F32_ZERO:
                        w += r_coef * self._c_EW[idx][slot]
                    if has_innate:
                        w_in = self._c_W_in[idx][slot]
                        w *= np.float32(0.9997)
                        w += np.float32(0.0003) * w_in
                        w_lower = np.maximum(_F32_W_MIN, w_in - np.float32(1.5))
                        w_upper = np.minimum(_F32_W_MAX, w_in + np.float32(1.5))
                        np.clip(w, w_lower, w_upper, out=w)
                    else:
                        _umath_clip(w, _F32_W_MIN, _F32_W_MAX, out=w)
                    if has_cm:
                        w *= self._c_cm[idx][slot]
                if active_k > 0:
                    self._accum_coef_cap[slot, :active_k] = _F32_ZERO
                if use_carryover:
                    self._res_accum_cap[slot] = _F32_ZERO
        if self._use_compact and self._c_W:
            sync_w = self._compact_w_dirty or flushed_pg
            sync_in = self._innate_compact_dirty and bool(self._c_W_in) and bool(self._W_innate_cap)
            if sync_w or sync_in:
                for idx in range(len(self._c_W)):
                    cr, cc = self._c_dims[idx], self._c_dims[idx + 1]
                    if sync_w:
                        self._W_cap[idx][slot, :cr, :cc] = self._c_W[idx][slot]
                    if sync_in:
                        self._W_innate_cap[idx][slot, :cr, :cc] = self._c_W_in[idx][slot]
        if slot < len(self._reward_baseline_cap):
            val_ev = float(self._reward_baseline_cap[slot])
            val_de = float(self._reward_baseline_dense_cap[slot]) if slot < len(self._reward_baseline_dense_cap) else 0.0
            brain._reward_baseline_event = val_ev
            brain._reward_baseline_dense = val_de
            brain._reward_baseline = val_ev + val_de

    def sync_single_blob(self, brain: BlobBrain, *, flush_abcd: bool = False) -> None:
        """Fast single-blob flush & sync (PG + compact weights + reward baselines; optional single-slot ABCD)."""
        slot = self._slot_map.get(id(brain))
        if slot is None:
            return
        self.flush_single_brain(brain)
        if flush_abcd and self._abcd_ptr > 0 and self._ring_ptr > 0 and self._c_W:
            active_k = self._ring_ptr
            t_steps = max(1, min(active_k, self._abcd_ptr))
            if np.any(self._M_eff_hist_cap[slot, :active_k] != _F32_ZERO):
                num_layers = len(self._c_W)
                has_innate = bool(self._c_W_in)
                has_cm = (not self._all_dense) and bool(self._c_cm)
                st_arr = (
                    self._abcd_stage_mult_buf
                    if (self._last_abcd_has_stage_mults and slot < len(self._abcd_stage_mult_buf))
                    else np.ones((slot + 1,), dtype=np.float32)
                )
                lw = np.float32(self._last_abcd_lambda_w)
                dc = np.float32(self._last_abcd_dw_cap)
                for lay in range(num_layers):
                    x_hist = self._c_A_hist[lay]
                    y_hist = self._c_A_hist[lay + 1] if (lay + 1 < num_layers) else self._c_Y_hist
                    w_base = self._c_W_in[lay] if has_innate else _EMPTY_3D_F32
                    b_base = self._B_innate_cap[lay] if has_innate else _EMPTY_F32_2D
                    cm_arr = self._c_cm[lay] if has_cm else _EMPTY_3D_U8
                    live_r, live_c = self._layer_live_shape(lay, num_layers)
                    _flush_abcd_slot_body(
                        slot,
                        self._c_W[lay],
                        w_base,
                        self._B_cap[lay],
                        b_base,
                        cm_arr,
                        x_hist,
                        y_hist,
                        self._M_eff_hist_cap,
                        self._abcd_A_cap,
                        self._abcd_B_cap,
                        self._abcd_C_cap,
                        self._abcd_D_cap,
                        self._abcd_eta_cap,
                        st_arr,
                        lay,
                        active_k,
                        t_steps,
                        has_innate,
                        has_cm,
                        lw,
                        dc,
                        live_r,
                        live_c,
                        self._abcd_x_bar_buf,
                        self._abcd_y_bar_buf,
                        self._abcd_h_row_buf,
                    )
                    if has_cm:
                        if lay < len(self._node_masks_cap):
                            self._B_cap[lay][slot, :live_c] *= self._node_masks_cap[lay][slot, :live_c]
                        elif self._recurrent_dim > 0 and live_c > OUTPUT_DIM:
                            r_len = live_c - OUTPUT_DIM
                            self._B_cap[lay][slot, OUTPUT_DIM:live_c] *= self._rec_mask_cap[slot, :r_len]
                    if self._use_compact:
                        cr, cc = self._c_dims[lay], self._c_dims[lay + 1]
                        self._W_cap[lay][slot, :cr, :cc] = self._c_W[lay][slot]
                self._M_eff_hist_cap[slot, :active_k] = _F32_ZERO

    def apply_single_brain_learning(self, brain: BlobBrain, reward: float, learning_rate: float) -> None:
        """Route single-brain online RL updates through the pool's low-rank ring buffer."""
        slot = self._slot_map.get(id(brain))
        if slot is None or learning_rate <= 0.0:
            return
        r = float(reward)
        prev_b_ev = float(self._reward_baseline_cap[slot]) if slot < len(self._reward_baseline_cap) else brain.reward_baseline_event
        prev_b_de = float(self._reward_baseline_dense_cap[slot]) if slot < len(self._reward_baseline_dense_cap) else brain.reward_baseline_dense
        if abs(r) < 1e-6:
            new_b_ev = prev_b_ev * 0.96
            new_b_de = prev_b_de * 0.98
            self._reward_baseline_cap[slot] = np.float32(new_b_ev)
            self._reward_baseline_dense_cap[slot] = np.float32(new_b_de)
            brain._reward_baseline_event = float(self._reward_baseline_cap[slot])
            brain._reward_baseline_dense = float(self._reward_baseline_dense_cap[slot])
            brain._reward_baseline = brain._reward_baseline_event + brain._reward_baseline_dense
            return
        is_dense = abs(r) <= 0.35
        if is_dense:
            new_b_ev = prev_b_ev * 0.98
            new_b_de = 0.95 * prev_b_de + 0.05 * r
            self._reward_baseline_cap[slot] = np.float32(new_b_ev)
            self._reward_baseline_dense_cap[slot] = np.float32(new_b_de)
            cur_baseline = prev_b_de
        else:
            new_b_ev = 0.90 * prev_b_ev + 0.10 * r
            new_b_de = prev_b_de * 0.98
            self._reward_baseline_cap[slot] = np.float32(new_b_ev)
            self._reward_baseline_dense_cap[slot] = np.float32(new_b_de)
            cur_baseline = prev_b_ev
        val_ev = float(self._reward_baseline_cap[slot])
        val_de = float(self._reward_baseline_dense_cap[slot])
        brain._reward_baseline_event = val_ev
        brain._reward_baseline_dense = val_de
        brain._reward_baseline = val_ev + val_de
        if is_dense:
            advantage = min(2.5, max(-2.5, r - cur_baseline))
        else:
            if r > 0.0:
                advantage = min(2.5, max(0.0, 0.75 * r, r - cur_baseline))
            else:
                advantage = max(-2.5, min(0.0, r, r - cur_baseline))
        step = np.float32(learning_rate * advantage * 0.18)
        half_step = np.float32(step * 0.5)
        active_k = self._ring_ptr
        if active_k > 0:
            self._accum_coef_cap[slot, :active_k] += step * self._trace_weights_cap[slot, :active_k]
            if self._EW_res_cap:
                self._res_accum_cap[slot] += step * self._res_scale_cap[slot]
            self._has_pending_w_updates = True
        has_innate_b = bool(self._B_innate_cap)
        for idx in range(len(self._B_cap)):
            b = self._B_cap[idx][slot]
            b += half_step * self._TB_cap[idx][slot]
            if has_innate_b:
                b_in = self._B_innate_cap[idx][slot]
                b_lower = np.maximum(_F32_B_MIN, b_in - np.float32(1.2))
                b_upper = np.minimum(_F32_B_MAX, b_in + np.float32(1.2))
                np.clip(b, b_lower, b_upper, out=b)
            else:
                _umath_clip(b, _F32_B_MIN, _F32_B_MAX, out=b)
            if not self._all_dense:
                if idx < len(self._node_masks_cap):
                    b *= self._node_masks_cap[idx][slot]
                elif self._recurrent_dim > 0:
                    b[OUTPUT_DIM:] *= self._rec_mask_cap[slot]

    def _allocate_capacity(
        self, dims: List[int], new_cap: int, preserve_n: int = 0, baldwin_plasticity: bool = False
    ) -> None:
        # Flush compact weights/traces back to logical before capacity growth so preserve_n is exact
        if self._use_compact and preserve_n > 0 and dims == self._layer_dims and self._c_W:
            self._sync_compact_to_logical(preserve_n, sync_innate=False)
            for lay in range(len(self._c_W)):
                cr, cc = self._c_dims[lay], self._c_dims[lay + 1]
                self._A_hist_cap[lay][:preserve_n, :, :cr] = self._c_A_hist[lay][:preserve_n]
                self._D_hist_cap[lay][:preserve_n, :, :cc] = self._c_D_hist[lay][:preserve_n]
                if self._EW_res_cap and self._c_EW:
                    self._EW_res_cap[lay][:preserve_n, :cr, :cc] = self._c_EW[lay][:preserve_n]
            self._Y_out_hist_cap[:preserve_n, :, : self._c_dims[-1]] = self._c_Y_hist[:preserve_n]

        num_layers = len(dims) - 1
        n_hidden = max(0, len(dims) - 2)
        is_large = max(dims) > 512
        trace_rank = _get_trace_rank_for_dims(dims)
        self._current_trace_rank = trace_rank
        use_carryover = trace_rank > 2
        cohort_cap = min(new_cap, max(64, (new_cap + 2) // 3 + 32)) if is_large else new_cap

        rec_dim = max(0, dims[0] - INPUT_DIM)
        self._recurrent_dim = rec_dim
        if rec_dim > 0:
            self._mem_alphas = _sigmoid_rec_gates(_default_rec_gate_logits(rec_dim))
            new_rec_alphas = np.broadcast_to(self._mem_alphas, (new_cap, rec_dim)).copy()
            new_rec_mask = np.ones((new_cap, rec_dim), dtype=np.float32)
            new_H_cap = np.zeros((new_cap, rec_dim), dtype=np.float32)
            new_in_buf_cap = np.empty((cohort_cap, dims[0]), dtype=np.float32)
        else:
            self._mem_alphas = np.empty((0,), dtype=np.float32)
            new_rec_alphas = np.empty((new_cap, 0), dtype=np.float32)
            new_rec_mask = np.empty((new_cap, 0), dtype=np.float32)
            new_H_cap = np.zeros((new_cap, 0), dtype=np.float32)
            new_in_buf_cap = np.empty((0, 0), dtype=np.float32)

        new_W_cap: List[np.ndarray] = []
        new_B_cap: List[np.ndarray] = []
        new_TB_cap: List[np.ndarray] = []
        new_W_innate_cap: List[np.ndarray] = []
        new_B_innate_cap: List[np.ndarray] = []
        new_nm_cap: List[np.ndarray] = []
        new_cm_cap: List[np.ndarray] = []
        new_A_cap: List[np.ndarray] = []
        new_D_cap: List[np.ndarray] = []
        new_Z_cap: List[np.ndarray] = []
        new_D_back_cap: List[np.ndarray] = []
        new_EW_res_cap: List[np.ndarray] = []

        topology_same = (
            (dims == self._layer_dims)
            and len(self._W_cap) == num_layers
            and (self._trace_weights_cap.shape[1] == trace_rank if len(self._trace_weights_cap.shape) > 1 else False)
        )
        if not topology_same:
            self._matmul_buf = [
                np.empty((_FLUSH_CHUNK, dims[lay], dims[lay + 1]), dtype=np.float32)
                for lay in range(num_layers)
            ]
            self._a_scaled_buf = [
                np.empty((_FLUSH_CHUNK, trace_rank, dims[lay]), dtype=np.float32)
                for lay in range(num_layers)
            ]

        for l_idx in range(n_hidden):
            nm_arr = np.ones((new_cap, dims[l_idx + 1]), dtype=np.float32)
            if topology_same and preserve_n > 0 and l_idx < len(self._node_masks_cap):
                nm_arr[:preserve_n] = self._node_masks_cap[l_idx][:preserve_n]
            new_nm_cap.append(nm_arr)

        for lay in range(num_layers):
            fan_in, fan_out = dims[lay], dims[lay + 1]
            w_arr = np.empty((new_cap, fan_in, fan_out), dtype=np.float32)
            b_arr = np.empty((new_cap, fan_out), dtype=np.float32)
            tb_arr = np.zeros((new_cap, fan_out), dtype=np.float32)
            cm_arr = np.ones((new_cap, fan_in, fan_out), dtype=np.uint8)
            a_arr = np.zeros((new_cap, trace_rank, fan_in), dtype=np.float32)
            d_arr = np.zeros((new_cap, trace_rank, fan_out), dtype=np.float32)
            z_arr = np.empty((cohort_cap, 1, fan_out), dtype=np.float32)
            db_arr = np.empty((cohort_cap, fan_in, 1), dtype=np.float32)
            if topology_same and preserve_n > 0:
                w_arr[:preserve_n] = self._W_cap[lay][:preserve_n]
                b_arr[:preserve_n] = self._B_cap[lay][:preserve_n]
                tb_arr[:preserve_n] = self._TB_cap[lay][:preserve_n]
                cm_arr[:preserve_n] = self._conn_masks_cap[lay][:preserve_n]
                a_arr[:preserve_n] = self._A_hist_cap[lay][:preserve_n]
                d_arr[:preserve_n] = self._D_hist_cap[lay][:preserve_n]
            new_W_cap.append(w_arr)
            new_B_cap.append(b_arr)
            new_TB_cap.append(tb_arr)
            new_cm_cap.append(cm_arr)
            new_A_cap.append(a_arr)
            new_D_cap.append(d_arr)
            new_Z_cap.append(z_arr)
            new_D_back_cap.append(db_arr)
            if use_carryover:
                ew_arr = np.zeros((new_cap, fan_in, fan_out), dtype=np.float32)
                if topology_same and preserve_n > 0 and len(self._EW_res_cap) == num_layers:
                    ew_arr[:preserve_n] = self._EW_res_cap[lay][:preserve_n]
                new_EW_res_cap.append(ew_arr)
            if baldwin_plasticity:
                w_in_arr = np.empty((new_cap, fan_in, fan_out), dtype=np.float32)
                b_in_arr = np.empty((new_cap, fan_out), dtype=np.float32)
                if topology_same and preserve_n > 0 and len(self._W_innate_cap) == num_layers:
                    w_in_arr[:preserve_n] = self._W_innate_cap[lay][:preserve_n]
                    b_in_arr[:preserve_n] = self._B_innate_cap[lay][:preserve_n]
                new_W_innate_cap.append(w_in_arr)
                new_B_innate_cap.append(b_in_arr)

        new_y_out_hist = np.zeros((new_cap, trace_rank, dims[-1]), dtype=np.float32)
        new_m_eff_hist = np.zeros((new_cap, trace_rank), dtype=np.float32)
        new_abcd_A = np.full((new_cap, num_layers), 0.18, dtype=np.float32)
        new_abcd_B = np.zeros((new_cap, num_layers), dtype=np.float32)
        new_abcd_C = np.zeros((new_cap, num_layers), dtype=np.float32)
        new_abcd_D = np.zeros((new_cap, num_layers), dtype=np.float32)
        new_abcd_eta = np.full((new_cap, num_layers), 0.025, dtype=np.float32)

        new_res_scale = np.ones((new_cap,), dtype=np.float32)
        new_res_accum = np.zeros((new_cap,), dtype=np.float32)
        new_tw = np.zeros((new_cap, trace_rank), dtype=np.float32)
        new_ac = np.zeros((new_cap, trace_rank), dtype=np.float32)
        new_last_out = np.zeros((new_cap, OUTPUT_DIM), dtype=np.float32)
        new_out_valid = np.zeros((new_cap,), dtype=np.bool_)
        new_noise = np.zeros((cohort_cap, dims[-1]), dtype=np.float32)
        new_eps_buf = np.zeros((new_cap, dims[-1]), dtype=np.float32)
        new_rb = np.zeros((new_cap,), dtype=np.float32)
        new_rb_dense = np.zeros((new_cap,), dtype=np.float32)

        if topology_same and preserve_n > 0:
            if self._Y_out_hist_cap.shape[0] >= preserve_n and self._Y_out_hist_cap.shape[1:] == (trace_rank, dims[-1]):
                new_y_out_hist[:preserve_n] = self._Y_out_hist_cap[:preserve_n]
            if self._M_eff_hist_cap.shape[0] >= preserve_n and self._M_eff_hist_cap.shape[1] == trace_rank:
                new_m_eff_hist[:preserve_n] = self._M_eff_hist_cap[:preserve_n]
            if self._abcd_A_cap.shape[0] >= preserve_n and self._abcd_A_cap.shape[1] == num_layers:
                new_abcd_A[:preserve_n] = self._abcd_A_cap[:preserve_n]
                new_abcd_B[:preserve_n] = self._abcd_B_cap[:preserve_n]
                new_abcd_C[:preserve_n] = self._abcd_C_cap[:preserve_n]
                new_abcd_D[:preserve_n] = self._abcd_D_cap[:preserve_n]
                new_abcd_eta[:preserve_n] = self._abcd_eta_cap[:preserve_n]
            if len(self._res_scale_cap) >= preserve_n:
                new_res_scale[:preserve_n] = self._res_scale_cap[:preserve_n]
            if len(self._res_accum_cap) >= preserve_n:
                new_res_accum[:preserve_n] = self._res_accum_cap[:preserve_n]
            new_tw[:preserve_n] = self._trace_weights_cap[:preserve_n]
            new_ac[:preserve_n] = self._accum_coef_cap[:preserve_n]
            new_last_out[:preserve_n] = self._last_out_cap[:preserve_n]
            new_out_valid[:preserve_n] = self._out_valid_cap[:preserve_n]
            if len(self._reward_baseline_cap) >= preserve_n:
                new_rb[:preserve_n] = self._reward_baseline_cap[:preserve_n]
            if len(self._reward_baseline_dense_cap) >= preserve_n:
                new_rb_dense[:preserve_n] = self._reward_baseline_dense_cap[:preserve_n]
            if rec_dim > 0 and self._H_cap.shape[1] == rec_dim:
                new_H_cap[:preserve_n] = self._H_cap[:preserve_n]
                new_rec_alphas[:preserve_n] = self._rec_alphas_cap[:preserve_n]
                new_rec_mask[:preserve_n] = self._rec_mask_cap[:preserve_n]

        self._W_cap = new_W_cap
        self._B_cap = new_B_cap
        self._TB_cap = new_TB_cap
        self._W_innate_cap = new_W_innate_cap
        self._B_innate_cap = new_B_innate_cap
        self._node_masks_cap = new_nm_cap
        self._conn_masks_cap = new_cm_cap
        self._A_hist_cap = new_A_cap
        self._D_hist_cap = new_D_cap
        self._Y_out_hist_cap = new_y_out_hist
        self._M_eff_hist_cap = new_m_eff_hist
        self._abcd_A_cap = new_abcd_A
        self._abcd_B_cap = new_abcd_B
        self._abcd_C_cap = new_abcd_C
        self._abcd_D_cap = new_abcd_D
        self._abcd_eta_cap = new_abcd_eta
        self._Z_cap = new_Z_cap
        self._D_back_cap = new_D_back_cap
        self._EW_res_cap = new_EW_res_cap
        self._res_scale_cap = new_res_scale
        self._res_accum_cap = new_res_accum
        self._H_cap = new_H_cap
        self._rec_alphas_cap = new_rec_alphas
        self._rec_mask_cap = new_rec_mask
        self._in_buf_cap = new_in_buf_cap
        self._trace_weights_cap = new_tw
        self._accum_coef_cap = new_ac
        self._last_out_cap = new_last_out
        self._out_valid_cap = new_out_valid
        self._noise_buf_cap = new_noise
        self._eps_buf_cap = new_eps_buf
        self._reward_baseline_cap = new_rb
        self._reward_baseline_dense_cap = new_rb_dense
        self._capacity = new_cap
        self._layer_dims = list(dims)

        # Reset compact view to logical until `_refresh_live_extents` builds optimal pad8 stride
        self._use_compact = False
        self._c_dims = list(dims)
        self._c_W = self._W_cap
        self._c_W_in = self._W_innate_cap
        self._c_cm = self._conn_masks_cap
        self._c_EW = self._EW_res_cap
        self._c_A_hist = self._A_hist_cap
        self._c_D_hist = self._D_hist_cap
        self._c_Y_hist = self._Y_out_hist_cap
        self._c_Z = self._Z_cap

        # Pre-allocate persistent zero-malloc scratch buffers for flush / RL / imitation / complexity
        max_w_dim = max(dims) if dims else OUTPUT_DIM
        self._flush_dw_row_buf = np.empty((new_cap, max_w_dim), dtype=np.float32)
        self._abcd_x_bar_buf = np.empty((new_cap, max_w_dim), dtype=np.float32)
        self._abcd_y_bar_buf = np.empty((new_cap, max_w_dim), dtype=np.float32)
        self._abcd_h_row_buf = np.empty((new_cap, max_w_dim), dtype=np.float32)
        new_abcd_stage = np.ones((new_cap,), dtype=np.float32)
        if preserve_n > 0 and len(self._abcd_stage_mult_buf) >= preserve_n:
            new_abcd_stage[:preserve_n] = self._abcd_stage_mult_buf[:preserve_n]
        self._abcd_stage_mult_buf = new_abcd_stage
        self._rl_steps_buf = np.zeros((new_cap,), dtype=np.float32)
        self._im_stu_buf = np.empty((new_cap,), dtype=np.int32)
        self._im_demo_buf = np.empty((new_cap,), dtype=np.int32)
        self._im_lr_buf = np.empty((new_cap,), dtype=np.float32)
        self._comp_neurons_buf = np.empty((new_cap,), dtype=np.int32)
        self._comp_syn_buf = np.empty((new_cap,), dtype=np.int32)
        self._comp_rec_buf = np.empty((new_cap,), dtype=np.int32)
        self._comp_l1_buf = np.empty((new_cap,), dtype=np.float64)
        self._comp_meta_buf = np.empty((new_cap,), dtype=np.float64)
        self._comp_min_buf = np.empty((new_cap,), dtype=np.float64)

    def _refresh_live_extents(self, n: int, brains: List[BlobBrain]) -> None:
        """Compute active-prefix bounds live_max_h[l], live_max_r, all_dense flag & compact L3 backing."""
        all_dense = True
        for br in brains:
            if not br._is_fully_dense:
                all_dense = False
                break
        self._all_dense = all_dense
        n_hidden = len(self._node_masks_cap)
        if all_dense:
            self._live_max_h = [self._layer_dims[lay + 1] for lay in range(n_hidden)]
            self._live_max_r = self._recurrent_dim
            self._sync_compact_layout(n)
            return
        live_h: List[int] = []
        for l_idx in range(n_hidden):
            any_act = np.any(self._node_masks_cap[l_idx][:n] > 0.5, axis=0)
            nz = np.flatnonzero(any_act)
            live_h.append(int(nz[-1]) + 1 if len(nz) > 0 else 1)
        self._live_max_h = live_h
        if self._recurrent_dim > 0:
            any_r = np.any(self._rec_mask_cap[:n] > 0.5, axis=0)
            nz_r = np.flatnonzero(any_r)
            self._live_max_r = int(nz_r[-1]) + 1 if len(nz_r) > 0 else 0
        else:
            self._live_max_r = 0
        self._sync_compact_layout(n)

    def rebake_effective_weights(self, brains: Optional[List[BlobBrain]] = None) -> None:
        """Re-bake pre-baked W_eff = clip(W_eff, -3.5, 3.5) * conn_mask across bound slots."""
        if brains is not None:
            self.bind(brains)
        n = len(self._bound_ids)
        if n == 0 or self._all_dense:
            return
        if self._use_compact:
            self._sync_compact_to_logical(n, sync_innate=self._innate_compact_dirty)
        for lay in range(len(self.W_batch)):
            w_sub = self.W_batch[lay]
            cm_sub = self._conn_masks_cap[lay][:n]
            _umath_clip(w_sub, _F32_W_MIN, _F32_W_MAX, out=w_sub)
            w_sub *= cm_sub
        if self._use_compact:
            self._sync_logical_to_compact(n)

    def maybe_promote_ceiling(
        self,
        brains: List[BlobBrain],
        utilization_threshold: Optional[float] = None,
        step: Optional[int] = None,
        max_ceiling: Optional[int] = None,
    ) -> bool:
        """
        Dynamic Ceiling Promotion (Section 3.6):
        When any living lineage reaches > 85% active neurons in hidden layer l of current H_max_l
        (and H_max_l < evolution_max_hidden_ceiling, or unbounded if max_ceiling <= 0),
        promotes H_max_l -> H_max_l + 16 with zero-padded dormant slots and exact 0.0 behavioral jump!
        """
        if not brains:
            return False
        cfg0 = brains[0].config
        thresh = float(
            getattr(cfg0, "promotion_utilization_threshold", 0.85)
            if utilization_threshold is None
            else utilization_threshold
        )
        promo_step = int(getattr(cfg0, "promotion_step", 16) if step is None else step)
        ceiling = int(
            getattr(cfg0, "evolution_max_hidden_ceiling", 256)
            if max_ceiling is None
            else max_ceiling
        )
        if promo_step <= 0:
            return False

        cur_hidden = list(brains[0].layer_dims[1:-1])
        new_hidden = list(cur_hidden)
        promoted = False
        for l_idx, h_max in enumerate(cur_hidden):
            if ceiling > 0 and h_max >= ceiling:
                continue
            max_act = max(br.active_hidden_counts[l_idx] for br in brains)
            if float(max_act) > thresh * float(h_max):
                target = h_max + promo_step
                if ceiling > 0:
                    target = min(ceiling, target)
                if target > h_max:
                    new_hidden[l_idx] = target
                    promoted = True

        if not promoted:
            return False

        # Flush & sync all compact somatic updates back to logical BlobBrains before resizing tensors
        if self._bound_ids:
            if self._has_pending_w_updates:
                self.flush_weights()
            elif self._use_compact:
                self._sync_compact_to_logical(len(self._bound_ids))

        for br in brains:
            br._pool_ref = None
            br.expand_hidden_layers(new_hidden)

        self.invalidate()
        self.bind(brains)
        return True

    def _flush_weights_core(self, sync_logical: bool = True) -> None:
        """Flush accumulated low-rank + carryover PG eligibility updates on compact L3 backing."""
        n = len(self._bound_ids)
        active_k = self._ring_ptr
        use_carryover = bool(self._c_EW)
        if not self._has_pending_w_updates or n == 0 or (active_k == 0 and not use_carryover):
            self._has_pending_w_updates = False
            if sync_logical and self._use_compact and n > 0:
                self._sync_compact_to_logical(n)
            return

        coef = self._accum_coef_cap[:n, :active_k] if active_k > 0 else np.empty((n, 0), dtype=np.float32)
        active_mask = np.any(coef != _F32_ZERO, axis=1) if active_k > 0 else np.zeros((n,), dtype=np.bool_)
        res_coef = self._res_accum_cap[:n] if use_carryover else _EMPTY_F32_1D
        if use_carryover:
            active_mask = active_mask | (res_coef != _F32_ZERO)
        if not np.any(active_mask):
            self._has_pending_w_updates = False
            if sync_logical and self._use_compact and n > 0:
                self._sync_compact_to_logical(n)
            return

        active_indices = np.flatnonzero(active_mask).astype(np.int64, copy=False)
        num_layers = len(self._c_W)
        has_innate = bool(self._c_W_in)
        has_cm = (not self._all_dense) and bool(self._c_cm)
        use_parallel = len(active_indices) >= _PARALLEL_N_THRESHOLD

        for idx in range(num_layers):
            w_lay = self._c_W[idx]
            a_lay = self._c_A_hist[idx]
            d_lay = self._c_D_hist[idx]
            ew_lay = self._c_EW[idx] if use_carryover else _EMPTY_3D_F32
            w_in_arr = self._c_W_in[idx] if (has_innate and idx < len(self._c_W_in)) else _EMPTY_3D_F32
            cm_arr = self._c_cm[idx] if has_cm else _EMPTY_3D_U8
            lr, lc = self._layer_live_shape(idx, num_layers)

            if use_parallel:
                _flush_pg_layer_masked_parallel(
                    active_indices, w_lay, w_in_arr, cm_arr, a_lay, d_lay,
                    self._accum_coef_cap, ew_lay, self._res_accum_cap,
                    active_k, has_innate, has_cm, use_carryover,
                    lr, lc, self._flush_dw_row_buf,
                )
            else:
                _flush_pg_layer_masked_serial(
                    active_indices, w_lay, w_in_arr, cm_arr, a_lay, d_lay,
                    self._accum_coef_cap, ew_lay, self._res_accum_cap,
                    active_k, has_innate, has_cm, use_carryover,
                    lr, lc, self._flush_dw_row_buf,
                )

        if active_k > 0:
            self._accum_coef_cap[:n, :active_k] = _F32_ZERO
        if use_carryover:
            self._res_accum_cap[:n] = _F32_ZERO
        self._has_pending_w_updates = False
        if self._use_compact:
            if sync_logical:
                self._sync_compact_to_logical(n)
            else:
                self._compact_w_dirty = True

    def flush_weights(self) -> None:
        """Flush accumulated low-rank + carryover eligibility trace RL updates into pre-baked W_batch."""
        self._flush_weights_core(sync_logical=True)
        self._sync_reward_baselines_to_brains()

    def flush_all(
        self,
        *,
        stage_lr_mults: Optional[np.ndarray] = None,
        lambda_w: Optional[float] = None,
        dw_cap: Optional[float] = None,
    ) -> None:
        """Flush BOTH pending PG eligibility updates AND pending ABCD plasticity AND reward baselines to BlobBrains."""
        n = len(self._bound_ids)
        if n == 0:
            return
        if self._abcd_ptr > 0 and self._ring_ptr > 0:
            st_mults = stage_lr_mults
            if st_mults is None and self._last_abcd_has_stage_mults and len(self._abcd_stage_mult_buf) >= n:
                st_mults = self._abcd_stage_mult_buf
            self.flush_abcd_plasticity(
                brains=None,
                stage_lr_mults=st_mults,
                lambda_w=self._last_abcd_lambda_w if lambda_w is None else float(lambda_w),
                dw_cap=self._last_abcd_dw_cap if dw_cap is None else float(dw_cap),
                fuse_pg=True,
                sync_logical=True,
            )
        else:
            self._flush_weights_core(sync_logical=True)
        self._sync_reward_baselines_to_brains()

    def record_abcd_modulation(
        self,
        homeo_rpe: np.ndarray,
        neuromod_out: Optional[np.ndarray] = None,
        mod_gain: float = ABCD_MOD_GAIN,
        rpe_gain: float = ABCD_RPE_GAIN,
    ) -> np.ndarray:
        """
        Record per-tick third-factor modulatory drive:
          M_eff(t) = clip(0.60 * o_15(t) + 0.40 * tanh(delta_homeo(t)), -1.5, 1.5)
        aligned to the most recently recorded ring slot.
        """
        n = len(self._bound_ids)
        if n == 0 or self._ring_ptr == 0:
            return np.empty((0,), dtype=np.float32)
        slot_t = self._ring_ptr - 1
        rpe_f32 = np.asarray(homeo_rpe, dtype=np.float32)[:n]
        o15 = (
            np.asarray(neuromod_out, dtype=np.float32)[:n]
            if neuromod_out is not None
            else self._last_out_cap[:n, OUT_NEUROMOD]
        )
        m_eff = _umath_clip(
            np.float32(mod_gain) * o15 + np.float32(rpe_gain) * np.tanh(rpe_f32),
            np.float32(-ABCD_MEFF_CLIP),
            np.float32(ABCD_MEFF_CLIP),
        )
        self._M_eff_hist_cap[:n, slot_t] = m_eff
        self._abcd_ptr = min(self._ring_ptr, self._abcd_ptr + 1)
        return m_eff

    def flush_abcd_plasticity(
        self,
        brains: Optional[List[BlobBrain]] = None,
        stage_lr_mults: Optional[np.ndarray] = None,
        lambda_w: float = ABCD_FLUSH_DECAY,
        dw_cap: float = ABCD_DW_CAP,
        pool_epoch: int = -1,
        fuse_pg: bool = False,
        sync_logical: bool = False,
    ) -> None:
        """
        Flush third-factor neuromodulated ABCD plasticity (and optionally fuse pending PG updates
        in a single weight pass!) directly on compact L3 backing tensors with zero allocations.
        """
        if brains is not None:
            self.bind(brains, pool_epoch=pool_epoch)
        n = len(self._bound_ids)
        if n == 0 or self._abcd_ptr <= 0 or self._ring_ptr <= 0:
            self._abcd_ptr = 0
            return
        active_k = self._ring_ptr
        t_steps = max(1, min(active_k, self._abcd_ptr))

        if stage_lr_mults is None:
            st_arr = self._abcd_stage_mult_buf[:n]
            st_arr.fill(_F32_ONE)
            self._last_abcd_has_stage_mults = False
        else:
            st_arr = np.asarray(stage_lr_mults, dtype=np.float32)[:n]

        num_layers = len(self._c_W)
        has_innate = bool(self._c_W_in)
        has_cm = (not self._all_dense) and bool(self._c_cm)
        do_pg = bool(fuse_pg and self._has_pending_w_updates)
        use_carryover = bool(self._c_EW)
        use_par = n >= _PARALLEL_N_THRESHOLD
        lw = np.float32(lambda_w)
        dc = np.float32(dw_cap)
        self._last_abcd_lambda_w = float(lambda_w)
        self._last_abcd_dw_cap = float(dw_cap)

        for lay in range(num_layers):
            x_hist = self._c_A_hist[lay]
            y_hist = self._c_A_hist[lay + 1] if (lay + 1 < num_layers) else self._c_Y_hist
            w_base = self._c_W_in[lay] if has_innate else _EMPTY_3D_F32
            b_base = self._B_innate_cap[lay] if has_innate else _EMPTY_F32_2D
            cm_arr = self._c_cm[lay] if has_cm else _EMPTY_3D_U8
            live_r, live_c = self._layer_live_shape(lay, num_layers)

            if do_pg:
                d_hist = self._c_D_hist[lay]
                ew_lay = self._c_EW[lay] if use_carryover else _EMPTY_3D_F32
                if use_par:
                    _flush_pg_and_abcd_layer_parallel(
                        n, self._c_W[lay], w_base, self._B_cap[lay], b_base, cm_arr,
                        x_hist, y_hist, d_hist, self._accum_coef_cap, ew_lay, self._res_accum_cap,
                        self._M_eff_hist_cap,
                        self._abcd_A_cap, self._abcd_B_cap, self._abcd_C_cap,
                        self._abcd_D_cap, self._abcd_eta_cap, st_arr,
                        lay, active_k, t_steps, has_innate, has_cm, use_carryover, True,
                        lw, dc, live_r, live_c,
                        self._abcd_x_bar_buf, self._abcd_y_bar_buf,
                        self._abcd_h_row_buf, self._flush_dw_row_buf,
                    )
                else:
                    _flush_pg_and_abcd_layer_serial(
                        n, self._c_W[lay], w_base, self._B_cap[lay], b_base, cm_arr,
                        x_hist, y_hist, d_hist, self._accum_coef_cap, ew_lay, self._res_accum_cap,
                        self._M_eff_hist_cap,
                        self._abcd_A_cap, self._abcd_B_cap, self._abcd_C_cap,
                        self._abcd_D_cap, self._abcd_eta_cap, st_arr,
                        lay, active_k, t_steps, has_innate, has_cm, use_carryover, True,
                        lw, dc, live_r, live_c,
                        self._abcd_x_bar_buf, self._abcd_y_bar_buf,
                        self._abcd_h_row_buf, self._flush_dw_row_buf,
                    )
            else:
                flush_abcd_baldwin_numba(
                    n,
                    self._c_W[lay],
                    w_base,
                    self._B_cap[lay],
                    b_base,
                    cm_arr,
                    x_hist,
                    y_hist,
                    self._M_eff_hist_cap,
                    self._abcd_A_cap,
                    self._abcd_B_cap,
                    self._abcd_C_cap,
                    self._abcd_D_cap,
                    self._abcd_eta_cap,
                    st_arr,
                    lay,
                    active_k,
                    has_innate,
                    has_cm,
                    lambda_w=lambda_w,
                    dw_cap=dw_cap,
                    live_rows=live_r,
                    live_cols=live_c,
                    x_bar_buf=self._abcd_x_bar_buf,
                    y_bar_buf=self._abcd_y_bar_buf,
                    h_row_buf=self._abcd_h_row_buf,
                    denom_steps=t_steps,
                )
            if has_cm:
                if lay < len(self._node_masks_cap):
                    self._B_cap[lay][:n, :live_c] *= self._node_masks_cap[lay][:n, :live_c]
                elif self._recurrent_dim > 0 and live_c > OUTPUT_DIM:
                    r_len = live_c - OUTPUT_DIM
                    self._B_cap[lay][:n, OUTPUT_DIM:live_c] *= self._rec_mask_cap[:n, :r_len]

        if do_pg:
            self._accum_coef_cap[:n, :active_k] = _F32_ZERO
            if use_carryover:
                self._res_accum_cap[:n] = _F32_ZERO
            self._has_pending_w_updates = False
        self._M_eff_hist_cap[:n, :active_k] = _F32_ZERO
        self._abcd_ptr = 0
        if self._use_compact:
            if sync_logical:
                self._sync_compact_to_logical(n)
            else:
                self._compact_w_dirty = True

    def apply_social_imitation_batch(
        self,
        brains: List[BlobBrain],
        student_indices: Sequence[int],
        demo_actions: np.ndarray,
        imitation_lrs: np.ndarray,
        stages: Optional[Sequence[int]] = None,
        pool_epoch: int = -1,
    ) -> float:
        """Compiled zero-copy in-place observational social imitation nudging ONLY output somatic dW."""
        self.bind(brains, pool_epoch=pool_epoch)
        m = len(student_indices)
        if m == 0 or self._ring_ptr == 0 or not self._c_W:
            return 0.0
        n_layers = len(self._c_W)
        last_k = self._ring_ptr - 1
        stu_arr = np.asarray(student_indices, dtype=np.int32)
        lr_raw = np.asarray(imitation_lrs, dtype=np.float32)[:m]
        if stages is not None:
            st_mult = np.fromiter(
                (get_ontogenetic_imitation_mult(int(st)) for st in stages),
                dtype=np.float32,
                count=m,
            )
            eff_lrs = (lr_raw * st_mult).astype(np.float32, copy=False)
        else:
            eff_lrs = lr_raw
        demo_f32 = np.ascontiguousarray(np.asarray(demo_actions, dtype=np.float32)[:m])
        has_innate = bool(self._c_W_in)
        w_base_all = self._c_W_in[-1] if has_innate else _EMPTY_3D_F32
        b_base_all = self._B_innate_cap[-1] if has_innate else _EMPTY_F32_2D
        has_cm = (not self._all_dense) and bool(self._c_cm)
        cm_all = self._c_cm[-1] if has_cm else _EMPTY_3D_U8
        r_lim, _ = self._layer_live_shape(n_layers - 1, n_layers)
        out_l2 = np.zeros((m,), dtype=np.float64)
        if m >= _PARALLEL_N_THRESHOLD:
            _social_imitation_phase2_weights_parallel(
                m, stu_arr, stu_arr, eff_lrs, demo_f32, True,
                self._c_A_hist[n_layers - 1], self._c_Y_hist, last_k,
                self._c_W[-1], w_base_all, self._B_cap[-1], b_base_all,
                cm_all, has_innate, has_cm, r_lim, _OBSERVABLE_IMITATION_CH_ARR, True, out_l2,
            )
        else:
            _social_imitation_phase2_weights_serial(
                m, stu_arr, stu_arr, eff_lrs, demo_f32, True,
                self._c_A_hist[n_layers - 1], self._c_Y_hist, last_k,
                self._c_W[-1], w_base_all, self._B_cap[-1], b_base_all,
                cm_all, has_innate, has_cm, r_lim, _OBSERVABLE_IMITATION_CH_ARR, True, out_l2,
            )
        if self._use_compact:
            self._compact_w_dirty = True
        return float(np.sum(out_l2))

    def step_social_imitation_soa(
        self,
        n: int,
        brains: List[BlobBrain],
        energy: np.ndarray,
        imitate_propensity: np.ndarray,
        copy_bias: np.ndarray,
        is_torpor: np.ndarray,
        life_stage: np.ndarray,
        actions_batch: np.ndarray,
        min_p_idxs: np.ndarray,
        min_p_dists: np.ndarray,
        base_lr: float,
        stride: float,
        cost_coeff: float,
        elder_prestige_mult: float,
        juvenile_social_mult: float,
        pool_epoch: int = -1,
    ) -> Tuple[float, int]:
        """Opt #4: Two-phase zero-copy compiled social imitation (strict f64 energy + in-place f32 weights)."""
        if n <= 0:
            return 0.0, 0
        self.bind(brains, pool_epoch=pool_epoch)
        last_k = self._ring_ptr - 1 if (self._ring_ptr > 0 and self._c_W) else -1
        n_layers = len(self._c_W)
        has_innate = bool(self._c_W_in)
        w_base_all = self._c_W_in[-1] if has_innate else _EMPTY_3D_F32
        b_base_all = self._B_innate_cap[-1] if has_innate else _EMPTY_F32_2D
        has_cm = (not self._all_dense) and bool(self._c_cm)
        cm_all = self._c_cm[-1] if has_cm else _EMPTY_3D_U8
        r_lim = self._layer_live_shape(n_layers - 1, n_layers)[0] if n_layers > 0 else 0
        h_hist = self._c_A_hist[n_layers - 1] if n_layers > 0 else _EMPTY_3D_F32
        w_out = self._c_W[-1] if n_layers > 0 else _EMPTY_3D_F32
        b_out = self._B_cap[-1] if n_layers > 0 else _EMPTY_F32_2D
        diss, n_im = step_social_imitation_numba(
            n, energy, imitate_propensity, copy_bias, is_torpor, life_stage,
            actions_batch, min_p_idxs, min_p_dists,
            h_hist, self._c_Y_hist, last_k,
            w_out, w_base_all, b_out, b_base_all, cm_all,
            has_innate, has_cm, r_lim,
            base_lr, stride, cost_coeff, elder_prestige_mult, juvenile_social_mult,
            self._im_stu_buf, self._im_demo_buf, self._im_lr_buf,
        )
        if n_im > 0 and self._use_compact:
            self._compact_w_dirty = True
        return diss, n_im

    def compute_complexity_stats_batch(
        self,
        brains: Optional[List[BlobBrain]] = None,
        neuron_cost: float = CLUNE_NEURON_COST,
        synapse_l1_cost: float = CLUNE_SYNAPSE_L1_COST,
        recurrent_cost: float = CLUNE_RECURRENT_COST,
        pool_epoch: int = -1,
    ) -> Dict[str, np.ndarray]:
        """Single-launch live-bounded Numba calculation of active counts, |W_eff|_1, Clune costs & mineral overheads."""
        if brains is not None:
            self.bind(brains, pool_epoch=pool_epoch)
        n = len(self._bound_ids)
        if n == 0:
            empty_i = np.empty((0,), dtype=np.int32)
            empty_f = np.empty((0,), dtype=np.float64)
            return {
                "active_neurons": empty_i,
                "active_synapses": empty_i,
                "active_recurrent": empty_i,
                "weight_l1": empty_f,
                "metabolic_costs": empty_f,
                "mineral_overhead": empty_f,
            }

        num_layers = len(self._c_W)
        has_cm = (not self._all_dense) and bool(self._c_cm)
        use_par = n >= _PARALLEL_N_THRESHOLD

        if num_layers == 3 and len(self._node_masks_cap) == 2:
            r0, c0 = self._layer_live_shape(0, 3)
            _, c1 = self._layer_live_shape(1, 3)
            _, c2 = self._layer_live_shape(2, 3)
            live_r = self._live_max_r if self._recurrent_dim > 0 else 0
            cm0 = self._c_cm[0] if has_cm else _EMPTY_3D_U8
            cm1 = self._c_cm[1] if has_cm else _EMPTY_3D_U8
            cm2 = self._c_cm[2] if has_cm else _EMPTY_3D_U8
            rm = self._rec_mask_cap if self._recurrent_dim > 0 else _EMPTY_F32_2D
            if use_par:
                _compute_complexity_d2_parallel(
                    n, self._c_W[0], self._c_W[1], self._c_W[2], cm0, cm1, cm2,
                    self._node_masks_cap[0], self._node_masks_cap[1], rm,
                    has_cm, self._recurrent_dim, r0, c0, c1, c2, live_r,
                    float(neuron_cost), float(synapse_l1_cost), float(recurrent_cost),
                    self._comp_neurons_buf, self._comp_syn_buf, self._comp_rec_buf,
                    self._comp_l1_buf, self._comp_meta_buf, self._comp_min_buf,
                )
            else:
                _compute_complexity_d2_serial(
                    n, self._c_W[0], self._c_W[1], self._c_W[2], cm0, cm1, cm2,
                    self._node_masks_cap[0], self._node_masks_cap[1], rm,
                    has_cm, self._recurrent_dim, r0, c0, c1, c2, live_r,
                    float(neuron_cost), float(synapse_l1_cost), float(recurrent_cost),
                    self._comp_neurons_buf, self._comp_syn_buf, self._comp_rec_buf,
                    self._comp_l1_buf, self._comp_meta_buf, self._comp_min_buf,
                )
            return {
                "active_neurons": self._comp_neurons_buf[:n],
                "active_synapses": self._comp_syn_buf[:n],
                "active_recurrent": self._comp_rec_buf[:n],
                "weight_l1": self._comp_l1_buf[:n],
                "metabolic_costs": self._comp_meta_buf[:n],
                "mineral_overhead": self._comp_min_buf[:n],
            }

        act_neurons = np.zeros((n,), dtype=np.int32)
        for nm_arr in self._node_masks_cap:
            act_neurons += np.count_nonzero(nm_arr[:n] > 0.5, axis=1).astype(np.int32)

        if self._recurrent_dim > 0:
            act_rec = np.count_nonzero(self._rec_mask_cap[:n] > 0.5, axis=1).astype(np.int32)
        else:
            act_rec = np.zeros((n,), dtype=np.int32)

        weight_l1 = np.zeros((n,), dtype=np.float64)
        act_syn = np.zeros((n,), dtype=np.int32)
        for lay in range(num_layers):
            cm_arr = self._c_cm[lay] if has_cm else _EMPTY_3D_U8
            lr, lc = self._layer_live_shape(lay, num_layers)
            if use_par:
                _compute_layer_l1_and_syn_parallel(self._c_W[lay], cm_arr, has_cm, n, weight_l1, act_syn, lr, lc)
            else:
                _compute_layer_l1_and_syn_serial(self._c_W[lay], cm_arr, has_cm, n, weight_l1, act_syn, lr, lc)

        metabolic_costs = (
            neuron_cost * act_neurons.astype(np.float64)
            + synapse_l1_cost * weight_l1
            + recurrent_cost * act_rec.astype(np.float64)
        )
        mineral_overhead = (
            BRAIN_BUILD_MINERAL_PER_NEURON * act_neurons.astype(np.float64)
            + BRAIN_BUILD_MINERAL_PER_SYNAPSE * act_syn.astype(np.float64)
        )
        return {
            "active_neurons": act_neurons,
            "active_synapses": act_syn,
            "active_recurrent": act_rec,
            "weight_l1": weight_l1,
            "metabolic_costs": metabolic_costs,
            "mineral_overhead": mineral_overhead,
        }

    def compute_metabolic_costs_batch(
        self,
        brains: Optional[List[BlobBrain]] = None,
        neuron_cost: float = CLUNE_NEURON_COST,
        synapse_l1_cost: float = CLUNE_SYNAPSE_L1_COST,
        recurrent_cost: float = CLUNE_RECURRENT_COST,
        pool_epoch: int = -1,
    ) -> np.ndarray:
        """Vectorized Clune et al. (2013) per-tick brain metabolic cost (blob-E) for all bound brains."""
        return self.compute_complexity_stats_batch(
            brains=brains,
            neuron_cost=neuron_cost,
            synapse_l1_cost=synapse_l1_cost,
            recurrent_cost=recurrent_cost,
            pool_epoch=pool_epoch,
        )["metabolic_costs"]

    def compute_spectral_modularity_q(
        self,
        brains: Optional[List[BlobBrain]] = None,
        max_sample: int = 64,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[float, np.ndarray]:
        """Zero-copy pooled Newman spectral modularity Q over up to `max_sample` bound brains."""
        if brains is not None:
            self.bind(brains)
        n = len(self._bound_ids)
        if n == 0:
            return 0.0, np.empty((0,), dtype=np.float64)
        if self._has_pending_w_updates:
            self._flush_weights_core(sync_logical=False)
        if len(self._c_W) == 3 and max(self._layer_dims) <= 256:
            if n <= max_sample:
                slots_arr = np.arange(n, dtype=np.int32)
            elif rng is not None:
                slots_arr = rng.choice(n, size=max_sample, replace=False).astype(np.int32)
            else:
                step = max(1, n // max_sample)
                slots_arr = np.arange(0, n, step, dtype=np.int32)[:max_sample]
            qs = np.empty((len(slots_arr),), dtype=np.float64)
            _batch_modularity_q_d2_slots_parallel(
                slots_arr,
                self._c_W[0], self._c_W[1], self._c_W[2],
                self._node_masks_cap[0], self._node_masks_cap[1],
                qs,
            )
            return float(np.mean(qs)) if len(qs) > 0 else 0.0, qs
        if self._last_bound_brains is not None:
            if self._use_compact:
                self._sync_compact_to_logical(n)
            return compute_batch_spectral_modularity_q(self._last_bound_brains, max_sample=max_sample, rng=rng)
        return 0.0, np.empty((0,), dtype=np.float64)

    def decay_weights(self, keep: float) -> None:
        """Homeostatic synaptic scaling: multiply all bound weights by ``keep`` (< 1)."""
        n = len(self._bound_ids)
        if n == 0 or not (0.0 < keep < 1.0):
            return
        self._flush_weights_core(sync_logical=False)
        k = np.float32(keep)
        for w_mat in self._c_W:
            np.multiply(w_mat[:n], k, out=w_mat[:n])
        k_b = np.float32(1.0 - 0.5 * (1.0 - float(keep)))
        for b_vec in self.B_batch:
            np.multiply(b_vec, k_b, out=b_vec)
        if self._c_W_in:
            for w_in in self._c_W_in:
                np.multiply(w_in[:n], k, out=w_in[:n])
        if self._B_innate_cap:
            for b_in in self._B_innate_cap:
                b_in[:n] *= k_b
        if self._use_compact:
            self._sync_compact_to_logical(n, sync_innate=bool(self._c_W_in))

    def decay_baldwin_plastic_pool(
        self,
        plastic_keep: float,
        germline_keep: float = 1.0,
        sync_logical: bool = True,
    ) -> None:
        """Compiled prange Baldwin decay directly over live compact pool buffers."""
        n = len(self._bound_ids)
        if n == 0 or not (0.0 < plastic_keep <= 1.0) or not (0.0 < germline_keep <= 1.0):
            return
        self._flush_weights_core(sync_logical=False)
        if not self._c_W_in:
            self.decay_weights(plastic_keep)
            return
        k_p = np.float32(plastic_keep)
        k_g = np.float32(germline_keep)
        kb_p = np.float32(1.0 - 0.5 * (1.0 - float(plastic_keep)))
        kb_g = np.float32(1.0 - 0.5 * (1.0 - float(germline_keep)))
        has_innate_b = bool(self._B_innate_cap)
        num_layers = len(self._c_W)
        use_par = n >= _PARALLEL_N_THRESHOLD
        for idx in range(num_layers):
            lr, lc = self._layer_live_shape(idx, num_layers)
            b_in = self._B_innate_cap[idx] if (has_innate_b and idx < len(self._B_innate_cap)) else _EMPTY_F32_2D
            if use_par:
                _decay_baldwin_layer_parallel(
                    n, self._c_W[idx], self._c_W_in[idx], self._B_cap[idx], b_in,
                    has_innate_b, k_p, k_g, kb_p, kb_g, lr, lc,
                )
            else:
                _decay_baldwin_layer_serial(
                    n, self._c_W[idx], self._c_W_in[idx], self._B_cap[idx], b_in,
                    has_innate_b, k_p, k_g, kb_p, kb_g, lr, lc,
                )
        if self._use_compact:
            if sync_logical:
                self._sync_compact_to_logical(n, sync_innate=(k_g != _F32_ONE))
            else:
                self._compact_w_dirty = True
                if k_g != _F32_ONE:
                    self._innate_compact_dirty = True

    def decay_baldwin_plastic(
        self, plastic_keep: float, germline_keep: float = 1.0
    ) -> None:
        """Relax plastic RL drift toward innate weights while gently stabilizing the germline."""
        self.decay_baldwin_plastic_pool(plastic_keep, germline_keep, sync_logical=True)

    # ------------------------------------------------------------------
    # Slot Management & Zero-Copy Pool Binding
    # ------------------------------------------------------------------

    def _copy_or_init_slot(
        self, new_idx: int, old_slot: Optional[int], br: BlobBrain, num_layers: int
    ) -> None:
        rec_dim = self._recurrent_dim
        has_innate = bool(self._W_innate_cap)
        use_carryover = bool(self._EW_res_cap)
        n_hidden = len(self._node_masks_cap)
        use_c = self._use_compact and len(self._c_W) == num_layers

        if old_slot is not None:
            if old_slot != new_idx:
                for l_idx in range(n_hidden):
                    self._node_masks_cap[l_idx][new_idx] = self._node_masks_cap[l_idx][old_slot]
                for lay in range(num_layers):
                    self._W_cap[lay][new_idx] = self._W_cap[lay][old_slot]
                    self._B_cap[lay][new_idx] = self._B_cap[lay][old_slot]
                    self._conn_masks_cap[lay][new_idx] = self._conn_masks_cap[lay][old_slot]
                    if has_innate:
                        self._W_innate_cap[lay][new_idx] = self._W_innate_cap[lay][old_slot]
                        self._B_innate_cap[lay][new_idx] = self._B_innate_cap[lay][old_slot]
                    self._TB_cap[lay][new_idx] = self._TB_cap[lay][old_slot]
                    if use_c:
                        self._c_W[lay][new_idx] = self._c_W[lay][old_slot]
                        self._c_cm[lay][new_idx] = self._c_cm[lay][old_slot]
                        if has_innate and self._c_W_in:
                            self._c_W_in[lay][new_idx] = self._c_W_in[lay][old_slot]
                        self._c_A_hist[lay][new_idx] = self._c_A_hist[lay][old_slot]
                        self._c_D_hist[lay][new_idx] = self._c_D_hist[lay][old_slot]
                        if use_carryover and self._c_EW:
                            self._c_EW[lay][new_idx] = self._c_EW[lay][old_slot]
                    else:
                        self._A_hist_cap[lay][new_idx] = self._A_hist_cap[lay][old_slot]
                        self._D_hist_cap[lay][new_idx] = self._D_hist_cap[lay][old_slot]
                        if use_carryover:
                            self._EW_res_cap[lay][new_idx] = self._EW_res_cap[lay][old_slot]
                if use_c:
                    self._c_Y_hist[new_idx] = self._c_Y_hist[old_slot]
                else:
                    self._Y_out_hist_cap[new_idx] = self._Y_out_hist_cap[old_slot]
                self._M_eff_hist_cap[new_idx] = self._M_eff_hist_cap[old_slot]
                self._abcd_A_cap[new_idx] = self._abcd_A_cap[old_slot]
                self._abcd_B_cap[new_idx] = self._abcd_B_cap[old_slot]
                self._abcd_C_cap[new_idx] = self._abcd_C_cap[old_slot]
                self._abcd_D_cap[new_idx] = self._abcd_D_cap[old_slot]
                self._abcd_eta_cap[new_idx] = self._abcd_eta_cap[old_slot]
                self._res_scale_cap[new_idx] = self._res_scale_cap[old_slot]
                self._res_accum_cap[new_idx] = self._res_accum_cap[old_slot]
                self._trace_weights_cap[new_idx] = self._trace_weights_cap[old_slot]
                self._accum_coef_cap[new_idx] = self._accum_coef_cap[old_slot]
                self._last_out_cap[new_idx] = self._last_out_cap[old_slot]
                self._out_valid_cap[new_idx] = False
                if len(self._reward_baseline_cap) > old_slot:
                    self._reward_baseline_cap[new_idx] = self._reward_baseline_cap[old_slot]
                if len(self._reward_baseline_dense_cap) > old_slot:
                    self._reward_baseline_dense_cap[new_idx] = self._reward_baseline_dense_cap[old_slot]
                if len(self._abcd_stage_mult_buf) > old_slot and len(self._abcd_stage_mult_buf) > new_idx:
                    self._abcd_stage_mult_buf[new_idx] = self._abcd_stage_mult_buf[old_slot]
                if rec_dim > 0:
                    self._H_cap[new_idx] = self._H_cap[old_slot]
                    self._rec_alphas_cap[new_idx] = self._rec_alphas_cap[old_slot]
                    self._rec_mask_cap[new_idx] = self._rec_mask_cap[old_slot]
        else:
            for l_idx in range(n_hidden):
                self._node_masks_cap[l_idx][new_idx] = br.node_masks[l_idx]
            for lay in range(num_layers):
                self._W_cap[lay][new_idx] = br.weights[lay]
                self._B_cap[lay][new_idx] = br.biases[lay]
                self._conn_masks_cap[lay][new_idx] = br.conn_masks[lay]
                if has_innate and br.innate_weights:
                    self._W_innate_cap[lay][new_idx] = br.innate_weights[lay]
                    self._B_innate_cap[lay][new_idx] = br.innate_biases[lay]
                self._TB_cap[lay][new_idx] = _F32_ZERO
                if use_c:
                    cr, cc = self._c_dims[lay], self._c_dims[lay + 1]
                    self._c_W[lay][new_idx] = br.weights[lay][:cr, :cc]
                    self._c_cm[lay][new_idx] = br.conn_masks[lay][:cr, :cc]
                    if has_innate and br.innate_weights and self._c_W_in:
                        self._c_W_in[lay][new_idx] = br.innate_weights[lay][:cr, :cc]
                    self._c_A_hist[lay][new_idx] = _F32_ZERO
                    self._c_D_hist[lay][new_idx] = _F32_ZERO
                    if use_carryover and self._c_EW:
                        self._c_EW[lay][new_idx] = _F32_ZERO
                else:
                    self._A_hist_cap[lay][new_idx] = _F32_ZERO
                    self._D_hist_cap[lay][new_idx] = _F32_ZERO
                    if use_carryover:
                        self._EW_res_cap[lay][new_idx] = _F32_ZERO
            if use_c:
                self._c_Y_hist[new_idx] = _F32_ZERO
            else:
                self._Y_out_hist_cap[new_idx] = _F32_ZERO
            self._M_eff_hist_cap[new_idx] = _F32_ZERO
            self._abcd_A_cap[new_idx] = br.abcd_A
            self._abcd_B_cap[new_idx] = br.abcd_B
            self._abcd_C_cap[new_idx] = br.abcd_C
            self._abcd_D_cap[new_idx] = br.abcd_D
            self._abcd_eta_cap[new_idx] = br.abcd_eta
            self._res_scale_cap[new_idx] = _F32_ONE
            self._res_accum_cap[new_idx] = _F32_ZERO
            self._trace_weights_cap[new_idx] = _F32_ZERO
            self._accum_coef_cap[new_idx] = _F32_ZERO
            self._last_out_cap[new_idx] = _F32_ZERO
            self._out_valid_cap[new_idx] = False
            if len(self._abcd_stage_mult_buf) > new_idx:
                self._abcd_stage_mult_buf[new_idx] = _F32_ONE
            if rec_dim > 0:
                if br.hidden_state is not None and br.hidden_state.shape == (rec_dim,):
                    self._H_cap[new_idx] = br.hidden_state
                else:
                    self._H_cap[new_idx] = _F32_ZERO
                rd = br.rec_decay
                self._rec_alphas_cap[new_idx] = rd if rd is not None else self._mem_alphas
                self._rec_mask_cap[new_idx] = br.rec_mask if br.rec_mask is not None else _F32_ONE
            d_br = br.__dict__
            rb_init = float(d_br.get("_reward_baseline_event", d_br.get("reward_baseline_event", 0.0)))
            rb_dense_init = float(d_br.get("_reward_baseline_dense", d_br.get("reward_baseline_dense", 0.0)))
            self._reward_baseline_cap[new_idx] = np.float32(rb_init)
            self._reward_baseline_dense_cap[new_idx] = np.float32(rb_dense_init)
            br._reward_baseline_event = float(self._reward_baseline_cap[new_idx])
            br._reward_baseline_dense = float(self._reward_baseline_dense_cap[new_idx])
            br._reward_baseline = br._reward_baseline_event + br._reward_baseline_dense

        for l_idx in range(n_hidden):
            br.node_masks[l_idx] = self._node_masks_cap[l_idx][new_idx]
        for lay in range(num_layers):
            br.weights[lay] = self._W_cap[lay][new_idx]
            br.biases[lay] = self._B_cap[lay][new_idx]
            br.conn_masks[lay] = self._conn_masks_cap[lay][new_idx]
            if has_innate and br.innate_weights:
                br.innate_weights[lay] = self._W_innate_cap[lay][new_idx]
                br.innate_biases[lay] = self._B_innate_cap[lay][new_idx]
        if rec_dim > 0:
            br.hidden_state = self._H_cap[new_idx]
            br.rec_mask = self._rec_mask_cap[new_idx]

    def swap_remove_slot(
        self,
        idx: int,
        last: int,
        moved_brain: Optional[BlobBrain] = None,
        new_epoch: int = -1,
    ) -> bool:
        """O(1) in-place slot swap-remove synchronized with world._compact_living_blobs (zero full rebind!)."""
        old_n = len(self._bound_ids)
        if old_n == 0 or last != old_n - 1 or not (0 <= idx <= last):
            self.invalidate()
            return False
        dead_id = self._bound_ids[idx]
        self._slot_map.pop(dead_id, None)
        num_layers = len(self._W_cap)

        if idx != last:
            moved_id = self._bound_ids[last]
            br = moved_brain
            if br is None and self._last_bound_brains is not None and last < len(self._last_bound_brains):
                cand = self._last_bound_brains[last]
                if id(cand) == moved_id:
                    br = cand
            if br is None:
                self.invalidate()
                return False
            self._copy_or_init_slot(idx, last, br, num_layers)
            self._bound_ids[idx] = moved_id
            self._slot_map[moved_id] = idx

        self._bound_ids.pop()
        new_n = old_n - 1
        self.W_batch = [w[:new_n] for w in self._W_cap]
        self.B_batch = [b[:new_n] for b in self._B_cap]
        self.TB_batch = [tb[:new_n] for tb in self._TB_cap]
        if new_epoch >= 0:
            self._last_epoch = new_epoch
        return True

    def append_slot(self, brain: BlobBrain, new_epoch: int = -1) -> bool:
        """O(1) slot append synchronized with world._append_blobs_to_kin_arrays (returns False if grow needed)."""
        old_n = len(self._bound_ids)
        if (
            old_n == 0
            or not self._layer_dims
            or brain.layer_dims != self._layer_dims
            or old_n >= self._capacity
            or bool(brain.config.baldwin_plasticity) != bool(self._W_innate_cap)
        ):
            return False
        num_layers = len(self._W_cap)
        new_idx = old_n
        # Check if this newborn brain extends active prefix beyond current compact backing
        need_layout = False
        if self._all_dense and not brain._is_fully_dense:
            self._all_dense = False
            need_layout = True
        if not self._all_dense:
            for l_idx in range(len(self._live_max_h)):
                nz = np.flatnonzero(brain.node_masks[l_idx] > 0.5)
                hi = int(nz[-1]) + 1 if len(nz) > 0 else 1
                if hi > self._live_max_h[l_idx]:
                    self._live_max_h[l_idx] = hi
                    if self._use_compact and hi > self._c_dims[l_idx + 1]:
                        need_layout = True
            if self._recurrent_dim > 0 and brain.rec_mask is not None:
                nz_r = np.flatnonzero(brain.rec_mask > 0.5)
                hi_r = int(nz_r[-1]) + 1 if len(nz_r) > 0 else 0
                if hi_r > self._live_max_r:
                    self._live_max_r = hi_r
                    if self._use_compact and (INPUT_DIM + hi_r) > self._c_dims[0]:
                        need_layout = True
        if need_layout:
            self._sync_compact_layout(old_n)

        brain._pool_ref = self
        self._copy_or_init_slot(new_idx, None, brain, num_layers)
        bid = id(brain)
        self._bound_ids.append(bid)
        self._slot_map[bid] = new_idx
        new_n = old_n + 1
        self.W_batch = [w[:new_n] for w in self._W_cap]
        self.B_batch = [b[:new_n] for b in self._B_cap]
        self.TB_batch = [tb[:new_n] for tb in self._TB_cap]
        if new_epoch >= 0:
            self._last_epoch = new_epoch
        return True

    def _bind_fallback_copy(self, brains: List[BlobBrain], num_layers: int) -> None:
        if self._bound_ids:
            if self._has_pending_w_updates:
                self.flush_weights()
            elif self._use_compact:
                self._sync_compact_to_logical(len(self._bound_ids))
        self._use_compact = False
        self._c_dims = list(self._layer_dims)
        self._c_W = self._W_cap
        self._c_W_in = self._W_innate_cap
        self._c_cm = self._conn_masks_cap
        self._c_EW = self._EW_res_cap
        self._c_A_hist = self._A_hist_cap
        self._c_D_hist = self._D_hist_cap
        self._c_Y_hist = self._Y_out_hist_cap
        self._c_Z = self._Z_cap
        rec_dim = self._recurrent_dim
        use_carryover = bool(self._EW_res_cap)
        n_hidden = len(self._node_masks_cap)
        needs_cycle = (
            any(
                any(br.weights[lay].base is self._W_cap[lay] for lay in range(num_layers))
                for br in brains
            )
            if len(self._W_cap) == num_layers
            else False
        )

        has_innate = bool(self._W_innate_cap)
        old_slots = [self._slot_map.get(id(br)) for br in brains]
        rb_len = len(self._reward_baseline_cap)
        rb_dense_len = len(self._reward_baseline_dense_cap)
        prior_rbs = [
            float(self._reward_baseline_cap[oslot])
            if (oslot is not None and oslot < rb_len)
            else float(br.__dict__.get("_reward_baseline_event", br.__dict__.get("reward_baseline_event", 0.0)))
            for br, oslot in zip(brains, old_slots, strict=False)
        ]
        prior_rb_denses = [
            float(self._reward_baseline_dense_cap[oslot])
            if (oslot is not None and oslot < rb_dense_len)
            else float(br.__dict__.get("_reward_baseline_dense", br.__dict__.get("reward_baseline_dense", 0.0)))
            for br, oslot in zip(brains, old_slots, strict=False)
        ]

        if not needs_cycle:
            for new_idx, br in enumerate(brains):
                br._pool_ref = self
                for l_idx in range(n_hidden):
                    self._node_masks_cap[l_idx][new_idx] = br.node_masks[l_idx]
                    br.node_masks[l_idx] = self._node_masks_cap[l_idx][new_idx]
                for lay in range(num_layers):
                    self._W_cap[lay][new_idx] = br.weights[lay]
                    self._B_cap[lay][new_idx] = br.biases[lay]
                    self._conn_masks_cap[lay][new_idx] = br.conn_masks[lay]
                    if has_innate and br.innate_weights:
                        self._W_innate_cap[lay][new_idx] = br.innate_weights[lay]
                        self._B_innate_cap[lay][new_idx] = br.innate_biases[lay]
                    self._TB_cap[lay][new_idx] = _F32_ZERO
                    self._A_hist_cap[lay][new_idx] = _F32_ZERO
                    self._D_hist_cap[lay][new_idx] = _F32_ZERO
                    if use_carryover:
                        self._EW_res_cap[lay][new_idx] = _F32_ZERO
                    br.weights[lay] = self._W_cap[lay][new_idx]
                    br.biases[lay] = self._B_cap[lay][new_idx]
                    br.conn_masks[lay] = self._conn_masks_cap[lay][new_idx]
                    if has_innate and br.innate_weights:
                        br.innate_weights[lay] = self._W_innate_cap[lay][new_idx]
                        br.innate_biases[lay] = self._B_innate_cap[lay][new_idx]
                self._Y_out_hist_cap[new_idx] = _F32_ZERO
                self._M_eff_hist_cap[new_idx] = _F32_ZERO
                self._abcd_A_cap[new_idx] = br.abcd_A
                self._abcd_B_cap[new_idx] = br.abcd_B
                self._abcd_C_cap[new_idx] = br.abcd_C
                self._abcd_D_cap[new_idx] = br.abcd_D
                self._abcd_eta_cap[new_idx] = br.abcd_eta
                self._res_scale_cap[new_idx] = _F32_ONE
                self._res_accum_cap[new_idx] = _F32_ZERO
                self._trace_weights_cap[new_idx] = _F32_ZERO
                self._accum_coef_cap[new_idx] = _F32_ZERO
                self._last_out_cap[new_idx] = _F32_ZERO
                self._out_valid_cap[new_idx] = False
                self._reward_baseline_cap[new_idx] = np.float32(prior_rbs[new_idx])
                self._reward_baseline_dense_cap[new_idx] = np.float32(prior_rb_denses[new_idx])
                br._reward_baseline_event = float(self._reward_baseline_cap[new_idx])
                br._reward_baseline_dense = float(self._reward_baseline_dense_cap[new_idx])
                br._reward_baseline = br._reward_baseline_event + br._reward_baseline_dense
                if rec_dim > 0:
                    if br.hidden_state is not None and br.hidden_state.shape == (rec_dim,):
                        self._H_cap[new_idx] = br.hidden_state
                    else:
                        self._H_cap[new_idx] = _F32_ZERO
                    rd = br.rec_decay
                    self._rec_alphas_cap[new_idx] = rd if rd is not None else self._mem_alphas
                    self._rec_mask_cap[new_idx] = br.rec_mask if br.rec_mask is not None else _F32_ONE
                    br.hidden_state = self._H_cap[new_idx]
                    br.rec_mask = self._rec_mask_cap[new_idx]
        else:
            saved_w: Dict[int, List[np.ndarray]] = {}
            saved_b: Dict[int, List[np.ndarray]] = {}
            saved_iw: Dict[int, List[np.ndarray]] = {}
            saved_ib: Dict[int, List[np.ndarray]] = {}
            saved_nm: Dict[int, List[np.ndarray]] = {}
            saved_cm: Dict[int, List[np.ndarray]] = {}
            saved_h: Dict[int, np.ndarray] = {}
            saved_ra: Dict[int, np.ndarray] = {}
            saved_rm: Dict[int, np.ndarray] = {}
            for new_idx, (_br, old_slot) in enumerate(zip(brains, old_slots, strict=False)):
                if old_slot is not None and old_slot != new_idx:
                    saved_w[new_idx] = [self._W_cap[lay][old_slot].copy() for lay in range(num_layers)]
                    saved_b[new_idx] = [self._B_cap[lay][old_slot].copy() for lay in range(num_layers)]
                    saved_nm[new_idx] = [self._node_masks_cap[lay][old_slot].copy() for lay in range(n_hidden)]
                    saved_cm[new_idx] = [self._conn_masks_cap[lay][old_slot].copy() for lay in range(num_layers)]
                    if has_innate:
                        saved_iw[new_idx] = [self._W_innate_cap[lay][old_slot].copy() for lay in range(num_layers)]
                        saved_ib[new_idx] = [self._B_innate_cap[lay][old_slot].copy() for lay in range(num_layers)]
                    if rec_dim > 0:
                        saved_h[new_idx] = self._H_cap[old_slot].copy()
                        saved_ra[new_idx] = self._rec_alphas_cap[old_slot].copy()
                        saved_rm[new_idx] = self._rec_mask_cap[old_slot].copy()
            for new_idx, br in enumerate(brains):
                br._pool_ref = self
                for l_idx in range(n_hidden):
                    if new_idx in saved_nm:
                        self._node_masks_cap[l_idx][new_idx] = saved_nm[new_idx][l_idx]
                    elif br.node_masks[l_idx].base is not self._node_masks_cap[l_idx]:
                        self._node_masks_cap[l_idx][new_idx] = br.node_masks[l_idx]
                    br.node_masks[l_idx] = self._node_masks_cap[l_idx][new_idx]
                for lay in range(num_layers):
                    if new_idx in saved_w:
                        self._W_cap[lay][new_idx] = saved_w[new_idx][lay]
                        self._B_cap[lay][new_idx] = saved_b[new_idx][lay]
                        self._conn_masks_cap[lay][new_idx] = saved_cm[new_idx][lay]
                        if has_innate and new_idx in saved_iw:
                            self._W_innate_cap[lay][new_idx] = saved_iw[new_idx][lay]
                            self._B_innate_cap[lay][new_idx] = saved_ib[new_idx][lay]
                    else:
                        if br.weights[lay].base is not self._W_cap[lay]:
                            self._W_cap[lay][new_idx] = br.weights[lay]
                            self._B_cap[lay][new_idx] = br.biases[lay]
                        if br.conn_masks[lay].base is not self._conn_masks_cap[lay]:
                            self._conn_masks_cap[lay][new_idx] = br.conn_masks[lay]
                        if has_innate and br.innate_weights:
                            if br.innate_weights[lay].base is not self._W_innate_cap[lay]:
                                self._W_innate_cap[lay][new_idx] = br.innate_weights[lay]
                                self._B_innate_cap[lay][new_idx] = br.innate_biases[lay]
                    self._TB_cap[lay][new_idx] = _F32_ZERO
                    self._A_hist_cap[lay][new_idx] = _F32_ZERO
                    self._D_hist_cap[lay][new_idx] = _F32_ZERO
                    if use_carryover:
                        self._EW_res_cap[lay][new_idx] = _F32_ZERO
                    br.weights[lay] = self._W_cap[lay][new_idx]
                    br.biases[lay] = self._B_cap[lay][new_idx]
                    br.conn_masks[lay] = self._conn_masks_cap[lay][new_idx]
                    if has_innate and br.innate_weights:
                        br.innate_weights[lay] = self._W_innate_cap[lay][new_idx]
                        br.innate_biases[lay] = self._B_innate_cap[lay][new_idx]
                self._Y_out_hist_cap[new_idx] = _F32_ZERO
                self._M_eff_hist_cap[new_idx] = _F32_ZERO
                self._abcd_A_cap[new_idx] = br.abcd_A
                self._abcd_B_cap[new_idx] = br.abcd_B
                self._abcd_C_cap[new_idx] = br.abcd_C
                self._abcd_D_cap[new_idx] = br.abcd_D
                self._abcd_eta_cap[new_idx] = br.abcd_eta
                self._res_scale_cap[new_idx] = _F32_ONE
                self._res_accum_cap[new_idx] = _F32_ZERO
                self._trace_weights_cap[new_idx] = _F32_ZERO
                self._accum_coef_cap[new_idx] = _F32_ZERO
                self._last_out_cap[new_idx] = _F32_ZERO
                self._out_valid_cap[new_idx] = False
                self._reward_baseline_cap[new_idx] = np.float32(prior_rbs[new_idx])
                self._reward_baseline_dense_cap[new_idx] = np.float32(prior_rb_denses[new_idx])
                br._reward_baseline_event = float(self._reward_baseline_cap[new_idx])
                br._reward_baseline_dense = float(self._reward_baseline_dense_cap[new_idx])
                br._reward_baseline = br._reward_baseline_event + br._reward_baseline_dense
                if rec_dim > 0:
                    if new_idx in saved_h:
                        self._H_cap[new_idx] = saved_h[new_idx]
                        self._rec_alphas_cap[new_idx] = saved_ra[new_idx]
                        self._rec_mask_cap[new_idx] = saved_rm[new_idx]
                    else:
                        if br.hidden_state is not None and br.hidden_state.shape == (rec_dim,):
                            self._H_cap[new_idx] = br.hidden_state
                        else:
                            self._H_cap[new_idx] = _F32_ZERO
                        rd = br.rec_decay
                        self._rec_alphas_cap[new_idx] = rd if rd is not None else self._mem_alphas
                        self._rec_mask_cap[new_idx] = br.rec_mask if br.rec_mask is not None else _F32_ONE
                    br.hidden_state = self._H_cap[new_idx]
                    br.rec_mask = self._rec_mask_cap[new_idx]
        self._ring_ptr = 0
        self._abcd_ptr = 0

    def _ensure_pool_capacity(self, dims: List[int], n: int, old_n: int, baldwin_plasticity: bool = False) -> bool:
        if dims != self._layer_dims or (baldwin_plasticity != bool(self._W_innate_cap)):
            if self._has_pending_w_updates and self._bound_ids:
                self.flush_weights()
            is_large = max(dims) > 512
            new_cap = max(64, ((n + 127) // 128) * 128) if is_large else max(64, int(n * 1.5))
            self._allocate_capacity(dims, new_cap, preserve_n=0, baldwin_plasticity=baldwin_plasticity)
            self._slot_map.clear()
            self._ring_ptr = 0
            self._abcd_ptr = 0
            return True
        if n > self._capacity:
            is_large = max(dims) > 512
            new_cap = max(64, ((n + 127) // 128) * 128) if is_large else max(64, int(self._capacity * 1.5), int(n * 1.25))
            self._allocate_capacity(dims, new_cap, preserve_n=old_n, baldwin_plasticity=baldwin_plasticity)
            return True
        return False

    def bind(self, brains: List[BlobBrain], pool_epoch: int = -1) -> None:
        n = len(brains)
        if n == 0:
            self.invalidate()
            return

        # O(1) instant fast-path when caller tracks pool_epoch (zero list scan!)
        if (
            pool_epoch >= 0
            and pool_epoch == self._last_epoch
            and n == len(self._bound_ids)
            and not self._masks_dirty
            and self._layer_dims
        ):
            self._last_bound_brains = brains
            return

        dims = brains[0].layer_dims
        baldwin_plasticity = bool(brains[0].config.baldwin_plasticity)
        old_n = len(self._bound_ids)
        if n == old_n and dims == self._layer_dims and (baldwin_plasticity == bool(self._W_innate_cap)):
            if getattr(self, "_last_bound_brains", None) is brains:
                if self._masks_dirty:
                    self._refresh_live_extents(n, brains)
                    if self._use_compact:
                        self._sync_conn_masks_logical_to_compact(n)
                    self._masks_dirty = False
                if pool_epoch >= 0:
                    self._last_epoch = pool_epoch
                return
            if self._bound_ids and id(brains[0]) == self._bound_ids[0] and id(brains[-1]) == self._bound_ids[-1]:
                if all(id(brains[i]) == self._bound_ids[i] for i in range(n)):
                    self._last_bound_brains = brains
                    if self._masks_dirty:
                        self._refresh_live_extents(n, brains)
                        if self._use_compact:
                            self._sync_conn_masks_logical_to_compact(n)
                        self._masks_dirty = False
                    if pool_epoch >= 0:
                        self._last_epoch = pool_epoch
                    return

        self._last_bound_brains = brains
        curr_ids = [id(br) for br in brains]
        num_layers = len(dims) - 1
        cap_reallocated = self._ensure_pool_capacity(dims, n, old_n, baldwin_plasticity=baldwin_plasticity)

        slot_map = self._slot_map
        is_monotonic = bool(slot_map) and all(
            (slot_map.get(bid) is None or slot_map[bid] >= new_idx)
            for new_idx, bid in enumerate(curr_ids)
        )

        if is_monotonic:
            first_diff = 0
            if not cap_reallocated:
                limit = min(old_n, n)
                while first_diff < limit and curr_ids[first_diff] == self._bound_ids[first_diff]:
                    first_diff += 1

            for new_idx in range(first_diff, n):
                br = brains[new_idx]
                br._pool_ref = self
                old_slot = slot_map.get(curr_ids[new_idx])
                if old_slot == new_idx and not cap_reallocated:
                    continue
                self._copy_or_init_slot(new_idx, old_slot, br, num_layers)
        else:
            self._bind_fallback_copy(brains, num_layers)

        self._bound_ids = curr_ids
        self._slot_map = {bid: idx for idx, bid in enumerate(curr_ids)}
        self.W_batch = [w[:n] for w in self._W_cap]
        self.B_batch = [b[:n] for b in self._B_cap]
        self.TB_batch = [tb[:n] for tb in self._TB_cap]
        self._refresh_live_extents(n, brains)
        self._masks_dirty = False
        self._last_epoch = pool_epoch if pool_epoch >= 0 else -1

    # ------------------------------------------------------------------
    # Ring-Buffer Rollover & Compiled Trace Recording
    # ------------------------------------------------------------------

    def _layer_live_shape(self, lay: int, num_layers: int) -> Tuple[int, int]:
        """Active-prefix (live_rows, live_cols) bounds for layer `lay`."""
        if self._all_dense or not self._live_max_h:
            return self._layer_dims[lay], self._layer_dims[lay + 1]
        if lay == 0:
            r_lim = INPUT_DIM + (self._live_max_r if self._recurrent_dim > 0 else 0)
        else:
            r_lim = self._live_max_h[lay - 1]
        if lay == num_layers - 1:
            c_lim = OUTPUT_DIM + (self._live_max_r if self._recurrent_dim > 0 else 0)
        else:
            c_lim = self._live_max_h[lay]
        return min(r_lim, self._layer_dims[lay]), min(c_lim, self._layer_dims[lay + 1])

    def _prepare_ring_slot(self, n: int, num_layers: int) -> int:
        """Advance ring pointer, compiling any wrap-around carryover fold on compact L3 buffers."""
        trace_rank = self._current_trace_rank
        use_carryover = bool(self._c_EW)
        if self._ring_ptr >= trace_rank:
            if self._abcd_ptr > 0:
                st_mults = (
                    self._abcd_stage_mult_buf
                    if (self._last_abcd_has_stage_mults and len(self._abcd_stage_mult_buf) >= n)
                    else None
                )
                self.flush_abcd_plasticity(
                    brains=None,
                    stage_lr_mults=st_mults,
                    lambda_w=self._last_abcd_lambda_w,
                    dw_cap=self._last_abcd_dw_cap,
                    fuse_pg=True,
                    sync_logical=False,
                )
            else:
                self._flush_weights_core(sync_logical=False)
            last_k = trace_rank - 1
            if use_carryover and last_k > 0:
                use_par = n >= _PARALLEL_N_THRESHOLD
                for idx in range(num_layers):
                    lr, lc = self._layer_live_shape(idx, num_layers)
                    if use_par:
                        _fold_ring_to_carryover_parallel(
                            self._c_EW[idx], self._res_scale_cap,
                            self._c_A_hist[idx], self._c_D_hist[idx],
                            self._trace_weights_cap, n, last_k, lr, lc,
                        )
                    else:
                        _fold_ring_to_carryover_serial(
                            self._c_EW[idx], self._res_scale_cap,
                            self._c_A_hist[idx], self._c_D_hist[idx],
                            self._trace_weights_cap, n, last_k, lr, lc,
                        )
                self._res_scale_cap[:n] = _F32_ONE
            else:
                for idx in range(num_layers):
                    self._c_A_hist[idx][:n, 0, :] = self._c_A_hist[idx][:n, last_k, :]
                    self._c_D_hist[idx][:n, 0, :] = self._c_D_hist[idx][:n, last_k, :]
            self._c_Y_hist[:n, 0, :] = self._c_Y_hist[:n, last_k, :]
            self._M_eff_hist_cap[:n, :] = _F32_ZERO
            self._trace_weights_cap[:n, 0] = self._trace_weights_cap[:n, last_k]
            self._trace_weights_cap[:n, 1:] = _F32_ZERO
            self._accum_coef_cap[:n, :] = _F32_ZERO
            if use_carryover:
                self._res_accum_cap[:n] = _F32_ZERO
            self._ring_ptr = 1
            self._abcd_ptr = 0

        k = self._ring_ptr
        self._trace_weights_cap[:n, k] = _F32_ZERO
        self._accum_coef_cap[:n, k] = _F32_ZERO
        self._ring_ptr = k + 1
        return k

    def _record_ring_buffer_traces(
        self,
        n: int,
        num_layers: int,
        acts: List[np.ndarray],
        out_act: np.ndarray,
        act_kind: str,
        eps: Optional[np.ndarray] = None,
    ) -> None:
        """Compiled Numba ring-buffer trace recorder for arbitrary-depth / wide networks."""
        k = self._prepare_ring_slot(n, num_layers)
        use_carryover = bool(self._EW_res_cap)
        decay = np.float32(0.98)
        one_minus_decay = np.float32(0.02)
        sl = slice(0, n)

        if k > 0:
            self._trace_weights_cap[sl, :k] *= decay
        if use_carryover:
            self._res_scale_cap[sl] *= decay
        self._trace_weights_cap[sl, k] = one_minus_decay
        self._Y_out_hist_cap[sl, k, :] = out_act

        sech2 = np.maximum(np.float32(0.15), _F32_ONE - out_act * out_act)
        if eps is not None:
            delta = _umath_clip(eps, np.float32(-3.0), np.float32(3.0)) * sech2
        else:
            delta = out_act * sech2
        if not self._all_dense and self._recurrent_dim > 0:
            delta[:, OUTPUT_DIM:] *= self._rec_mask_cap[sl]

        act_code = _ACT_CODE_MAP.get(act_kind, 0)
        use_par = n >= _PARALLEL_N_THRESHOLD
        target_len = len(out_act)
        d_back_cap_len = len(self._D_back_cap[0]) if self._D_back_cap else 0
        has_masks = not self._all_dense

        for idx in range(num_layers - 1, -1, -1):
            if use_par:
                record_ring_traces_layer_numba(
                    acts[idx], delta, self._A_hist_cap[idx], self._D_hist_cap[idx],
                    self._TB_cap[idx], k, n, decay, one_minus_decay,
                )
            else:
                _record_ring_traces_layer_serial(
                    acts[idx], delta, self._A_hist_cap[idx], self._D_hist_cap[idx],
                    self._TB_cap[idx], k, n, decay, one_minus_decay,
                )
            if idx > 0:
                if target_len <= d_back_cap_len:
                    d_out = self._D_back_cap[idx][:target_len, :, 0]
                else:
                    d_out = np.empty((target_len, self._layer_dims[idx]), dtype=np.float32)
                nm = self._node_masks_cap[idx - 1] if (has_masks and (idx - 1) < len(self._node_masks_cap)) else _EMPTY_F32_2D
                if use_par:
                    _backprop_delta_masked_parallel(
                        self.W_batch[idx][sl], delta, acts[idx], nm, has_masks, d_out, act_code
                    )
                else:
                    _backprop_delta_masked_serial(
                        self.W_batch[idx][sl], delta, acts[idx], nm, has_masks, d_out, act_code
                    )
                delta = d_out

    # ------------------------------------------------------------------
    # Batched Forward & Trace (L1-Fused Fast Path + Arbitrary-Depth Path)
    # ------------------------------------------------------------------

    def forward_and_trace(
        self,
        brains: List[BlobBrain],
        obs_batch: np.ndarray,
        explore_noise: float,
        rng: np.random.Generator,
        inspect_idx: int = -1,
        update_traces: bool = True,
        pool_epoch: int = -1,
        use_kernel_rng: bool = False,
    ) -> np.ndarray:
        self.bind(brains, pool_epoch=pool_epoch)
        n = len(brains)
        if n == 0:
            return np.empty((0, OUTPUT_DIM), dtype=np.float32)

        num_layers = len(self._c_W)
        act_kind = brains[0].config.activation
        act_code = _ACT_CODE_MAP.get(act_kind, 0)
        chunk_cap = len(self._c_Z[0]) if self._c_Z else n
        rec_dim = self._recurrent_dim
        has_noise = explore_noise > 1e-6
        max_dim = max(self._layer_dims)

        # Zero-copy fast path when obs_batch is already C-contiguous float32 of exact width INPUT_DIM
        if (
            isinstance(obs_batch, np.ndarray)
            and obs_batch.dtype == np.float32
            and obs_batch.shape[1] == INPUT_DIM
            and obs_batch.flags.c_contiguous
        ):
            obs_in = obs_batch[:n]
        else:
            obs_in = np.asarray(obs_batch[:n], dtype=np.float32)
            if obs_in.shape[1] < INPUT_DIM:
                padded_obs = np.zeros((n, INPUT_DIM), dtype=np.float32)
                padded_obs[:, : obs_in.shape[1]] = obs_in
                obs_in = padded_obs
            elif obs_in.shape[1] > INPUT_DIM:
                obs_in = np.ascontiguousarray(obs_in[:, :INPUT_DIM])
            elif not obs_in.flags.c_contiguous:
                obs_in = np.ascontiguousarray(obs_in)

        # Fused L1/L3-cache-resident single-launch path for 1- or 2-hidden-layer networks (width <= 512)
        if num_layers in (2, 3) and max_dim <= 512 and n <= chunk_cap:
            out_dim = self._layer_dims[-1]
            if has_noise:
                if use_kernel_rng:
                    if n <= len(self._eps_buf_cap) and self._eps_buf_cap.shape[1] == out_dim:
                        eps_arr = self._eps_buf_cap
                    else:
                        eps_arr = np.empty((n, out_dim), dtype=np.float32)
                    step_seed = np.uint64(rng.integers(0, (1 << 63) - 1))
                    krng_flag = True
                else:
                    if n <= len(self._eps_buf_cap) and self._eps_buf_cap.shape[1] == out_dim:
                        eps_arr = self._eps_buf_cap[:n]
                        rng.standard_normal((n, out_dim), dtype=np.float32, out=eps_arr)
                    else:
                        eps_arr = rng.standard_normal((n, out_dim), dtype=np.float32)
                    step_seed = np.uint64(0)
                    krng_flag = False
            else:
                eps_arr = self._eps_buf_cap if len(self._eps_buf_cap) >= n else _EMPTY_F32_2D
                step_seed = np.uint64(0)
                krng_flag = False

            ring_k = self._prepare_ring_slot(n, num_layers) if update_traces else 0
            use_carryover = bool(self._c_EW)
            has_masks = not self._all_dense
            use_par = n >= _PARALLEL_N_THRESHOLD
            en_f32 = np.float32(explore_noise)
            pre_h_ins = (
                self._H_cap[inspect_idx].copy()
                if (0 <= inspect_idx < n and not update_traces and rec_dim > 0)
                else None
            )

            if num_layers == 3:
                live_h0 = self._live_max_h[0] if self._live_max_h else self._layer_dims[1]
                live_h1 = self._live_max_h[1] if len(self._live_max_h) > 1 else self._layer_dims[2]
                live_r = self._live_max_r if rec_dim > 0 else 0
                if use_par:
                    _fused_forward_trace_d2_parallel(
                        n, obs_in, self._H_cap, self._rec_alphas_cap, self._rec_mask_cap,
                        self._c_W[0], self._B_cap[0], self._c_W[1], self._B_cap[1],
                        self._c_W[2], self._B_cap[2],
                        self._node_masks_cap[0], self._node_masks_cap[1], has_masks,
                        act_code, rec_dim, live_h0, live_h1, live_r,
                        has_noise, en_f32, eps_arr, krng_flag, step_seed, self._last_out_cap,
                        update_traces, ring_k,
                        self._c_A_hist[0], self._c_D_hist[0], self._TB_cap[0],
                        self._c_A_hist[1], self._c_D_hist[1], self._TB_cap[1],
                        self._c_A_hist[2], self._c_D_hist[2], self._TB_cap[2],
                        self._c_Y_hist, self._trace_weights_cap, self._res_scale_cap,
                        use_carryover, self._c_Z[0], self._c_Z[1], self._c_Z[2],
                    )
                else:
                    _fused_forward_trace_d2_serial(
                        n, obs_in, self._H_cap, self._rec_alphas_cap, self._rec_mask_cap,
                        self._c_W[0], self._B_cap[0], self._c_W[1], self._B_cap[1],
                        self._c_W[2], self._B_cap[2],
                        self._node_masks_cap[0], self._node_masks_cap[1], has_masks,
                        act_code, rec_dim, live_h0, live_h1, live_r,
                        has_noise, en_f32, eps_arr, krng_flag, step_seed, self._last_out_cap,
                        update_traces, ring_k,
                        self._c_A_hist[0], self._c_D_hist[0], self._TB_cap[0],
                        self._c_A_hist[1], self._c_D_hist[1], self._TB_cap[1],
                        self._c_A_hist[2], self._c_D_hist[2], self._TB_cap[2],
                        self._c_Y_hist, self._trace_weights_cap, self._res_scale_cap,
                        use_carryover, self._c_Z[0], self._c_Z[1], self._c_Z[2],
                    )
            else:  # num_layers == 2 (depth == 1)
                live_h0 = self._live_max_h[0] if self._live_max_h else self._layer_dims[1]
                live_r = self._live_max_r if rec_dim > 0 else 0
                if use_par:
                    _fused_forward_trace_d1_parallel(
                        n, obs_in, self._H_cap, self._rec_alphas_cap, self._rec_mask_cap,
                        self._c_W[0], self._B_cap[0], self._c_W[1], self._B_cap[1],
                        self._node_masks_cap[0], has_masks,
                        act_code, rec_dim, live_h0, live_r,
                        has_noise, en_f32, eps_arr, krng_flag, step_seed, self._last_out_cap,
                        update_traces, ring_k,
                        self._c_A_hist[0], self._c_D_hist[0], self._TB_cap[0],
                        self._c_A_hist[1], self._c_D_hist[1], self._TB_cap[1],
                        self._c_Y_hist, self._trace_weights_cap, self._res_scale_cap,
                        use_carryover, self._c_Z[0], self._c_Z[1],
                    )
                else:
                    _fused_forward_trace_d1_serial(
                        n, obs_in, self._H_cap, self._rec_alphas_cap, self._rec_mask_cap,
                        self._c_W[0], self._B_cap[0], self._c_W[1], self._B_cap[1],
                        self._node_masks_cap[0], has_masks,
                        act_code, rec_dim, live_h0, live_r,
                        has_noise, en_f32, eps_arr, krng_flag, step_seed, self._last_out_cap,
                        update_traces, ring_k,
                        self._c_A_hist[0], self._c_D_hist[0], self._TB_cap[0],
                        self._c_A_hist[1], self._c_D_hist[1], self._TB_cap[1],
                        self._c_Y_hist, self._trace_weights_cap, self._res_scale_cap,
                        use_carryover, self._c_Z[0], self._c_Z[1],
                    )

            self._out_valid_cap[:n] = True

            if 0 <= inspect_idx < n:
                if update_traces:
                    ins_acts: List[np.ndarray] = []
                    for lay in range(num_layers):
                        full_d = self._layer_dims[lay]
                        src_a = self._c_A_hist[lay][inspect_idx, ring_k]
                        if len(src_a) == full_d:
                            ins_acts.append(src_a.copy())
                        else:
                            pad_a = np.zeros((full_d,), dtype=np.float32)
                            pad_a[: len(src_a)] = src_a
                            ins_acts.append(pad_a)
                    src_y = self._c_Y_hist[inspect_idx, ring_k]
                    full_out_d = self._layer_dims[-1]
                    if len(src_y) == full_out_d:
                        ins_acts.append(src_y.copy())
                    else:
                        pad_y = np.zeros((full_out_d,), dtype=np.float32)
                        pad_y[: len(src_y)] = src_y
                        ins_acts.append(pad_y)
                    brains[inspect_idx].last_activations = ins_acts
                else:
                    ins_a = (
                        np.concatenate([obs_in[inspect_idx], pre_h_ins])
                        if (rec_dim > 0 and pre_h_ins is not None)
                        else obs_in[inspect_idx]
                    )
                    ins_acts = [ins_a.copy()]
                    for idx in range(num_layers):
                        w_full = self.W_batch[idx][inspect_idx]
                        if self._use_compact:
                            cr, cc = self._c_dims[idx], self._c_dims[idx + 1]
                            w_full = np.zeros_like(w_full)
                            w_full[:cr, :cc] = self._c_W[idx][inspect_idx]
                        iz = ins_a @ w_full + self.B_batch[idx][inspect_idx]
                        if idx < num_layers - 1:
                            ins_a = apply_activation(iz, act_kind)
                            if has_masks:
                                ins_a = ins_a * self._node_masks_cap[idx][inspect_idx]
                        else:
                            ins_a = np.tanh(iz)
                        ins_acts.append(ins_a)
                    brains[inspect_idx].last_activations = ins_acts

            return self._last_out_cap[:n]

        # General arbitrary-depth / wide (>512, e.g. width=10000) path
        dummy_noise = np.empty((0, 0), dtype=np.float32)
        has_masks = not self._all_dense

        if n <= chunk_cap:
            if rec_dim > 0:
                in_buf = self._in_buf_cap[:n]
                in_buf[:, :INPUT_DIM] = obs_in
                in_buf[:, INPUT_DIM:] = self._H_cap[:n]
                a = in_buf
            else:
                a = obs_in

            acts: List[np.ndarray] = [a]
            use_numba = n >= _PARALLEL_N_THRESHOLD
            eps_batch: Optional[np.ndarray] = None

            for idx in range(num_layers):
                is_out = idx == num_layers - 1
                w_sub = self.W_batch[idx][:n]
                b_sub = self.B_batch[idx][:n]
                z = self._Z_cap[idx][:n, 0, :]

                if is_out and has_noise:
                    out_dim = z.shape[1]
                    if update_traces and n <= len(self._eps_buf_cap) and self._eps_buf_cap.shape[1] == out_dim:
                        eps_batch = self._eps_buf_cap[:n]
                        rng.standard_normal((n, out_dim), dtype=np.float32, out=eps_batch)
                    else:
                        eps_batch = rng.standard_normal((n, out_dim), dtype=np.float32)

                if use_numba:
                    has_n = is_out and has_noise
                    if has_n and eps_batch is not None:
                        if n <= len(self._noise_buf_cap) and self._noise_buf_cap.shape[1] == z.shape[1]:
                            n_arr = self._noise_buf_cap[:n]
                        else:
                            n_arr = np.zeros(z.shape, dtype=np.float32)
                        n_arr[:, :OUTPUT_DIM] = eps_batch[:, :OUTPUT_DIM] * np.float32(explore_noise)
                        if n_arr.shape[1] > OUTPUT_DIM:
                            n_arr[:, OUTPUT_DIM:] = eps_batch[:, OUTPUT_DIM:] * np.float32(0.25 * explore_noise)
                    else:
                        n_arr = dummy_noise
                    parallel_mlp_layer_forward(a, w_sub, b_sub, z, act_code, is_out, n_arr, has_n)
                    a = z
                else:
                    z_3d = self._Z_cap[idx][:n]
                    np.matmul(a[:, None, :], w_sub, out=z_3d)
                    z += b_sub
                    if not is_out:
                        a = apply_activation(z, act_kind, out=z)
                    else:
                        if has_noise and eps_batch is not None:
                            z[:, :OUTPUT_DIM] += eps_batch[:, :OUTPUT_DIM] * np.float32(explore_noise)
                            if z.shape[1] > OUTPUT_DIM:
                                z[:, OUTPUT_DIM:] += eps_batch[:, OUTPUT_DIM:] * np.float32(0.25 * explore_noise)
                        a = np.tanh(z, out=z)

                if has_masks:
                    if not is_out:
                        a *= self._node_masks_cap[idx][:n]
                    elif rec_dim > 0:
                        a[:, OUTPUT_DIM:] *= self._rec_mask_cap[:n]
                acts.append(a)

            out_full = acts[-1]
            self._last_out_cap[:n] = out_full[:, :OUTPUT_DIM]
            self._out_valid_cap[:n] = True

            if rec_dim > 0:
                alphas = self._rec_alphas_cap[:n]
                next_h = (_F32_ONE - alphas) * self._H_cap[:n] + alphas * out_full[:, OUTPUT_DIM:]
                if has_masks:
                    next_h *= self._rec_mask_cap[:n]
                self._H_cap[:n] = next_h

            if update_traces:
                self._record_ring_buffer_traces(n, num_layers, acts, out_full, act_kind, eps=eps_batch)

            if 0 <= inspect_idx < n:
                brains[inspect_idx].last_activations = [layer_act[inspect_idx].copy() for layer_act in acts]
        else:
            # Chunked execution for very wide hidden networks (e.g. width=10000)
            last_acts_full: Optional[List[np.ndarray]] = (
                [np.empty((n, d), dtype=np.float32) for d in self._layer_dims] if update_traces else None
            )
            out_dim = self._layer_dims[-1]
            eps_full: Optional[np.ndarray] = (
                (
                    self._eps_buf_cap[:n]
                    if (n <= len(self._eps_buf_cap) and self._eps_buf_cap.shape[1] == out_dim)
                    else np.empty((n, out_dim), dtype=np.float32)
                )
                if (update_traces and has_noise)
                else None
            )
            out_full_cap = np.empty((n, out_dim), dtype=np.float32)
            pre_h_ins_chunk = (
                self._H_cap[inspect_idx].copy()
                if (0 <= inspect_idx < n and rec_dim > 0 and last_acts_full is None)
                else None
            )
            for c_start in range(0, n, chunk_cap):
                c_end = min(c_start + chunk_cap, n)
                cur_len = c_end - c_start
                c_slice = slice(c_start, c_end)
                if rec_dim > 0:
                    in_buf = self._in_buf_cap[:cur_len]
                    in_buf[:, :INPUT_DIM] = obs_in[c_slice]
                    in_buf[:, INPUT_DIM:] = self._H_cap[c_slice]
                    a = in_buf
                else:
                    a = obs_in[c_slice]
                c_acts = [a]
                if last_acts_full is not None:
                    last_acts_full[0][c_slice] = a

                use_numba = cur_len >= _PARALLEL_N_THRESHOLD
                for idx in range(num_layers):
                    is_out = idx == num_layers - 1
                    w_sub = self.W_batch[idx][c_slice]
                    b_sub = self.B_batch[idx][c_slice]
                    z = self._Z_cap[idx][:cur_len, 0, :]

                    eps_c: Optional[np.ndarray] = None
                    if is_out and has_noise:
                        eps_c = rng.standard_normal((cur_len, out_dim), dtype=np.float32)
                        if eps_full is not None:
                            eps_full[c_slice] = eps_c

                    if use_numba:
                        has_n = is_out and has_noise
                        if has_n and eps_c is not None:
                            if cur_len <= len(self._noise_buf_cap) and self._noise_buf_cap.shape[1] == z.shape[1]:
                                n_arr = self._noise_buf_cap[:cur_len]
                            else:
                                n_arr = np.zeros(z.shape, dtype=np.float32)
                            n_arr[:, :OUTPUT_DIM] = eps_c[:, :OUTPUT_DIM] * np.float32(explore_noise)
                            if n_arr.shape[1] > OUTPUT_DIM:
                                n_arr[:, OUTPUT_DIM:] = eps_c[:, OUTPUT_DIM:] * np.float32(0.25 * explore_noise)
                        else:
                            n_arr = dummy_noise
                        parallel_mlp_layer_forward(a, w_sub, b_sub, z, act_code, is_out, n_arr, has_n)
                        a = z
                    else:
                        z_3d = self._Z_cap[idx][:cur_len]
                        np.matmul(a[:, None, :], w_sub, out=z_3d)
                        z += b_sub
                        if not is_out:
                            a = apply_activation(z, act_kind, out=z)
                        else:
                            if has_noise and eps_c is not None:
                                z[:, :OUTPUT_DIM] += eps_c[:, :OUTPUT_DIM] * np.float32(explore_noise)
                                if z.shape[1] > OUTPUT_DIM:
                                    z[:, OUTPUT_DIM:] += eps_c[:, OUTPUT_DIM:] * np.float32(0.25 * explore_noise)
                            a = np.tanh(z, out=z)
                    if has_masks:
                        if not is_out:
                            a *= self._node_masks_cap[idx][c_slice]
                        elif rec_dim > 0:
                            a[:, OUTPUT_DIM:] *= self._rec_mask_cap[c_slice]
                    c_acts.append(a)
                    if last_acts_full is not None:
                        last_acts_full[idx + 1][c_slice] = a

                c_out = c_acts[-1]
                out_full_cap[c_slice] = c_out
                self._last_out_cap[c_slice] = c_out[:, :OUTPUT_DIM]
                self._out_valid_cap[c_slice] = True
                if rec_dim > 0:
                    alphas = self._rec_alphas_cap[c_slice]
                    next_h = (_F32_ONE - alphas) * self._H_cap[c_slice] + alphas * c_out[:, OUTPUT_DIM:]
                    if has_masks:
                        next_h *= self._rec_mask_cap[c_slice]
                    self._H_cap[c_slice] = next_h

            if update_traces and last_acts_full is not None:
                self._record_ring_buffer_traces(n, num_layers, last_acts_full, out_full_cap[:n], act_kind, eps=eps_full)

            if 0 <= inspect_idx < n:
                if last_acts_full is not None:
                    brains[inspect_idx].last_activations = [
                        layer_act[inspect_idx].copy() for layer_act in last_acts_full
                    ]
                else:
                    if rec_dim > 0 and pre_h_ins_chunk is not None:
                        ins_a = np.concatenate([obs_in[inspect_idx], pre_h_ins_chunk])
                    else:
                        ins_a = obs_in[inspect_idx]
                    ins_acts = [ins_a.copy()]
                    for idx in range(num_layers):
                        iz = ins_a @ self.W_batch[idx][inspect_idx] + self.B_batch[idx][inspect_idx]
                        if idx < num_layers - 1:
                            ins_a = apply_activation(iz, act_kind)
                            if has_masks:
                                ins_a = ins_a * self._node_masks_cap[idx][inspect_idx]
                        else:
                            ins_a = np.tanh(iz)
                        ins_acts.append(ins_a)
                    brains[inspect_idx].last_activations = ins_acts

        return self._last_out_cap[:n]

    def apply_online_learning_batch(
        self,
        brains: List[BlobBrain],
        rewards: np.ndarray,
        learning_rate: float,
        flush: bool = False,
        lr_scales: Optional[np.ndarray] = None,
        pool_epoch: int = -1,
    ) -> None:
        """Compiled zero-allocation online eligibility-trace RL update (Opt #1)."""
        if learning_rate <= 0.0 or not brains:
            return
        self.bind(brains, pool_epoch=pool_epoch)
        n = len(brains)
        rew_arr = np.asarray(rewards, dtype=np.float32)
        if lr_scales is not None:
            lrs_arr = np.asarray(lr_scales, dtype=np.float32)
            has_lrs = True
        else:
            lrs_arr = _EMPTY_F32_1D
            has_lrs = False

        n_layers = len(self._B_cap)
        has_innate_b = bool(self._B_innate_cap)
        has_masks = not self._all_dense
        rec_dim = self._recurrent_dim
        use_carryover = bool(self._c_EW)
        lr_coeff = np.float32(learning_rate * 0.18)

        fast_bias = n_layers in (2, 3)
        B0 = self._B_cap[0]
        B1 = self._B_cap[1] if n_layers >= 2 else _EMPTY_F32_2D
        B2 = self._B_cap[2] if n_layers >= 3 else _EMPTY_F32_2D
        Bi0 = self._B_innate_cap[0] if has_innate_b else _EMPTY_F32_2D
        Bi1 = self._B_innate_cap[1] if (has_innate_b and n_layers >= 2) else _EMPTY_F32_2D
        Bi2 = self._B_innate_cap[2] if (has_innate_b and n_layers >= 3) else _EMPTY_F32_2D
        TB0 = self._TB_cap[0]
        TB1 = self._TB_cap[1] if n_layers >= 2 else _EMPTY_F32_2D
        TB2 = self._TB_cap[2] if n_layers >= 3 else _EMPTY_F32_2D
        nm0 = self._node_masks_cap[0] if len(self._node_masks_cap) >= 1 else _EMPTY_F32_2D
        nm1 = self._node_masks_cap[1] if len(self._node_masks_cap) >= 2 else _EMPTY_F32_2D
        rm = self._rec_mask_cap if rec_dim > 0 else _EMPTY_F32_2D
        live_h0 = self._live_max_h[0] if len(self._live_max_h) >= 1 else (self._layer_dims[1] if n_layers >= 2 else 0)
        live_h1 = self._live_max_h[1] if len(self._live_max_h) >= 2 else (self._layer_dims[2] if n_layers >= 3 else 0)
        eff_out = OUTPUT_DIM + (self._live_max_r if rec_dim > 0 else 0)

        if n >= _PARALLEL_N_THRESHOLD:
            any_p = _apply_online_rl_batch_parallel(
                n, rew_arr, lr_coeff, lrs_arr, has_lrs,
                self._reward_baseline_cap, self._reward_baseline_dense_cap,
                self._ring_ptr, self._trace_weights_cap, self._accum_coef_cap,
                use_carryover, self._res_scale_cap, self._res_accum_cap,
                n_layers, fast_bias,
                B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2, nm0, nm1, rm,
                has_innate_b, has_masks, rec_dim, live_h0, live_h1, eff_out,
                self._rl_steps_buf, not fast_bias,
            )
        else:
            any_p = _apply_online_rl_batch_serial(
                n, rew_arr, lr_coeff, lrs_arr, has_lrs,
                self._reward_baseline_cap, self._reward_baseline_dense_cap,
                self._ring_ptr, self._trace_weights_cap, self._accum_coef_cap,
                use_carryover, self._res_scale_cap, self._res_accum_cap,
                n_layers, fast_bias,
                B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2, nm0, nm1, rm,
                has_innate_b, has_masks, rec_dim, live_h0, live_h1, eff_out,
                self._rl_steps_buf, not fast_bias,
            )
        if any_p:
            self._has_pending_w_updates = True

        if not fast_bias:
            use_par_b = n >= _PARALLEL_N_THRESHOLD
            for idx in range(n_layers):
                is_out = idx == n_layers - 1
                bi_arr = self._B_innate_cap[idx] if (has_innate_b and idx < len(self._B_innate_cap)) else _EMPTY_F32_2D
                m_arr = (
                    (rm if rec_dim > 0 else _EMPTY_F32_2D)
                    if is_out
                    else (self._node_masks_cap[idx] if idx < len(self._node_masks_cap) else _EMPTY_F32_2D)
                )
                _, c_lim = self._layer_live_shape(idx, n_layers)
                if use_par_b:
                    _apply_online_rl_bias_layer_parallel(
                        n, self._rl_steps_buf, self._B_cap[idx], bi_arr, self._TB_cap[idx],
                        m_arr, has_innate_b, has_masks, is_out, rec_dim, c_lim,
                    )
                else:
                    _apply_online_rl_bias_layer_serial(
                        n, self._rl_steps_buf, self._B_cap[idx], bi_arr, self._TB_cap[idx],
                        m_arr, has_innate_b, has_masks, is_out, rec_dim, c_lim,
                    )

        if flush:
            self.flush_weights()

    def step_rpe_abcd_and_rl(
        self,
        n: int,
        brains: List[BlobBrain],
        energy: np.ndarray,
        max_energy: np.ndarray,
        mineral: np.ndarray,
        mineral_cap: np.ndarray,
        food_today: np.ndarray,
        surplus_food: np.ndarray,
        hit_rock: np.ndarray,
        disgust_pain: np.ndarray,
        drive_energy: np.ndarray,
        drive_pain: np.ndarray,
        plasticity_lr: np.ndarray,
        life_stage: np.ndarray,
        last_reward: np.ndarray,
        cumulative_reward: np.ndarray,
        tick_start_energy: np.ndarray,
        tick_start_mineral: np.ndarray,
        tick_start_food: np.ndarray,
        step_voluntary_e: np.ndarray,
        step_kin_bonus: np.ndarray,
        actions_batch: np.ndarray,
        *,
        energy_per_food: float = 44.0,
        stoich_enabled: bool = True,
        learning_rate: float = 0.015,
        abcd_enabled: bool = True,
        rl_enabled: bool = True,
        baldwin_plasticity: bool = True,
        mod_gain: float = ABCD_MOD_GAIN,
        rpe_gain: float = ABCD_RPE_GAIN,
        abcd_flush_stride: int = 12,
        juvenile_plasticity_mult: float = 2.0,
        elder_plasticity_mult: float = 0.35,
        abcd_flush_decay: float = ABCD_FLUSH_DECAY,
        abcd_weight_cap: float = ABCD_DW_CAP,
        pool_epoch: int = -1,
        drive_social: Optional[np.ndarray] = None,
    ) -> float:
        """
        Opt #1 + #2 Fused Step-9: Computes interoceptive homeostatic RPE, records ABCD third-factor
        modulation M_eff, executes online eligibility-trace RL, and triggers fused single-pass
        PG+ABCD flush on ring cadence — ALL in zero-allocation compiled Numba!
        """
        if n <= 0:
            return 0.0
        self.bind(brains, pool_epoch=pool_epoch)
        n_layers = len(self._B_cap)
        has_innate_b = bool(self._B_innate_cap)
        has_masks = not self._all_dense
        rec_dim = self._recurrent_dim
        use_carryover = bool(self._c_EW)
        fast_bias = n_layers in (2, 3)

        B0 = self._B_cap[0]
        B1 = self._B_cap[1] if n_layers >= 2 else _EMPTY_F32_2D
        B2 = self._B_cap[2] if n_layers >= 3 else _EMPTY_F32_2D
        Bi0 = self._B_innate_cap[0] if has_innate_b else _EMPTY_F32_2D
        Bi1 = self._B_innate_cap[1] if (has_innate_b and n_layers >= 2) else _EMPTY_F32_2D
        Bi2 = self._B_innate_cap[2] if (has_innate_b and n_layers >= 3) else _EMPTY_F32_2D
        TB0 = self._TB_cap[0]
        TB1 = self._TB_cap[1] if n_layers >= 2 else _EMPTY_F32_2D
        TB2 = self._TB_cap[2] if n_layers >= 3 else _EMPTY_F32_2D
        nm0 = self._node_masks_cap[0] if len(self._node_masks_cap) >= 1 else _EMPTY_F32_2D
        nm1 = self._node_masks_cap[1] if len(self._node_masks_cap) >= 2 else _EMPTY_F32_2D
        rm = self._rec_mask_cap if rec_dim > 0 else _EMPTY_F32_2D
        live_h0 = self._live_max_h[0] if len(self._live_max_h) >= 1 else (self._layer_dims[1] if n_layers >= 2 else 0)
        live_h1 = self._live_max_h[1] if len(self._live_max_h) >= 2 else (self._layer_dims[2] if n_layers >= 3 else 0)
        eff_out = OUTPUT_DIM + (self._live_max_r if rec_dim > 0 else 0)
        has_ds = drive_social is not None
        ds_arr = drive_social if has_ds else _EMPTY_F32_1D
        juv_m = np.float32(juvenile_plasticity_mult)
        eld_m = np.float32(elder_plasticity_mult)

        if n >= _PARALLEL_N_THRESHOLD:
            mean_rew, any_p = _fused_rpe_abcd_rl_step_parallel(
                n, energy, max_energy, mineral, mineral_cap, food_today, surplus_food,
                hit_rock, disgust_pain, drive_energy, drive_pain, ds_arr, has_ds,
                plasticity_lr, life_stage, juv_m, eld_m,
                last_reward, cumulative_reward, tick_start_energy, tick_start_mineral,
                tick_start_food, step_voluntary_e, step_kin_bonus, actions_batch,
                float(energy_per_food), bool(stoich_enabled), float(learning_rate),
                bool(abcd_enabled), bool(rl_enabled), bool(baldwin_plasticity),
                np.float32(mod_gain), np.float32(rpe_gain), self._ring_ptr,
                self._M_eff_hist_cap, self._reward_baseline_cap, self._reward_baseline_dense_cap,
                self._trace_weights_cap, self._accum_coef_cap, use_carryover,
                self._res_scale_cap, self._res_accum_cap,
                n_layers, fast_bias, B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2, nm0, nm1, rm,
                has_innate_b, has_masks, rec_dim, live_h0, live_h1, eff_out,
                self._rl_steps_buf, not fast_bias,
            )
        else:
            mean_rew, any_p = _fused_rpe_abcd_rl_step_serial(
                n, energy, max_energy, mineral, mineral_cap, food_today, surplus_food,
                hit_rock, disgust_pain, drive_energy, drive_pain, ds_arr, has_ds,
                plasticity_lr, life_stage, juv_m, eld_m,
                last_reward, cumulative_reward, tick_start_energy, tick_start_mineral,
                tick_start_food, step_voluntary_e, step_kin_bonus, actions_batch,
                float(energy_per_food), bool(stoich_enabled), float(learning_rate),
                bool(abcd_enabled), bool(rl_enabled), bool(baldwin_plasticity),
                np.float32(mod_gain), np.float32(rpe_gain), self._ring_ptr,
                self._M_eff_hist_cap, self._reward_baseline_cap, self._reward_baseline_dense_cap,
                self._trace_weights_cap, self._accum_coef_cap, use_carryover,
                self._res_scale_cap, self._res_accum_cap,
                n_layers, fast_bias, B0, B1, B2, Bi0, Bi1, Bi2, TB0, TB1, TB2, nm0, nm1, rm,
                has_innate_b, has_masks, rec_dim, live_h0, live_h1, eff_out,
                self._rl_steps_buf, not fast_bias,
            )

        if any_p:
            self._has_pending_w_updates = True

        if not fast_bias and learning_rate > 0.0 and rl_enabled:
            use_par_b = n >= _PARALLEL_N_THRESHOLD
            for idx in range(n_layers):
                is_out = idx == n_layers - 1
                bi_arr = self._B_innate_cap[idx] if (has_innate_b and idx < len(self._B_innate_cap)) else _EMPTY_F32_2D
                m_arr = (
                    (rm if rec_dim > 0 else _EMPTY_F32_2D)
                    if is_out
                    else (self._node_masks_cap[idx] if idx < len(self._node_masks_cap) else _EMPTY_F32_2D)
                )
                _, c_lim = self._layer_live_shape(idx, n_layers)
                if use_par_b:
                    _apply_online_rl_bias_layer_parallel(
                        n, self._rl_steps_buf, self._B_cap[idx], bi_arr, self._TB_cap[idx],
                        m_arr, has_innate_b, has_masks, is_out, rec_dim, c_lim,
                    )
                else:
                    _apply_online_rl_bias_layer_serial(
                        n, self._rl_steps_buf, self._B_cap[idx], bi_arr, self._TB_cap[idx],
                        m_arr, has_innate_b, has_masks, is_out, rec_dim, c_lim,
                    )

        if abcd_enabled and self._ring_ptr > 0:
            self._abcd_ptr = min(self._ring_ptr, self._abcd_ptr + 1)
            self._last_abcd_lambda_w = float(abcd_flush_decay)
            self._last_abcd_dw_cap = float(abcd_weight_cap)
            lr_scale_ratio = (float(learning_rate) / 0.015) if learning_rate > 0.0 else 1.0
            if baldwin_plasticity:
                lr_scale_ratio *= 2.8
            _fill_abcd_stage_mults_numba(
                n, life_stage, plasticity_lr,
                juv_m, eld_m,
                np.float32(lr_scale_ratio), self._abcd_stage_mult_buf,
            )
            self._last_abcd_has_stage_mults = True
            ring_cap = max(1, int(self._current_trace_rank))
            cfg_stride = max(1, int(abcd_flush_stride))
            flush_win = ring_cap if (cfg_stride >= ring_cap - 1) else cfg_stride
            if self._abcd_ptr >= flush_win or self._ring_ptr >= ring_cap:
                # Single-pass fused PG + ABCD flush loads each compact W/W_in/cm cache line ONCE!
                self.flush_abcd_plasticity(
                    brains=None,
                    stage_lr_mults=self._abcd_stage_mult_buf,
                    lambda_w=abcd_flush_decay,
                    dw_cap=abcd_weight_cap,
                    fuse_pg=True,
                    sync_logical=False,
                )

        return float(mean_rew)


# ---------------------------------------------------------------------------
# Sensory-to-Motor Jacobian (48x16 Masked Supernet Compatible)
# ---------------------------------------------------------------------------

def _single_brain_jacobian(
    brain: BlobBrain,
    obs_vec: np.ndarray,
    use_hidden_state: bool = False,
) -> np.ndarray:
    """Single-brain Jacobian supporting sparse supernet node_masks and live compact pre-baked W_eff."""
    rec = int(getattr(brain, "recurrent_dim", 0) or 0)
    if rec > 0:
        hs = brain._get_readonly_hidden_state() if use_hidden_state else None
        if hs is not None and np.asarray(hs).shape == (rec,):
            h_vec = np.asarray(hs, dtype=np.float64)
        else:
            h_vec = np.zeros(rec, dtype=np.float64)
        a = np.concatenate([obs_vec, h_vec])
    else:
        a = obs_vec
    weights = brain._get_readonly_weights()
    biases = brain._get_readonly_biases()
    if not weights or a.shape[0] != weights[0].shape[0]:
        return np.zeros((INPUT_DIM, OUTPUT_DIM), dtype=np.float64)
    act = brain.config.activation
    n_layers = len(weights)
    use_masks = not getattr(brain, "_is_fully_dense", True)
    node_masks = getattr(brain, "node_masks", None)
    jac = np.eye(a.shape[0], dtype=np.float64)
    for idx in range(n_layers):
        w = np.asarray(weights[idx], dtype=np.float64)
        z = a @ w + np.asarray(biases[idx], dtype=np.float64)
        jz = jac @ w
        if idx < n_layers - 1:
            a32 = apply_activation(z.astype(np.float32), act)
            a = a32.astype(np.float64)
            d = activation_derivative(a32, act).astype(np.float64)
            if use_masks and node_masks is not None and idx < len(node_masks):
                nm = np.asarray(node_masks[idx], dtype=np.float64)
                a = a * nm
                d = d * nm
        else:
            a = np.tanh(z)
            d = 1.0 - a * a
        jac = jz * d[None, :]
    return jac[:INPUT_DIM, :OUTPUT_DIM]


def batch_brain_input_output_jacobian(
    brains: List[BlobBrain],
    obs_batch: Optional[np.ndarray] = None,
    use_hidden_state: bool = False,
) -> np.ndarray:
    """
    Compute batched local sensory-to-motor Jacobians d(action)/d(sensor) of shape
    ``(M, INPUT_DIM, OUTPUT_DIM)`` (48x16) for ``M`` brains in a single 3D BLAS sweep.
    """
    m = len(brains)
    if m == 0:
        return np.empty((0, INPUT_DIM, OUTPUT_DIM), dtype=np.float64)

    if obs_batch is None:
        obs_arr = np.zeros((m, INPUT_DIM), dtype=np.float64)
    else:
        raw = np.asarray(obs_batch, dtype=np.float64)
        if raw.ndim == 1:
            obs_row = np.zeros((INPUT_DIM,), dtype=np.float64)
            take = min(INPUT_DIM, len(raw))
            obs_row[:take] = raw[:take]
            obs_arr = np.broadcast_to(obs_row, (m, INPUT_DIM)).copy()
        else:
            obs_arr = np.zeros((m, INPUT_DIM), dtype=np.float64)
            rows = min(m, raw.shape[0])
            cols = min(INPUT_DIM, raw.shape[1])
            obs_arr[:rows, :cols] = raw[:rows, :cols]

    ref_dims = brains[0].layer_dims
    ref_act = brains[0].config.activation
    rec = int(getattr(brains[0], "recurrent_dim", 0) or 0)
    in_total = INPUT_DIM + rec

    uniform = (
        bool(brains[0].weights)
        and brains[0].weights[0].shape[0] == in_total
        and all(
            b.layer_dims == ref_dims
            and b.config.activation == ref_act
            and int(getattr(b, "recurrent_dim", 0) or 0) == rec
            for b in brains
        )
    )
    if not uniform:
        return np.stack(
            [
                _single_brain_jacobian(b, obs_arr[i], use_hidden_state=use_hidden_state)
                for i, b in enumerate(brains)
            ],
            axis=0,
        )

    if rec > 0:
        h_arr = np.zeros((m, rec), dtype=np.float64)
        if use_hidden_state:
            for i, br in enumerate(brains):
                hs = br._get_readonly_hidden_state()
                if hs is not None and np.asarray(hs).shape == (rec,):
                    h_arr[i] = hs
        a = np.concatenate([obs_arr, h_arr], axis=1)
    else:
        a = obs_arr

    any_sparse = any(not getattr(b, "_is_fully_dense", True) for b in brains)
    n_layers = len(brains[0].weights)
    ro_w_list = [b._get_readonly_weights() for b in brains]
    ro_b_list = [b._get_readonly_biases() for b in brains]
    jac = np.broadcast_to(np.eye(in_total, dtype=np.float64), (m, in_total, in_total)).copy()
    for idx in range(n_layers):
        w = np.stack([ro_w_list[i][idx] for i in range(m)], axis=0).astype(np.float64)
        b_vec = np.stack([ro_b_list[i][idx] for i in range(m)], axis=0).astype(np.float64)
        z = np.matmul(a[:, None, :], w)[:, 0, :] + b_vec
        jz = np.matmul(jac, w)
        if idx < n_layers - 1:
            a32 = apply_activation(z.astype(np.float32), ref_act)
            a = a32.astype(np.float64)
            d = activation_derivative(a32, ref_act).astype(np.float64)
            if any_sparse:
                nm = np.stack([b.node_masks[idx] for b in brains], axis=0).astype(np.float64)
                a = a * nm
                d = d * nm
        else:
            a = np.tanh(z)
            d = 1.0 - a * a
        jac = jz * d[:, None, :]
    return jac[:, :INPUT_DIM, :OUTPUT_DIM]
