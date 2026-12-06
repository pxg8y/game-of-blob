"""Configuration models for Neural Networks, Training Preferences, and Open-Ended World Rules."""

from dataclasses import dataclass, asdict
import math
from typing import List, Optional, Dict, Any, Tuple

VALID_ACTIVATIONS: Tuple[str, ...] = ("tanh", "relu", "gelu", "silu")


def _finite_float(val: Any, default: float, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        v = float(default)
    if not math.isfinite(v):
        v = float(default)
    if lo is not None and v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return v


def _finite_int(val: Any, default: int, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    try:
        vf = float(val)
        v = int(vf) if math.isfinite(vf) else int(default)
    except (TypeError, ValueError):
        v = int(default)
    if lo is not None and v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    return v


@dataclass
class NetworkConfig:
    """User-configurable neural network topology and Pillar 5 cognitive growth settings."""
    depth: int = 2  # Number of hidden layers (1..6)
    width: int = 24  # Neurons per hidden layer (4..10000); default 24 preserved for compatibility
    custom_layers: Optional[List[int]] = None  # Optional explicit layer widths e.g. [32, 16]
    activation: str = "tanh"  # 'tanh', 'relu', 'gelu', 'silu'
    recurrent_dim: int = 0  # Number of recurrent working memory units (0..64)
    baldwin_plasticity: bool = True  # Baldwin evolution with genome/plastic weight separation

    # Pillar 5: Masked supernet complexification, gated recurrence, ABCD plasticity & Clune costs
    complexification: bool = True
    gated_recurrence: bool = True
    abcd_plasticity: bool = True
    wiring_cost_enabled: bool = True
    # Applies ONLY to evolutionary Ohno ceiling promotion; never caps explicit user width
    evolution_max_hidden_ceiling: int = 256
    initial_active_width: int = 16
    initial_active_recurrent: int = 4
    initial_connection_density: float = 0.55
    ohno_duplication_prob: float = 0.060
    silent_neuron_deletion_prob: float = 0.04
    silent_neuron_l1_threshold: float = 0.15
    min_active_hidden: int = 6
    synapse_sprout_prob: float = 0.06
    synapse_prune_prob: float = 0.06
    synapse_prune_threshold: float = 0.04
    promotion_utilization_threshold: float = 0.85
    promotion_step: int = 16
    clune_neuron_cost: float = 6.0e-5
    clune_synapse_cost: float = 2.2e-6
    clune_recurrent_cost: float = 1.2e-4
    abcd_flush_decay: float = 0.004
    abcd_weight_cap: float = 2.5
    abcd_modulator_gain: float = 0.60
    abcd_rpe_gain: float = 0.40

    def __post_init__(self) -> None:
        self.depth = _finite_int(self.depth, 2, 1, 6)
        self.width = _finite_int(self.width, 24, 4, 10000)
        if self.custom_layers is not None:
            if not isinstance(self.custom_layers, (list, tuple)):
                raise ValueError("custom_layers must be a list of positive integers or None")
            cleaned = [_finite_int(w, self.width, 4, 10000) for w in list(self.custom_layers)[:8]]
            self.custom_layers = cleaned if cleaned else None
        act = str(self.activation or "tanh").strip().lower()
        if act not in VALID_ACTIVATIONS:
            raise ValueError(f"Unsupported activation {self.activation!r}; expected one of {VALID_ACTIVATIONS}")
        self.activation = act
        self.recurrent_dim = _finite_int(self.recurrent_dim, 0, 0, 64)
        self.baldwin_plasticity = bool(self.baldwin_plasticity)
        self.complexification = bool(self.complexification)
        self.gated_recurrence = bool(self.gated_recurrence)
        self.abcd_plasticity = bool(self.abcd_plasticity)
        self.wiring_cost_enabled = bool(self.wiring_cost_enabled)
        self.evolution_max_hidden_ceiling = _finite_int(self.evolution_max_hidden_ceiling, 256, 4, 10000)
        self.initial_active_width = _finite_int(self.initial_active_width, 16, 1, 10000)
        self.initial_active_recurrent = _finite_int(self.initial_active_recurrent, 4, 0, 64)
        self.initial_connection_density = _finite_float(self.initial_connection_density, 0.55, 0.05, 1.0)
        self.ohno_duplication_prob = _finite_float(self.ohno_duplication_prob, 0.060, 0.0, 1.0)
        self.silent_neuron_deletion_prob = _finite_float(self.silent_neuron_deletion_prob, 0.04, 0.0, 1.0)
        self.silent_neuron_l1_threshold = _finite_float(self.silent_neuron_l1_threshold, 0.15, 0.0, 10.0)
        self.min_active_hidden = _finite_int(self.min_active_hidden, 6, 1, 10000)
        self.synapse_sprout_prob = _finite_float(self.synapse_sprout_prob, 0.06, 0.0, 1.0)
        self.synapse_prune_prob = _finite_float(self.synapse_prune_prob, 0.06, 0.0, 1.0)
        self.synapse_prune_threshold = _finite_float(self.synapse_prune_threshold, 0.04, 0.0, 10.0)
        self.promotion_utilization_threshold = _finite_float(self.promotion_utilization_threshold, 0.85, 0.1, 1.0)
        self.promotion_step = _finite_int(self.promotion_step, 16, 1, 256)
        self.clune_neuron_cost = _finite_float(self.clune_neuron_cost, 6.0e-5, 0.0, 1.0)
        self.clune_synapse_cost = _finite_float(self.clune_synapse_cost, 2.2e-6, 0.0, 1.0)
        self.clune_recurrent_cost = _finite_float(self.clune_recurrent_cost, 1.2e-4, 0.0, 1.0)
        self.abcd_flush_decay = _finite_float(self.abcd_flush_decay, 0.004, 0.0, 1.0)
        self.abcd_weight_cap = _finite_float(self.abcd_weight_cap, 2.5, 0.1, 20.0)
        self.abcd_modulator_gain = _finite_float(self.abcd_modulator_gain, 0.60, 0.0, 10.0)
        self.abcd_rpe_gain = _finite_float(self.abcd_rpe_gain, 0.40, 0.0, 10.0)

    def get_hidden_dims(self) -> List[int]:
        if self.custom_layers and len(self.custom_layers) > 0:
            return [max(4, min(10000, int(w))) for w in self.custom_layers[:8]]
        d = max(1, min(6, int(self.depth)))
        w = max(4, min(10000, int(self.width)))
        return [w] * d

    def get_recurrent_dim(self) -> int:
        return max(0, min(64, int(self.recurrent_dim)))

    def to_dict(self) -> Dict[str, Any]:
        from .neural import INPUT_DIM, OUTPUT_DIM
        return {
            "depth": self.depth,
            "width": self.width,
            "custom_layers": self.custom_layers,
            "activation": self.activation,
            "recurrent_dim": self.get_recurrent_dim(),
            "hidden_dims": self.get_hidden_dims(),
            "input_dim": INPUT_DIM,
            "output_dim": OUTPUT_DIM,
            "baldwin_plasticity": bool(self.baldwin_plasticity),
            "complexification": bool(self.complexification),
            "gated_recurrence": bool(self.gated_recurrence),
            "abcd_plasticity": bool(self.abcd_plasticity),
            "wiring_cost_enabled": bool(self.wiring_cost_enabled),
            "evolution_max_hidden_ceiling": int(self.evolution_max_hidden_ceiling),
            "initial_active_width": int(self.initial_active_width),
            "initial_active_recurrent": int(self.initial_active_recurrent),
            "initial_connection_density": float(self.initial_connection_density),
            "ohno_duplication_prob": float(self.ohno_duplication_prob),
            "silent_neuron_deletion_prob": float(self.silent_neuron_deletion_prob),
            "silent_neuron_l1_threshold": float(self.silent_neuron_l1_threshold),
            "min_active_hidden": int(self.min_active_hidden),
            "synapse_sprout_prob": float(self.synapse_sprout_prob),
            "synapse_prune_prob": float(self.synapse_prune_prob),
            "synapse_prune_threshold": float(self.synapse_prune_threshold),
            "promotion_utilization_threshold": float(self.promotion_utilization_threshold),
            "promotion_step": int(self.promotion_step),
            "clune_neuron_cost": float(self.clune_neuron_cost),
            "clune_synapse_cost": float(self.clune_synapse_cost),
            "clune_recurrent_cost": float(self.clune_recurrent_cost),
            "abcd_flush_decay": float(self.abcd_flush_decay),
            "abcd_weight_cap": float(self.abcd_weight_cap),
            "abcd_modulator_gain": float(self.abcd_modulator_gain),
            "abcd_rpe_gain": float(self.abcd_rpe_gain),
        }


@dataclass
class TrainingPreferences:
    """User-configurable online RL & evolutionary plasticity parameters."""
    learning_rate: float = 0.015    # Lifetime online RL learning rate (plasticity)
    mutation_rate: float = 0.18     # Probability of mutating each weight/gene on reproduction
    mutation_strength: float = 0.14 # Gaussian std dev of weight/gene mutations

    def __post_init__(self) -> None:
        self.learning_rate = _finite_float(self.learning_rate, 0.015, 0.0, 5.0)
        self.mutation_rate = _finite_float(self.mutation_rate, 0.18, 0.0, 1.0)
        self.mutation_strength = _finite_float(self.mutation_strength, 0.14, 0.0, 5.0)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """2D Open-Ended Artificial Life world, thermodynamics, climate, and ecology parameters."""
    width: float = 8000.0
    height: float = 6000.0
    initial_blobs: int = 350
    daily_food_spawn: int = 750       # Solar nutrient influx budget per day (food units)
    ticks_per_day: int = 600
    daylight_ratio: float = 0.68
    survival_food_need: float = 1.0
    reproduction_food_Multiplier: float = 2.0
    max_starvation_ticks: int = 900
    num_rock_formations: int = 32
    num_swamps: int = 14
    max_population_cap: int = 0       # 0 = unlimited: only thermodynamics limits population

    # Closed soil nutrient & energy cycle
    soil_grid_res: float = 100.0
    soil_diffusion_rate: float = 0.018
    soil_lambda_loss: float = 0.000065
    soil_detritus_decay: float = 0.02
    soil_humus_mineralization: float = 0.032
    soil_abiotic_detritus_decay: float = 0.0004
    soil_detritus_inhibition: float = 0.65
    soil_p_sprout_max: float = 0.035
    soil_fruit_energy: float = 1.0
    soil_p_fungus_max: float = 0.026
    soil_fungus_energy: float = 0.85
    sprout_ripen_rate: float = 0.0085
    carcass_decay_rate: float = 0.00025
    fruit_rot_ticks: int = 580
    natural_rock_energy: float = 28.0
    soil_drift_speed: float = 0.0

    # Open-ended evolution & abiotic non-stationarity
    weight_decay_per_day: float = 0.0015
    gene_bounds_scale: float = 1.35
    climate_variability: float = 0.25
    climate_timescale_days: float = 40.0
    disturbance_rate_per_day: float = 0.15
    disturbance_radius: float = 700.0
    landscape_wander: float = 0.008
    max_births_per_tick: int = 0      # 0 = unlimited: only thermodynamics limits reproduction
    repro_cooldown_ticks: int = 0
    speciation_kinship_min: float = 0.22

    # --- v5 Master De-Scaffolding & Per-Pillar Ablation Switches ---
    legacy_guild_scaffolding: bool = False  # False = true biophysical emergence (retires v4 crutches)
    stoichiometry_enabled: bool = True      # P1: E + M dual conservation & Liebig bottleneck
    climate_epochs_enabled: bool = True     # P2: 4-timescale epochs, topography, hysteresis & TPC
    flora_coevolution_enabled: bool = True  # P3: Co-evolving toxic/mutualistic flora & seed bank
    pathogens_enabled: bool = True          # P4: Co-evolving S^5 pathogens, diploid MHC & symbionts
    multicellular_enabled: bool = True      # P7: Fixed-slot adhesion, vascular transport & epigenetics
    social_learning_enabled: bool = True    # P6: Non-Lamarckian observational imitation & culture

    # --- P1: Ecological Stoichiometry (E + M) ---
    energy_per_food: float = 44.0
    initial_soil_mineral_inorg_per_tile: float = 1.2
    initial_soil_mineral_org_per_tile: float = 0.35
    natural_rock_mineral: float = 6.0
    autotroph_mineral_base_ratio: float = 0.22
    autotroph_mineral_toxin_slope: float = 0.28
    autotroph_mineral_km: float = 0.35
    autotroph_mineral_min_ratio: float = 0.12
    autotroph_mineral_max_ratio: float = 0.55
    soil_abiotic_mineralization_floor: float = 0.0005
    rock_weathering_mineral_rate: float = 0.0002
    detox_basal_cost_coeff: float = 0.005
    conservation_tolerance: float = 1e-9

    # --- P2: Multi-Timescale Planetary Climate, Geography & TPC ---
    days_per_year: int = 120                # 120 default (configurable to 60 or 365)
    climate_update_stride: int = 10
    climate_base_temp_c: float = 20.0
    climate_polar_offset_c: float = -9.0
    climate_tropical_offset_c: float = 8.0
    climate_equator_season_amp_c: float = 3.5
    climate_polar_season_extra_c: float = 7.5
    climate_lapse_rate_c: float = 16.0
    climate_enso_period_years: float = 6.0
    climate_enso_temp_amp_c: float = 3.0
    climate_enso_moisture_amp: float = 0.28
    climate_ou_tau_years: float = 2.0
    climate_ou_sigma: float = 0.14
    climate_milankovitch_major_years: float = 25.0
    climate_milankovitch_minor_years: float = 11.0
    climate_milankovitch_major_amp_c: float = 7.0
    climate_milankovitch_minor_amp_c: float = 2.5
    climate_volcanic_rate_per_year: float = 0.025
    climate_geothermal_basins: int = 3
    climate_geothermal_max_warm_c: float = 10.0
    climate_geothermal_thermostat_c: float = 22.0
    climate_albedo_cooling_coeff: float = 2.5
    climate_tectonic_drift_rate: float = 0.0002
    tpc_specialist_exponent: float = -0.32
    tpc_t_opt_min_c: float = 0.0
    tpc_t_opt_max_c: float = 46.0
    torpor_output_threshold: float = 0.45
    torpor_speed_mult: float = 0.05
    torpor_basal_mult: float = 0.15
    torpor_thermal_damage_mult: float = 0.30

    # --- P3: Co-Evolving Flora, Convex Toxins, Janzen-Connell & Seed Bank ---
    flora_toxin_growth_penalty: float = 0.55
    flora_toxin_convex_exp: float = 1.6
    flora_toxin_energy_lock_frac: float = 0.35
    flora_palatability_detox_mask: float = 0.85
    seed_bank_capacity: int = 4096
    seed_endozoochory_energy: float = 0.06
    seed_dormant_decay_per_tick: float = 1e-5
    seed_germination_stride: int = 10
    seed_germination_min_moisture: float = 0.20
    jc_fouling_decay_per_tick: float = 0.999
    jc_conspecific_dot_threshold: float = 0.85
    jc_germination_penalty_coeff: float = 1.5
    soil_chem_toxin_decay_per_tick: float = 0.004
    stash_creator_grace_ticks: int = 90

    # --- P4: Co-Evolving Pathogens, S^5 Diploid MHC & Endosymbiosis ---
    pathogen_max_strains: int = 512
    pathogen_epitope_dim: int = 6
    pathogen_hypersphere_radius: float = 1.6
    pathogen_virulence_min: float = 0.0001
    pathogen_virulence_max: float = 0.006
    pathogen_virulence_nu50: float = 0.0012
    pathogen_endosymbiont_nu_max: float = 0.0008
    pathogen_endosymbiont_vert_min: float = 0.45
    pathogen_immune_basal_e_cost: float = 0.004
    pathogen_immune_active_e_cost: float = 0.025
    pathogen_immune_active_m_cost_e_equiv: float = 0.005
    pathogen_clearance_rate: float = 0.026
    pathogen_zoonotic_rate_per_day: float = 0.015
    pathogen_colony_transmission_mult: float = 2.0

    # --- P5/P6: Striding, Body Plans, Pheromones, Shelters & Social Culture ---
    soil_slow_pde_stride: int = 4
    abcd_flush_stride: int = 12
    mate_output_threshold: float = 0.15
    pheromone_emit_cost_per_intensity: float = 0.0035
    pheromone_tau_fast: float = 60.0
    pheromone_tau_med: float = 240.0
    pheromone_tau_slow: float = 1200.0
    venom_basal_cost_coeff: float = 0.003
    venom_self_tox_match_threshold: float = 0.70
    max_obstacles: int = 480
    nest_hp_v5: float = 240.0
    nest_weathering_per_day_v5: float = 2.0
    social_imitation_stride: int = 12
    social_imitation_cost_coeff: float = 0.0004
    juvenile_plasticity_mult: float = 2.0
    juvenile_social_mult: float = 1.8
    elder_plasticity_mult: float = 0.35
    elder_sprint_mult: float = 0.78
    elder_prestige_mult: float = 1.5

    # --- P7: Multicellularity, Vascular Transport, Epigenetics & HGT ---
    multicellular_max_bonds: int = 4
    multicellular_spring_k: float = 0.12
    multicellular_spring_damping: float = 0.18
    multicellular_bond_break_force: float = 14.0
    multicellular_drag_size_cap: int = 12
    multicellular_drag_exponent: float = -0.30
    multicellular_predation_refuge_coeff: float = 0.35
    multicellular_vascular_max_outflow_frac: float = 0.15
    multicellular_vascular_heat_loss_frac: float = 0.002
    multicellular_core_germ_shield_mult: float = 0.50
    multicellular_cheater_recip_threshold: float = -0.35
    multicellular_cheater_grace_ticks: int = 120
    hgt_max_prob: float = 0.005

    # --- P8: Century-Scale OEE v2 & Multi-Resolution Telemetry ---
    oee_persistence_min_days: int = 15
    oee_persistence_min_gens: int = 3
    oee_persistence_alt_gens: int = 8
    oee_spectral_probe_stride_days: int = 5
    telemetry_daily_ring_days: int = 365
    telemetry_decadal_bin_days: int = 10
    telemetry_coupling_snapshot_cap: int = 64

    def __post_init__(self) -> None:
        self.width = _finite_float(self.width, 8000.0, 100.0, 100000.0)
        self.height = _finite_float(self.height, 6000.0, 100.0, 100000.0)
        self.initial_blobs = _finite_int(self.initial_blobs, 350, 0, 100000)
        self.daily_food_spawn = _finite_int(self.daily_food_spawn, 750, 0, 1000000)
        self.ticks_per_day = _finite_int(self.ticks_per_day, 600, 1, 100000)
        self.daylight_ratio = _finite_float(self.daylight_ratio, 0.68, 0.01, 1.0)
        self.survival_food_need = _finite_float(self.survival_food_need, 1.0, 0.05, 100.0)
        self.reproduction_food_Multiplier = _finite_float(self.reproduction_food_Multiplier, 2.0, 0.5, 50.0)
        self.max_starvation_ticks = _finite_int(self.max_starvation_ticks, 900, 0, 1000000)
        self.num_rock_formations = _finite_int(self.num_rock_formations, 32, 0, 2000)
        self.num_swamps = _finite_int(self.num_swamps, 14, 0, 1000)
        self.max_population_cap = _finite_int(self.max_population_cap, 0, 0, 1000000)
        self.soil_grid_res = _finite_float(self.soil_grid_res, 100.0, 1.0, 2000.0)
        self.soil_diffusion_rate = _finite_float(self.soil_diffusion_rate, 0.018, 0.0, 0.25)
        self.soil_lambda_loss = _finite_float(self.soil_lambda_loss, 0.000065, 0.0, 1.0)
        self.energy_per_food = _finite_float(self.energy_per_food, 44.0, 1.0, 10000.0)
        self.conservation_tolerance = _finite_float(self.conservation_tolerance, 1e-9, 1e-15, 1.0)
        self.days_per_year = _finite_int(self.days_per_year, 120, 4, 10000)
        self.climate_update_stride = _finite_int(self.climate_update_stride, 10, 1, 1000)
        self.seed_bank_capacity = _finite_int(self.seed_bank_capacity, 4096, 1, 1000000)
        self.seed_germination_stride = _finite_int(self.seed_germination_stride, 10, 1, 1000)
        self.stash_creator_grace_ticks = _finite_int(self.stash_creator_grace_ticks, 90, 0, 100000)
        self.pathogen_max_strains = _finite_int(self.pathogen_max_strains, 512, 1, 65536)
        self.soil_slow_pde_stride = _finite_int(self.soil_slow_pde_stride, 4, 1, 1000)
        self.abcd_flush_stride = _finite_int(self.abcd_flush_stride, 12, 1, 1000)
        self.max_obstacles = _finite_int(self.max_obstacles, 480, 0, 10000)
        self.nest_hp_v5 = _finite_float(self.nest_hp_v5, 240.0, 1.0, 100000.0)
        self.nest_weathering_per_day_v5 = _finite_float(self.nest_weathering_per_day_v5, 2.0, 0.0, 10000.0)
        self.social_imitation_stride = _finite_int(self.social_imitation_stride, 12, 1, 1000)
        self.multicellular_max_bonds = _finite_int(self.multicellular_max_bonds, 4, 1, 8)
        self.hgt_max_prob = _finite_float(self.hgt_max_prob, 0.005, 0.0, 1.0)
        self.oee_spectral_probe_stride_days = _finite_int(self.oee_spectral_probe_stride_days, 5, 1, 365)
        self.telemetry_daily_ring_days = _finite_int(self.telemetry_daily_ring_days, 365, 1, 10000)
        self.telemetry_decadal_bin_days = _finite_int(self.telemetry_decadal_bin_days, 10, 1, 1000)
        self.telemetry_coupling_snapshot_cap = _finite_int(self.telemetry_coupling_snapshot_cap, 64, 1, 1000)

    @property
    def reproduction_food_multiplier(self) -> float:
        """Snake_case alias for `reproduction_food_Multiplier`."""
        return float(self.reproduction_food_Multiplier)

    @reproduction_food_multiplier.setter
    def reproduction_food_multiplier(self, value: float) -> None:
        self.reproduction_food_Multiplier = _finite_float(value, 2.0, 0.5, 50.0)

    @property
    def population_cap(self) -> int:
        """Effective hard population cap; max_population_cap <= 0 means unlimited."""
        return int(self.max_population_cap) if int(self.max_population_cap) > 0 else 10 ** 9

    @property
    def solar_food_budget(self) -> int:
        """Daily solar nutrient budget in food units."""
        return int(self.daily_food_spawn)

    @property
    def reproduction_food_need(self) -> float:
        return self.survival_food_need * self.reproduction_food_Multiplier

    @property
    def ticks_per_year(self) -> int:
        """Total simulation ticks in one planetary orbital year."""
        return max(1, int(self.days_per_year) * int(self.ticks_per_day))

    @property
    def soil_grid_shape(self) -> Tuple[int, int]:
        """(ny, nx) dimensions of the 2D climate and soil grid (matches SoilGrid ceil semantics)."""
        res = max(20.0, float(self.soil_grid_res))
        ny = max(1, int(math.ceil(float(self.height) / res)))
        nx = max(1, int(math.ceil(float(self.width) / res)))
        return (ny, nx)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["reproduction_food_multiplier"] = self.reproduction_food_Multiplier
        d["reproduction_food_need"] = self.reproduction_food_need
        d["solar_food_budget"] = self.solar_food_budget
        d["ticks_per_year"] = self.ticks_per_year
        d["soil_grid_shape"] = list(self.soil_grid_shape)
        return d
