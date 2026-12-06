// =========================================================================
// Blob Life Century Observatory (/analyse) — Production v21
// OEE v2, Dual Conservation (E+M), Planetary Epochs, Coalescent Phylogeny,
// MET Scorecard, Checkpoints & 48x16 Named Cortex
// =========================================================================

"use strict";

const SEASON_BG = {
  spring: "rgba(16, 185, 129, 0.04)",
  summer: "rgba(245, 158, 11, 0.045)",
  autumn: "rgba(234, 88, 12, 0.055)",
  winter: "rgba(56, 189, 248, 0.11)",
};

const EPOCH_META = {
  volcanic_winter: {
    label: "Vulkan-Winter",
    bg: "rgba(168, 85, 247, 0.16)",
    pill: "obs-pill--violet",
  },
  glacial: {
    label: "Eiszeit (Glazial)",
    bg: "rgba(56, 189, 248, 0.15)",
    pill: "obs-pill--cool",
  },
  cooling: {
    label: "Abkühlung",
    bg: "rgba(125, 211, 252, 0.09)",
    pill: "obs-pill--sky",
  },
  temperate: {
    label: "Gemäßigt",
    bg: "rgba(16, 185, 129, 0.035)",
    pill: "obs-pill--ok",
  },
  interglacial_warm: {
    label: "Warmzeit",
    bg: "rgba(251, 191, 36, 0.07)",
    pill: "obs-pill--warn",
  },
  greenhouse: {
    label: "Treibhaus-Epoche",
    bg: "rgba(245, 158, 11, 0.13)",
    pill: "obs-pill--danger",
  },
};

const EPOCH_ALIASES = {
  glacial_maximum: "glacial",
  ice_age: "glacial",
  glaciation: "glacial",
  volcanic: "volcanic_winter",
  warm: "interglacial_warm",
  interglacial: "interglacial_warm",
};

const GUILD_COLORS = {
  herbivore: "#10b981",
  scavenger: "#f59e0b",
  saprophyte: "#a855f7",
  generalist: "#38bdf8",
};

const GUILD_LABELS = {
  herbivore: "Herbivor",
  scavenger: "Aasfresser",
  saprophyte: "Saprophyt",
  generalist: "Generalist",
};

const EPIGENETIC_ROLE_MAP = {
  0: "Solitär",
  1: "Undiff.",
  2: "Wächter",
  3: "Motil",
  4: "Verdauung",
  5: "Keimbahn",
  6: "Sensorik",
  solitary: "Solitär",
  undifferentiated: "Undiff.",
  guard: "Wächter",
  motile: "Motil",
  digestive: "Verdauung",
  germline: "Keimbahn",
  core_germ: "Kern-Keim",
  edge_soma: "Rand-Soma",
  sensory: "Sensorik",
};

const SCATTER_TRAIT_LABELS = {
  speed: "Speed",
  size: "Größe",
  sense: "Sicht",
  armor: "Panzerung",
  venom: "Gift",
  t_opt: "T_opt (°C)",
  enz_flora: "Enzym Flora",
  enz_carrion: "Enzym Aas",
  enz_fungus: "Enzym Pilz",
  insulation: "Isolation",
  detox_cap: "Detox-Kap.",
  imm_invest: "Immun-Invest",
  colony_size: "Koloniegröße",
};

const OUTPUT_SHORT = [
  "Schub",
  "Drehung",
  "Sprint",
  "Teilen",
  "Biss",
  "Stash",
  "Signal",
  "Mining",
  "Schubs",
  "Nest",
  "Kiefer",
  "Paarung",
  "Torpor",
  "Pheromon",
  "Adhäsion",
  "ABCD-Mod",
];

const DEFAULT_INPUT_LABELS = [
  "Nahrung Vorne", "Nahrung Rechts", "Nahrung Nähe", "Nachbar Vorne",
  "Nachbar Rechts", "Nachbar Nähe", "Nachbar Sättigung", "Verwandtschaft",
  "Magen-Füllstand", "Körper-Energie", "Tageszeit", "Boden-Grad Vorne",
  "Boden-Grad Rechts", "Boden-Fruchtbarkeit", "Raumged. Vorne", "Raumged. Rechts",
  "Fühler Links", "Fühler Vorne", "Fühler Rechts", "Nachbar Signal",
  "Eigenes Signal", "Verdaulichkeit", "Detritus-Grad V.", "Detritus-Grad R.",
  "Humus/Fäulnis", "Surplus-Vorrat", "Ziel-Nährwert", "Nachbardichte",
  "Nachbar-Kampfkraft", "Flora-Enzym", "Aas/Pilz-Balance", "Sumpf/Cooldown",
  "Körper-Mineral (M)", "Mineral-Grad V.", "Mineral-Grad R.", "Temp vs. Optimum",
  "Höhe / UV", "Rest-Toxizität", "Infektionslast", "Nachbar-Gesundheit",
  "Pheromon Ch0", "Pheromon Ch1", "Pheromon Ch2", "Pheromon-Grad V.",
  "Pheromon-Grad R.", "Lebensphase/Torpor", "Kolonie-Grad", "Morphogen U0",
];

const PATHWAY_GROUPS = {
  emergent_v5: [
    "toxin_avoidance",
    "thermal_torpor",
    "behavioral_immunology",
    "pheromone_stigmergy",
    "multicellular_coordination",
    "abcd_metacognition",
  ],
  navigation: [
    "food_nav",
    "soil_chemotaxis",
    "hazard_avoid",
    "memory_nav",
    "trophic_chemotaxis",
    "selective_foraging",
  ],
  social_niche: [
    "kin_trophallaxis",
    "predation_drive",
    "niche_engineering",
    "signal_comm",
    "crowd_avoid",
    "speciation_mating",
  ],
};

// Exact 43-column VERIFICATION_CSV_COLUMNS (mirrors blob_sim/logger.py; client fallback)
const VERIFICATION_CSV_COLUMNS = [
  "day", "season_id", "population", "births", "deaths",
  "oee_novelty_rel", "oee_niches", "oee_shannon", "oee_new_components", "oee_null_new_components",
  "system_energy", "soil_energy", "biomass_energy", "drift_error", "soil_saturation", "climate_multiplier",
  "trophallaxis", "predation_bites", "foods_stashed", "nests_built", "rocks_mined", "crowd_shoves",
  "avg_speed", "avg_sense", "avg_size", "avg_basal_cost",
  "weight_drift_day1", "brain_diversity_std", "baldwin_divergence_l2",
  "guild_entropy", "n_herbivore", "n_scavenger", "n_saprophyte", "n_generalist",
  "mean_enz_flora", "std_enz_flora", "mean_enz_carrion", "std_enz_carrion",
  "mean_enz_fungus", "std_enz_fungus", "std_size", "births_sexual", "births_asexual",
];

// Exact 37 extra Century columns -> 80-column CENTURY_CSV_COLUMNS (mirrors blob_sim/logger.py)
const CENTURY_EXTRA_CSV_COLUMNS = [
  "system_mineral", "mineral_drift",
  "soil_chem_toxin_energy", "seed_bank_energy", "pathogens_energy", "vascular_dissipation_energy",
  "epoch_name", "year_number", "global_temp_c", "ice_fraction", "volcanic_tau",
  "bedau_class", "total_unique_components",
  "modes_change", "modes_novelty", "modes_complexity", "modes_ecology",
  "spectral_modularity_q", "mrca_depth_days", "mrca_depth_gens",
  "phylo_richness", "mean_patristic_dist", "speciation_rate", "extinction_rate",
  "mean_active_neurons", "max_active_neurons", "mean_active_synapses", "mean_active_recurrent",
  "mti", "dol_r2", "sei", "cir", "v_rq", "nci",
  "infected_fraction", "multicell_colonies", "max_colony_size",
];

const CENTURY_CSV_COLUMNS = [...VERIFICATION_CSV_COLUMNS, ...CENTURY_EXTRA_CSV_COLUMNS];

const ENERGY_PER_FOOD = 44.0;
const MAX_CHART_POINTS = 600;
const DAY_REFETCH_THROTTLE_MS = 1200;
const SAFE_COLOR_RE = /^(#[0-9a-f]{3,8}|(?:rgba?|hsla?|oklch)\([0-9a-zA-Z.,%\s/+-]+\))$/i;
const VALID_SEVERITIES = new Set(["info", "warn", "danger", "ok"]);

const state = {
  analyticsData: null,
  staticCache: {
    session_id: null,
    input_labels: DEFAULT_INPUT_LABELS,
    output_labels: OUTPUT_SHORT,
    pathway_defs: [],
    initial_coupling_matrix: null,
    initial_coupling_matrix_abs: null,
    net_cfg: null,
    prefs: null,
    world_cfg: null,
  },
  dailyRecords: [],
  resolution: "daily",
  daysPerYear: 120,
  totalDays: 0,
  lastKnownDay: -1,
  activeTab: "tab-conservation",
  activeWindow: "all",
  running: true,
  speed: 1,
  isStepping: false,
  isExporting: false,
  // Connection & polling hygiene
  ws: null,
  wsReconnectTimer: null,
  wsReconnectAttempt: 0,
  wsConnected: false,
  wsWasDisconnected: false,
  apiOfflineNotified: false,
  pollTimer: null,
  isFetchingAnalytics: false,
  lastDayRefetchAt: 0,
  dayRefetchTimer: null,
  // Lazy per-tab endpoint payloads
  climateData: null,
  climateFetchedKey: "",
  climateSeriesCache: null,
  phylogenyData: null,
  phylogenyFetchedDay: -1,
  couplingData: null,
  couplingFetchedDay: -1,
  couplingCacheByDay: new Map(),
  selectedCouplingKey: "latest",
  // Interactive canvas state
  heatmapLayout: null,
  heatmapHoverCell: null,
  oeeChartMeta: null,
  oeeHoverIdx: -1,
  climateChartMeta: null,
  climateHoverIdx: -1,
  phyloRenderNodes: [],
  phyloHoverNode: null,
  phyloCanvasMeta: null,
  // Checkpoints dialog state
  checkpointsLoadedOnce: false,
  pendingDeleteId: null,
  pendingDeleteTimer: null,
};

const dom = {};
const domHtmlCache = new WeakMap();

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeCssColor(raw, fallback = "#38bdf8") {
  const s = String(raw || "").trim();
  if (!s || s.includes(";") || s.includes("{") || s.includes("}") || /url\s*\(/i.test(s)) {
    return fallback;
  }
  return SAFE_COLOR_RE.test(s) ? s : fallback;
}

function safeSeverity(raw) {
  const s = String(raw || "info").trim().toLowerCase();
  return VALID_SEVERITIES.has(s) ? s : "info";
}

function setHtmlIfChanged(el, html) {
  if (!el) return false;
  if (domHtmlCache.get(el) === html) return false;
  domHtmlCache.set(el, html);
  el.innerHTML = html;
  return true;
}

function clearHtmlCache(el) {
  if (el) domHtmlCache.delete(el);
}

function pluralDe(count, singular, plural) {
  return `${count} ${Math.abs(count) === 1 ? singular : plural}`;
}

function num(v, fallback = 0) {
  if (v === null || v === undefined || v === "") return fallback;
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmtFloat(v, digits = 2, fallback = "-") {
  if (v === null || v === undefined || v === "") return fallback;
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits) : fallback;
}

function fmtDrift(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "0.0000";
  const a = Math.abs(n);
  if (a > 0 && a < 1e-4) return (n >= 0 ? "+" : "") + n.toExponential(2);
  return (n >= 0 ? "+" : "") + n.toFixed(4);
}

function fmtCompact(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "-";
  const a = Math.abs(n);
  if (a >= 1e7) return `${(n / 1e6).toFixed(2)}M`;
  if (a >= 1e5) return `${(n / 1e3).toFixed(1)}k`;
  if (a >= 1e4) return `${(n / 1e3).toFixed(2)}k`;
  return n.toFixed(1);
}

function fmtBytes(bytes) {
  const b = Math.max(0, num(bytes, 0));
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${Math.round(b)} B`;
}

function fmtTimestamp(mtime) {
  const sec = num(mtime, 0);
  if (sec <= 0) return "";
  const ms = sec > 1e12 ? sec : sec * 1000;
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleString("de-DE", {
    day: "2-digit",
    month: "2-digit",
    year: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function csvEscape(val) {
  if (val === null || val === undefined) return "";
  const s = String(val);
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

// =========================================================================
// Accessible Live Announcer & Persistent Toast Notifications (popover="manual")
// =========================================================================

function announceStatus(message) {
  if (!dom.anLiveStatus) return;
  dom.anLiveStatus.textContent = "";
  requestAnimationFrame(() => {
    if (dom.anLiveStatus) dom.anLiveStatus.textContent = String(message || "");
  });
}

function showToast(message, { variant = "info", durationMs = 4200 } = {}) {
  const region = dom.obsToastRegion;
  if (!region) return;
  const safeVar = ["ok", "warn", "danger", "info"].includes(variant) ? variant : "info";
  const toast = document.createElement("div");
  toast.className = `obs-toast obs-toast--${safeVar}`;
  toast.setAttribute("role", safeVar === "danger" ? "alert" : "status");

  const msgSpan = document.createElement("span");
  msgSpan.className = "obs-toast-msg";
  msgSpan.textContent = String(message || "");

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "obs-toast-close";
  closeBtn.setAttribute("aria-label", "Meldung schließen");
  closeBtn.textContent = "×";

  toast.appendChild(msgSpan);
  toast.appendChild(closeBtn);

  // Use top-layer popover="manual" on region if supported so toasts stay visible above dialogs
  if (!region.hasAttribute("popover") && typeof region.showPopover === "function") {
    try {
      region.setAttribute("popover", "manual");
    } catch (err) {
      console.warn("[Observatory] Popover attribute unavailable:", err);
    }
  }
  region.appendChild(toast);
  if (typeof region.showPopover === "function" && !region.matches(":popover-open")) {
    try {
      region.showPopover();
    } catch (err) {
      console.warn("[Observatory] showPopover fallback:", err);
    }
  }

  // Keep stack lean (max 4 simultaneous toasts)
  while (region.children.length > 4) {
    region.firstElementChild?.remove();
  }

  let timer = null;
  let remaining = Math.max(1500, num(durationMs, 4200));
  let startedAt = Date.now();

  const dismiss = () => {
    clearTimeout(timer);
    toast.remove();
    if (region.children.length === 0 && typeof region.hidePopover === "function") {
      try {
        if (region.matches(":popover-open")) region.hidePopover();
      } catch (err) {
        console.warn("[Observatory] hidePopover ignored:", err);
      }
    }
  };

  const arm = () => {
    startedAt = Date.now();
    clearTimeout(timer);
    timer = setTimeout(dismiss, remaining);
  };

  const pause = () => {
    clearTimeout(timer);
    remaining = Math.max(800, remaining - (Date.now() - startedAt));
  };

  closeBtn.addEventListener("click", dismiss);
  toast.addEventListener("mouseenter", pause);
  toast.addEventListener("mouseleave", arm);
  toast.addEventListener("focusin", pause);
  toast.addEventListener("focusout", arm);
  arm();

  announceStatus(message);
}

// =========================================================================
// Safe Field Accessors (Unified across Daily Snapshots & Rollups)
// =========================================================================

function normalizeEpochId(raw) {
  const k = String(raw || "").trim().toLowerCase();
  if (!k) return "";
  return EPOCH_ALIASES[k] || k;
}

function getClimateTemp(cl) {
  if (!cl) return 20.0;
  return num(cl.global_mean_temp_c ?? cl.global_temp_c, 20.0);
}

function getClimateEpochId(cl, fallbackSeason = "") {
  if (!cl) return normalizeEpochId(fallbackSeason);
  const raw = cl.epoch_id ?? cl.epoch_name ?? fallbackSeason ?? "";
  return normalizeEpochId(raw);
}

function getClimateEpochLabel(cl, fallback = "Gemäßigt") {
  if (!cl) return fallback;
  const normId = getClimateEpochId(cl);
  if (normId && EPOCH_META[normId]) return EPOCH_META[normId].label;
  if (cl.epoch_label) return String(cl.epoch_label);
  if (cl.epoch_name) {
    const alias = normalizeEpochId(cl.epoch_name);
    if (EPOCH_META[alias]) return EPOCH_META[alias].label;
    return String(cl.epoch_name);
  }
  return fallback;
}

function getEpochPillClass(epochId) {
  const norm = normalizeEpochId(epochId);
  return EPOCH_META[norm]?.pill || "obs-pill--sky";
}

function getEpochBgColor(epochId, seasonId = "") {
  const norm = normalizeEpochId(epochId);
  if (norm && EPOCH_META[norm]) return EPOCH_META[norm].bg;
  return SEASON_BG[String(seasonId || "").toLowerCase()] || null;
}

function getClimateVolcanicTau(cl) {
  if (!cl) return 0.0;
  return num(cl.dust_optical_depth ?? cl.volcanic_tau, 0.0);
}

// Unified 1-based Year (Jahr 1.0 on Day 1, matching Arena)
function getClimateYear(cl, day, dpy = state.daysPerYear) {
  const safeDpy = Math.max(16, num(dpy, 120));
  if (cl && cl.year != null && cl.year_fraction != null) {
    const baseYear = Math.max(1, Math.floor(num(cl.year, 1)));
    const frac = Math.max(0, Math.min(0.999, num(cl.year_fraction, 0)));
    return baseYear + frac;
  }
  if (cl && cl.year != null) {
    return Math.max(1.0, num(cl.year, 1.0));
  }
  if (cl && cl.year_number != null) {
    const yn = num(cl.year_number, 0);
    return yn >= 1.0 ? yn : 1.0 + Math.max(0, yn);
  }
  const d = Math.max(1, num(day, 1));
  return 1.0 + (d - 1) / safeDpy;
}

function getGenTrait(rec, trait, field = "mean", fallback = 0) {
  const g = rec?.genetics;
  if (!g) return fallback;
  const nested = g[trait];
  if (nested && typeof nested === "object" && nested[field] != null) {
    return num(nested[field], fallback);
  }
  if (field === "p50" && nested && typeof nested === "object" && nested.median != null) {
    return num(nested.median, fallback);
  }
  if (field === "mean" && g[`${trait}_mean`] != null) {
    return num(g[`${trait}_mean`], fallback);
  }
  return fallback;
}

function getOeeField(rec, key, fallback = 0) {
  const o = rec?.oee;
  if (!o || o[key] == null) return fallback;
  return num(o[key], fallback);
}

function getLatestOee() {
  const data = state.analyticsData;
  const oee = data?.oee || {};
  const hist = Array.isArray(oee.history) ? oee.history : [];
  for (let i = hist.length - 1; i >= 0; i--) {
    if (hist[i] && !hist[i].skipped) return hist[i];
  }
  const recs = state.dailyRecords;
  for (let i = recs.length - 1; i >= 0; i--) {
    if (recs[i]?.oee && !recs[i].oee.skipped) return recs[i].oee;
  }
  return oee.summary || (recs.length ? recs[recs.length - 1].oee || {} : {});
}

// =========================================================================
// Zoom Window & Bucket Downsampling (<= 600 pts at 60fps across 36,500+ days)
// =========================================================================

function getWindowDays(windowKey) {
  const dpy = Math.max(16, state.daysPerYear || 120);
  switch (windowKey) {
    case "1y": return dpy;
    case "5y": return dpy * 5;
    case "25y": return dpy * 25;
    case "100y": return dpy * 100;
    default: return Infinity;
  }
}

function filterByWindow(records, windowKey = state.activeWindow) {
  if (!Array.isArray(records) || records.length === 0) return [];
  if (windowKey === "all") return records;
  const span = getWindowDays(windowKey);
  const maxDay = num(records[records.length - 1]?.day, 0);
  const cutoff = maxDay - span;
  const filtered = records.filter((r) => num(r?.day, 0) >= cutoff);
  return filtered.length >= 2 ? filtered : records.slice(-Math.min(records.length, 2));
}

function downsampleRecords(records, maxPoints = MAX_CHART_POINTS) {
  const n = records.length;
  if (n <= maxPoints || maxPoints < 4) return records;
  const out = [records[0]];
  const interiorTarget = maxPoints - 2;
  const step = (n - 2) / interiorTarget;
  for (let i = 0; i < interiorTarget; i++) {
    const idx = Math.min(n - 2, Math.max(1, Math.floor(1 + i * step)));
    out.push(records[idx]);
  }
  out.push(records[n - 1]);
  return out;
}

// =========================================================================
// DOM Cache
// =========================================================================

function cacheDom() {
  const ids = [
    // Header & Transport
    "anYearBadge", "anDayBadge", "anSeasonBadge", "anTimeProgressFill", "anPhaseLabel", "anTickLabel",
    "anConnBadge", "anConnText",
    "anBtnPlayPause", "anPlayPauseLabel", "anBtnStepDay", "anBtnStep10Days",
    "anBtnSpeedMenu", "anSpeedPopover", "anCurrentSpeedLabel",
    "anBtnCheckpoints", "anBtnGlossary",
    "anBtnExportMenu", "anExportPopover", "anBtnExportTelemetry", "anBtnExportCsv", "anBtnExportCenturyCsv",
    "anQuickStepBtn", "btnToggleKpiDetails", "telemetryRibbon",
    "diagStatusDot", "diagDaysTrackedBadge", "diagnosticFindingsRow",
    "cockpitTabsShell",
    // Persistent Conservation, Resolution & Zoom Strip
    "stripEnergyPill", "stripEnergyText", "stripMineralPill", "stripMineralText",
    "stripEpochPill", "stripEpochText", "stripBedauPill", "stripBedauText",
    "stripResolutionBadge", "resolutionNoticeBanner", "resolutionNoticeText", "btnSwitchDailyWindow",
    // 8-Cell Telemetry Ribbon
    "kpiAnPop", "kpiAnPopSub", "kpiAnOee", "kpiAnOeeSub",
    "kpiAnThermo", "kpiAnThermoSub", "kpiAnMineral", "kpiAnMineralSub",
    "kpiAnClimate", "kpiAnClimateSub", "kpiAnCortex", "kpiAnCortexSub",
    "kpiAnMet", "kpiAnMetSub", "kpiAnRq", "kpiAnRqSub",
    // Panel 1: Conservation
    "ledgerStatusBadge", "ledgerSystem", "ledgerNutrients", "ledgerHumus", "ledgerDetritus",
    "ledgerChemToxin", "ledgerSeedBank", "ledgerFruits", "ledgerBiomass", "ledgerPathogens",
    "ledgerNests", "ledgerSolar", "ledgerDissipation", "ledgerVascDiss", "ledgerDrift",
    "mLedgerSystem", "mLedgerSoilInorg", "mLedgerSoilOrg", "mLedgerRocks",
    "mLedgerFoods", "mLedgerSeeds", "mLedgerBiomass", "mLedgerDrift",
    "selectThermoMode", "thermoChartCanvas", "thermoChartLegend",
    "disturbanceCountBadge", "disturbanceCardsContainer",
    // Panel 2: Climate
    "climateEpochBadge", "climYearVal", "climTempVal", "climIceVal", "climVolcVal", "climMoistVal", "climSolarVal",
    "selectClimateMode", "climateTimelineCanvas", "climateHoverReadout", "climateChartLegend", "climateSummaryCards",
    // Panel 3: MODES & OEE
    "oeeBedauClassBadge", "selectOeeMode", "oeeTimelineCanvas", "oeeHoverReadout",
    "oeeLegendSummary", "oeeChartLegend", "oeeUniqueCompBadge", "oeeStatusContainer",
    // Panel 4: Phylogeny & MET
    "phyloSubtitle", "selectPhyloLimit", "phyloNodeCountBadge", "phyloMrcaDays", "phyloMrcaGens", "phyloRichness",
    "phyloPatristic", "phyloSpecRate", "phyloExtRate", "phylogenyCanvas", "phyloHoverReadout",
    "metValMti", "metBarMti", "metSubMti",
    "metValDol", "metBarDol", "metSubDol",
    "metValSei", "metBarSei", "metSubSei",
    "metValCir", "metBarCir", "metSubCir",
    "metValVrq", "metBarVrq", "metSubVrq",
    "metValNci", "metBarNci", "metSubNci",
    "chronicleCountBadge", "paleoChronicleContainer",
    // Panel 5: Growth & Red Queen
    "selectCognitiveMode", "cognitiveGrowthCanvas", "cognitiveGrowthLegend",
    "selectRedQueenMode", "redQueenGrowthCanvas", "redQueenGrowthLegend",
    "selectGeneticsMode", "geneticsChartCanvas", "geneticsChartLegend",
    "selectScatterX", "selectScatterY", "scatterCountBadge", "geneScatterCanvas", "scatterChartLegend",
    // Panel 6: 48x16 Cortex & Logs
    "selectPathwayGroup", "pathwayChartCanvas", "pathwayChartLegend",
    "selectInteractionMode", "interactionsChartCanvas", "interactionsChartLegend",
    "selectHeatmapMode", "heatmapDaySlider", "heatmapDayLabel", "couplingHeatmapCanvas", "heatmapHoverReadout",
    "cockpitBrainTitle", "cockpitBrainParamBadge", "ckDeepLinkArena",
    "ckInspEnergyFood", "ckInspActions", "ckInspSignal", "ckInspGenes",
    "cockpitNnCanvas", "motorProfileContainer",
    "collapseCountBadge", "collapseCardsContainer",
    "dailyLogCountBadge", "dailyLogTableBody",
    "eventCountBadge", "eventSearchInput", "eventCategoryFilter", "cockpitEventLogContainer",
    // Dialogs & Live Accessibility
    "checkpointsDialog", "btnCloseCkptDialog", "ckptSaveForm", "ckptNameInput",
    "btnSaveCheckpoint", "btnRefreshCheckpoints", "ckptListContainer",
    "glossaryDialog", "btnCloseGlossaryDialog",
    "anLiveStatus", "obsToastRegion",
  ];
  for (const id of ids) {
    dom[id] = $(id);
  }
}

// =========================================================================
// Command Dispatch, Step Controls & WebSocket Live Clock (/ws?stream=lite)
// =========================================================================

function setConnectionState(kind, label, srDetail = "") {
  if (dom.anConnBadge) {
    dom.anConnBadge.classList.remove("obs-conn-pill--ok", "obs-conn-pill--warn", "obs-conn-pill--danger");
    dom.anConnBadge.classList.add(`obs-conn-pill--${kind}`);
  }
  if (dom.anConnText) {
    dom.anConnText.textContent = label;
  }
  if (dom.anPhaseLabel && srDetail) {
    dom.anPhaseLabel.textContent = srDetail;
  }
}

async function sendCommand(payload, { silent = false } = {}) {
  try {
    const res = await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let json = null;
    try {
      json = await res.json();
    } catch (parseErr) {
      console.warn("[Observatory] Non-JSON command response:", parseErr);
    }

    if (!res.ok || (json && json.ok === false)) {
      const errMsg = json?.error || `Befehl fehlgeschlagen (HTTP ${res.status})`;
      console.warn("[Observatory] Command rejected:", payload.cmd, errMsg);
      if (!silent) showToast(errMsg, { variant: "danger" });
      return { ok: false, error: errMsg, data: json };
    }

    if (json && typeof json.running === "boolean") {
      state.running = json.running;
      updateTransportButtons();
    }
    if (json && typeof json.speed === "number") {
      state.speed = json.speed;
      updateSpeedUI();
    }
    return { ok: true, data: json || { ok: true } };
  } catch (err) {
    const msg = `Server nicht erreichbar (${payload.cmd}): ${err?.message || "Netzwerkfehler"}`;
    console.warn("[Observatory] Command network error:", err);
    if (!silent) showToast(msg, { variant: "danger" });
    return { ok: false, error: msg, data: null };
  }
}

function updateTransportButtons() {
  if (!dom.anBtnPlayPause || !dom.anPlayPauseLabel) return;
  const isRun = Boolean(state.running);
  dom.anBtnPlayPause.setAttribute("aria-pressed", isRun ? "true" : "false");
  dom.anBtnPlayPause.setAttribute("aria-label", isRun ? "Simulation pausieren" : "Simulation starten");
  dom.anPlayPauseLabel.textContent = isRun ? "Pause" : "Start";
  const svg = dom.anBtnPlayPause.querySelector("svg");
  if (svg) {
    svg.innerHTML = isRun
      ? `<rect x="6" y="4" width="4" height="16" rx="1" /><rect x="14" y="4" width="4" height="16" rx="1" />`
      : `<polygon points="6 4 20 12 6 20 6 4" />`;
  }
}

function updateSpeedUI() {
  if (dom.anCurrentSpeedLabel) {
    dom.anCurrentSpeedLabel.textContent = `${state.speed}×`;
  }
  if (dom.anSpeedPopover) {
    dom.anSpeedPopover.querySelectorAll(".speed-btn").forEach((btn) => {
      const isCur = Number(btn.dataset.speed) === Number(state.speed);
      btn.classList.toggle("active", isCur);
      btn.setAttribute("aria-pressed", isCur ? "true" : "false");
    });
  }
}

function setButtonBusy(btn, busy, busyLabel = "") {
  if (!btn) return;
  if (busy) {
    if (!btn.dataset.origHtml) btn.dataset.origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.classList.add("is-busy");
    btn.setAttribute("aria-busy", "true");
    if (busyLabel) {
      btn.innerHTML = `<span class="btn-spinner" aria-hidden="true"></span><span>${escapeHtml(busyLabel)}</span>`;
    }
  } else {
    btn.disabled = false;
    btn.classList.remove("is-busy");
    btn.removeAttribute("aria-busy");
    if (btn.dataset.origHtml) {
      btn.innerHTML = btn.dataset.origHtml;
      delete btn.dataset.origHtml;
    }
  }
}

async function triggerStep(days, sourceBtn = null) {
  if (state.isStepping) return;
  const clampedDays = Math.max(1, Math.min(30, Math.round(num(days, 1))));
  state.isStepping = true;

  const stepBtns = [dom.anBtnStepDay, dom.anBtnStep10Days, dom.anQuickStepBtn].filter(Boolean);
  for (const b of stepBtns) {
    if (b === sourceBtn) {
      setButtonBusy(b, true, `+${clampedDays}d…`);
    } else {
      b.disabled = true;
      b.classList.add("is-busy");
    }
  }

  try {
    const res = await sendCommand({ cmd: "step_days", days: clampedDays });
    if (res.ok) {
      const targetDay = num(res.data?.day, state.lastKnownDay + clampedDays);
      if (targetDay > 0) state.lastKnownDay = targetDay;
      await fetchAnalytics({ force: true });
      await ensureLazyTabData(state.activeTab, true);
      const finalDay = Math.max(1, num(state.analyticsData?.day ?? targetDay, 1));
      showToast(
        `+${pluralDe(clampedDays, "Tag", "Tage")} simuliert — jetzt Tag ${finalDay}`,
        { variant: "ok", durationMs: 3200 }
      );
    }
  } finally {
    for (const b of stepBtns) {
      setButtonBusy(b, false);
    }
    state.isStepping = false;
  }
}

function scheduleThrottledDayRefetch() {
  const now = Date.now();
  const elapsed = now - state.lastDayRefetchAt;
  if (elapsed >= DAY_REFETCH_THROTTLE_MS) {
    clearTimeout(state.dayRefetchTimer);
    state.dayRefetchTimer = null;
    state.lastDayRefetchAt = now;
    fetchAnalytics({ force: false });
    return;
  }
  if (!state.dayRefetchTimer) {
    state.dayRefetchTimer = setTimeout(() => {
      state.dayRefetchTimer = null;
      state.lastDayRefetchAt = Date.now();
      fetchAnalytics({ force: false });
    }, DAY_REFETCH_THROTTLE_MS - elapsed);
  }
}

function connectLiteWebSocket({ manual = false } = {}) {
  clearTimeout(state.wsReconnectTimer);
  state.wsReconnectTimer = null;

  if (state.ws) {
    const old = state.ws;
    state.ws = null;
    old.onopen = null;
    old.onmessage = null;
    old.onerror = null;
    old.onclose = null;
    try {
      old.close();
    } catch (err) {
      console.warn("[Observatory] Closing prior WS failed:", err);
    }
  }

  if (manual) {
    state.wsReconnectAttempt = 0;
  }
  setConnectionState("warn", "Verbinde…", "Live-Telemetrie wird verbunden");

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${location.host}/ws?stream=lite`;
  try {
    const ws = new WebSocket(url);
    state.ws = ws;

    ws.onopen = () => {
      if (state.ws !== ws) return;
      const recovered = state.wsWasDisconnected;
      state.wsConnected = true;
      state.wsWasDisconnected = false;
      state.wsReconnectAttempt = 0;
      state.apiOfflineNotified = false;
      setConnectionState("ok", "Live", "Live-Telemetrie verbunden");
      if (recovered || manual) {
        showToast("Live-Telemetrie verbunden", { variant: "ok", durationMs: 2600 });
        fetchAnalytics({ force: true });
      }
    };

    ws.onmessage = (ev) => {
      if (state.ws !== ws || typeof ev.data !== "string") return;
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (err) {
        console.warn("[Observatory] Invalid WS JSON frame:", err);
        return;
      }
      if (msg.type !== "state" || !msg.data) return;

      if (typeof msg.running === "boolean" && msg.running !== state.running) {
        state.running = msg.running;
        updateTransportButtons();
      }
      if (typeof msg.speed === "number" && msg.speed !== state.speed) {
        state.speed = msg.speed;
        updateSpeedUI();
      }

      const d = msg.data;
      const day = num(d.day, state.lastKnownDay);
      const tpd = Math.max(1, num(d.ticks_per_day, 600));
      const tid = num(d.tick_in_day, 0);
      const cl = d.climate || state.analyticsData?.climate || {};
      const dpy = num(cl.days_per_year ?? d.days_per_year, state.daysPerYear);
      if (dpy >= 16) state.daysPerYear = dpy;

      updateHeaderClock(day, tid, tpd, d.season, cl);

      if (day !== state.lastKnownDay && state.lastKnownDay >= 0) {
        state.lastKnownDay = day;
        scheduleThrottledDayRefetch();
      } else if (state.lastKnownDay < 0) {
        state.lastKnownDay = day;
      }
    };

    ws.onclose = () => {
      if (state.ws !== ws) return;
      state.ws = null;
      state.wsConnected = false;
      state.wsWasDisconnected = true;
      state.wsReconnectAttempt += 1;
      const baseDelay = Math.min(15000, 1000 * Math.pow(2, Math.min(4, state.wsReconnectAttempt - 1)));
      const delayMs = baseDelay + Math.floor(Math.random() * 400);
      setConnectionState(
        state.wsReconnectAttempt >= 3 ? "danger" : "warn",
        state.wsReconnectAttempt >= 3 ? "Offline" : "Verbinde…",
        `Verbindung unterbrochen — nächster Versuch in ${(delayMs / 1000).toFixed(1)}s`
      );
      clearTimeout(state.wsReconnectTimer);
      state.wsReconnectTimer = setTimeout(() => connectLiteWebSocket(), delayMs);
    };

    ws.onerror = (err) => {
      console.warn("[Observatory] WS transport error:", err);
      try {
        ws.close();
      } catch (closeErr) {
        console.warn("[Observatory] WS close on error failed:", closeErr);
      }
    };
  } catch (err) {
    console.warn("[Observatory] WS init failed:", err);
    setConnectionState("danger", "Offline", "WebSocket-Initialisierung fehlgeschlagen");
    state.wsReconnectAttempt += 1;
    const delayMs = Math.min(15000, 1500 * state.wsReconnectAttempt);
    state.wsReconnectTimer = setTimeout(() => connectLiteWebSocket(), delayMs);
  }
}

function updateHeaderClock(day, tickInDay, ticksPerDay, season, climate) {
  const safeDay = Math.max(1, num(day, 1));
  const yearVal = getClimateYear(climate, safeDay, state.daysPerYear);
  if (dom.anYearBadge) dom.anYearBadge.textContent = `Jahr ${yearVal.toFixed(1)}`;
  if (dom.anDayBadge) dom.anDayBadge.textContent = `Tag ${safeDay}`;
  if (dom.anSeasonBadge) {
    const label = season?.label || climate?.season_label || "Frühling";
    dom.anSeasonBadge.textContent = label;
  }
  if (dom.anTickLabel) {
    dom.anTickLabel.textContent = `${tickInDay} / ${ticksPerDay}`;
  }
  if (dom.anTimeProgressFill) {
    const pct = Math.max(0, Math.min(100, (tickInDay / Math.max(1, ticksPerDay)) * 100));
    dom.anTimeProgressFill.style.width = `${pct.toFixed(1)}%`;
  }
}

// =========================================================================
// Session Reset Helper & Decimated Century Polling + Lazy Tab Fetches
// =========================================================================

function resetSessionState(newSessionId = null) {
  state.lastKnownDay = -1;
  state.totalDays = 0;
  state.dailyRecords = [];
  state.climateData = null;
  state.climateFetchedKey = "";
  state.climateSeriesCache = null;
  state.phylogenyData = null;
  state.phylogenyFetchedDay = -1;
  state.couplingData = null;
  state.couplingFetchedDay = -1;
  state.couplingCacheByDay.clear();
  state.selectedCouplingKey = "latest";
  state.oeeHoverIdx = -1;
  state.climateHoverIdx = -1;
  state.heatmapHoverCell = null;
  state.phyloHoverNode = null;
  state.staticCache.session_id = newSessionId;
  state.staticCache.pathway_defs = [];
  state.staticCache.initial_coupling_matrix = null;
  state.staticCache.initial_coupling_matrix_abs = null;
  [
    dom.diagnosticFindingsRow,
    dom.disturbanceCardsContainer,
    dom.climateSummaryCards,
    dom.oeeStatusContainer,
    dom.paleoChronicleContainer,
    dom.motorProfileContainer,
    dom.collapseCardsContainer,
    dom.dailyLogTableBody,
    dom.cockpitEventLogContainer,
  ].forEach(clearHtmlCache);
}

function getWindowQueryRange() {
  const dpy = Math.max(16, state.daysPerYear || 120);
  const latestDay = Math.max(0, state.lastKnownDay, state.totalDays);

  if (state.activeWindow === "1y") {
    return {
      resolution: "daily",
      from_day: latestDay > dpy ? Math.max(0, latestDay - dpy) : null,
      to_day: latestDay > 0 ? latestDay : null,
    };
  }
  if (state.activeWindow === "5y") {
    return {
      resolution: "auto",
      from_day: latestDay > dpy * 5 ? Math.max(0, latestDay - dpy * 5) : null,
      to_day: latestDay > 0 ? latestDay : null,
    };
  }
  if (state.activeWindow === "25y") {
    return {
      resolution: "auto",
      from_day: latestDay > dpy * 25 ? Math.max(0, latestDay - dpy * 25) : null,
      to_day: latestDay > 0 ? latestDay : null,
    };
  }
  if (state.activeWindow === "100y") {
    return {
      resolution: "auto",
      from_day: latestDay > dpy * 100 ? Math.max(0, latestDay - dpy * 100) : null,
      to_day: latestDay > 0 ? latestDay : null,
    };
  }
  return { resolution: "auto", from_day: null, to_day: null };
}

function buildAnalyticsQuery(includeStatic) {
  const params = new URLSearchParams();
  params.set("max_points", String(MAX_CHART_POINTS));
  params.set("include_static", includeStatic ? "1" : "0");

  const range = getWindowQueryRange();
  params.set("resolution", range.resolution);
  if (range.from_day !== null) {
    params.set("from_day", String(range.from_day));
  } else {
    params.set("since_day", "0");
  }
  if (range.to_day !== null && range.from_day !== null) {
    params.set("to_day", String(range.to_day));
  }
  return params.toString();
}

function buildClimateQuery() {
  const params = new URLSearchParams();
  params.set("max_points", String(MAX_CHART_POINTS));
  const range = getWindowQueryRange();
  params.set("resolution", range.resolution);
  if (range.from_day !== null) params.set("from_day", String(range.from_day));
  if (range.to_day !== null) params.set("to_day", String(range.to_day));
  return params.toString();
}

async function fetchAnalytics({ force = false, includeStatic = false } = {}) {
  if (state.isFetchingAnalytics && !force) return false;
  state.isFetchingAnalytics = true;
  try {
    const needStatic = includeStatic || !state.staticCache.pathway_defs.length || state.staticCache.session_id === null;
    const qs = buildAnalyticsQuery(needStatic);
    const res = await fetch(`/api/analytics?${qs}`);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const payload = await res.json();

    if (state.apiOfflineNotified) {
      state.apiOfflineNotified = false;
      if (!state.wsConnected) setConnectionState("ok", "Live", "Telemetrie-API wieder erreichbar");
    }

    // Detect session reset (world reset or loaded checkpoint) -> clear stale bounds & lazy caches
    if (
      state.staticCache.session_id !== null &&
      payload.session_id != null &&
      payload.session_id !== state.staticCache.session_id
    ) {
      resetSessionState(payload.session_id);
      state.isFetchingAnalytics = false;
      return fetchAnalytics({ force: true, includeStatic: true });
    }

    if (payload.session_id != null) state.staticCache.session_id = payload.session_id;
    if (Array.isArray(payload.input_labels) && payload.input_labels.length) {
      state.staticCache.input_labels = payload.input_labels;
    }
    if (Array.isArray(payload.output_labels) && payload.output_labels.length) {
      state.staticCache.output_labels = payload.output_labels;
    }
    if (Array.isArray(payload.pathway_defs) && payload.pathway_defs.length) {
      state.staticCache.pathway_defs = payload.pathway_defs;
    }
    if (payload.initial_coupling_matrix) {
      state.staticCache.initial_coupling_matrix = payload.initial_coupling_matrix;
    }
    if (payload.initial_coupling_matrix_abs) {
      state.staticCache.initial_coupling_matrix_abs = payload.initial_coupling_matrix_abs;
    }
    if (payload.net_cfg) state.staticCache.net_cfg = payload.net_cfg;
    if (payload.prefs) state.staticCache.prefs = payload.prefs;
    if (payload.world_cfg) state.staticCache.world_cfg = payload.world_cfg;

    state.analyticsData = {
      ...payload,
      input_labels: state.staticCache.input_labels,
      output_labels: state.staticCache.output_labels,
      pathway_defs: state.staticCache.pathway_defs,
      initial_coupling_matrix: state.staticCache.initial_coupling_matrix,
      initial_coupling_matrix_abs: state.staticCache.initial_coupling_matrix_abs,
      net_cfg: payload.net_cfg || state.staticCache.net_cfg,
      prefs: payload.prefs || state.staticCache.prefs,
      world_cfg: payload.world_cfg || state.staticCache.world_cfg,
    };

    state.dailyRecords = Array.isArray(payload.daily_logs) ? payload.daily_logs : [];
    state.resolution = payload.resolution || "daily";
    state.totalDays = num(payload.total_days, state.dailyRecords.length);
    const dpy = num(
      payload.climate?.days_per_year ?? state.staticCache.world_cfg?.days_per_year,
      state.daysPerYear
    );
    if (dpy >= 16) state.daysPerYear = dpy;

    if (typeof payload.running === "boolean") {
      state.running = payload.running;
      updateTransportButtons();
    }
    if (typeof payload.speed === "number") {
      state.speed = payload.speed;
      updateSpeedUI();
    }
    state.lastKnownDay = num(payload.day, state.lastKnownDay);

    updateHeaderClock(
      num(payload.day, 1),
      num(payload.tick_in_day, 0),
      Math.max(1, num(payload.ticks_per_day, 600)),
      payload.season,
      payload.climate
    );

    renderGlobalChrome();
    renderActiveTab();
    ensureLazyTabData(state.activeTab);
    return true;
  } catch (err) {
    console.warn("[Observatory] /api/analytics fetch error:", err);
    if (!state.apiOfflineNotified) {
      state.apiOfflineNotified = true;
      setConnectionState("danger", "Offline", "Telemetrie-API nicht erreichbar");
      showToast("Telemetrie-Abruf fehlgeschlagen — versuche automatisch erneut.", { variant: "warn" });
    }
    return false;
  } finally {
    state.isFetchingAnalytics = false;
  }
}

async function ensureLazyTabData(tabId, force = false) {
  const curDay = Math.max(0, state.lastKnownDay);
  if (tabId === "tab-climate") {
    const fetchKey = `${curDay}:${state.activeWindow}`;
    if (force || state.climateFetchedKey !== fetchKey || !state.climateData) {
      try {
        const res = await fetch(`/api/analytics/climate?${buildClimateQuery()}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        state.climateData = await res.json();
        state.climateFetchedKey = fetchKey;
        if (state.activeTab === "tab-climate") renderClimateTab();
      } catch (err) {
        console.warn("[Observatory] /api/analytics/climate fallback:", err);
      }
    }
  } else if (tabId === "tab-phylogeny") {
    if (force || state.phylogenyFetchedDay !== curDay || !state.phylogenyData) {
      try {
        const res = await fetch("/api/analytics/phylogeny?max_nodes=400");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        state.phylogenyData = await res.json();
        state.phylogenyFetchedDay = curDay;
        if (state.activeTab === "tab-phylogeny") renderPhylogenyTab();
      } catch (err) {
        console.warn("[Observatory] /api/analytics/phylogeny fallback:", err);
      }
    }
  } else if (tabId === "tab-cortex") {
    if (force || state.couplingFetchedDay !== curDay || !state.couplingData) {
      await fetchCouplingForDay(state.selectedCouplingKey || "latest", true);
    }
  }
}

async function fetchCouplingForDay(dayKey = "latest", bypassCache = false) {
  const key = String(dayKey);
  if (!bypassCache && key !== "latest" && state.couplingCacheByDay.has(key)) {
    state.couplingData = state.couplingCacheByDay.get(key);
    syncHeatmapScrubber();
    if (state.activeTab === "tab-cortex") renderCouplingHeatmap();
    return;
  }
  try {
    const res = await fetch(`/api/analytics/coupling?day=${encodeURIComponent(key)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (Array.isArray(data.input_labels) && data.input_labels.length) {
      state.staticCache.input_labels = data.input_labels;
    }
    if (Array.isArray(data.output_labels) && data.output_labels.length) {
      state.staticCache.output_labels = data.output_labels;
    }
    if (Array.isArray(data.pathway_defs) && data.pathway_defs.length) {
      state.staticCache.pathway_defs = data.pathway_defs;
    }
    if (data.initial_coupling_matrix) {
      state.staticCache.initial_coupling_matrix = data.initial_coupling_matrix;
    }
    if (data.initial_coupling_matrix_abs) {
      state.staticCache.initial_coupling_matrix_abs = data.initial_coupling_matrix_abs;
    }
    state.couplingData = data;
    state.couplingFetchedDay = Math.max(0, state.lastKnownDay);
    if (key !== "latest") {
      state.couplingCacheByDay.set(key, data);
    }
    syncHeatmapScrubber();
    if (state.activeTab === "tab-cortex") renderCouplingHeatmap();
  } catch (err) {
    console.warn("[Observatory] /api/analytics/coupling fallback:", err);
  }
}

// =========================================================================
// Global Chrome: Conservation Strip, Resolution Notice, 8-Cell Ribbon & Diagnostics
// =========================================================================

function setPillStatus(el, statusClass) {
  if (!el) return;
  el.classList.remove("obs-pill--ok", "obs-pill--warn", "obs-pill--danger", "obs-pill--sky", "obs-pill--cool", "obs-pill--violet");
  el.classList.add(statusClass);
}

function renderGlobalChrome() {
  const data = state.analyticsData;
  if (!data) return;

  const th = data.thermodynamics || {};
  const mi = data.minerals || {};
  const cl = data.climate || {};
  const sum = data.summary || {};
  const latestOee = getLatestOee();
  const latestSnap = state.dailyRecords.length ? state.dailyRecords[state.dailyRecords.length - 1] : null;

  // 1. Persistent Conservation & Epoch Strip
  const eDrift = num(th.drift_error_exact ?? th.drift_error, 0);
  const eAbs = Math.abs(eDrift);
  if (dom.stripEnergyText) dom.stripEnergyText.textContent = `ΔE: ${fmtDrift(eDrift)}`;
  setPillStatus(
    dom.stripEnergyPill,
    eAbs < 1e-3 ? "obs-pill--ok" : eAbs < 5.0 ? "obs-pill--warn" : "obs-pill--danger"
  );

  const mDrift = num(mi.mineral_drift, 0);
  const mAbs = Math.abs(mDrift);
  if (dom.stripMineralText) dom.stripMineralText.textContent = `ΔM: ${fmtDrift(mDrift)}`;
  setPillStatus(
    dom.stripMineralPill,
    mAbs < 1e-3 ? "obs-pill--ok" : mAbs < 0.05 ? "obs-pill--warn" : "obs-pill--danger"
  );

  const epochId = getClimateEpochId(cl, data.season?.id || "");
  const epochLabel = getClimateEpochLabel(cl, data.season?.label || "Gemäßigt");
  const tempC = getClimateTemp(cl);
  const icePct = num(cl.ice_fraction, 0) * 100;
  if (dom.stripEpochText) {
    dom.stripEpochText.textContent = `Epoche: ${epochLabel} · ${tempC.toFixed(1)}°C · Eis ${icePct.toFixed(0)}%`;
  }
  setPillStatus(dom.stripEpochPill, getEpochPillClass(epochId));

  const bedauClass = num(latestOee.bedau_class ?? data.oee?.summary?.bedau_class, 1);
  if (dom.stripBedauText) dom.stripBedauText.textContent = `Bedau Klasse ${bedauClass}`;
  setPillStatus(
    dom.stripBedauPill,
    bedauClass >= 3 ? "obs-pill--ok" : bedauClass === 2 ? "obs-pill--violet" : "obs-pill--warn"
  );

  const winRecs = filterByWindow(state.dailyRecords);
  if (dom.stripResolutionBadge) {
    const resLabel = state.resolution === "annual"
      ? "jährlich"
      : state.resolution === "decadal"
      ? "10d-Mittel"
      : "täglich";
    dom.stripResolutionBadge.textContent = `${resLabel} · ${winRecs.length} Pkt`;
  }

  // Show aggregation notice banner when viewing decadal / annual rollups past Day 365
  if (dom.resolutionNoticeBanner) {
    const isAggregated = state.resolution !== "daily";
    dom.resolutionNoticeBanner.hidden = !isAggregated;
    if (isAggregated && dom.resolutionNoticeText) {
      const modeDesc = state.resolution === "annual"
        ? "Jahres-Rollups (Langzeit-Durchschnitte)"
        : "10-Tages-Rollups (Dekaden-Durchschnitte)";
      dom.resolutionNoticeText.textContent =
        `Aggregierte Auflösung aktiv: ${modeDesc} über ${pluralDe(state.totalDays, "Tag", "Tage")}. Für exakte Tageswerte der letzten 365 Tage auf 1J wechseln.`;
    }
  }

  // 2. 8-Cell Telemetry Ribbon
  if (dom.kpiAnPop) dom.kpiAnPop.textContent = String(Math.round(num(sum.current_population, 0)));
  if (dom.kpiAnPopSub) {
    dom.kpiAnPopSub.textContent = `Peak: ${Math.round(num(sum.peak_population, 0))} (T${Math.round(num(sum.peak_pop_day, 1))}) · Max Gen: ${Math.round(num(sum.max_gen, 1))}`;
  }

  const novRel = num(latestOee.novelty_rel ?? data.oee?.summary?.novelty_rel, 0);
  const niches = num(latestOee.niches ?? data.oee?.summary?.niches, 0);
  const uniq64 = num(latestOee.total_unique_components ?? data.oee?.summary?.total_unique_components, 0);
  if (dom.kpiAnOee) dom.kpiAnOee.textContent = novRel.toFixed(3);
  if (dom.kpiAnOeeSub) {
    dom.kpiAnOeeSub.textContent = `Nischen: ${Math.round(niches)} · 64b Komp.: ${uniq64.toLocaleString("de-DE")}`;
  }

  if (dom.kpiAnThermo) dom.kpiAnThermo.textContent = fmtCompact(num(th.system_energy, 0));
  if (dom.kpiAnThermoSub) dom.kpiAnThermoSub.textContent = `ΔE: ${fmtDrift(eDrift)}`;

  if (dom.kpiAnMineral) dom.kpiAnMineral.textContent = fmtCompact(num(mi.system_mineral, 0));
  if (dom.kpiAnMineralSub) {
    const soilM = num(mi.soil_inorg_M, 0) + num(mi.soil_org_M, 0);
    dom.kpiAnMineralSub.textContent = `ΔM: ${fmtDrift(mDrift)} · Boden: ${fmtCompact(soilM)}`;
  }

  if (dom.kpiAnClimate) dom.kpiAnClimate.textContent = `${tempC.toFixed(1)}°C / ${icePct.toFixed(0)}%`;
  if (dom.kpiAnClimateSub) {
    dom.kpiAnClimateSub.textContent = `${epochLabel} · Stör.: ${Math.round(num(sum.disturbances_total, 0))}`;
  }

  // Kortex H / Q (always show H / Q format even on Day 1)
  const rawH = num(latestOee.mean_active_neurons, 0);
  const fallbackH = num(
    data.selected?.brain?.active_hidden_count ??
    data.selected?.brain?.active_hidden ??
    state.staticCache.net_cfg?.initial_active_width,
    0
  );
  const hAct = rawH > 0 ? rawH : fallbackH;
  const modQ = num(
    latestOee.spectral_modularity_q ??
    data.oee?.summary?.spectral_modularity_q ??
    data.selected?.brain?.modularity_q,
    0
  );
  const synAct = num(latestOee.mean_active_synapses, 0);
  const baldwin = num(latestSnap?.weights?.baldwin_divergence_l2, 0);
  if (dom.kpiAnCortex) {
    dom.kpiAnCortex.textContent = `${hAct > 0 ? hAct.toFixed(1) : "—"} / Q ${modQ.toFixed(2)}`;
  }
  if (dom.kpiAnCortexSub) {
    dom.kpiAnCortexSub.textContent = `Synapsen: ${Math.round(synAct)} · Baldwin L2: ${baldwin.toFixed(3)}`;
  }

  const mti = num(latestOee.mti ?? data.oee?.summary?.mti, 0);
  const dol = num(latestOee.dol_r2 ?? data.oee?.summary?.dol_r2, 0);
  const nCol = num(latestOee.multicell_colonies, 0);
  const maxCol = num(latestOee.max_colony_size, 1);
  if (dom.kpiAnMet) dom.kpiAnMet.textContent = `${mti.toFixed(2)} / ${dol.toFixed(2)}`;
  if (dom.kpiAnMetSub) dom.kpiAnMetSub.textContent = `Kolonien: ${Math.round(nCol)} · Max Größe: ${Math.round(maxCol)}`;

  const vrq = num(latestOee.v_rq ?? data.oee?.summary?.v_rq, 0);
  const mrca = num(latestOee.mrca_depth_days ?? data.oee?.summary?.mrca_depth_days, 0);
  const infPct = num(latestOee.infected_fraction, 0) * 100;
  if (dom.kpiAnRq) dom.kpiAnRq.textContent = `${vrq.toFixed(2)} / ${Math.round(mrca)}d`;
  if (dom.kpiAnRqSub) dom.kpiAnRqSub.textContent = `MRCA: ${mrca.toFixed(1)}d · Infiziert: ${infPct.toFixed(1)}%`;

  // 3. Automated System Diagnostics Disclosure
  renderDiagnostics(data, th, mi, cl, latestOee);
}

function renderDiagnostics(data, th, mi, cl, latestOee) {
  if (!dom.diagnosticFindingsRow) return;
  const daysTracked = Math.max(state.totalDays, state.dailyRecords.length);
  if (dom.diagDaysTrackedBadge) {
    dom.diagDaysTrackedBadge.textContent = pluralDe(daysTracked, "Tag", "Tage");
  }

  const chips = [];
  let worst = "ok";
  const rank = { ok: 0, info: 1, warn: 2, danger: 3 };
  const raise = (lvl) => {
    if (rank[lvl] > rank[worst]) worst = lvl;
  };

  const eAbs = Math.abs(num(th.drift_error_exact ?? th.drift_error, 0));
  const mAbs = Math.abs(num(mi.mineral_drift, 0));
  if (eAbs < 1e-3 && mAbs < 1e-3) {
    chips.push({ cls: "chip-ok", text: `Doppel-Bilanz geschlossen (|ΔE|=${eAbs.toExponential(1)}, |ΔM|=${mAbs.toExponential(1)})` });
  } else {
    raise(eAbs > 5 || mAbs > 0.05 ? "danger" : "warn");
    chips.push({
      cls: eAbs > 5 || mAbs > 0.05 ? "chip-danger" : "chip-warn",
      text: `Bilanz-Drift erkannt: ΔE=${fmtDrift(th.drift_error)}, ΔM=${fmtDrift(mi.mineral_drift)}`,
    });
  }

  const bClass = num(latestOee.bedau_class, 1);
  if (daysTracked === 0) {
    raise("info");
    chips.push({ cls: "chip-info", text: "Noch kein abgeschlossener Tag — klicke +1d oder +10d für Zeitreihen, MODES & Phylogenie." });
  } else if (daysTracked === 1) {
    raise("info");
    chips.push({ cls: "chip-info", text: "Tag 1 Basiswert erfasst — mindestens 2 Tage für Zeitreihen-Verläufe (+1d / +10d)." });
  } else if (bClass >= 3) {
    chips.push({
      cls: "chip-ok",
      text: `Bedau Klasse 3 (Unbounded OEE): ${num(latestOee.total_unique_components, 0).toLocaleString("de-DE")} einzigartige 64-Bit Motive`,
    });
  } else if (data.oee?.converged) {
    raise("warn");
    chips.push({ cls: "chip-warn", text: "Konvergenz-Alarm: OEE-Neuheit & Komponentenzuwachs abgeflacht." });
  } else {
    raise("info");
    chips.push({
      cls: "chip-info",
      text: `Bedau Klasse ${bClass} aktiv (${Math.round(num(latestOee.niches, 0))} Nischen, MODES-N=${num(latestOee.modes_novelty, 0).toFixed(3)})`,
    });
  }

  const volc = getClimateVolcanicTau(cl);
  if (volc > 0.15) {
    raise("warn");
    chips.push({
      cls: "chip-warn",
      text: `Vulkan-Winter aktiv: Optische Tiefe τ=${volc.toFixed(2)}, Eis=${(num(cl.ice_fraction, 0) * 100).toFixed(0)}%`,
    });
  }

  const metTriggered = [
    ["MTI", num(latestOee.mti, 0), 0.10],
    ["DoL", num(latestOee.dol_r2, 0), 0.35],
    ["SEI", num(latestOee.sei, 0), 0.12],
    ["CIR", num(latestOee.cir, 0), 0.05],
    ["V_RQ", num(latestOee.v_rq, 0), 0.15],
    ["NCI", num(latestOee.nci, 0), 0.15],
  ].filter(([, v, thr]) => v >= thr);
  if (metTriggered.length > 0) {
    chips.push({
      cls: "chip-ok",
      text: `Aktive MET-Übergänge (${metTriggered.length}/6): ${metTriggered.map(([k, v]) => `${k}=${v.toFixed(2)}`).join(", ")}`,
    });
  }

  const collapses = Array.isArray(data.collapse_logs) ? data.collapse_logs.length : 0;
  if (collapses > 0) {
    raise("warn");
    chips.push({ cls: "chip-warn", text: `${pluralDe(collapses, "Populations-Kollaps", "Populations-Kollapse")} in der Chronik protokolliert.` });
  }

  if (dom.diagStatusDot) {
    dom.diagStatusDot.className = `status-dot status-${worst}`;
  }
  const html = chips
    .map((c) => `<div class="diag-chip ${c.cls}">${escapeHtml(c.text)}</div>`)
    .join("");
  setHtmlIfChanged(dom.diagnosticFindingsRow, html);
}

// =========================================================================
// HiDPI-Safe Canvas Engine (Zero Buffer-Doubling / Zero CLS)
// =========================================================================

function prepareCanvas(canvas) {
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return null;
  const cssW = Math.round(rect.width);
  const cssH = Math.round(rect.height);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  return { ctx, w: cssW, h: cssH };
}

function renderLegend(legendEl, series) {
  if (!legendEl) return;
  const html = series
    .map((s) => {
      const col = safeCssColor(s.color, "#38bdf8");
      const style = s.dashed
        ? `background: repeating-linear-gradient(90deg, ${col} 0 4px, transparent 4px 7px);`
        : `background: ${col};`;
      return `<span class="legend-item"><span class="legend-swatch" style="${style}"></span>${escapeHtml(s.label)}</span>`;
    })
    .join("");
  setHtmlIfChanged(legendEl, html);
}

function drawMultiLineChart(canvas, legendEl, rawRecords, series, opts = {}) {
  const prep = prepareCanvas(canvas);
  if (!prep) return null;
  const { ctx, w, h } = prep;

  renderLegend(legendEl, series);

  const windowed = opts.skipWindow ? rawRecords : filterByWindow(rawRecords);
  const records = downsampleRecords(windowed, MAX_CHART_POINTS);

  if (!records || records.length === 0) {
    ctx.fillStyle = "rgba(186, 200, 220, 0.88)";
    ctx.font = "500 13px 'Inter', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      opts.emptyText || "Noch keine Tagesdaten — klicke auf +1d oder +10d für den ersten Verlauf.",
      w / 2,
      h / 2
    );
    return null;
  }

  const padL = opts.padL ?? 56;
  const padR = opts.padR ?? 18;
  const padT = opts.padT ?? 18;
  const padB = opts.padB ?? 28;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);
  const n = records.length;

  let minY = opts.minY !== undefined ? opts.minY : Infinity;
  let maxY = opts.maxY !== undefined ? opts.maxY : -Infinity;
  const evaluated = series.map((s) => {
    const vals = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const v = Number(s.get(records[i], i));
      const fv = Number.isFinite(v) ? v : 0;
      vals[i] = fv;
      if (opts.minY === undefined && fv < minY) minY = fv;
      if (opts.maxY === undefined && fv > maxY) maxY = fv;
    }
    return { ...s, color: safeCssColor(s.color, "#38bdf8"), vals };
  });

  if (!Number.isFinite(minY)) minY = 0;
  if (!Number.isFinite(maxY)) maxY = 1;
  if (Math.abs(maxY - minY) < 1e-6) {
    const pad = Math.max(0.5, Math.abs(maxY) * 0.2);
    minY = opts.minY !== undefined ? opts.minY : minY - pad;
    maxY = maxY + pad;
  } else {
    const span = maxY - minY;
    if (opts.minY === undefined) minY -= span * 0.06;
    if (opts.maxY === undefined) maxY += span * 0.08;
  }

  const xOf = (i) => (n === 1 ? padL + plotW * 0.5 : padL + (i / (n - 1)) * plotW);
  const yOf = (v) => padT + plotH - ((v - minY) / Math.max(1e-9, maxY - minY)) * plotH;

  // Background season / planetary epoch shading (all 6 canonical epochs)
  if (opts.epochBands !== false) {
    const bandW = n > 1 ? plotW / (n - 1) : plotW;
    for (let i = 0; i < n; i++) {
      const r = records[i];
      const ep = getClimateEpochId(r.climate || r, r.season_id || "");
      const bg = getEpochBgColor(ep, r.season_id || "");
      if (bg) {
        const bx = n === 1 ? padL : Math.max(padL, xOf(i) - bandW * 0.5);
        const bw = n === 1 ? plotW : Math.min(padL + plotW - bx, bandW + 0.6);
        ctx.fillStyle = bg;
        ctx.fillRect(bx, padT, bw, plotH);
      }
      const distCount = num(r?.interactions?.disturbances_today, 0);
      const extCount = num(r?.interactions?.extinctions_today, 0);
      if (distCount > 0) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.30)";
        ctx.fillRect(xOf(i) - 1, padT, 2, plotH);
      }
      if (extCount > 0) {
        ctx.fillStyle = "rgba(244, 63, 94, 0.48)";
        ctx.fillRect(xOf(i) - 1.5, padT, 3, plotH);
      }
    }
  }

  // Horizontal grid lines & Y-axis ticks
  const yTicks = 4;
  ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let t = 0; t <= yTicks; t++) {
    const frac = t / yTicks;
    const val = minY + (maxY - minY) * (1 - frac);
    const yy = padT + plotH * frac;
    ctx.strokeStyle = t === yTicks ? "rgba(148, 163, 184, 0.25)" : "rgba(148, 163, 184, 0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, yy);
    ctx.lineTo(padL + plotW, yy);
    ctx.stroke();

    ctx.fillStyle = "rgba(186, 200, 220, 0.88)";
    const lbl = opts.yFmt
      ? opts.yFmt(val)
      : Math.abs(val) >= 1000
      ? fmtCompact(val)
      : Math.abs(val) >= 10
      ? val.toFixed(1)
      : val.toFixed(2);
    ctx.fillText(lbl, padL - 7, yy);
  }

  // Zero baseline if straddling zero
  if (minY < 0 && maxY > 0) {
    const y0 = yOf(0);
    ctx.save();
    ctx.strokeStyle = "rgba(226, 232, 240, 0.26)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(padL + plotW, y0);
    ctx.stroke();
    ctx.restore();
  }

  // X-axis ticks (smart deduplicated T{day} vs 1-based J{year})
  const firstDay = num(records[0]?.day, 1);
  const lastDay = num(records[n - 1]?.day, 1);
  const spanDays = Math.max(0, lastDay - firstDay);
  const useYears = spanDays >= state.daysPerYear * 2;
  const xTickCount = Math.min(n, w < 520 ? 4 : 7);

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = "rgba(186, 200, 220, 0.88)";
  const seenLabels = new Set();
  for (let k = 0; k < xTickCount; k++) {
    const idx = xTickCount === 1 ? 0 : Math.round((k / (xTickCount - 1)) * (n - 1));
    const r = records[idx];
    const xx = xOf(idx);
    const d = num(r?.day, idx + 1);
    const lbl = useYears
      ? `J${getClimateYear(r.climate || r, d).toFixed(1)}`
      : `T${Math.round(d)}`;
    if (seenLabels.has(lbl)) continue;
    seenLabels.add(lbl);
    ctx.fillText(lbl, xx, padT + plotH + 7);
  }

  // Plot series lines
  for (const s of evaluated) {
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.9;
    if (s.dashed) ctx.setLineDash([5, 4]);

    if (s.fill && n > 1) {
      ctx.beginPath();
      ctx.moveTo(xOf(0), yOf(s.vals[0]));
      for (let i = 1; i < n; i++) ctx.lineTo(xOf(i), yOf(s.vals[i]));
      ctx.lineTo(xOf(n - 1), padT + plotH);
      ctx.lineTo(xOf(0), padT + plotH);
      ctx.closePath();
      ctx.fillStyle = s.fill;
      ctx.fill();
    }

    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xOf(i);
      const y = yOf(s.vals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    if (n === 1) {
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(xOf(0), yOf(s.vals[0]), 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#0b1120";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
    ctx.restore();
  }

  // Clear Day-1 warm-up banner so single-point charts explain how to grow the series
  if (n === 1) {
    const msg = "Tag 1 Basiswert — mind. 2 Tage für Zeitreihen (+1d oder +10d)";
    ctx.save();
    ctx.font = "500 11.5px 'Inter', system-ui, sans-serif";
    const tw = ctx.measureText(msg).width;
    const pillW = Math.min(plotW - 12, tw + 22);
    const pillH = 24;
    const pillX = padL + (plotW - pillW) * 0.5;
    const pillY = padT + 6;
    ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.42)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(pillX, pillY, pillW, pillH, 999);
    } else {
      ctx.rect(pillX, pillY, pillW, pillH);
    }
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#bae6fd";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(msg, pillX + pillW * 0.5, pillY + pillH * 0.5, pillW - 14);
    ctx.restore();
  }

  // Optional hover crosshair
  const hIdx = opts.hoverIdx;
  if (Number.isInteger(hIdx) && hIdx >= 0 && hIdx < n) {
    const hx = xOf(hIdx);
    ctx.save();
    ctx.strokeStyle = "rgba(226, 232, 240, 0.48)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    for (const s of evaluated) {
      const hy = yOf(s.vals[hIdx]);
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(hx, hy, 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#0b1120";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.restore();
  }

  return { records, evaluated, padL, padR, padT, padB, plotW, plotH, w, h };
}

// =========================================================================
// PANEL 1: DUAL CONSERVATION & BIOGEOCHEMISTRY (E + M)
// =========================================================================

function renderConservationTab() {
  const data = state.analyticsData;
  if (!data) return;

  const th = data.thermodynamics || {};
  const mi = data.minerals || {};

  const setTxt = (el, val) => { if (el) el.textContent = val; };
  setTxt(dom.ledgerSystem, fmtCompact(num(th.system_energy, 0)));
  setTxt(dom.ledgerNutrients, fmtCompact(num(th.soil_nutrients_energy, 0)));
  setTxt(dom.ledgerHumus, fmtCompact(num(th.soil_humus_energy, 0)));
  setTxt(dom.ledgerDetritus, fmtCompact(num(th.soil_detritus_energy, 0)));
  setTxt(dom.ledgerChemToxin, fmtCompact(num(th.soil_chem_toxin_energy, 0)));
  setTxt(dom.ledgerSeedBank, fmtCompact(num(th.seed_bank_energy, 0)));
  setTxt(dom.ledgerFruits, fmtCompact(num(th.fruits_energy, 0)));
  setTxt(dom.ledgerBiomass, fmtCompact(num(th.biomass_energy, 0)));
  setTxt(dom.ledgerPathogens, fmtCompact(num(th.pathogens_energy, 0)));
  setTxt(dom.ledgerNests, fmtCompact(num(th.nest_obstacles_energy, 0)));
  setTxt(dom.ledgerSolar, fmtCompact(num(th.solar_absorbed, 0)));
  setTxt(dom.ledgerDissipation, fmtCompact(num(th.metabolic_dissipation, 0)));
  setTxt(dom.ledgerVascDiss, fmtCompact(num(th.vascular_dissipation_energy, 0)));
  const eDrift = num(th.drift_error_exact ?? th.drift_error, 0);
  setTxt(dom.ledgerDrift, fmtDrift(eDrift));

  setTxt(dom.mLedgerSystem, fmtCompact(num(mi.system_mineral, 0)));
  setTxt(dom.mLedgerSoilInorg, fmtCompact(num(mi.soil_inorg_M, 0)));
  setTxt(dom.mLedgerSoilOrg, fmtCompact(num(mi.soil_org_M, 0)));
  setTxt(dom.mLedgerRocks, fmtCompact(num(mi.rocks_M, 0)));
  setTxt(dom.mLedgerFoods, fmtCompact(num(mi.foods_M, 0)));
  setTxt(dom.mLedgerSeeds, fmtCompact(num(mi.seeds_M, 0)));
  setTxt(dom.mLedgerBiomass, fmtCompact(num(mi.blobs_M, 0) + num(mi.pathogens_M, 0)));
  const mDrift = num(mi.mineral_drift, 0);
  setTxt(dom.mLedgerDrift, fmtDrift(mDrift));

  if (dom.ledgerStatusBadge) {
    const eOk = Math.abs(eDrift) < 1e-3;
    const mOk = Math.abs(mDrift) < 1e-3;
    if (eOk && mOk) {
      dom.ledgerStatusBadge.textContent = "Doppel-Bilanz Geschlossen (E+M)";
      setPillStatus(dom.ledgerStatusBadge, "obs-pill--ok");
    } else {
      dom.ledgerStatusBadge.textContent = `Bilanz-Prüfung: ΔE=${fmtDrift(eDrift)} · ΔM=${fmtDrift(mDrift)}`;
      setPillStatus(dom.ledgerStatusBadge, Math.abs(eDrift) > 5 || Math.abs(mDrift) > 0.05 ? "obs-pill--danger" : "obs-pill--warn");
    }
  }

  // Biogeochemical time-series chart (series aligned 1:1 with dropdown labels!)
  const mode = dom.selectThermoMode?.value || "reservoirs";
  let series = [];
  let chartOpts = { minY: 0 };

  if (mode === "reservoirs") {
    series = [
      {
        label: "Mineralboden (E)",
        color: "#10b981",
        get: (r) => num(r.thermodynamics?.soil_nutrients_energy ?? r.thermodynamics?.soil_energy, 0),
      },
      {
        label: "Humus (E)",
        color: "#84cc16",
        get: (r) => num(r.thermodynamics?.soil_humus_energy, 0),
      },
      {
        label: "Detritus (E)",
        color: "#d97706",
        dashed: true,
        get: (r) => num(r.thermodynamics?.soil_detritus_energy, 0),
      },
      {
        label: "Nahrungs-Pool (E)",
        color: "#f59e0b",
        get: (r) => num(r.thermodynamics?.fruits_energy, 0),
      },
      {
        label: "Blob-Biomasse (E)",
        color: "#38bdf8",
        get: (r) => num(r.thermodynamics?.biomass_energy, 0),
      },
      {
        label: "Nester & Felsen (E)",
        color: "#94a3b8",
        dashed: true,
        get: (r) => num(r.thermodynamics?.nest_obstacles_energy, 0),
      },
      {
        label: "Samen & Toxine (E)",
        color: "#a855f7",
        get: (r) => num(r.thermodynamics?.seed_bank_energy, 0) + num(r.thermodynamics?.soil_chem_toxin_energy, 0),
      },
    ];
  } else if (mode === "minerals") {
    chartOpts = {};
    series = [
      { label: "System-Mineral M_std", color: "#14b8a6", get: (r) => num(r.minerals?.system_mineral, 0) },
      { label: "Boden Anorg. (M)", color: "#38bdf8", get: (r) => num(r.minerals?.soil_inorg_M, 0) },
      { label: "Blobs & Flora (M)", color: "#10b981", get: (r) => num(r.minerals?.blobs_M, 0) + num(r.minerals?.foods_M, 0) },
      { label: "|ΔM| × 1000", color: "#f43f5e", dashed: true, get: (r) => Math.abs(num(r.minerals?.mineral_drift, 0)) * 1000 },
    ];
  } else if (mode === "food_stages") {
    series = [
      { label: "Keimlinge", color: "#84cc16", get: (r) => num(r.ecology?.sprouts_count, 0) },
      { label: "Reife Früchte", color: "#10b981", get: (r) => num(r.ecology?.ripe_fruits_count, 0) },
      { label: "Aas / Kadaver", color: "#f43f5e", get: (r) => num(r.ecology?.carcasses_count, 0) },
      { label: "Pilze (Saprophyt)", color: "#a855f7", get: (r) => num(r.ecology?.fungi_count, 0) },
      { label: "Vergrabene Depots", color: "#f59e0b", get: (r) => num(r.ecology?.stashes_count, 0) },
    ];
  } else if (mode === "fluxes") {
    series = [
      { label: "System-Energie (Ist)", color: "#38bdf8", get: (r) => num(r.thermodynamics?.system_energy, 0) },
      { label: "Solar absorbiert (kum.)", color: "#f59e0b", get: (r) => num(r.thermodynamics?.solar_absorbed, 0) },
      { label: "Dissipation gesamt (kum.)", color: "#f43f5e", dashed: true, get: (r) => num(r.thermodynamics?.metabolic_dissipation, 0) },
    ];
  } else {
    series = [
      { label: "Boden-Sättigung (%)", color: "#10b981", get: (r) => num(r.ecology?.mean_soil_saturation, 0) * 100 },
      { label: "Humus (%)", color: "#a855f7", get: (r) => num(r.ecology?.mean_soil_humus, 0) * 100 },
      { label: "Detritus (%)", color: "#f59e0b", get: (r) => num(r.ecology?.mean_soil_detritus, 0) * 100 },
      { label: "Klima-Mult (×50)", color: "#38bdf8", dashed: true, get: (r) => num(r.ecology?.climate_multiplier, 1) * 50 },
    ];
  }

  drawMultiLineChart(dom.thermoChartCanvas, dom.thermoChartLegend, state.dailyRecords, series, chartOpts);

  // Disturbance & Volcanic Shock cards with Arena deep-link coordinates
  const distLogs = Array.isArray(data.disturbance_logs) ? data.disturbance_logs : [];
  if (dom.disturbanceCountBadge) {
    dom.disturbanceCountBadge.textContent = pluralDe(distLogs.length, "Störung", "Störungen");
  }
  if (dom.disturbanceCardsContainer) {
    let html;
    if (!distLogs.length) {
      html = `<div class="empty-state-box">Bisher wurden keine ökologischen Störungen oder Vulkan-Schocks protokolliert.</div>`;
    } else {
      const recent = distLogs.slice(-30).reverse();
      html = recent
        .map((d) => {
          const lostUnits = num(d.lost_units ?? d.units_lost, 0);
          const lostPct = num(d.lost_pct ?? (d.severity != null ? d.severity * 100 : 0), 0);
          const lostEnergy = num(d.lost_energy, lostUnits * ENERGY_PER_FOOD);
          const radius = num(d.radius, 0);
          const cx = num(d.x, 0);
          const cy = num(d.y, 0);
          const sevCls = lostPct >= 55 ? "danger" : lostPct >= 25 ? "warn" : "sky";
          const focusHref = `/?focus_x=${Math.round(cx)}&focus_y=${Math.round(cy)}`;
          return `
            <div class="collapse-card ${lostPct >= 55 ? "" : "collapse-card--info"}">
              <div class="collapse-card-top">
                <strong>Tag ${Math.round(num(d.day, 0))} · Umwelt-Störung (${escapeHtml(d.kind || "Schock")})</strong>
                <span class="obs-pill obs-pill--${sevCls}">-${lostPct.toFixed(1)}% · -${lostUnits.toFixed(1)} Einh. (-${lostEnergy.toFixed(0)} E)</span>
              </div>
              <div class="collapse-card-foot">
                <div class="collapse-card-meta">
                  Epizentrum (${cx.toFixed(0)}, ${cy.toFixed(0)}) · Radius ${radius.toFixed(0)} px · Tick ${Math.round(num(d.tick, 0))}
                </div>
                <a class="hud-btn hud-btn-sm hud-btn-accent" href="${focusHref}">Ort in Arena ↗</a>
              </div>
            </div>
          `;
        })
        .join("");
    }
    setHtmlIfChanged(dom.disturbanceCardsContainer, html);
  }
}

// =========================================================================
// PANEL 2: PLANETARY EPOCHS & BIOMES (Canvas-Only Hover Redraw)
// =========================================================================

function getEffectiveClimateTimeline() {
  if (state.climateData && Array.isArray(state.climateData.timeline) && state.climateData.timeline.length > 0) {
    return state.climateData.timeline;
  }
  return state.dailyRecords.map((r) => {
    const cl = r.climate || {};
    const ec = r.ecology || {};
    return {
      day: num(r.day, 1),
      epoch_id: getClimateEpochId(cl, r.season_id || "temperate"),
      epoch_name: cl.epoch_id || cl.epoch_name || r.season_id || "temperate",
      epoch_label: getClimateEpochLabel(cl, r.season_label || "Gemäßigt"),
      global_temp_c: getClimateTemp(cl),
      ice_fraction: num(cl.ice_fraction, 0),
      volcanic_tau: getClimateVolcanicTau(cl),
      year_number: getClimateYear(cl, r.day),
      climate_multiplier: num(ec.climate_multiplier, 1.0),
      population: num(r.population, 0),
      mean_soil_saturation: num(ec.mean_soil_saturation, 0),
      biomass_energy: num(r.thermodynamics?.biomass_energy, 0),
      interactions: r.interactions,
    };
  });
}

function buildClimateTimelineSeries() {
  const popByDay = new Map();
  for (const r of state.dailyRecords) {
    popByDay.set(num(r.day, 0), r);
  }
  const timeline = getEffectiveClimateTimeline().map((pt) => {
    const matched = popByDay.get(num(pt.day, 0));
    return {
      ...pt,
      population: pt.population ?? num(matched?.population, 0),
      mean_soil_saturation: pt.mean_soil_saturation ?? num(matched?.ecology?.mean_soil_saturation, 0),
      biomass_energy: pt.biomass_energy ?? num(matched?.thermodynamics?.biomass_energy, 0),
      interactions: pt.interactions || matched?.interactions,
      season_id: matched?.season_id || "",
      climate: pt,
    };
  });

  const mode = dom.selectClimateMode?.value || "temp_ice";
  let series;
  if (mode === "temp_ice") {
    series = [
      { label: "Globale Temp. (°C)", color: "#f59e0b", get: (r) => getClimateTemp(r) },
      { label: "Eisbedeckung (%)", color: "#38bdf8", fill: "rgba(56, 189, 248, 0.08)", get: (r) => num(r.ice_fraction, 0) * 100 },
      { label: "Vulkan-Staub τ (×20)", color: "#a855f7", dashed: true, get: (r) => getClimateVolcanicTau(r) * 20 },
    ];
  } else if (mode === "epoch_pop") {
    series = [
      { label: "Population", color: "#10b981", get: (r) => num(r.population, 0) },
      { label: "Globale Temp. (°C × 4)", color: "#f59e0b", dashed: true, get: (r) => getClimateTemp(r) * 4 },
      { label: "Eisbedeckung (%)", color: "#38bdf8", get: (r) => num(r.ice_fraction, 0) * 100 },
    ];
  } else {
    series = [
      { label: "Klima-Multiplikator (×50)", color: "#38bdf8", get: (r) => num(r.climate_multiplier, 1) * 50 },
      { label: "Boden-Sättigung (%)", color: "#10b981", get: (r) => num(r.mean_soil_saturation, 0) * 100 },
      { label: "Biomasse (E / 500)", color: "#f59e0b", dashed: true, get: (r) => num(r.biomass_energy, 0) / 500 },
    ];
  }
  state.climateSeriesCache = { timeline, series };
  return state.climateSeriesCache;
}

function drawClimateChartOnly() {
  const cached = state.climateSeriesCache || buildClimateTimelineSeries();
  state.climateChartMeta = drawMultiLineChart(
    dom.climateTimelineCanvas,
    dom.climateChartLegend,
    cached.timeline,
    cached.series,
    { hoverIdx: state.climateHoverIdx }
  );
}

function renderClimateTab() {
  const data = state.analyticsData;
  const cur = (state.climateData && state.climateData.current && Object.keys(state.climateData.current).length)
    ? state.climateData.current
    : (data?.climate || {});

  const day = num(cur.day ?? data?.day, 1);
  const yearVal = getClimateYear(cur, day);
  const tempC = getClimateTemp(cur);
  const icePct = num(cur.ice_fraction, 0) * 100;
  const volcTau = getClimateVolcanicTau(cur);
  const moist = num(cur.mean_moisture, 0.55);
  const solar = num(cur.solar_multiplier ?? data?.season?.climate_mult, 1.0);
  const epochId = getClimateEpochId(cur);
  const epochLabel = getClimateEpochLabel(cur, data?.season?.label || "Gemäßigt");

  if (dom.climateEpochBadge) {
    dom.climateEpochBadge.textContent = epochLabel;
    setPillStatus(dom.climateEpochBadge, getEpochPillClass(epochId));
  }
  if (dom.climYearVal) dom.climYearVal.textContent = `${yearVal.toFixed(1)} J`;
  if (dom.climTempVal) dom.climTempVal.textContent = `${tempC.toFixed(1)} °C`;
  if (dom.climIceVal) dom.climIceVal.textContent = `${icePct.toFixed(1)}%`;
  if (dom.climVolcVal) dom.climVolcVal.textContent = volcTau.toFixed(3);
  if (dom.climMoistVal) dom.climMoistVal.textContent = moist.toFixed(2);
  if (dom.climSolarVal) dom.climSolarVal.textContent = `${solar.toFixed(2)}×`;

  const { timeline } = buildClimateTimelineSeries();
  drawClimateChartOnly();

  // Epoch Chronicle & Geothermal Refugia Summary Cards (DOM-diffed)
  if (dom.climateSummaryCards) {
    const cards = [];
    const minT = cur.min_temp_c != null ? num(cur.min_temp_c, 0).toFixed(1) : "-";
    const maxT = cur.max_temp_c != null ? num(cur.max_temp_c, 0).toFixed(1) : "-";
    const refT = cur.refugia_mean_temp_c != null ? num(cur.refugia_mean_temp_c, 0).toFixed(1) : "-";
    const basins = Array.isArray(cur.geothermal_basins) ? cur.geothermal_basins.length : 0;

    cards.push(`
      <div class="collapse-card collapse-card--neutral">
        <div class="collapse-card-top">
          <strong>Aktuelle Forcing-Komponenten &amp; Geothermische Refugien</strong>
          <span class="obs-pill ${getEpochPillClass(epochId)}">${escapeHtml(epochLabel)}</span>
        </div>
        <div class="collapse-card-meta">
          Milankovitch ΔT: ${fmtFloat(cur.delta_t_milank_c, 2)}°C · ENSO ΔT: ${fmtFloat(cur.delta_t_enso_c, 2)}°C ·
          Vulkan ΔT: ${fmtFloat(cur.delta_t_volcanic_c, 2)}°C · Albedo: ${fmtFloat(cur.mean_albedo, 3)}
        </div>
        <div class="collapse-card-meta">
          Thermische Spanne: ${minT}°C bis ${maxT}°C · Refugien-Ø: ${refT}°C (${basins} geotherm. Becken) · Vulkan-Schocks: ${Math.round(num(cur.volcanic_shocks_total, 0))}
        </div>
      </div>
    `);

    const climEvents = (data?.events || [])
      .filter((e) => ["climate_epoch", "volcanic_shock", "climate"].includes(String(e.kind || "").toLowerCase()))
      .slice(-12)
      .reverse();

    for (const ev of climEvents) {
      cards.push(`
        <div class="collapse-card collapse-card--info">
          <div class="collapse-card-top">
            <strong>Tag ${Math.round(num(ev.day, 0))} · ${escapeHtml(ev.kind || "Klima")}</strong>
            <span class="badge-dim">Tick ${Math.round(num(ev.tick, 0))}</span>
          </div>
          <div class="collapse-card-meta">${escapeHtml(ev.message || "")}</div>
        </div>
      `);
    }

    if (timeline.length > 0 && climEvents.length === 0) {
      let prevEp = null;
      const transitions = [];
      for (const pt of timeline) {
        const ep = getClimateEpochLabel(pt);
        if (ep !== prevEp) {
          transitions.push({
            day: num(pt.day, 1),
            year: getClimateYear(pt, pt.day),
            ep,
            epId: getClimateEpochId(pt),
            temp: getClimateTemp(pt),
            ice: num(pt.ice_fraction, 0) * 100,
          });
          prevEp = ep;
        }
      }
      for (const tr of transitions.slice(-8).reverse()) {
        cards.push(`
          <div class="collapse-card collapse-card--neutral">
            <div class="collapse-card-top">
              <strong>Jahr ${tr.year.toFixed(1)} (Tag ${Math.round(tr.day)}) · ${escapeHtml(tr.ep)}</strong>
              <span class="obs-pill ${getEpochPillClass(tr.epId)}">${tr.temp.toFixed(1)}°C · Eis ${tr.ice.toFixed(0)}%</span>
            </div>
          </div>
        `);
      }
    }

    setHtmlIfChanged(dom.climateSummaryCards, cards.join(""));
  }
}

// =========================================================================
// PANEL 3: 4-AXIS MODES & BEDAU CLASS-3 OEE (Canvas-Only Hover Redraw)
// =========================================================================

function getOeeSeriesForMode() {
  const mode = dom.selectOeeMode?.value || "modes_4axis";
  if (mode === "modes_4axis") {
    return [
      { label: "MODES Change (C)", color: "#38bdf8", get: (r) => getOeeField(r, "modes_change", 0) },
      { label: "MODES Novelty (N)", color: "#10b981", get: (r) => getOeeField(r, "modes_novelty", 0) },
      { label: "MODES Complexity (K)", color: "#a855f7", get: (r) => getOeeField(r, "modes_complexity", 0) },
      { label: "MODES Ecology (E)", color: "#f59e0b", get: (r) => getOeeField(r, "modes_ecology", 0) },
    ];
  }
  if (mode === "bedau_packard") {
    return [
      { label: "64-Bit A_new (Real)", color: "#10b981", get: (r) => getOeeField(r, "bedau_a_new", getOeeField(r, "new_components", 0)) },
      { label: "64-Bit A_new (Wright-Fisher Null)", color: "#94a3b8", dashed: true, get: (r) => getOeeField(r, "bedau_a_new_null", getOeeField(r, "null_new_components", 0)) },
      { label: "Aktive 64-Bit Motive", color: "#a855f7", get: (r) => getOeeField(r, "bedau_active_motifs", getOeeField(r, "active_components", 0)) },
    ];
  }
  if (mode === "novelty_niches") {
    return [
      { label: "Rel. Neuheit (Archiv)", color: "#10b981", get: (r) => getOeeField(r, "novelty_rel", 0) },
      { label: "Meilenstein-Neuheit", color: "#38bdf8", dashed: true, get: (r) => getOeeField(r, "milestone_novelty", 0) },
      { label: "Ökologische Nischen (÷10)", color: "#f59e0b", get: (r) => getOeeField(r, "niches", 0) / 10 },
      { label: "Shannon-Diversität H", color: "#a855f7", get: (r) => getOeeField(r, "shannon", 0) },
    ];
  }
  return [
    { label: "Population", color: "#38bdf8", fill: "rgba(56, 189, 248, 0.08)", get: (r) => num(r.population, 0) },
    { label: "Geburten", color: "#10b981", get: (r) => num(r.births, 0) },
    { label: "Tode", color: "#f43f5e", dashed: true, get: (r) => num(r.deaths, 0) },
  ];
}

function drawOeeChartOnly() {
  state.oeeChartMeta = drawMultiLineChart(
    dom.oeeTimelineCanvas,
    dom.oeeChartLegend,
    state.dailyRecords,
    getOeeSeriesForMode(),
    { minY: 0, hoverIdx: state.oeeHoverIdx }
  );
}

function renderOeeTab() {
  const data = state.analyticsData;
  if (!data) return;

  const latestOee = getLatestOee();
  const bedauClass = num(latestOee.bedau_class ?? data.oee?.summary?.bedau_class, 1);
  const unique64 = Math.round(num(latestOee.total_unique_components ?? data.oee?.summary?.total_unique_components, 0));

  if (dom.oeeBedauClassBadge) {
    dom.oeeBedauClassBadge.textContent = `Bedau Klasse ${bedauClass}`;
    setPillStatus(
      dom.oeeBedauClassBadge,
      bedauClass >= 3 ? "obs-pill--ok" : bedauClass === 2 ? "obs-pill--violet" : "obs-pill--warn"
    );
  }
  if (dom.oeeUniqueCompBadge) {
    dom.oeeUniqueCompBadge.textContent =
      `${unique64.toLocaleString("de-DE")} ${unique64 === 1 ? "einzigartiges 64-Bit Motiv" : "einzigartige 64-Bit Motive"}`;
  }

  drawOeeChartOnly();

  if (dom.oeeStatusContainer) {
    const sumOee = data.oee?.summary || {};
    const extEvents = Array.isArray(data.extinction_events) ? data.extinction_events : [];

    if (!state.dailyRecords.length) {
      setHtmlIfChanged(
        dom.oeeStatusContainer,
        `<div class="empty-state-rich"><span>Sammle erste OEE-Fenster-Daten… Klicke auf +1d oder +10d, um 4-Achsen MODES &amp; 64-Bit Bedau-Statistiken zu berechnen.</span></div>`
      );
      return;
    }

    const cards = [];
    cards.push(`
      <div class="collapse-card collapse-card--neutral">
        <div class="collapse-card-top">
          <strong>4-Achsen MODES (Persistenz-gefiltert) &amp; Spektrale Modularität</strong>
          <span class="obs-pill ${bedauClass >= 3 ? "obs-pill--ok" : "obs-pill--violet"}">Bedau Klasse ${bedauClass}</span>
        </div>
        <div class="collapse-card-meta">
          Change: ${fmtFloat(latestOee.modes_change ?? sumOee.modes_change, 4)} ·
          Novelty: ${fmtFloat(latestOee.modes_novelty ?? sumOee.modes_novelty, 4)} ·
          Complexity: ${fmtFloat(latestOee.modes_complexity ?? sumOee.modes_complexity, 4)} ·
          Ecology: ${fmtFloat(latestOee.modes_ecology ?? sumOee.modes_ecology, 4)} ·
          Newman Q: ${fmtFloat(latestOee.spectral_modularity_q ?? sumOee.spectral_modularity_q, 4)}
        </div>
      </div>
    `);

    cards.push(`
      <div class="collapse-card collapse-card--neutral">
        <div class="collapse-card-top">
          <strong>Unbounded 64-Bit Bedau Aktivität vs. Wright-Fisher Neutral-Null</strong>
          <span class="badge-dim">Archiv: ${Math.round(num(data.oee?.archive_size, 0))} Prototypen</span>
        </div>
        <div class="collapse-card-meta">
          A_new Real: ${fmtFloat(latestOee.bedau_a_new ?? latestOee.new_components, 2)} vs. Null: ${fmtFloat(latestOee.bedau_a_new_null ?? latestOee.null_new_components, 2)} ·
          Ā_bar Real: ${fmtFloat(latestOee.bedau_a_bar ?? latestOee.persistence_real, 2)} vs. Null: ${fmtFloat(latestOee.bedau_a_bar_null ?? latestOee.persistence_null, 2)} ·
          A_cum: ${fmtFloat(latestOee.bedau_a_cum, 1)} ·
          Entrainment (Saison/Jahr): ${(num(latestOee.entrainment, 0) * 100).toFixed(1)}% / ${(num(latestOee.entrainment_annual, 0) * 100).toFixed(1)}%
        </div>
      </div>
    `);

    if (extEvents.length > 0) {
      for (const ex of extEvents.slice(-5).reverse()) {
        cards.push(`
          <div class="collapse-card">
            <div class="collapse-card-top">
              <strong>Aussterben &amp; Abiogenese — Tag ${Math.round(num(ex.day, 0))}</strong>
              <span class="obs-pill obs-pill--danger">Neu gesät: ${Math.round(num(ex.seeded ?? ex.seeded_count, 0))}</span>
            </div>
            <div class="collapse-card-meta">Tick ${Math.round(num(ex.tick, 0))} · Neustart auf Basis frischer Gen-1-Netzwerke</div>
          </div>
        `);
      }
    }

    setHtmlIfChanged(dom.oeeStatusContainer, cards.join(""));
  }
}

// =========================================================================
// PANEL 4: COALESCENT PHYLOGENY (Top-N Cap & Deduplicated Ticks) & MET
// =========================================================================

function getEffectivePhylogeny() {
  if (state.phylogenyData && Array.isArray(state.phylogenyData.nodes)) {
    return state.phylogenyData;
  }
  const oee = state.analyticsData?.oee || {};
  const embedded = oee.phylogeny || {};
  return {
    day: num(embedded.day ?? state.analyticsData?.day, 1),
    total_nodes: num(embedded.total_nodes, 0),
    total_fossils: num(embedded.total_fossils, 0),
    mrca_depth_days: num(embedded.mrca_depth_days ?? oee.summary?.mrca_depth_days, 0),
    mrca_depth_gens: num(embedded.mrca_depth_gens ?? oee.summary?.mrca_depth_gens, 0),
    phylo_richness: num(embedded.phylo_richness ?? oee.summary?.phylo_richness, 0),
    mean_patristic_dist: num(embedded.mean_patristic_dist ?? oee.summary?.mean_patristic_dist, 0),
    speciation_rate: num(embedded.speciation_rate, 0),
    extinction_rate: num(embedded.extinction_rate, 0),
    nodes: Array.isArray(embedded.nodes) ? embedded.nodes : [],
    fossils: Array.isArray(embedded.fossils) ? embedded.fossils : [],
    paleo_chronicle: Array.isArray(oee.paleo_chronicle) ? oee.paleo_chronicle : [],
  };
}

function renderPhylogenyTab() {
  const phylo = getEffectivePhylogeny();
  const latestOee = getLatestOee();
  const sumOee = state.analyticsData?.oee?.summary || {};

  const totNodes = Math.round(num(phylo.total_nodes, phylo.nodes.length));
  const totFossils = Math.round(num(phylo.total_fossils, phylo.fossils.length));
  if (dom.phyloNodeCountBadge) {
    dom.phyloNodeCountBadge.textContent = `${pluralDe(totNodes, "Knoten", "Knoten")} · ${pluralDe(totFossils, "Fossil", "Fossilien")}`;
  }
  if (dom.phyloMrcaDays) dom.phyloMrcaDays.textContent = `${num(phylo.mrca_depth_days, 0).toFixed(1)} d`;
  if (dom.phyloMrcaGens) dom.phyloMrcaGens.textContent = num(phylo.mrca_depth_gens, 0).toFixed(1);
  if (dom.phyloRichness) dom.phyloRichness.textContent = String(Math.round(num(phylo.phylo_richness, 0)));
  if (dom.phyloPatristic) dom.phyloPatristic.textContent = `${num(phylo.mean_patristic_dist, 0).toFixed(1)} d`;
  if (dom.phyloSpecRate) dom.phyloSpecRate.textContent = num(phylo.speciation_rate, 0).toFixed(3);
  if (dom.phyloExtRate) dom.phyloExtRate.textContent = num(phylo.extinction_rate, 0).toFixed(3);

  drawPhylogenyCanvas(phylo);

  const metDefs = [
    { key: "mti", valEl: dom.metValMti, barEl: dom.metBarMti, subEl: dom.metSubMti, thr: 0.10, max: 0.60, hint: "Kolonien ≥ 3 Zellen" },
    { key: "dol_r2", valEl: dom.metValDol, barEl: dom.metBarDol, subEl: dom.metSubDol, thr: 0.35, max: 1.00, hint: "Positionales R²" },
    { key: "sei", valEl: dom.metValSei, barEl: dom.metBarSei, subEl: dom.metSubSei, thr: 0.12, max: 0.80, hint: "Endosymbionten & Chimären" },
    { key: "cir", valEl: dom.metValCir, barEl: dom.metBarCir, subEl: dom.metSubCir, thr: 0.05, max: 0.50, hint: "12-Probe Kosinus-Delta" },
    { key: "v_rq", valEl: dom.metValVrq, barEl: dom.metBarVrq, subEl: dom.metSubVrq, thr: 0.15, max: 1.00, hint: "4D Toxin & 6D MHC Shift" },
    { key: "nci", valEl: dom.metValNci, barEl: dom.metBarNci, subEl: dom.metSubNci, thr: 0.15, max: 1.00, hint: "Nester/Pheromone vs. Kontrolle" },
  ];

  for (const m of metDefs) {
    const val = num(latestOee[m.key] ?? sumOee[m.key], 0);
    const pct = Math.max(0, Math.min(100, (Math.max(0, val) / m.max) * 100));
    const hit = val >= m.thr;
    if (m.valEl) {
      m.valEl.textContent = val.toFixed(3);
      m.valEl.style.color = hit ? "#6ee7b7" : "";
    }
    if (m.barEl) m.barEl.style.width = `${pct.toFixed(1)}%`;
    if (m.subEl) {
      m.subEl.textContent = hit
        ? `✓ Schwelle ≥ ${m.thr.toFixed(2)} erreicht · ${m.hint}`
        : `Schwelle ≥ ${m.thr.toFixed(2)} · ${m.hint}`;
    }
  }

  const chronicle = Array.isArray(phylo.paleo_chronicle) && phylo.paleo_chronicle.length
    ? phylo.paleo_chronicle
    : (state.analyticsData?.oee?.paleo_chronicle || []);

  if (dom.chronicleCountBadge) {
    dom.chronicleCountBadge.textContent = pluralDe(chronicle.length, "Meilenstein", "Meilensteine");
  }
  if (dom.paleoChronicleContainer) {
    let html;
    if (!chronicle.length) {
      html = `<div class="empty-state-box">Noch keine paläontologischen MET-Meilensteine ausgelöst — evolviere weiter über Dekaden!</div>`;
    } else {
      html = chronicle
        .slice()
        .reverse()
        .map((c) => {
          const yr = getClimateYear(c, c.day);
          return `
            <div class="chronicle-item">
              <div class="chronicle-item-left">
                <span class="obs-pill obs-pill--violet">Jahr ${yr.toFixed(1)} · T${Math.round(num(c.day, 1))}</span>
                <span class="chronicle-title">${escapeHtml(c.title || c.key || "Meilenstein")}</span>
              </div>
              <span class="chronicle-meta">Wert: ${fmtFloat(c.value, 3)}</span>
            </div>
          `;
        })
        .join("");
    }
    setHtmlIfChanged(dom.paleoChronicleContainer, html);
  }
}

function selectTopPhylogenyNodes(allMap, limitVal, curDay) {
  if (!limitVal || limitVal === "all") {
    return { kept: allMap, shownCount: allMap.size, totalCount: allMap.size };
  }
  const maxKeep = Math.max(12, Math.round(num(limitVal, 48)));
  if (allMap.size <= maxKeep) {
    return { kept: allMap, shownCount: allMap.size, totalCount: allMap.size };
  }

  // Score lineages by alive status, persistence, generation depth & lifespan
  const ranked = Array.from(allMap.values()).sort((a, b) => {
    if (Boolean(a.alive) !== Boolean(b.alive)) return a.alive ? -1 : 1;
    if (Boolean(a.persistent) !== Boolean(b.persistent)) return a.persistent ? -1 : 1;
    const spanA = (a.alive ? curDay : num(a.extinct_day, num(a.birth_day, 0))) - num(a.birth_day, 0);
    const spanB = (b.alive ? curDay : num(b.extinct_day, num(b.birth_day, 0))) - num(b.birth_day, 0);
    if (num(b.max_gen, 0) !== num(a.max_gen, 0)) return num(b.max_gen, 0) - num(a.max_gen, 0);
    if (spanB !== spanA) return spanB - spanA;
    return num(a.id, 0) - num(b.id, 0);
  });

  const keepIds = new Set();
  for (const nd of ranked) {
    if (keepIds.size >= maxKeep) break;
    keepIds.add(nd.id);
    // Preserve ancestor backbone so selected clades stay connected
    let cur = nd;
    let guard = 0;
    while (cur && cur.parent != null && guard < 32) {
      const p = allMap.get(cur.parent);
      if (!p || p.id === cur.id || keepIds.has(p.id)) break;
      keepIds.add(p.id);
      cur = p;
      guard++;
    }
  }

  const kept = new Map();
  for (const id of keepIds) {
    const orig = allMap.get(id);
    if (orig) kept.set(id, { ...orig, children: [] });
  }
  return { kept, shownCount: kept.size, totalCount: allMap.size };
}

function drawPhylogenyCanvas(phylo) {
  const prep = prepareCanvas(dom.phylogenyCanvas);
  if (!prep) return;
  const { ctx, w, h } = prep;
  state.phyloRenderNodes = [];
  state.phyloCanvasMeta = { w, h };

  const nodes = Array.isArray(phylo.nodes) ? phylo.nodes : [];
  const fossils = Array.isArray(phylo.fossils) ? phylo.fossils : [];
  const combined = [
    ...nodes.map((n) => ({ ...n, isFossil: !n.alive })),
    ...fossils.map((f) => ({
      id: f.id,
      parent: f.parent,
      birth_day: f.birth_day,
      extinct_day: f.extinct_day,
      max_gen: f.max_gen,
      alive: false,
      persistent: true,
      guild: f.guild || "generalist",
      isFossil: true,
    })),
  ];

  if (combined.length === 0) {
    if (dom.phyloSubtitle) {
      dom.phyloSubtitle.textContent =
        "Komprimierter Stammbaum lebender Kladen und persistenter Fossil-Linien (MRCA-Tiefe, patristische Distanz, Artbildungs- & Aussterberate).";
    }
    ctx.fillStyle = "rgba(186, 200, 220, 0.88)";
    ctx.font = "500 13px 'Inter', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      "Noch keine Stammbaum-Knoten erfasst — simuliere mindestens 1 Tag für die Koaleszenz-Phylogenie.",
      w / 2,
      h / 2
    );
    return;
  }

  const curDay = Math.max(1, num(phylo.day ?? state.lastKnownDay, 1));
  const fullMap = new Map();
  for (const nd of combined) {
    if (!fullMap.has(nd.id)) fullMap.set(nd.id, { ...nd, children: [] });
  }

  const limitVal = dom.selectPhyloLimit?.value || "48";
  const { kept: byId, shownCount, totalCount } = selectTopPhylogenyNodes(fullMap, limitVal, curDay);

  if (dom.phyloSubtitle) {
    dom.phyloSubtitle.textContent = shownCount < totalCount
      ? `Zeige Top ${shownCount} von ${totalCount} Kladen (priorisiert nach Lebendstatus, Persistenz & Tiefe inkl. Ahnen-Stamm) — umschaltbar rechts.`
      : `Komprimierter Stammbaum aller ${totalCount} geladenen lebenden Kladen und persistenten Fossil-Linien.`;
  }

  const roots = [];
  for (const nd of byId.values()) {
    const p = byId.get(nd.parent);
    if (p && p.id !== nd.id) p.children.push(nd);
    else roots.push(nd);
  }

  for (const nd of byId.values()) {
    nd.children.sort((a, b) => num(a.birth_day, 0) - num(b.birth_day, 0) || num(a.id, 0) - num(b.id, 0));
  }
  roots.sort((a, b) => num(a.birth_day, 0) - num(b.birth_day, 0) || num(a.id, 0) - num(b.id, 0));

  let leafIndex = 0;
  const visited = new Set();
  function assignY(nd) {
    if (visited.has(nd.id)) return nd._y ?? 0;
    visited.add(nd.id);
    if (!nd.children.length) {
      nd._y = leafIndex++;
      return nd._y;
    }
    let sumY = 0;
    for (const ch of nd.children) sumY += assignY(ch);
    nd._y = sumY / nd.children.length;
    return nd._y;
  }
  for (const r of roots) assignY(r);
  const maxLeaves = Math.max(1, leafIndex);

  let minDay = curDay;
  for (const nd of byId.values()) {
    const bd = num(nd.birth_day, 0);
    if (bd < minDay) minDay = bd;
  }
  if (curDay - minDay < 1) minDay = Math.max(0, curDay - 1);

  const padL = 48;
  const padR = 24;
  const padT = 22;
  const padB = 30;
  const plotW = Math.max(60, w - padL - padR);
  const plotH = Math.max(60, h - padT - padB);

  const xOf = (d) => padL + ((d - minDay) / Math.max(1, curDay - minDay)) * plotW;
  const yOf = (yi) => (maxLeaves === 1 ? padT + plotH * 0.5 : padT + (yi / (maxLeaves - 1)) * plotH);

  // Deduplicated time axis gridlines (no T0 T0 T0 T1 T1 T1!)
  ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const spanDays = Math.max(1, curDay - minDay);
  const useYears = spanDays >= state.daysPerYear * 2;
  const maxTicks = w < 520 ? 4 : 6;
  const ticks = useYears ? maxTicks : Math.min(maxTicks, Math.max(2, Math.round(spanDays) + 1));
  const seenLabels = new Set();

  for (let i = 0; i < ticks; i++) {
    const frac = i / Math.max(1, ticks - 1);
    const dVal = minDay + frac * (curDay - minDay);
    const lbl = useYears
      ? `J${getClimateYear(null, Math.max(1, dVal)).toFixed(1)}`
      : `T${Math.round(dVal)}`;
    if (seenLabels.has(lbl)) continue;
    seenLabels.add(lbl);

    const xx = padL + frac * plotW;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(xx, padT);
    ctx.lineTo(xx, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = "rgba(186, 200, 220, 0.88)";
    ctx.fillText(lbl, xx, padT + plotH + 8);
  }

  // MRCA vertical reference line
  const mrcaDepth = num(phylo.mrca_depth_days, 0);
  if (mrcaDepth > 0 && mrcaDepth <= curDay - minDay) {
    const mrcaDay = curDay - mrcaDepth;
    const mx = xOf(mrcaDay);
    ctx.save();
    ctx.strokeStyle = "rgba(245, 158, 11, 0.55)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(mx, padT);
    ctx.lineTo(mx, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = "#fcd34d";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(`MRCA (T${Math.round(mrcaDay)})`, Math.min(padL + plotW - 96, mx + 4), padT + 12);
    ctx.restore();
  }

  // Draw orthogonal cladogram branches & tips
  for (const nd of byId.values()) {
    const startDay = num(nd.birth_day, minDay);
    const endDay = nd.alive ? curDay : Math.max(startDay, num(nd.extinct_day, startDay));
    const x1 = xOf(startDay);
    const x2 = xOf(endDay);
    const yy = yOf(nd._y);
    const color = nd.alive ? (GUILD_COLORS[nd.guild] || "#38bdf8") : "rgba(148, 163, 184, 0.48)";

    const parent = byId.get(nd.parent);
    if (parent) {
      const py = yOf(parent._y);
      ctx.save();
      ctx.strokeStyle = nd.alive ? color : "rgba(148, 163, 184, 0.34)";
      ctx.lineWidth = nd.alive ? 1.5 : 1.0;
      if (!nd.alive) ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x1, py);
      ctx.lineTo(x1, yy);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = nd.alive ? 1.85 : 1.1;
    if (!nd.alive) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x1, yy);
    ctx.lineTo(Math.max(x1 + 2, x2), yy);
    ctx.stroke();
    ctx.restore();

    const tipX = Math.max(x1 + 2, x2);
    const isHover = state.phyloHoverNode && state.phyloHoverNode.id === nd.id;
    ctx.fillStyle = nd.alive ? color : "#64748b";
    ctx.beginPath();
    ctx.arc(tipX, yy, isHover ? 5.2 : nd.alive ? 3.0 : 2.1, 0, Math.PI * 2);
    ctx.fill();
    if (isHover) {
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    state.phyloRenderNodes.push({ ...nd, tipX, tipY: yy, startDay, endDay });
  }
}

// =========================================================================
// PANEL 5: COGNITIVE, MORPHOLOGICAL & RED QUEEN GROWTH (p50 Quantiles + 13-Trait Scatter)
// =========================================================================

function renderGrowthTab() {
  const data = state.analyticsData;
  if (!data) return;

  // 1. Cognitive Complexity Envelope (P5)
  const cogMode = dom.selectCognitiveMode?.value || "neurons_rec";
  let cogSeries = [];
  if (cogMode === "neurons_rec") {
    cogSeries = [
      { label: "Ø Aktive Neuronen (H_act)", color: "#38bdf8", get: (r) => getOeeField(r, "mean_active_neurons", 0) },
      { label: "Max H_act (Champion)", color: "#a855f7", get: (r) => getOeeField(r, "max_active_neurons", 0) },
      { label: "Ø Rekurrenz (R_act)", color: "#10b981", dashed: true, get: (r) => getOeeField(r, "mean_active_recurrent", 0) },
    ];
  } else if (cogMode === "synapses_mod") {
    cogSeries = [
      { label: "Ø Aktive Synapsen (÷20)", color: "#38bdf8", get: (r) => getOeeField(r, "mean_active_synapses", 0) / 20 },
      { label: "Spektrale Modularität Q (×100)", color: "#10b981", get: (r) => getOeeField(r, "spectral_modularity_q", 0) * 100 },
      { label: "Baldwin L2 (×20)", color: "#f59e0b", dashed: true, get: (r) => num(r.weights?.baldwin_divergence_l2, 0) * 20 },
    ];
  } else {
    cogSeries = [
      { label: "Weight-Drift ab T1", color: "#38bdf8", get: (r) => num(r.weights?.weight_drift_day1, 0) },
      { label: "Gehirn-Diversität (σ×20)", color: "#a855f7", get: (r) => num(r.weights?.brain_diversity_std, 0) * 20 },
      { label: "Sättigung (%)", color: "#f43f5e", dashed: true, get: (r) => num(r.weights?.saturation_pct, 0) },
    ];
  }
  drawMultiLineChart(dom.cognitiveGrowthCanvas, dom.cognitiveGrowthLegend, state.dailyRecords, cogSeries, { minY: 0 });

  // 2. Red Queen & Multicellularity / MET Growth (P4/P7)
  const rqMode = dom.selectRedQueenMode?.value || "red_queen";
  let rqSeries = [];
  if (rqMode === "red_queen") {
    rqSeries = [
      { label: "V_RQ Gesamt", color: "#f43f5e", get: (r) => getOeeField(r, "v_rq", 0) },
      { label: "V_RQ Flora-Toxin", color: "#10b981", get: (r) => getOeeField(r, "v_rq_flora", 0) },
      { label: "V_RQ Pathogen-MHC", color: "#a855f7", get: (r) => getOeeField(r, "v_rq_pathogen", 0) },
      { label: "Infektionsrate (0..1)", color: "#f59e0b", dashed: true, get: (r) => getOeeField(r, "infected_fraction", 0) },
    ];
  } else if (rqMode === "colony_dol") {
    rqSeries = [
      { label: "Max Koloniegröße", color: "#38bdf8", get: (r) => getOeeField(r, "max_colony_size", 1) },
      { label: "Aktive Kolonien", color: "#10b981", get: (r) => getOeeField(r, "multicell_colonies", 0) },
      { label: "MTI (×10)", color: "#f59e0b", dashed: true, get: (r) => getOeeField(r, "mti", 0) * 10 },
      { label: "DoL R² (×10)", color: "#a855f7", dashed: true, get: (r) => getOeeField(r, "dol_r2", 0) * 10 },
    ];
  } else {
    rqSeries = [
      { label: "Kultur-Ratio (CIR)", color: "#f59e0b", get: (r) => getOeeField(r, "cir", 0) },
      { label: "Symbiose-Index (SEI)", color: "#a855f7", get: (r) => getOeeField(r, "sei", 0) },
      { label: "Nischenbau-Index (NCI)", color: "#14b8a6", get: (r) => getOeeField(r, "nci", 0) },
    ];
  }
  drawMultiLineChart(dom.redQueenGrowthCanvas, dom.redQueenGrowthLegend, state.dailyRecords, rqSeries, {});

  // 3. Genetics, Guilds & Enzymes (Fix: read "p50" for Median!)
  const genMode = dom.selectGeneticsMode?.value || "all_means";
  let genSeries = [];
  if (genMode === "all_means") {
    genSeries = [
      { label: "Ø Speed", color: "#38bdf8", get: (r) => getGenTrait(r, "speed", "mean", 1) },
      { label: "Ø Sichtweite", color: "#10b981", get: (r) => getGenTrait(r, "sense", "mean", 1) },
      { label: "Ø Größe", color: "#f59e0b", get: (r) => getGenTrait(r, "size", "mean", 1) },
      { label: "Ø Grundumsatz (×15)", color: "#f43f5e", dashed: true, get: (r) => getGenTrait(r, "basal_cost", "mean", 0) * 15 },
    ];
  } else if (genMode === "trophic_guilds") {
    genSeries = [
      { label: "Herbivor", color: "#10b981", get: (r) => num(r.genetics?.guild_counts?.herbivore, 0) },
      { label: "Aasfresser", color: "#f59e0b", get: (r) => num(r.genetics?.guild_counts?.scavenger, 0) },
      { label: "Saprophyt", color: "#a855f7", get: (r) => num(r.genetics?.guild_counts?.saprophyte, 0) },
      { label: "Generalist", color: "#38bdf8", get: (r) => num(r.genetics?.guild_counts?.generalist, 0) },
    ];
  } else if (genMode === "enzymes") {
    genSeries = [
      { label: "Enzym Flora", color: "#10b981", get: (r) => getGenTrait(r, "enz_flora", "mean", 0.33) },
      { label: "Enzym Aas", color: "#f43f5e", get: (r) => getGenTrait(r, "enz_carrion", "mean", 0.33) },
      { label: "Enzym Pilz", color: "#a855f7", get: (r) => getGenTrait(r, "enz_fungus", "mean", 0.33) },
    ];
  } else if (genMode === "drives_plasticity") {
    genSeries = [
      { label: "Drive Energie", color: "#10b981", get: (r) => getGenTrait(r, "drive_energy", "mean", 0) },
      { label: "Drive Schmerz", color: "#f43f5e", get: (r) => getGenTrait(r, "drive_pain", "mean", 0) },
      { label: "Drive Sozial", color: "#38bdf8", get: (r) => getGenTrait(r, "drive_social", "mean", 0) },
      { label: "Plastizität LR (×10)", color: "#f59e0b", dashed: true, get: (r) => getGenTrait(r, "plasticity_lr", "mean", 0) * 10 },
    ];
  } else if (genMode === "baldwin_l2") {
    genSeries = [
      { label: "Baldwin L2-Divergenz", color: "#a855f7", get: (r) => num(r.weights?.baldwin_divergence_l2, 0) },
      { label: "Max Generation (÷10)", color: "#38bdf8", dashed: true, get: (r) => num(r.genetics?.generation?.max ?? r.genetics?.max_gen, 1) / 10 },
    ];
  } else {
    const lblMap = { speed: "Speed", size: "Größe", sense: "Sicht", basal_cost: "Grundumsatz" };
    const lbl = lblMap[genMode] || genMode;
    genSeries = [
      { label: `${lbl} p90`, color: "#f59e0b", dashed: true, get: (r) => getGenTrait(r, genMode, "p90", getGenTrait(r, genMode, "mean", 0)) },
      { label: `${lbl} Mean`, color: "#38bdf8", get: (r) => getGenTrait(r, genMode, "mean", 0) },
      { label: `${lbl} Median (p50)`, color: "#10b981", get: (r) => getGenTrait(r, genMode, "p50", getGenTrait(r, genMode, "mean", 0)) },
      { label: `${lbl} p10`, color: "#94a3b8", dashed: true, get: (r) => getGenTrait(r, genMode, "p10", getGenTrait(r, genMode, "mean", 0)) },
    ];
  }
  drawMultiLineChart(dom.geneticsChartCanvas, dom.geneticsChartLegend, state.dailyRecords, genSeries, {});

  // 4. Live Trait, Organ & Enzyme Scatter Plot
  drawGeneScatter(data.scatter_blobs || []);
}

function getScatterTraitVal(blob, key) {
  if (!blob) return 0;
  switch (key) {
    case "armor": return num(blob.armor ?? blob.g_armor, 0);
    case "venom": return num(blob.venom ?? blob.g_venom, 0);
    case "t_opt": return num(blob.t_opt ?? blob.g_t_opt, 20.0);
    case "insulation": return num(blob.insulation ?? blob.g_insulation, 0);
    case "detox_cap": return num(blob.detox_cap ?? blob.g_detox_cap, 0);
    case "imm_invest": return num(blob.imm_invest ?? blob.g_imm_invest, 0);
    case "colony_size": return num(blob.colony_size, 1);
    default: return num(blob[key], 0);
  }
}

function drawGeneScatter(blobs) {
  const prep = prepareCanvas(dom.geneScatterCanvas);
  if (!prep) return;
  const { ctx, w, h } = prep;

  if (dom.scatterCountBadge) {
    dom.scatterCountBadge.textContent = pluralDe(blobs.length, "Blob", "Blobs");
  }

  if (!blobs.length) {
    ctx.fillStyle = "rgba(186, 200, 220, 0.88)";
    ctx.font = "500 13px 'Inter', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Keine lebenden Blobs für Live-Scatter vorhanden.", w / 2, h / 2);
    return;
  }

  const xKey = dom.selectScatterX?.value || "speed";
  const yKey = dom.selectScatterY?.value || "size";
  const xs = blobs.map((b) => getScatterTraitVal(b, xKey));
  const ys = blobs.map((b) => getScatterTraitVal(b, yKey));

  const rawMinX = Math.min(...xs);
  const rawMaxX = Math.max(...xs);
  const rawMinY = Math.min(...ys);
  const rawMaxY = Math.max(...ys);
  const flatX = rawMaxX - rawMinX < 1e-6;
  const flatY = rawMaxY - rawMinY < 1e-6;

  let minX = rawMinX;
  let maxX = rawMaxX;
  let minY = rawMinY;
  let maxY = rawMaxY;
  if (flatX) { minX -= 0.25; maxX += 0.25; }
  if (flatY) { minY -= 0.25; maxY += 0.25; }
  const dx = (maxX - minX) * 0.08;
  const dy = (maxY - minY) * 0.08;
  minX -= dx; maxX += dx; minY -= dy; maxY += dy;

  const padL = 50;
  const padR = 16;
  const padT = 22;
  const padB = 34;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(40, h - padT - padB);
  const px = (v) => padL + ((v - minX) / (maxX - minX)) * plotW;
  const py = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

  ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
  ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    const yy = padT + f * plotH;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + plotW, yy); ctx.stroke();
    ctx.fillStyle = "rgba(186, 200, 220, 0.85)";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText((maxY - f * (maxY - minY)).toFixed(2), padL - 6, yy);

    const xx = padL + f * plotW;
    ctx.beginPath(); ctx.moveTo(xx, padT); ctx.lineTo(xx, padT + plotH); ctx.stroke();
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText((minX + f * (maxX - minX)).toFixed(2), xx, padT + plotH + 6);
  }

  // Axis captions
  ctx.fillStyle = "rgba(186, 200, 220, 0.9)";
  ctx.font = "600 11px 'Inter', system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(`Y: ${SCATTER_TRAIT_LABELS[yKey] || yKey}`, padL, padT - 5);
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(`X: ${SCATTER_TRAIT_LABELS[xKey] || xKey}`, padL + plotW, h - 2);

  for (let i = 0; i < blobs.length; i++) {
    const b = blobs[i];
    const cost = num(b.cost, 0.05);
    const col = cost < 0.055 ? "#10b981" : cost <= 0.075 ? "#f59e0b" : "#f43f5e";
    const r = Math.max(2.6, Math.min(6.5, 2.5 + num(b.children, 0) * 0.55));
    ctx.fillStyle = col;
    ctx.globalAlpha = 0.84;
    ctx.beginPath();
    ctx.arc(px(xs[i]), py(ys[i]), r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1.0;

  if (flatX || flatY) {
    const note = flatX && flatY
      ? "Beide Achsen derzeit ohne Streuung"
      : `${flatX ? (SCATTER_TRAIT_LABELS[xKey] || xKey) : (SCATTER_TRAIT_LABELS[yKey] || yKey)} derzeit ohne Streuung`;
    ctx.fillStyle = "rgba(148, 163, 184, 0.88)";
    ctx.font = "500 11px 'Inter', system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(note, padL + plotW - 4, padT + 4);
  }
}

// =========================================================================
// PANEL 6: 48x16 NAMED CORTEX, CAUSALITY, BRAIN INSPECTOR & EVENT LOG
// =========================================================================

function renderCortexTab() {
  const data = state.analyticsData;
  if (!data) return;

  renderPathwaysChart();
  renderInteractionsChart();
  syncHeatmapScrubber();
  renderCouplingHeatmap();
  renderBrainInspector(data.selected);
  renderMotorBars();
  renderCollapseCards(data.collapse_logs || []);
  renderDailyLogTable();
  renderEventLog(data.events || []);
}

function renderPathwaysChart() {
  const defs = state.staticCache.pathway_defs || [];
  const group = dom.selectPathwayGroup?.value || "all";
  let filtered = defs;
  if (group !== "all" && PATHWAY_GROUPS[group]) {
    const allow = new Set(PATHWAY_GROUPS[group]);
    filtered = defs.filter((d) => allow.has(d.id));
  }
  if (!filtered.length) {
    filtered = [
      { id: "food_nav", label: "Nahrungs-Navigation", color: "#10b981" },
      { id: "hazard_avoid", label: "Hindernis-Reflex", color: "#f59e0b" },
      { id: "kin_trophallaxis", label: "Verwandten-Trophallaxis", color: "#38bdf8" },
      { id: "predation_drive", label: "Prädations-Kopplung", color: "#f43f5e" },
    ];
  }
  const series = filtered.map((d) => ({
    label: d.label || d.id,
    color: safeCssColor(d.color, "#38bdf8"),
    get: (r) => num(r.weights?.pathways?.[d.id], 0),
  }));
  drawMultiLineChart(dom.pathwayChartCanvas, dom.pathwayChartLegend, state.dailyRecords, series, { minY: 0 });
}

function renderInteractionsChart() {
  const mode = dom.selectInteractionMode?.value || "social_conflict";
  let series = [];
  if (mode === "social_conflict") {
    series = [
      { label: "Trophallaxis", color: "#38bdf8", get: (r) => num(r.interactions?.trophallaxis_count, 0) },
      { label: "Prädations-Bisse", color: "#f43f5e", get: (r) => num(r.interactions?.predation_bites, 0) },
      { label: "Anti-Crowding Schübe", color: "#fb923c", dashed: true, get: (r) => num(r.interactions?.crowd_shoves, 0) },
    ];
  } else if (mode === "niche_engineering") {
    series = [
      { label: "Vorräte vergraben", color: "#f59e0b", get: (r) => num(r.interactions?.foods_stashed, 0) },
      { label: "Nest-Felsen gebaut", color: "#10b981", get: (r) => num(r.interactions?.nests_built, 0) },
      { label: "Felsen abgebaut (Mining)", color: "#a855f7", get: (r) => num(r.interactions?.rocks_mined, 0) },
    ];
  } else {
    // Matches dropdown label: Ernte, Ekel, Geburten (Sex/Klon) & Tode
    series = [
      { label: "Ernte (Foraging)", color: "#84cc16", get: (r) => num(r.interactions?.foraged_count, 0) },
      { label: "Ekel-Kontakte", color: "#f59e0b", get: (r) => num(r.interactions?.disgust_contacts, 0) },
      { label: "Sexuelle Geburten", color: "#10b981", get: (r) => num(r.interactions?.births_sexual ?? r.sexual_births, 0) },
      { label: "Klonale Geburten", color: "#38bdf8", get: (r) => num(r.interactions?.births_asexual ?? r.clonal_births, 0) },
      { label: "Tode gesamt", color: "#f43f5e", dashed: true, get: (r) => num(r.deaths, 0) },
      { label: "Pathogen/Thermal Tode", color: "#a855f7", dashed: true, get: (r) => num(r.interactions?.deaths_pathogen, 0) + num(r.interactions?.deaths_thermal, 0) },
    ];
  }
  drawMultiLineChart(dom.interactionsChartCanvas, dom.interactionsChartLegend, state.dailyRecords, series, { minY: 0 });
}

function syncSliderVisualVars(slider) {
  if (!slider) return;
  const min = num(slider.min, 0);
  const max = num(slider.max, 0);
  const val = num(slider.value, 0);
  if (max <= min) {
    slider.style.setProperty("--attr-min", "0");
    slider.style.setProperty("--attr-max", "1");
    slider.style.setProperty("--control-value", state.selectedCouplingKey === "latest" ? "1" : "0");
  } else {
    slider.style.setProperty("--attr-min", String(min));
    slider.style.setProperty("--attr-max", String(max));
    slider.style.setProperty("--control-value", String(val));
  }
}

function syncHeatmapScrubber() {
  if (!dom.heatmapDaySlider || !dom.heatmapDayLabel) return;
  const avail = Array.isArray(state.couplingData?.available_days)
    ? state.couplingData.available_days
    : (state.analyticsData?.coupling_snapshot_days || []);
  const maxIdx = avail.length; // index === avail.length means "Live"
  dom.heatmapDaySlider.min = "0";
  dom.heatmapDaySlider.max = String(maxIdx);

  if (state.selectedCouplingKey === "latest") {
    dom.heatmapDaySlider.value = String(maxIdx);
    const liveDay = num(state.couplingData?.day ?? state.lastKnownDay, 0);
    dom.heatmapDayLabel.textContent = liveDay > 0 ? `Live (T${Math.round(liveDay)})` : "Live";
  } else {
    const idx = avail.findIndex((d) => String(d) === String(state.selectedCouplingKey));
    dom.heatmapDaySlider.value = String(idx >= 0 ? idx : maxIdx);
    dom.heatmapDayLabel.textContent = `Tag ${state.selectedCouplingKey}`;
  }
  syncSliderVisualVars(dom.heatmapDaySlider);
}

function getEffectiveCouplingMatrices() {
  const c = state.couplingData;
  if (c && Array.isArray(c.coupling_matrix) && c.coupling_matrix.length > 0) {
    return {
      signed: c.coupling_matrix,
      abs: c.coupling_matrix_abs || c.coupling_matrix.map((row) => row.map((v) => Math.abs(v))),
      initSigned: c.initial_coupling_matrix || state.staticCache.initial_coupling_matrix,
      initAbs: c.initial_coupling_matrix_abs || state.staticCache.initial_coupling_matrix_abs,
    };
  }
  const latest = state.dailyRecords.length ? state.dailyRecords[state.dailyRecords.length - 1] : null;
  const w = latest?.weights;
  if (w && Array.isArray(w.coupling_matrix) && w.coupling_matrix.length > 0) {
    return {
      signed: w.coupling_matrix,
      abs: w.coupling_matrix_abs || w.coupling_matrix.map((row) => row.map((v) => Math.abs(v))),
      initSigned: state.staticCache.initial_coupling_matrix,
      initAbs: state.staticCache.initial_coupling_matrix_abs,
    };
  }
  return null;
}

function renderCouplingHeatmap() {
  const prep = prepareCanvas(dom.couplingHeatmapCanvas);
  if (!prep) return;
  const { ctx, w, h } = prep;

  const mats = getEffectiveCouplingMatrices();
  if (!mats || !mats.signed || !mats.signed.length) {
    state.heatmapLayout = null;
    ctx.fillStyle = "rgba(186, 200, 220, 0.88)";
    ctx.font = "500 13px 'Inter', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      "Noch keine 48×16 Jacobi-Matrix berechnet — klicke +1d für die erste Kortex-Kopplung.",
      w / 2,
      h / 2
    );
    return;
  }

  const mode = dom.selectHeatmapMode?.value || "magnitude";
  const nIn = mats.signed.length;
  const nOut = mats.signed[0]?.length || 16;
  const inLabels = state.staticCache.input_labels || DEFAULT_INPUT_LABELS;
  const outLabels = OUTPUT_SHORT;

  // Generous right & top padding so rotated "ABCD-Mod" at col 15 NEVER clips,
  // and generous left padding so 48 sensor labels stay legible.
  const padL = w < 540 ? 136 : 204;
  const padR = 58;
  const padT = 76;
  const padB = 14;
  const gridW = Math.max(80, w - padL - padR);
  const gridH = Math.max(120, h - padT - padB);
  const cellW = gridW / nOut;
  const cellH = gridH / nIn;

  let maxAbs = 0.05;
  const vals = Array.from({ length: nIn }, (_, r) => {
    const row = new Float64Array(nOut);
    for (let c = 0; c < nOut; c++) {
      let v = 0;
      if (mode === "magnitude") {
        v = num(mats.abs?.[r]?.[c], Math.abs(num(mats.signed[r]?.[c], 0)));
      } else if (mode === "signed") {
        v = num(mats.signed[r]?.[c], 0);
      } else {
        const curV = num(mats.abs?.[r]?.[c], Math.abs(num(mats.signed[r]?.[c], 0)));
        const initV = num(mats.initAbs?.[r]?.[c], Math.abs(num(mats.initSigned?.[r]?.[c], 0)));
        v = curV - initV;
      }
      row[c] = v;
      if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
    }
    return row;
  });

  for (let r = 0; r < nIn; r++) {
    const y = padT + r * cellH;
    for (let c = 0; c < nOut; c++) {
      const x = padL + c * cellW;
      const v = vals[r][c];
      const norm = Math.min(1, Math.abs(v) / maxAbs);
      if (mode === "magnitude") {
        const alpha = 0.08 + norm * 0.88;
        ctx.fillStyle = `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
      } else {
        const alpha = 0.06 + norm * 0.88;
        ctx.fillStyle = v >= 0
          ? `rgba(16, 185, 129, ${alpha.toFixed(3)})`
          : `rgba(244, 63, 94, ${alpha.toFixed(3)})`;
      }
      ctx.fillRect(x + 0.5, y + 0.5, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
    }
  }

  // Pillar 1-7 boundary divider lines (Row 32 & Col 12)
  ctx.strokeStyle = "rgba(251, 191, 36, 0.7)";
  ctx.lineWidth = 1.4;
  if (nIn > 32) {
    const ySplit = padT + 32 * cellH;
    ctx.beginPath(); ctx.moveTo(padL, ySplit); ctx.lineTo(padL + gridW, ySplit); ctx.stroke();
  }
  if (nOut > 12) {
    const xSplit = padL + 12 * cellW;
    ctx.beginPath(); ctx.moveTo(xSplit, padT); ctx.lineTo(xSplit, padT + gridH); ctx.stroke();
  }

  // Column labels (16 motors, rotated -45deg with clean headroom)
  ctx.font = "500 11px 'JetBrains Mono', ui-monospace, monospace";
  ctx.fillStyle = "rgba(226, 232, 240, 0.9)";
  for (let c = 0; c < nOut; c++) {
    const cx = padL + (c + 0.5) * cellW;
    ctx.save();
    ctx.translate(cx, padT - 7);
    ctx.rotate(-Math.PI / 4);
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(outLabels[c] || `Out ${c}`, 0, 0);
    ctx.restore();
  }

  // Row labels (48 sensors, readable width)
  const rowFontPx = Math.max(9.2, Math.min(11, cellH * 0.88));
  ctx.font = `500 ${rowFontPx.toFixed(1)}px 'JetBrains Mono', ui-monospace, monospace`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const maxChars = w < 540 ? 18 : 26;
  for (let r = 0; r < nIn; r++) {
    const cy = padT + (r + 0.5) * cellH;
    const rawLbl = inLabels[r] || `In ${r}`;
    const shortLbl = rawLbl.length > maxChars ? `${rawLbl.slice(0, maxChars - 1)}…` : rawLbl;
    ctx.fillStyle = r >= 32 ? "#7dd3fc" : "rgba(214, 224, 238, 0.88)";
    ctx.fillText(`${String(r).padStart(2, "0")} ${shortLbl}`, padL - 7, cy);
  }

  if (state.heatmapHoverCell) {
    const { r, c } = state.heatmapHoverCell;
    if (r >= 0 && r < nIn && c >= 0 && c < nOut) {
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.8;
      ctx.strokeRect(padL + c * cellW, padT + r * cellH, cellW, cellH);
    }
  }

  state.heatmapLayout = { padL, padT, cellW, cellH, nIn, nOut, vals, mats, mode, w, h };
}

function formatEpigeneticRole(rawRole) {
  if (rawRole === null || rawRole === undefined || rawRole === "") return "Solitär";
  if (EPIGENETIC_ROLE_MAP[rawRole] !== undefined) return EPIGENETIC_ROLE_MAP[rawRole];
  const lower = String(rawRole).trim().toLowerCase();
  if (EPIGENETIC_ROLE_MAP[lower] !== undefined) return EPIGENETIC_ROLE_MAP[lower];
  return String(rawRole);
}

function renderBrainInspector(selected) {
  if (!selected || !selected.blob) {
    if (dom.cockpitBrainTitle) dom.cockpitBrainTitle.textContent = "Champion / Ausgewählter Blob";
    if (dom.ckDeepLinkArena) dom.ckDeepLinkArena.hidden = true;
    if (dom.ckInspEnergyFood) dom.ckInspEnergyFood.textContent = "-";
    if (dom.ckInspActions) dom.ckInspActions.textContent = "-";
    if (dom.ckInspSignal) dom.ckInspSignal.textContent = "-";
    if (dom.ckInspGenes) dom.ckInspGenes.textContent = "-";
    const prep = prepareCanvas(dom.cockpitNnCanvas);
    if (prep) {
      prep.ctx.fillStyle = "rgba(186, 200, 220, 0.85)";
      prep.ctx.font = "500 12.5px 'Inter', system-ui, sans-serif";
      prep.ctx.textAlign = "center";
      prep.ctx.textBaseline = "middle";
      prep.ctx.fillText("Kein lebender Blob ausgewählt.", prep.w / 2, prep.h / 2);
    }
    return;
  }

  const b = selected.blob;
  const br = selected.brain || {};
  const gen = Math.round(num(b.gen ?? b.generation, 1));
  if (dom.cockpitBrainTitle) {
    dom.cockpitBrainTitle.textContent = `Blob #${b.id ?? "?"} (Gen ${gen})`;
  }
  if (dom.ckDeepLinkArena) {
    if (b.id != null) {
      dom.ckDeepLinkArena.href = `/?blob=${encodeURIComponent(b.id)}`;
      dom.ckDeepLinkArena.hidden = false;
    } else {
      dom.ckDeepLinkArena.hidden = true;
    }
  }

  const rawDims = Array.isArray(br.layer_dims) && br.layer_dims.length >= 2
    ? br.layer_dims
    : (Array.isArray(br.layer_sizes) && br.layer_sizes.length >= 2 ? br.layer_sizes : [48, 48, 48, 16]);
  const activeH = br.active_hidden_count ?? br.active_hidden ?? b.active_hidden_count ?? b.active_hidden;
  const modQ = br.modularity_q ?? b.modularity_q;

  if (dom.cockpitBrainParamBadge) {
    const archTxt = rawDims.join(" → ");
    dom.cockpitBrainParamBadge.textContent = activeH != null
      ? `${archTxt} (H_act=${Math.round(num(activeH, 0))}${modQ != null ? `, Q=${num(modQ, 0).toFixed(2)}` : ""})`
      : archTxt;
  }

  if (dom.ckInspEnergyFood) {
    const eVal = num(b.energy, 0).toFixed(0);
    const mVal = b.mineral != null
      ? `${num(b.mineral, 0).toFixed(2)} M`
      : `${num(b.food_today ?? selected.food_eaten_lifetime, 0).toFixed(1)} F`;
    dom.ckInspEnergyFood.textContent = `${eVal} E / ${mVal}`;
  }
  if (dom.ckInspActions) {
    const tCnt = Math.round(num(b.trophallaxis ?? b.trophallaxis_count, 0));
    const bCnt = Math.round(num(b.bites ?? b.bites_won, 0));
    const nCnt = Math.round(num(b.nests ?? b.nests_built, 0));
    const mCnt = Math.round(num(b.mined ?? b.rocks_mined, 0));
    dom.ckInspActions.textContent = `${tCnt} / ${bCnt} / ${nCnt} / ${mCnt}`;
  }
  if (dom.ckInspSignal) {
    const stageNames = ["Juv", "Adult", "Elder"];
    const inTorpor = Boolean(b.is_torpor ?? b.in_torpor);
    const stg = inTorpor ? "Torpor" : (stageNames[Math.round(num(b.life_stage, 1))] || "Adult");
    const colSz = Math.max(1, Math.round(num(selected.colony_size ?? b.colony_size, 1)));
    const roleLabel = formatEpigeneticRole(selected.epigenetic_role ?? b.epigenetic_role);
    const ageDays = Math.round(num(b.age_days, 0));
    dom.ckInspSignal.textContent = colSz > 1
      ? `${stg} · Kol.${colSz} (${roleLabel}) · ${ageDays}d`
      : `${stg} · ${roleLabel} · ${ageDays}d`;
  }
  if (dom.ckInspGenes) {
    const g = b.genes || b;
    dom.ckInspGenes.textContent = `${fmtFloat(g.speed, 2)} / ${fmtFloat(g.sense, 2)} / ${fmtFloat(g.size, 2)}`;
  }

  drawNeuralNetCanvas(br, rawDims);
}

function drawNeuralNetCanvas(brain, resolvedDims = null) {
  const prep = prepareCanvas(dom.cockpitNnCanvas);
  if (!prep) return;
  const { ctx, w, h } = prep;

  const sizes = Array.isArray(resolvedDims) && resolvedDims.length >= 2
    ? resolvedDims
    : Array.isArray(brain?.layer_dims) && brain.layer_dims.length >= 2
    ? brain.layer_dims
    : Array.isArray(brain?.layer_sizes) && brain.layer_sizes.length >= 2
    ? brain.layer_sizes
    : [48, 48, 48, 16];
  const weights = Array.isArray(brain?.weights) ? brain.weights : [];
  const acts = Array.isArray(brain?.activations) ? brain.activations : [];

  const nLayers = sizes.length;
  const padX = 32;
  const padY = 22;
  const usableW = Math.max(80, w - padX * 2);
  const usableH = Math.max(80, h - padY * 2);

  const MAX_VIS = 16;
  const layerCoords = [];
  for (let l = 0; l < nLayers; l++) {
    const totalN = Math.max(1, Math.round(num(sizes[l], 1)));
    const visN = Math.min(totalN, MAX_VIS);
    const step = totalN / visN;
    const x = padX + (l / Math.max(1, nLayers - 1)) * usableW;
    const nodes = [];
    for (let k = 0; k < visN; k++) {
      const realIdx = Math.min(totalN - 1, Math.floor(k * step));
      const y = visN === 1 ? padY + usableH * 0.5 : padY + (k / (visN - 1)) * usableH;
      const aArr = Array.isArray(acts[l]) ? acts[l] : null;
      const aVal = aArr && realIdx < aArr.length ? num(aArr[realIdx], 0) : 0;
      nodes.push({ x, y, realIdx, aVal });
    }
    layerCoords.push({ totalN, nodes });
  }

  // Draw strongest synapses with safe matrix bounds
  for (let l = 0; l < nLayers - 1; l++) {
    const mat = weights[l];
    const src = layerCoords[l].nodes;
    const dst = layerCoords[l + 1].nodes;
    if (!Array.isArray(mat) || !mat.length) continue;
    for (const s of src) {
      if (s.realIdx >= mat.length) continue;
      const row = mat[s.realIdx];
      if (!Array.isArray(row) || !row.length) continue;
      for (const d of dst) {
        if (d.realIdx >= row.length) continue;
        const wVal = num(row[d.realIdx], 0);
        const mag = Math.abs(wVal);
        if (mag < 0.25) continue;
        const alpha = Math.min(0.65, mag * 0.28);
        ctx.strokeStyle = wVal >= 0
          ? `rgba(16, 185, 129, ${alpha.toFixed(3)})`
          : `rgba(244, 63, 94, ${alpha.toFixed(3)})`;
        ctx.lineWidth = Math.min(1.8, 0.5 + mag * 0.4);
        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(d.x, d.y);
        ctx.stroke();
      }
    }
  }

  // Draw nodes + layer labels
  ctx.font = "500 10.5px 'JetBrains Mono', ui-monospace, monospace";
  ctx.textAlign = "center";
  for (let l = 0; l < nLayers; l++) {
    const lc = layerCoords[l];
    for (const nd of lc.nodes) {
      const glow = Math.min(1, Math.abs(nd.aVal));
      ctx.fillStyle = nd.aVal >= 0
        ? `rgba(56, 189, 248, ${(0.28 + glow * 0.72).toFixed(2)})`
        : `rgba(244, 63, 94, ${(0.28 + glow * 0.72).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(nd.x, nd.y, l === 0 || l === nLayers - 1 ? 4.2 : 3.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    const lx = lc.nodes[0]?.x ?? padX;
    ctx.fillStyle = "rgba(186, 200, 220, 0.9)";
    ctx.textBaseline = "bottom";
    const tag = l === 0 ? `In (${lc.totalN})` : l === nLayers - 1 ? `Out (${lc.totalN})` : `H${l} (${lc.totalN})`;
    ctx.fillText(tag, lx, padY - 5);
  }
}

function renderMotorBars() {
  if (!dom.motorProfileContainer) return;
  const latest = state.dailyRecords.length ? state.dailyRecords[state.dailyRecords.length - 1] : null;
  const act = latest?.actions;
  const absArr = Array.isArray(act?.mean_abs) ? act.mean_abs : null;
  const pctArr = Array.isArray(act?.active_pct) ? act.active_pct : null;

  if (!absArr || !absArr.length) {
    setHtmlIfChanged(
      dom.motorProfileContainer,
      `<div class="empty-state-box">Noch keine Tagesstatistik für die 16 Motor-Outputs vorhanden.</div>`
    );
    return;
  }

  const count = Math.min(16, absArr.length);
  const html = [];
  for (let i = 0; i < count; i++) {
    const lbl = OUTPUT_SHORT[i] || `Out ${i}`;
    const mag = Math.max(0, Math.min(1, num(absArr[i], 0)));
    const pct = pctArr ? num(pctArr[i], mag * 100) : mag * 100;
    const color = i >= 12 ? "#a855f7" : i >= 3 && i <= 9 ? "#10b981" : "#38bdf8";
    html.push(`
      <div class="motor-bar-card">
        <div class="motor-bar-top">
          <span>${String(i).padStart(2, "0")} ${escapeHtml(lbl)}</span>
          <strong>${mag.toFixed(2)} (${pct.toFixed(0)}%)</strong>
        </div>
        <div class="motor-bar-track">
          <div class="motor-bar-fill" style="width: ${(mag * 100).toFixed(1)}%; background: ${color};"></div>
        </div>
      </div>
    `);
  }
  setHtmlIfChanged(dom.motorProfileContainer, html.join(""));
}

function renderCollapseCards(collapses) {
  if (dom.collapseCountBadge) {
    dom.collapseCountBadge.textContent = pluralDe(collapses.length, "Kollaps", "Kollapse");
  }
  if (!dom.collapseCardsContainer) return;
  let html;
  if (!collapses.length) {
    html = `<div class="empty-state-box">Noch kein Populations-Kollaps oder Aussterben aufgetreten.</div>`;
  } else {
    html = collapses
      .slice(-20)
      .reverse()
      .map((c) => {
        const causes = Array.isArray(c.causes) ? c.causes.map((x) => escapeHtml(x)).join(" · ") : "";
        return `
          <div class="collapse-card">
            <div class="collapse-card-top">
              <strong>Kollaps #${Math.round(num(c.id, 0))} — Tag ${Math.round(num(c.day, 0))} (${escapeHtml(c.season_label || c.season_id || "")})</strong>
              <span class="obs-pill obs-pill--danger">-${fmtFloat(c.drop_pct, 1)}% (${Math.round(num(c.peak_population, 0))} → ${Math.round(num(c.post_population, 0))})</span>
            </div>
            <div class="collapse-card-meta">${causes}</div>
            <div class="collapse-card-foot">
              <div class="collapse-card-meta">
                Boden-Sätt.: ${(num(c.mean_soil_saturation, 0) * 100).toFixed(0)}% · Klima: ${fmtFloat(c.climate_multiplier, 2)}× ·
                Tode: ${Math.round(num(c.deaths_total, 0))} · System-E: ${fmtCompact(num(c.system_energy, 0))}
              </div>
              <a class="hud-btn hud-btn-sm" href="/">In Arena prüfen ↗</a>
            </div>
          </div>
        `;
      })
      .join("");
  }
  setHtmlIfChanged(dom.collapseCardsContainer, html);
}

function renderDailyLogTable() {
  if (!dom.dailyLogTableBody) return;
  const windowed = filterByWindow(state.dailyRecords);
  if (dom.dailyLogCountBadge) {
    dom.dailyLogCountBadge.textContent = `${pluralDe(windowed.length, "Eintrag", "Einträge")} (${state.resolution})`;
  }
  let html;
  if (!windowed.length) {
    html = `
      <tr>
        <td colspan="9" class="table-empty-cell">
          Noch keine abgeschlossenen Tage — klicke auf +1d oder +10d.
        </td>
      </tr>
    `;
  } else {
    const rows = windowed.slice(-60).reverse();
    html = rows
      .map((r) => {
        const ep = getClimateEpochLabel(r.climate, r.season_label || r.season_id || "-");
        const nov = getOeeField(r, "novelty_rel", 0).toFixed(3);
        const niches = Math.round(getOeeField(r, "niches", 0));
        const shannon = getOeeField(r, "shannon", 0).toFixed(2);
        const soilPct = (num(r.ecology?.mean_soil_saturation, 0) * 100).toFixed(0);
        const drift = num(r.weights?.weight_drift_day1, 0).toFixed(2);
        return `
          <tr>
            <th scope="row" data-label="Tag">T${Math.round(num(r.day, 0))}</th>
            <td data-label="Epoche / Saison">${escapeHtml(ep)}</td>
            <td data-label="Pop">${Math.round(num(r.population, 0))}</td>
            <td data-label="OEE Neuheit">${nov}</td>
            <td data-label="Nischen / H">${niches} / ${shannon}</td>
            <td data-label="Geb. / Tode">${Math.round(num(r.births, 0))} / ${Math.round(num(r.deaths, 0))}</td>
            <td data-label="Teilen / Bisse">${Math.round(num(r.interactions?.trophallaxis_count, 0))} / ${Math.round(num(r.interactions?.predation_bites, 0))}</td>
            <td data-label="Boden-Sätt.">${soilPct}%</td>
            <td data-label="Weight-Drift">${drift}</td>
          </tr>
        `;
      })
      .join("");
  }
  setHtmlIfChanged(dom.dailyLogTableBody, html);
}

function classifyEventCategory(kindRaw) {
  const k = String(kindRaw || "system").toLowerCase();
  if (k === "collapse" || k === "extinction" || k === "mass_extinction") {
    return "collapse";
  }
  if (
    k === "disturbance" ||
    k === "climate" ||
    k === "climate_epoch" ||
    k === "volcanic_shock" ||
    k === "pandemic_wave" ||
    k === "world"
  ) {
    return "disturbance";
  }
  if (k === "met" || k === "met_milestone" || k === "speciation_burst" || k === "hgt_event") {
    return "met";
  }
  return "system";
}

function renderEventLog(events) {
  if (!dom.cockpitEventLogContainer) return;
  const search = (dom.eventSearchInput?.value || "").trim().toLowerCase();
  const cat = dom.eventCategoryFilter?.value || "all";

  const filtered = events.filter((ev) => {
    if (cat !== "all" && classifyEventCategory(ev.kind) !== cat) return false;
    if (search) {
      const hay = `${ev.kind || ""} ${ev.message || ""} tag ${ev.day || ""}`.toLowerCase();
      if (!hay.includes(search)) return false;
    }
    return true;
  });

  if (dom.eventCountBadge) {
    const suffix = events.length === 1 ? "Ereignis" : "Ereignisse";
    dom.eventCountBadge.textContent = filtered.length === events.length
      ? pluralDe(events.length, "Ereignis", "Ereignisse")
      : `${filtered.length} / ${events.length} ${suffix}`;
  }

  if (!filtered.length) {
    if (events.length > 0 && (search || cat !== "all")) {
      const html = `
        <div class="empty-state-rich">
          <span>Keine Ereignisse für den aktiven Filter gefunden (${pluralDe(events.length, "Ereignis", "Ereignisse")} vorhanden).</span>
          <button type="button" class="hud-btn hud-btn-sm" id="btnResetEventFilter">Filter zurücksetzen</button>
        </div>
      `;
      if (setHtmlIfChanged(dom.cockpitEventLogContainer, html)) {
        const btn = $("btnResetEventFilter");
        if (btn) {
          btn.addEventListener("click", () => {
            if (dom.eventSearchInput) dom.eventSearchInput.value = "";
            if (dom.eventCategoryFilter) dom.eventCategoryFilter.value = "all";
            renderEventLog(state.analyticsData?.events || []);
          });
        }
      }
    } else {
      setHtmlIfChanged(
        dom.cockpitEventLogContainer,
        `<div class="empty-state-box">Noch keine Ereignisse im Logbuch aufgezeichnet.</div>`
      );
    }
    return;
  }

  const html = filtered
    .slice(-120)
    .reverse()
    .map((ev) => {
      const sev = safeSeverity(ev.severity);
      const pillCls = sev === "danger"
        ? "obs-pill--danger"
        : sev === "warn"
        ? "obs-pill--warn"
        : sev === "ok"
        ? "obs-pill--ok"
        : "obs-pill--sky";
      return `
        <div class="event-log-row sev-${sev}">
          <div class="event-log-meta">
            <span class="obs-pill ${pillCls}">${escapeHtml(ev.kind || "system")}</span>
            <span class="badge-dim">Tag ${Math.round(num(ev.day, 0))} · Tick ${Math.round(num(ev.tick, 0))}</span>
          </div>
          <div class="event-log-msg">${escapeHtml(ev.message || "")}</div>
        </div>
      `;
    })
    .join("");
  setHtmlIfChanged(dom.cockpitEventLogContainer, html);
}

// =========================================================================
// Server-Side Exports (Fetch + Blob Download, with Graceful CSV Fallback)
// =========================================================================

function snapshotToVerificationRow(snap) {
  const oee = snap.oee || {};
  const th = snap.thermodynamics || {};
  const ec = snap.ecology || {};
  const ix = snap.interactions || {};
  const g = snap.genetics || {};
  const w = snap.weights || {};
  const gc = g.guild_counts || {};
  const guildEntropy = !oee.skipped && oee.guild_entropy != null ? oee.guild_entropy : num(g.guild_entropy, 0);
  const birthsSex = ix.births_sexual ?? snap.sexual_births ?? 0;
  const birthsAsex = ix.births_asexual ?? snap.clonal_births ?? 0;

  return [
    num(snap.day, 0),
    snap.season_id || "",
    num(snap.population, 0),
    num(snap.births, 0),
    num(snap.deaths, 0),
    num(oee.novelty_rel, 0),
    num(oee.niches, 0),
    num(oee.shannon, 0),
    num(oee.new_components, 0),
    num(oee.null_new_components, 0),
    num(th.system_energy, 0),
    num(th.soil_energy, 0),
    num(th.biomass_energy, 0),
    num(th.drift_error, 0),
    num(ec.mean_soil_saturation, 0),
    num(ec.climate_multiplier, 1),
    num(ix.trophallaxis_count, 0),
    num(ix.predation_bites, 0),
    num(ix.foods_stashed, 0),
    num(ix.nests_built, 0),
    num(ix.rocks_mined, 0),
    num(ix.crowd_shoves, 0),
    getGenTrait(snap, "speed", "mean", 1),
    getGenTrait(snap, "sense", "mean", 1),
    getGenTrait(snap, "size", "mean", 1),
    getGenTrait(snap, "basal_cost", "mean", 0),
    num(w.weight_drift_day1, 0),
    num(w.brain_diversity_std, 0),
    num(w.baldwin_divergence_l2, 0),
    num(guildEntropy, 0),
    num(gc.herbivore, 0),
    num(gc.scavenger, 0),
    num(gc.saprophyte, 0),
    num(gc.generalist, 0),
    getGenTrait(snap, "enz_flora", "mean", 0),
    getGenTrait(snap, "enz_flora", "std", 0),
    getGenTrait(snap, "enz_carrion", "mean", 0),
    getGenTrait(snap, "enz_carrion", "std", 0),
    getGenTrait(snap, "enz_fungus", "mean", 0),
    getGenTrait(snap, "enz_fungus", "std", 0),
    getGenTrait(snap, "size", "std", 0),
    num(birthsSex, 0),
    num(birthsAsex, 0),
  ];
}

function snapshotToCenturyRow(snap) {
  const base = snapshotToVerificationRow(snap);
  const oee = snap.oee || {};
  const th = snap.thermodynamics || {};
  const mi = snap.minerals || {};
  const cl = snap.climate || {};
  return [
    ...base,
    num(mi.system_mineral, 0),
    num(mi.mineral_drift, 0),
    num(th.soil_chem_toxin_energy, 0),
    num(th.seed_bank_energy, 0),
    num(th.pathogens_energy, 0),
    num(th.vascular_dissipation_energy, 0),
    getClimateEpochId(cl, snap.season_id || "") || "",
    getClimateYear(cl, snap.day),
    getClimateTemp(cl),
    num(cl.ice_fraction, 0),
    getClimateVolcanicTau(cl),
    num(oee.bedau_class, 1),
    num(oee.total_unique_components, 0),
    num(oee.modes_change, 0),
    num(oee.modes_novelty, 0),
    num(oee.modes_complexity, 0),
    num(oee.modes_ecology, 0),
    num(oee.spectral_modularity_q, 0),
    num(oee.mrca_depth_days, 0),
    num(oee.mrca_depth_gens, 0),
    num(oee.phylo_richness, 0),
    num(oee.mean_patristic_dist, 0),
    num(oee.speciation_rate, 0),
    num(oee.extinction_rate, 0),
    num(oee.mean_active_neurons, 0),
    num(oee.max_active_neurons, 0),
    num(oee.mean_active_synapses, 0),
    num(oee.mean_active_recurrent, 0),
    num(oee.mti, 0),
    num(oee.dol_r2, 0),
    num(oee.sei, 0),
    num(oee.cir, 0),
    num(oee.v_rq, 0),
    num(oee.nci, 0),
    num(oee.infected_fraction, 0),
    num(oee.multicell_colonies, 0),
    num(oee.max_colony_size, 1),
  ];
}

function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2500);
}

function parseFilenameFromHeader(disposition, fallback) {
  if (!disposition) return fallback;
  const match = /filename\*?=(?:UTF-8''|")?([^";\r\n]+)"?/i.exec(disposition);
  if (match && match[1]) {
    try {
      return decodeURIComponent(match[1].trim());
    } catch (err) {
      console.warn("[Observatory] Filename decode fallback:", err);
      return match[1].trim();
    }
  }
  return fallback;
}

async function downloadServerExport(url, fallbackName, { fallbackCsv = null } = {}) {
  if (state.isExporting) return;
  state.isExporting = true;
  if (dom.anBtnExportMenu) dom.anBtnExportMenu.classList.add("is-busy");
  try {
    const res = await fetch(url);
    if ((res.status === 404 || res.status === 501) && typeof fallbackCsv === "function") {
      const { columns, rows } = fallbackCsv();
      const lines = [columns.join(","), ...rows.map((r) => r.map(csvEscape).join(","))];
      triggerBlobDownload(new Blob([`${lines.join("\n")}\n`], { type: "text/csv;charset=utf-8;" }), fallbackName);
      showToast(`Export lokal erstellt (${fallbackName})`, { variant: "info" });
      return;
    }
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const blob = await res.blob();
    const fname = parseFilenameFromHeader(res.headers.get("Content-Disposition"), fallbackName);
    triggerBlobDownload(blob, fname);
    showToast(`Export heruntergeladen: ${fname}`, { variant: "ok", durationMs: 3200 });
  } catch (err) {
    console.warn("[Observatory] Export failed:", url, err);
    showToast(`Export fehlgeschlagen: ${err?.message || "Serverfehler"}`, { variant: "danger" });
  } finally {
    if (dom.anBtnExportMenu) dom.anBtnExportMenu.classList.remove("is-busy");
    state.isExporting = false;
  }
}

// =========================================================================
// Checkpoints & Saved Runs Dialog (/api/checkpoints)
// =========================================================================

async function loadCheckpointsList() {
  if (!dom.ckptListContainer) return;
  dom.ckptListContainer.innerHTML = `
    <div class="ckpt-item">
      <div class="ckpt-item-info"><span class="obs-skeleton">checkpoint_beispiel_tag_120</span></div>
    </div>
    <div class="ckpt-item">
      <div class="ckpt-item-info"><span class="obs-skeleton">run_jahr_5_eiszeit</span></div>
    </div>
  `;

  try {
    const res = await fetch("/api/checkpoints");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const payload = await res.json();
    const items = Array.isArray(payload.checkpoints)
      ? payload.checkpoints
      : Array.isArray(payload.items)
      ? payload.items
      : [];
    state.checkpointsLoadedOnce = true;

    if (!items.length) {
      dom.ckptListContainer.innerHTML =
        `<div class="empty-state-box">Noch keine Checkpoints oder Läufe gespeichert. Speichere oben den aktuellen Zustand!</div>`;
      return;
    }

    dom.ckptListContainer.innerHTML = items
      .map((item) => {
        const id = String(item.id ?? item.name ?? "");
        const name = String(item.name || id || "Unbenannt");
        const source = String(item.source || "checkpoint").toLowerCase();
        const isCheckpoint = source === "checkpoint";
        const dayTxt = item.day != null ? `Tag ${Math.round(num(item.day, 0))}` : "";
        const sizeTxt = item.size_bytes != null ? fmtBytes(item.size_bytes) : "";
        const mtimeTxt = fmtTimestamp(item.mtime);
        const metaParts = [dayTxt, sizeTxt, mtimeTxt].filter(Boolean).join(" · ");
        return `
          <div class="ckpt-item" data-ckpt-id="${escapeHtml(id)}">
            <div class="ckpt-item-info">
              <div class="ckpt-item-name">
                <span>${escapeHtml(name)}</span>
                <span class="obs-pill ${isCheckpoint ? "obs-pill--sky" : "obs-pill--violet"}">${isCheckpoint ? "Checkpoint" : "Run"}</span>
              </div>
              <div class="ckpt-item-meta">${escapeHtml(metaParts || id)}</div>
            </div>
            <div class="ckpt-item-actions">
              <button type="button" class="hud-btn hud-btn-sm hud-btn-primary" data-ckpt-action="load" data-ckpt-id="${escapeHtml(id)}" data-ckpt-name="${escapeHtml(name)}">Laden</button>
              ${isCheckpoint ? `<button type="button" class="hud-btn hud-btn-sm" data-ckpt-action="delete" data-ckpt-id="${escapeHtml(id)}" data-ckpt-name="${escapeHtml(name)}">Löschen</button>` : ""}
            </div>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    console.warn("[Observatory] /api/checkpoints load failed:", err);
    dom.ckptListContainer.innerHTML = `
      <div class="empty-state-rich">
        <span>Checkpoints konnten nicht geladen werden (${escapeHtml(err?.message || "Fehler")}).</span>
        <button type="button" class="hud-btn hud-btn-sm" id="btnRetryCkpts">Erneut versuchen</button>
      </div>
    `;
    const retry = $("btnRetryCkpts");
    if (retry) retry.addEventListener("click", () => loadCheckpointsList());
  }
}

async function handleSaveCheckpoint(e) {
  e.preventDefault();
  const rawName = (dom.ckptNameInput?.value || "").trim();
  setButtonBusy(dom.btnSaveCheckpoint, true, "Speichere…");
  try {
    const res = await fetch("/api/checkpoints/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(rawName ? { name: rawName } : {}),
    });
    const json = await res.json().catch(() => null);
    if (!res.ok || (json && json.ok === false)) {
      throw new Error(json?.error || `HTTP ${res.status}`);
    }
    if (dom.ckptNameInput) dom.ckptNameInput.value = "";
    const savedName = json?.name || json?.id || rawName || "Checkpoint";
    showToast(`Checkpoint gespeichert: ${savedName}`, { variant: "ok" });
    await loadCheckpointsList();
  } catch (err) {
    console.warn("[Observatory] Save checkpoint failed:", err);
    showToast(`Speichern fehlgeschlagen: ${err?.message || "Fehler"}`, { variant: "danger" });
  } finally {
    setButtonBusy(dom.btnSaveCheckpoint, false);
  }
}

async function handleLoadCheckpoint(id, name, btn) {
  setButtonBusy(btn, true, "Lade…");
  try {
    const res = await fetch("/api/checkpoints/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id }),
    });
    const json = await res.json().catch(() => null);
    if (!res.ok || (json && json.ok === false)) {
      throw new Error(json?.error || `HTTP ${res.status}`);
    }
    resetSessionState(null);
    if (dom.checkpointsDialog?.open) dom.checkpointsDialog.close();
    await fetchAnalytics({ force: true, includeStatic: true });
    await ensureLazyTabData(state.activeTab, true);
    showToast(`Lauf geladen: ${name}`, { variant: "ok" });
  } catch (err) {
    console.warn("[Observatory] Load checkpoint failed:", err);
    showToast(`Laden fehlgeschlagen: ${err?.message || "Fehler"}`, { variant: "danger" });
  } finally {
    setButtonBusy(btn, false);
  }
}

async function handleDeleteCheckpoint(id, name, btn) {
  // Two-click confirmation inside the dialog without blocking window.confirm()
  if (state.pendingDeleteId !== id) {
    state.pendingDeleteId = id;
    clearTimeout(state.pendingDeleteTimer);
    btn.textContent = "Wirklich?";
    btn.classList.add("hud-btn-primary");
    state.pendingDeleteTimer = setTimeout(() => {
      if (state.pendingDeleteId === id) {
        state.pendingDeleteId = null;
        btn.textContent = "Löschen";
        btn.classList.remove("hud-btn-primary");
      }
    }, 3500);
    return;
  }

  clearTimeout(state.pendingDeleteTimer);
  state.pendingDeleteId = null;
  setButtonBusy(btn, true, "Lösche…");
  try {
    const delTarget = encodeURIComponent(name || id);
    const res = await fetch(`/api/checkpoints/${delTarget}`, { method: "DELETE" });
    const json = await res.json().catch(() => null);
    if (!res.ok || (json && json.ok === false)) {
      throw new Error(json?.error || `HTTP ${res.status}`);
    }
    showToast(`Checkpoint gelöscht: ${name}`, { variant: "info" });
    await loadCheckpointsList();
  } catch (err) {
    console.warn("[Observatory] Delete checkpoint failed:", err);
    showToast(`Löschen fehlgeschlagen: ${err?.message || "Fehler"}`, { variant: "danger" });
    setButtonBusy(btn, false);
  }
}

// =========================================================================
// Cross-Browser Helpers: Firefox Anchor-Positioning & Tab Scroll-Fade Fallback
// =========================================================================

function positionPopoverNearTrigger(popoverEl, triggerEl) {
  if (!popoverEl || !triggerEl) return;
  if (typeof CSS !== "undefined" && CSS.supports && CSS.supports("position-area", "block-end")) {
    return;
  }
  const margin = 8;
  const tRect = triggerEl.getBoundingClientRect();
  const pRect = popoverEl.getBoundingClientRect();
  const popW = pRect.width || 220;
  const popH = pRect.height || 140;

  let left = tRect.right - popW;
  if (left < margin) left = Math.max(margin, tRect.left);
  if (left + popW > window.innerWidth - margin) {
    left = Math.max(margin, window.innerWidth - popW - margin);
  }

  let top = tRect.bottom + 6;
  if (top + popH > window.innerHeight - margin && tRect.top - popH - 6 >= margin) {
    top = tRect.top - popH - 6;
  }

  popoverEl.style.left = `${Math.round(left)}px`;
  popoverEl.style.top = `${Math.round(top)}px`;
}

function initTabsScrollFadeFallback() {
  const shell = dom.cockpitTabsShell;
  const list = shell?.querySelector(".cockpit-tabs");
  if (!shell || !list) return;
  if (typeof CSS !== "undefined" && CSS.supports && CSS.supports("animation-timeline", "scroll(self inline)")) {
    return;
  }
  const update = () => {
    const maxScroll = list.scrollWidth - list.clientWidth;
    shell.classList.toggle("more-start", list.scrollLeft > 4);
    shell.classList.toggle("more-end", maxScroll > 4 && list.scrollLeft < maxScroll - 4);
  };
  list.addEventListener("scroll", update, { passive: true });
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(update);
    ro.observe(list);
  }
  window.addEventListener("resize", update, { passive: true });
  requestAnimationFrame(update);
}

// =========================================================================
// Tab Controller (hidden="until-found" + beforematch)
// =========================================================================

function renderActiveTab() {
  if (!state.analyticsData) return;
  switch (state.activeTab) {
    case "tab-conservation": renderConservationTab(); break;
    case "tab-climate": renderClimateTab(); break;
    case "tab-oee": renderOeeTab(); break;
    case "tab-phylogeny": renderPhylogenyTab(); break;
    case "tab-growth": renderGrowthTab(); break;
    case "tab-cortex": renderCortexTab(); break;
    default: renderConservationTab(); break;
  }
}

function selectTab(tabId, { focus = false, scroll = true } = {}) {
  const tabs = Array.from(document.querySelectorAll(".cockpit-tab-btn"));
  const panels = Array.from(document.querySelectorAll(".cockpit-tab-panel"));
  const targetBtn = tabs.find((b) => b.dataset.tab === tabId);
  const targetPanel = $(tabId);
  if (!targetBtn || !targetPanel) return;

  state.activeTab = tabId;

  for (const btn of tabs) {
    const isSel = btn === targetBtn;
    btn.setAttribute("aria-selected", isSel ? "true" : "false");
    btn.setAttribute("tabindex", isSel ? "0" : "-1");
  }

  for (const panel of panels) {
    if (panel === targetPanel) {
      panel.removeAttribute("hidden");
      panel.setAttribute("tabindex", "0");
    } else {
      panel.setAttribute("hidden", "until-found");
      panel.removeAttribute("tabindex");
    }
  }

  if (focus) targetBtn.focus({ preventScroll: true });
  if (scroll) {
    try {
      targetBtn.scrollIntoView({ block: "nearest", inline: "nearest", container: "nearest" });
    } catch (_err) {
      targetBtn.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }

  requestAnimationFrame(() => {
    renderActiveTab();
    ensureLazyTabData(tabId);
  });
}

function setActiveWindow(windowKey) {
  state.activeWindow = windowKey;
  state.climateFetchedKey = "";
  const winBtns = Array.from(document.querySelectorAll(".zoom-win-btn"));
  for (const b of winBtns) {
    b.setAttribute("aria-pressed", (b.dataset.window || "all") === windowKey ? "true" : "false");
  }
  fetchAnalytics({ force: true });
  if (state.activeTab === "tab-climate") {
    ensureLazyTabData("tab-climate", true);
  }
}

// =========================================================================
// Event Wiring & Coordinate-Scaled Canvas Hover Readouts
// =========================================================================

function wireDialogLightDismiss(dialogEl, closeBtn) {
  if (!dialogEl) return;
  if (closeBtn) {
    closeBtn.addEventListener("click", () => dialogEl.close());
  }
  dialogEl.addEventListener("click", (e) => {
    if (e.target === dialogEl) dialogEl.close();
  });
}

function bindEvents() {
  // 1. 6-Tab Bar Click & Keyboard (ArrowLeft/ArrowRight/Home/End)
  const tabList = document.querySelector(".cockpit-tabs[role='tablist']");
  const tabBtns = Array.from(document.querySelectorAll(".cockpit-tab-btn"));
  for (const btn of tabBtns) {
    btn.addEventListener("click", () => selectTab(btn.dataset.tab, { focus: false, scroll: true }));
  }
  if (tabList) {
    tabList.addEventListener("keydown", (e) => {
      const idx = tabBtns.indexOf(document.activeElement);
      if (idx < 0) return;
      let next = -1;
      if (e.key === "ArrowRight") next = (idx + 1) % tabBtns.length;
      else if (e.key === "ArrowLeft") next = (idx - 1 + tabBtns.length) % tabBtns.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabBtns.length - 1;
      if (next >= 0) {
        e.preventDefault();
        selectTab(tabBtns[next].dataset.tab, { focus: true, scroll: true });
      }
    });
  }

  document.querySelectorAll(".cockpit-tab-panel").forEach((panel) => {
    panel.addEventListener("beforematch", () => {
      if (state.activeTab !== panel.id) {
        selectTab(panel.id, { focus: false, scroll: true });
      }
    });
  });

  // 2. Global Century Time-Window Selector & Resolution Switch
  document.querySelectorAll(".zoom-win-btn").forEach((btn) => {
    btn.addEventListener("click", () => setActiveWindow(btn.dataset.window || "all"));
  });
  if (dom.btnSwitchDailyWindow) {
    dom.btnSwitchDailyWindow.addEventListener("click", () => setActiveWindow("1y"));
  }

  // 3. Connection pill click -> manual reconnect
  if (dom.anConnBadge) {
    dom.anConnBadge.addEventListener("click", () => {
      connectLiteWebSocket({ manual: true });
      fetchAnalytics({ force: true });
    });
  }

  // 4. Transport Controls
  if (dom.anBtnPlayPause) {
    dom.anBtnPlayPause.addEventListener("click", () => {
      sendCommand({ cmd: state.running ? "pause" : "resume" });
    });
  }
  if (dom.anBtnStepDay) dom.anBtnStepDay.addEventListener("click", () => triggerStep(1, dom.anBtnStepDay));
  if (dom.anBtnStep10Days) dom.anBtnStep10Days.addEventListener("click", () => triggerStep(10, dom.anBtnStep10Days));
  if (dom.anQuickStepBtn) dom.anQuickStepBtn.addEventListener("click", () => triggerStep(1, dom.anQuickStepBtn));

  // Speed popover (with Firefox anchor positioning fallback)
  if (dom.anSpeedPopover) {
    dom.anSpeedPopover.addEventListener("toggle", (e) => {
      const open = e.newState === "open";
      if (dom.anBtnSpeedMenu) dom.anBtnSpeedMenu.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) positionPopoverNearTrigger(dom.anSpeedPopover, dom.anBtnSpeedMenu);
    });
    dom.anSpeedPopover.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sp = Number(btn.dataset.speed || 1);
        const prev = state.speed;
        state.speed = sp;
        updateSpeedUI();
        const res = await sendCommand({ cmd: "set_speed", speed: sp });
        if (!res.ok) {
          state.speed = prev;
          updateSpeedUI();
        }
        try {
          if (dom.anSpeedPopover.matches(":popover-open")) dom.anSpeedPopover.hidePopover();
        } catch (err) {
          console.warn("[Observatory] hidePopover ignored:", err);
        }
      });
    });
  }

  // Export popover (server-side JSON, 43-col Verification CSV & 80-col Century CSV via Fetch+Blob)
  if (dom.anExportPopover) {
    dom.anExportPopover.addEventListener("toggle", (e) => {
      const open = e.newState === "open";
      if (dom.anBtnExportMenu) dom.anBtnExportMenu.setAttribute("aria-expanded", open ? "true" : "false");
      if (open) positionPopoverNearTrigger(dom.anExportPopover, dom.anBtnExportMenu);
    });
  }
  const closeExportPopover = () => {
    try {
      if (dom.anExportPopover?.matches(":popover-open")) dom.anExportPopover.hidePopover();
    } catch (err) {
      console.warn("[Observatory] hidePopover ignored:", err);
    }
  };
  if (dom.anBtnExportTelemetry) {
    dom.anBtnExportTelemetry.addEventListener("click", () => {
      closeExportPopover();
      const day = Math.max(0, state.lastKnownDay);
      downloadServerExport("/api/analytics/export", `blob_telemetry_tag_${day}.json`);
    });
  }
  if (dom.anBtnExportCsv) {
    dom.anBtnExportCsv.addEventListener("click", () => {
      closeExportPopover();
      const day = Math.max(0, state.lastKnownDay);
      downloadServerExport(
        "/api/analytics/export.csv?format=verification",
        `blob_verification_43col_tag_${day}.csv`,
        {
          fallbackCsv: () => ({
            columns: VERIFICATION_CSV_COLUMNS,
            rows: state.dailyRecords.map(snapshotToVerificationRow),
          }),
        }
      );
    });
  }
  if (dom.anBtnExportCenturyCsv) {
    dom.anBtnExportCenturyCsv.addEventListener("click", () => {
      closeExportPopover();
      const day = Math.max(0, state.lastKnownDay);
      downloadServerExport(
        "/api/analytics/export.csv?format=century",
        `blob_century_80col_tag_${day}.csv`,
        {
          fallbackCsv: () => ({
            columns: CENTURY_CSV_COLUMNS,
            rows: state.dailyRecords.map(snapshotToCenturyRow),
          }),
        }
      );
    });
  }

  // 5. Native Dialogs: Checkpoints & Glossar
  wireDialogLightDismiss(dom.checkpointsDialog, dom.btnCloseCkptDialog);
  wireDialogLightDismiss(dom.glossaryDialog, dom.btnCloseGlossaryDialog);

  if (dom.anBtnCheckpoints && dom.checkpointsDialog) {
    dom.anBtnCheckpoints.addEventListener("click", () => {
      dom.checkpointsDialog.showModal();
      loadCheckpointsList();
    });
  }
  if (dom.ckptSaveForm) {
    dom.ckptSaveForm.addEventListener("submit", handleSaveCheckpoint);
  }
  if (dom.btnRefreshCheckpoints) {
    dom.btnRefreshCheckpoints.addEventListener("click", () => loadCheckpointsList());
  }
  if (dom.ckptListContainer) {
    dom.ckptListContainer.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-ckpt-action]");
      if (!btn) return;
      const action = btn.dataset.ckptAction;
      const id = btn.dataset.ckptId || "";
      const name = btn.dataset.ckptName || id;
      if (action === "load") handleLoadCheckpoint(id, name, btn);
      else if (action === "delete") handleDeleteCheckpoint(id, name, btn);
    });
  }

  if (dom.anBtnGlossary && dom.glossaryDialog) {
    dom.anBtnGlossary.addEventListener("click", () => dom.glossaryDialog.showModal());
  }

  // Global '?' keyboard shortcut for Glossar (guarded against inputs & modifier keys)
  document.addEventListener("keydown", (e) => {
    if (e.key !== "?" || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (document.activeElement?.tagName || "").toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || document.activeElement?.isContentEditable) return;
    if (dom.glossaryDialog && !dom.glossaryDialog.open && !dom.checkpointsDialog?.open) {
      e.preventDefault();
      dom.glossaryDialog.showModal();
    }
  });

  // KPI Ribbon detail toggle
  if (dom.btnToggleKpiDetails && dom.telemetryRibbon) {
    dom.btnToggleKpiDetails.addEventListener("click", () => {
      const next = dom.telemetryRibbon.getAttribute("data-expanded") !== "true";
      dom.telemetryRibbon.setAttribute("data-expanded", next ? "true" : "false");
      dom.btnToggleKpiDetails.setAttribute("aria-pressed", next ? "true" : "false");
    });
  }

  // 6. Per-panel chart mode selectors
  const wireChange = (el, fn) => { if (el) el.addEventListener("change", fn); };
  wireChange(dom.selectThermoMode, () => renderConservationTab());
  wireChange(dom.selectClimateMode, () => {
    state.climateHoverIdx = -1;
    buildClimateTimelineSeries();
    drawClimateChartOnly();
  });
  wireChange(dom.selectOeeMode, () => {
    state.oeeHoverIdx = -1;
    drawOeeChartOnly();
  });
  wireChange(dom.selectPhyloLimit, () => drawPhylogenyCanvas(getEffectivePhylogeny()));
  wireChange(dom.selectCognitiveMode, () => renderGrowthTab());
  wireChange(dom.selectRedQueenMode, () => renderGrowthTab());
  wireChange(dom.selectGeneticsMode, () => renderGrowthTab());
  wireChange(dom.selectScatterX, () => drawGeneScatter(state.analyticsData?.scatter_blobs || []));
  wireChange(dom.selectScatterY, () => drawGeneScatter(state.analyticsData?.scatter_blobs || []));
  wireChange(dom.selectPathwayGroup, () => renderPathwaysChart());
  wireChange(dom.selectInteractionMode, () => renderInteractionsChart());
  wireChange(dom.selectHeatmapMode, () => renderCouplingHeatmap());

  // Coupling keyframe day scrubber (keeps CSS visual vars in sync!)
  if (dom.heatmapDaySlider) {
    dom.heatmapDaySlider.addEventListener("input", () => {
      const avail = Array.isArray(state.couplingData?.available_days)
        ? state.couplingData.available_days
        : (state.analyticsData?.coupling_snapshot_days || []);
      const idx = Number(dom.heatmapDaySlider.value);
      if (idx >= avail.length) {
        state.selectedCouplingKey = "latest";
        const liveDay = num(state.couplingData?.day ?? state.lastKnownDay, 0);
        if (dom.heatmapDayLabel) dom.heatmapDayLabel.textContent = liveDay > 0 ? `Live (T${Math.round(liveDay)})` : "Live";
        syncSliderVisualVars(dom.heatmapDaySlider);
        fetchCouplingForDay("latest", true);
      } else {
        const d = avail[idx];
        state.selectedCouplingKey = String(d);
        if (dom.heatmapDayLabel) dom.heatmapDayLabel.textContent = `Tag ${d}`;
        syncSliderVisualVars(dom.heatmapDaySlider);
        fetchCouplingForDay(d, false);
      }
    });
  }

  // Event log search & category filter
  if (dom.eventSearchInput) {
    dom.eventSearchInput.addEventListener("input", () => renderEventLog(state.analyticsData?.events || []));
  }
  if (dom.eventCategoryFilter) {
    dom.eventCategoryFilter.addEventListener("change", () => renderEventLog(state.analyticsData?.events || []));
  }

  // 7. Interactive Canvas Hover Readouts (Canvas-ONLY redraw + scaled coordinates!)
  bindLineChartHover(dom.climateTimelineCanvas, () => state.climateChartMeta, (idx) => {
    state.climateHoverIdx = idx;
    drawClimateChartOnly();
    if (!dom.climateHoverReadout) return;
    const meta = state.climateChartMeta;
    if (idx < 0 || !meta || !meta.records[idx]) {
      dom.climateHoverReadout.innerHTML =
        `<span>Bewege den Mauszeiger über das Epochen-Diagramm für historische Klima- &amp; Eiswerte.</span><span>Eisblau = Eiszeit · Bernstein/Rot = Treibhaus · Violett = Vulkan-Winter</span>`;
      return;
    }
    const r = meta.records[idx];
    const yr = getClimateYear(r, r.day).toFixed(1);
    const ep = getClimateEpochLabel(r);
    const vals = meta.evaluated.map((s) => `${s.label}: ${s.vals[idx].toFixed(2)}`).join(" · ");
    dom.climateHoverReadout.innerHTML =
      `<span><strong>Jahr ${yr} (T${Math.round(num(r.day, 0))}) · ${escapeHtml(ep)}</strong></span><span>${escapeHtml(vals)}</span>`;
  });

  bindLineChartHover(dom.oeeTimelineCanvas, () => state.oeeChartMeta, (idx) => {
    state.oeeHoverIdx = idx;
    drawOeeChartOnly();
    if (!dom.oeeHoverReadout) return;
    const meta = state.oeeChartMeta;
    if (idx < 0 || !meta || !meta.records[idx]) {
      dom.oeeHoverReadout.innerHTML =
        `<span>Bewege den Mauszeiger über das Diagramm, um exakte MODES- &amp; OEE-Werte abzulesen.</span><span id="oeeLegendSummary">Eisblau = Winter/Eiszeit · Bernstein = Störung · Rot = Aussterben</span>`;
      return;
    }
    const r = meta.records[idx];
    const vals = meta.evaluated.map((s) => `${s.label}: ${s.vals[idx].toFixed(3)}`).join(" · ");
    dom.oeeHoverReadout.innerHTML =
      `<span><strong>Tag ${Math.round(num(r.day, 0))} (Pop ${Math.round(num(r.population, 0))})</strong></span><span>${escapeHtml(vals)}</span>`;
  });

  // Phylogeny cladogram hover (scaled coords)
  if (dom.phylogenyCanvas) {
    dom.phylogenyCanvas.addEventListener("mousemove", (e) => {
      const meta = state.phyloCanvasMeta;
      if (!meta) return;
      const rect = dom.phylogenyCanvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const mx = (e.clientX - rect.left) * (meta.w / rect.width);
      const my = (e.clientY - rect.top) * (meta.h / rect.height);
      let best = null;
      let bestD2 = 196;
      for (const nd of state.phyloRenderNodes) {
        const dx = nd.tipX - mx;
        const dy = nd.tipY - my;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = nd;
        }
      }
      if (best !== state.phyloHoverNode) {
        state.phyloHoverNode = best;
        drawPhylogenyCanvas(getEffectivePhylogeny());
        if (dom.phyloHoverReadout) {
          if (best) {
            const st = best.alive ? "Lebend" : `Fossil (†T${Math.round(best.endDay)})`;
            const guildLabel = GUILD_LABELS[best.guild] || best.guild || "Generalist";
            dom.phyloHoverReadout.innerHTML = `
              <span><strong>Klade #${escapeHtml(best.id)} (${escapeHtml(guildLabel)})</strong> · ${escapeHtml(st)}</span>
              <span>Geburt T${Math.round(best.startDay)} · Max Gen ${Math.round(num(best.max_gen, 1))}${best.persistent ? " · Persistent" : ""}</span>
            `;
          } else {
            dom.phyloHoverReadout.innerHTML =
              `<span>Aktive Kladen nach Gilde gefärbt · Gestrichelt = persistente Fossil-Linien.</span><span>Grün = Herbivor · Orange = Aas · Violett = Saprophyt · Blau = Generalist</span>`;
          }
        }
      }
    });
    dom.phylogenyCanvas.addEventListener("mouseleave", () => {
      if (state.phyloHoverNode) {
        state.phyloHoverNode = null;
        drawPhylogenyCanvas(getEffectivePhylogeny());
      }
    });
  }

  // 48x16 Coupling Heatmap hover (scaled coords)
  if (dom.couplingHeatmapCanvas) {
    dom.couplingHeatmapCanvas.addEventListener("mousemove", (e) => {
      const lay = state.heatmapLayout;
      if (!lay) return;
      const rect = dom.couplingHeatmapCanvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const mx = (e.clientX - rect.left) * (lay.w / rect.width);
      const my = (e.clientY - rect.top) * (lay.h / rect.height);
      const c = Math.floor((mx - lay.padL) / lay.cellW);
      const r = Math.floor((my - lay.padT) / lay.cellH);
      if (r >= 0 && r < lay.nIn && c >= 0 && c < lay.nOut) {
        if (!state.heatmapHoverCell || state.heatmapHoverCell.r !== r || state.heatmapHoverCell.c !== c) {
          state.heatmapHoverCell = { r, c };
          renderCouplingHeatmap();
          if (dom.heatmapHoverReadout) {
            const inLbl = (state.staticCache.input_labels || DEFAULT_INPUT_LABELS)[r] || `Sensor ${r}`;
            const outLbl = OUTPUT_SHORT[c] || `Out ${c}`;
            const val = lay.vals[r][c];
            const signed = num(lay.mats.signed?.[r]?.[c], 0);
            dom.heatmapHoverReadout.innerHTML = `
              <span><strong>[${r}] ${escapeHtml(inLbl)} → [${c}] ${escapeHtml(outLbl)}</strong></span>
              <span>Wert (${escapeHtml(lay.mode)}): ${val >= 0 ? "+" : ""}${val.toFixed(4)} · Signed ∂a/∂s: ${signed >= 0 ? "+" : ""}${signed.toFixed(4)}</span>
            `;
          }
        }
      } else if (state.heatmapHoverCell) {
        state.heatmapHoverCell = null;
        renderCouplingHeatmap();
      }
    });
    dom.couplingHeatmapCanvas.addEventListener("mouseleave", () => {
      if (state.heatmapHoverCell) {
        state.heatmapHoverCell = null;
        renderCouplingHeatmap();
      }
    });
  }

  // Responsive redraw + popover repositioning on resize (debounced via rAF)
  let resizeRaf = null;
  window.addEventListener("resize", () => {
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      renderActiveTab();
      try {
        if (dom.anSpeedPopover?.matches(":popover-open")) {
          positionPopoverNearTrigger(dom.anSpeedPopover, dom.anBtnSpeedMenu);
        }
        if (dom.anExportPopover?.matches(":popover-open")) {
          positionPopoverNearTrigger(dom.anExportPopover, dom.anBtnExportMenu);
        }
      } catch (err) {
        console.warn("[Observatory] Resize popover sync ignored:", err);
      }
    });
  });

  // Pause timers cleanly when page is hidden / re-sync on return
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      fetchAnalytics({ force: false });
    }
  });
}

function bindLineChartHover(canvas, getMeta, onIdx) {
  if (!canvas) return;
  let lastIdx = -1;
  canvas.addEventListener("mousemove", (e) => {
    const meta = getMeta();
    if (!meta || !meta.records.length) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    const mx = (e.clientX - rect.left) * (meta.w / rect.width);
    const n = meta.records.length;
    if (mx < meta.padL || mx > meta.padL + meta.plotW) {
      if (lastIdx !== -1) {
        lastIdx = -1;
        onIdx(-1);
      }
      return;
    }
    const frac = (mx - meta.padL) / Math.max(1, meta.plotW);
    const idx = n === 1 ? 0 : Math.max(0, Math.min(n - 1, Math.round(frac * (n - 1))));
    if (idx !== lastIdx) {
      lastIdx = idx;
      onIdx(idx);
    }
  });
  canvas.addEventListener("mouseleave", () => {
    if (lastIdx !== -1) {
      lastIdx = -1;
      onIdx(-1);
    }
  });
}

// =========================================================================
// Bootstrap
// =========================================================================

function boot() {
  cacheDom();
  bindEvents();
  initTabsScrollFadeFallback();
  syncSliderVisualVars(dom.heatmapDaySlider);
  connectLiteWebSocket();
  fetchAnalytics({ force: true, includeStatic: true });
  state.pollTimer = setInterval(() => {
    if (!document.hidden) fetchAnalytics({ force: false });
  }, 3500);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
