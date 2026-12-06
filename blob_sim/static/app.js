/**
 * Blob Life — Open-Ended Biosphere Simulator Frontend (v5, 48x16 Cortex, WS Binary v2 0x424C4F32)
 */

(() => {
  const WS_V1_MAGIC = 0x424c4f42; // "BLOB"
  const WS_V2_MAGIC = 0x424c4f32; // "BLO2"
  const WS_V2_HEADER_BYTES = 32;
  const WS_V2_BLOB_WORDS = 10;    // 40 bytes
  const WS_V2_FOOD_WORDS = 4;     // 16 bytes
  const FEELER_BASE_FALLBACK = 72.0;
  const SESSION_STATE_KEY = "blob_arena_ui_v1";

  const worldCanvas = document.getElementById("worldCanvas");
  const wCtx = worldCanvas ? worldCanvas.getContext("2d") : null;
  const minimapCanvas = document.getElementById("minimapCanvas");
  const mCtx = minimapCanvas ? minimapCanvas.getContext("2d") : null;
  const nnCanvas = document.getElementById("nnCanvas");
  const nnCtx = nnCanvas ? nnCanvas.getContext("2d") : null;
  const chartCanvas = document.getElementById("chartCanvas");
  const chartCtx = chartCanvas ? chartCanvas.getContext("2d") : null;
  const srLiveStatus = document.getElementById("srLiveStatus");
  const toastRegion = document.getElementById("toastRegion");
  const arenaLoadingOverlay = document.getElementById("arenaLoadingOverlay");
  const wsStatusPill = document.getElementById("wsStatusPill");
  const wsStatusText = document.getElementById("wsStatusText");

  // --- Map Layer Registry (Spec §7.1 Bits 0..9 + Extra UI Bits 10..13) ---
  const MAP_LAYERS = [
    {
      id: "soil",
      chip: "Boden",
      name: "Boden (E / Humus / Detritus)",
      mask: 0x07, // bits 0 (humus), 1 (detritus), 2 (inorganic_E)
      gradient: "linear-gradient(90deg, #0e131a, #785630, #10b981, #a855f7)",
      labels: ["Karg", "Humus", "Fruchtbar"],
    },
    {
      id: "minerals",
      chip: "Mineral M",
      name: "Mineralien (M)",
      mask: 0x08, // bit 3 (mineral_inorg)
      gradient: "linear-gradient(90deg, #0b101b, #0369a1, #38bdf8, #c084fc)",
      labels: ["M-Arm", "Mittel", "M-Reich"],
    },
    {
      id: "temp_ice",
      chip: "Temp & Eis",
      name: "Temperatur & Eis",
      mask: 0x1010, // bit 4 (temperature) | bit 12 (ice_mask)
      gradient: "linear-gradient(90deg, #e0f2fe, #0284c7, #10b981, #f59e0b, #ef4444)",
      labels: ["-20 °C", "+15 °C", "+50 °C"],
    },
    {
      id: "elevation",
      chip: "Biome",
      name: "Relief & Biome",
      mask: 0x2020, // bit 5 (elevation) | bit 13 (moisture)
      gradient: "linear-gradient(90deg, #065f46, #4d7c0f, #92400e, #64748b, #f1f5f9)",
      labels: ["Tiefland", "Hügel", "Alpin"],
    },
    {
      id: "pheromones",
      chip: "Pheromone",
      name: "Pheromone (RGB)",
      mask: 0x380, // bits 7, 8, 9 (ch0, ch1, ch2)
      gradient: "linear-gradient(90deg, #ef4444, #22c55e, #3b82f6)",
      labels: ["R: Alarm", "G: Futter", "B: Pfad"],
    },
    {
      id: "toxins",
      chip: "Toxine",
      name: "Flora-Toxine",
      mask: 0x40, // bit 6 (chem_toxin_conc)
      gradient: "linear-gradient(90deg, #0f1024, #7e22ce, #d946ef, #facc15)",
      labels: ["Rein", "Mäßig", "Giftig"],
    },
    {
      id: "spores",
      chip: "Sporen",
      name: "Pathogen-Sporen",
      mask: 0x400, // bit 10 (pathogen_spores)
      gradient: "linear-gradient(90deg, #111318, #9f1239, #f43f5e, #fb923c)",
      labels: ["Steril", "Sporen", "Herd"],
    },
    {
      id: "shelters",
      chip: "Schutz",
      name: "Schutz-Mikroklima",
      mask: 0x800, // bit 11 (shelter)
      gradient: "linear-gradient(90deg, #0c1220, #0284c7, #38bdf8, #fbbf24)",
      labels: ["Exponiert", "Geschützt", "Refugium"],
    },
  ];
  const MAP_LAYER_BY_ID = new Map(MAP_LAYERS.map((l) => [l.id, l]));

  const HELPER_TRAIT_LABELS = ["Keine", "Flora-Verdauung", "Mineral-Recycling", "Toxin-Detox", "Thermo-Puffer"];

  // All 6 canonical planetary climate epochs (+ legacy ice_age alias)
  const EPOCH_META = {
    temperate: { icon: "◉", cls: "epoch-pill--temperate", label: "Gemäßigt" },
    glacial: { icon: "❄", cls: "epoch-pill--glacial", label: "Eiszeit" },
    ice_age: { icon: "❄", cls: "epoch-pill--glacial", label: "Eiszeit" },
    cooling: { icon: "❆", cls: "epoch-pill--cooling", label: "Abkühlung" },
    interglacial_warm: { icon: "☀", cls: "epoch-pill--interglacial_warm", label: "Warmzeit" },
    greenhouse: { icon: "☼", cls: "epoch-pill--greenhouse", label: "Treibhaus" },
    volcanic_winter: { icon: "▲", cls: "epoch-pill--volcanic_winter", label: "Vulkanwinter" },
  };

  // Canonical epigenetic role codes (0..6) & string labels
  const ROLE_LABELS = {
    0: "Solitär",
    1: "Undifferenziert",
    2: "Wächter (Guard)",
    3: "Motil",
    4: "Verdauer",
    5: "Keimbahn (Germ)",
    6: "Sensorisch",
    solitary: "Solitär",
    undifferentiated: "Undifferenziert",
    guard: "Wächter (Guard)",
    motile: "Motil",
    digestive: "Verdauer",
    germ: "Keimbahn (Germ)",
    sensory: "Sensorisch",
    edge_soma: "Rand-Soma",
    core_germ: "Kern-Keimbahn",
  };

  const FALLBACK_PRESETS = [
    {
      id: "open_ended",
      name: "Offene Biosphäre (Standard)",
      description: "Ausgewogene v5-Biosphäre mit allen Modulen: Mineral-Kreislauf, Klima-Epochen, Flora-Toxine, Pathogene und Multizellularität.",
      tags: ["Standard", "P1–P7"],
    },
    {
      id: "lush_paradise",
      name: "Üppiges Paradies",
      description: "Hoher solarer Zufluss und sanftes Klima für schnelles Wachstum, Kolonien und vielfältige Nischenbildung.",
      tags: ["Reichhaltig", "Einsteiger"],
    },
    {
      id: "ice_age_challenge",
      name: "Eiszeit-Herausforderung",
      description: "Starke Klimaschwankungen und lange Kältephasen fördern Torpor, thermische Isolation und Geothermie-Refugien.",
      tags: ["Klima", "Hart"],
    },
    {
      id: "pathogen_arms_race",
      name: "Pathogen-Wettrüsten",
      description: "Intensiver Druck durch Erreger und Flora-Toxine begünstigt 6D-MHC-Diversität, Detox und Endosymbionten.",
      tags: ["Immun", "Koevolution"],
    },
    {
      id: "fast_sandbox",
      name: "Schnelle Sandbox",
      description: "Kürzere Tage und kompaktes Orbitaljahr für rasche Evolutionszyklen und Experimente.",
      tags: ["Schnell", "Labor"],
    },
  ];

  // --- URL Deep Link Parsing (from /analyse) ---
  const urlParams = new URLSearchParams(window.location.search);
  let pendingDeepLinkBlobId = urlParams.has("blob") ? parseInt(urlParams.get("blob"), 10) : null;
  if (pendingDeepLinkBlobId !== null && !Number.isFinite(pendingDeepLinkBlobId)) pendingDeepLinkBlobId = null;
  const rawFocusX = urlParams.has("focus_x") ? parseFloat(urlParams.get("focus_x")) : NaN;
  const rawFocusY = urlParams.has("focus_y") ? parseFloat(urlParams.get("focus_y")) : NaN;
  let pendingDeepLinkFocus = Number.isFinite(rawFocusX) && Number.isFinite(rawFocusY) ? { x: rawFocusX, y: rawFocusY } : null;
  const hasDeepLinkCameraOverride = pendingDeepLinkBlobId !== null || pendingDeepLinkFocus !== null;

  function loadSessionUiState() {
    try {
      const raw = sessionStorage.getItem(SESSION_STATE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_) {
      return null;
    }
  }
  const savedUiState = loadSessionUiState();

  let simState = null;
  let activeProto = 2;
  let activeMapLayerId = savedUiState && MAP_LAYER_BY_ID.has(savedUiState.activeMapLayerId) ? savedUiState.activeMapLayerId : "soil";
  let gridW = 80;
  let gridH = 60;
  const binaryGridLayers = new Map(); // bit -> Uint8Array(gridW * gridH)

  // Unified Zero-Allocation Double-Buffered Blob Storage (40 bytes / 10 words per blob)
  let maxBlobsCap = 12000;
  let blobRawA = new ArrayBuffer(maxBlobsCap * 40);
  let blobRawB = new ArrayBuffer(maxBlobsCap * 40);
  let currRaw = blobRawA;
  let prevRaw = blobRawB;
  let currBlobF32 = new Float32Array(currRaw);
  let currBlobU32 = new Uint32Array(currRaw);
  let prevBlobF32 = new Float32Array(prevRaw);
  let prevBlobU32 = new Uint32Array(prevRaw);
  let nBlobsCount = 0;

  // Food Buffers (v2: 16B = 4 words; v1: 12B = 3 floats)
  let foodsProto = 2;
  let foodsF32 = null;
  let foodsU32 = null;
  let nFoodsCount = 0;
  let lastFoodVersion = -1;
  let pendingFoodClear = false;
  let lastServerTick = -1;

  // Section C Multicellular Bond Edges (uint32 pairs: idx_a, idx_b into Section A)
  let bondsU32 = null;
  let nBondsCount = 0;

  let cachedObstacles = [];
  let lastWorldW = 0;
  let lastWorldH = 0;
  let lastTickTime = performance.now();
  const colorHexCache = new Map();

  // Map Layer, Vision & Guild Overlays
  let showSoilHeatmap = typeof savedUiState?.showSoilHeatmap === "boolean" ? savedUiState.showSoilHeatmap : true;
  let showGuildColors = typeof savedUiState?.showGuildColors === "boolean" ? savedUiState.showGuildColors : false;
  let showVisionLines = typeof savedUiState?.showVisionLines === "boolean" ? savedUiState.showVisionLines : true;
  let offscreenSoil = null;
  let offscreenSoilCtx = null;
  let offscreenSoilImgData = null;

  // HiDPI Logical Canvas Dimensions
  let worldCssW = 1440;
  let worldCssH = 900;
  let worldDpr = Math.min(2, window.devicePixelRatio || 1);
  let minimapCssW = 168;
  let minimapCssH = 126;
  let minimapDpr = Math.min(2, window.devicePixelRatio || 1);

  // Offscreen Static Minimap Canvas
  const staticMinimapCanvas = document.createElement("canvas");
  staticMinimapCanvas.width = 168;
  staticMinimapCanvas.height = 126;
  const smCtx = staticMinimapCanvas.getContext("2d");
  let staticMinimapDirty = true;
  let minimapViewportDirty = true;
  let lastMinimapRenderTime = 0;

  // Viewport culling debounce & RAF dirtiness tracking
  let viewportDebounceTimer = null;
  let lastSentViewport = null;
  let lastFollowVpX = -1;
  let lastFollowVpY = -1;
  let lastHudCamX = NaN;
  let lastHudCamY = NaN;

  let lastStateTime = performance.now();
  let smoothedIntervalMs = 34.0;
  let stateDirty = false;
  let cameraDirty = true;
  let lastHeavyUiUpdateTime = 0;
  let isRunning = true;
  let currentSpeed = 1;
  let currentTool = "inspect";
  let ws = null;
  let wsReconnectAttempt = 0;
  let wsReconnectTimer = null;
  let hasReceivedFirstState = false;

  // Camera State
  let camX = !hasDeepLinkCameraOverride && typeof savedUiState?.camX === "number" ? savedUiState.camX : 4000.0;
  let camY = !hasDeepLinkCameraOverride && typeof savedUiState?.camY === "number" ? savedUiState.camY : 3000.0;
  let camZoom = !hasDeepLinkCameraOverride && typeof savedUiState?.camZoom === "number" ? savedUiState.camZoom : 0.14;
  let hasRestoredCamera = Boolean(!hasDeepLinkCameraOverride && typeof savedUiState?.camZoom === "number");
  let followSelected = false;
  let isPanning = false;
  let panStartScreenX = 0;
  let panStartScreenY = 0;
  let panStartCamX = 0;
  let panStartCamY = 0;
  let pointerMovedDist = 0;
  let isMinimapDragging = false;

  // Multi-touch Pinch-Zoom State
  const activePointers = new Map(); // pointerId -> { x, y }
  let isPinching = false;
  let pinchStartDist = 0;
  let pinchStartZoom = 0.14;
  let pinchAnchorWx = 0;
  let pinchAnchorWy = 0;

  // Color-Bucket Path Batching
  const colorBuckets = new Map();
  const energyRingTiers = { high: [], mid: [], low: [] };

  let persistTimer = null;
  function schedulePersistUiState() {
    if (persistTimer) clearTimeout(persistTimer);
    persistTimer = setTimeout(() => {
      try {
        sessionStorage.setItem(
          SESSION_STATE_KEY,
          JSON.stringify({
            camX: Math.round(camX),
            camY: Math.round(camY),
            camZoom: Number(camZoom.toFixed(4)),
            activeMapLayerId,
            showSoilHeatmap,
            showGuildColors,
            showVisionLines,
            minimapVisible,
          })
        );
      } catch (_) {}
    }, 350);
  }

  function syncSliderVisualVars(slider) {
    if (!slider) return;
    slider.style.setProperty("--attr-min", slider.min || "0");
    slider.style.setProperty("--attr-max", slider.max || "100");
    slider.style.setProperty("--control-value", slider.value);
  }

  function announceStatus(msg) {
    if (!srLiveStatus) return;
    srLiveStatus.textContent = msg;
  }

  function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  function setWsStatus(state, label) {
    if (wsStatusPill) {
      wsStatusPill.classList.remove("ws-status--ok", "ws-status--connecting", "ws-status--error");
      wsStatusPill.classList.add(`ws-status--${state}`);
      wsStatusPill.title = label;
    }
    if (wsStatusText) wsStatusText.textContent = label;
  }

  // --- Accessible Persistent Toast Notifications (top-layer popover="manual" on #toastRegion) ---
  function openToastRegion() {
    if (!toastRegion) return;
    if (typeof toastRegion.showPopover === "function") {
      try {
        if (!toastRegion.matches(":popover-open")) toastRegion.showPopover();
      } catch (_) {}
    } else {
      toastRegion.classList.add(":popover-open");
    }
  }

  function closeToastRegionIfEmpty() {
    if (!toastRegion || toastRegion.children.length > 0) return;
    if (typeof toastRegion.hidePopover === "function") {
      try {
        if (toastRegion.matches(":popover-open")) toastRegion.hidePopover();
      } catch (_) {}
    } else {
      toastRegion.classList.remove(":popover-open");
    }
  }

  function showToast(message, variant = "info", durationMs = 4500) {
    announceStatus(message);
    if (!toastRegion) return;

    while (toastRegion.children.length >= 4) {
      toastRegion.firstElementChild?.remove();
    }

    const item = document.createElement("div");
    item.className = `toast-item toast-item--${variant}`;
    item.setAttribute("role", variant === "error" ? "alert" : "status");

    const msgSpan = document.createElement("span");
    msgSpan.textContent = message;

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "toast-close-btn";
    closeBtn.setAttribute("aria-label", "Meldung schließen");
    closeBtn.textContent = "×";

    let timer = null;
    let dismissed = false;
    const dismiss = () => {
      if (dismissed) return;
      dismissed = true;
      if (timer) clearTimeout(timer);
      item.classList.add("is-leaving");
      setTimeout(() => {
        item.remove();
        closeToastRegionIfEmpty();
      }, 190);
    };

    const startTimer = () => {
      if (durationMs > 0 && !dismissed) {
        if (timer) clearTimeout(timer);
        timer = setTimeout(dismiss, durationMs);
      }
    };
    const pauseTimer = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
    };

    closeBtn.addEventListener("click", dismiss);
    item.addEventListener("pointerenter", pauseTimer);
    item.addEventListener("pointerleave", startTimer);
    item.addEventListener("focusin", pauseTimer);
    item.addEventListener("focusout", startTimer);

    item.append(msgSpan, closeBtn);
    toastRegion.appendChild(item);
    openToastRegion();
    startTimer();
  }

  // --- Sanctioned API Command Helper & Async Button Loading ---
  async function sendApiCommand(payload) {
    const res = await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = null;
    try {
      data = await res.json();
    } catch (_) {}
    if (!res.ok || (data && data.ok === false)) {
      const errMsg = (data && (data.error || data.detail)) || `HTTP ${res.status}`;
      throw new Error(errMsg);
    }
    return data || { ok: true };
  }

  async function withButtonLoading(btn, asyncFn) {
    if (!btn) return asyncFn();
    const prevDisabled = btn.disabled;
    btn.disabled = true;
    btn.classList.add("is-loading");
    btn.setAttribute("aria-busy", "true");
    try {
      return await asyncFn();
    } finally {
      btn.disabled = prevDisabled;
      btn.classList.remove("is-loading");
      btn.removeAttribute("aria-busy");
    }
  }

  function sendCommand(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    } else {
      sendApiCommand(payload).catch((err) => {
        showToast(`Befehl fehlgeschlagen: ${err.message}`, "error", 5000);
      });
    }
  }

  function getActiveMapLayer() {
    return MAP_LAYER_BY_ID.get(activeMapLayerId) || MAP_LAYERS[0];
  }

  function ensureOffscreenMapCanvas(w, h) {
    if (!offscreenSoil || offscreenSoil.width !== w || offscreenSoil.height !== h) {
      offscreenSoil = document.createElement("canvas");
      offscreenSoil.width = w;
      offscreenSoil.height = h;
      offscreenSoilCtx = offscreenSoil.getContext("2d");
      offscreenSoilImgData = offscreenSoilCtx.createImageData(w, h);
    }
  }

  // Legacy v1 hex soil decoder (fallback when connected to proto=1 server)
  function updateSoilOffscreenLegacyHex(soil) {
    if (!soil || !soil.nutrients_hex) return;
    const gw = soil.grid_w || 80;
    const gh = soil.grid_h || 60;
    gridW = gw;
    gridH = gh;
    ensureOffscreenMapCanvas(gw, gh);
    const data = offscreenSoilImgData.data;
    const nHex = soil.nutrients_hex;
    const hHex = soil.humus_hex || "";
    const dHex = soil.detritus_hex || "";
    const total = gw * gh;

    for (let i = 0; i < total; i++) {
      const hexIdx = i * 2;
      const sn = parseInt(nHex.substr(hexIdx, 2), 16) / 255.0;
      const sh = hHex ? parseInt(hHex.substr(hexIdx, 2), 16) / 255.0 : 0.0;
      const sd = dHex ? parseInt(dHex.substr(hexIdx, 2), 16) / 255.0 : 0.0;

      const r = Math.round(14 + sn * 14 + sh * 148 + sd * 124);
      const g = Math.round(19 + sn * 142 + sh * 92 + sd * 34);
      const b = Math.round(26 + sn * 86 + sh * 18 + sd * 84);
      const a = Math.round(92 + Math.min(1.0, sn * 0.85 + sh * 0.65 + sd * 0.8) * 140);

      const p = i * 4;
      data[p] = r > 255 ? 255 : r;
      data[p + 1] = g > 255 ? 255 : g;
      data[p + 2] = b > 255 ? 255 : b;
      data[p + 3] = a > 255 ? 255 : a;
    }
    offscreenSoilCtx.putImageData(offscreenSoilImgData, 0, 0);
  }

  // Fast Zero-Hex Binary Uint8Array Colormap Renderer for All 8 Map Layers (WS v2 Section D)
  function renderActiveMapLayerOffscreen() {
    const total = gridW * gridH;
    if (total <= 0) return;
    ensureOffscreenMapCanvas(gridW, gridH);
    const data = offscreenSoilImgData.data;
    const lid = activeMapLayerId;

    if (lid === "soil") {
      const hArr = binaryGridLayers.get(0);
      const dArr = binaryGridLayers.get(1);
      const nArr = binaryGridLayers.get(2);
      if (!hArr && !dArr && !nArr) return;
      for (let i = 0; i < total; i++) {
        const sn = nArr ? nArr[i] * (1 / 255) : 0;
        const sh = hArr ? hArr[i] * (1 / 255) : 0;
        const sd = dArr ? dArr[i] * (1 / 255) : 0;
        const r = Math.round(14 + sn * 14 + sh * 148 + sd * 124);
        const g = Math.round(19 + sn * 142 + sh * 92 + sd * 34);
        const b = Math.round(26 + sn * 86 + sh * 18 + sd * 84);
        const a = Math.round(92 + Math.min(1.0, sn * 0.85 + sh * 0.65 + sd * 0.8) * 140);
        const p = i * 4;
        data[p] = r > 255 ? 255 : r;
        data[p + 1] = g > 255 ? 255 : g;
        data[p + 2] = b > 255 ? 255 : b;
        data[p + 3] = a > 255 ? 255 : a;
      }
    } else if (lid === "minerals") {
      const mArr = binaryGridLayers.get(3);
      if (!mArr) return;
      for (let i = 0; i < total; i++) {
        const t = mArr[i] * (1 / 255);
        let r, g, b;
        if (t < 0.5) {
          const u = t * 2;
          r = 10 + u * 26;
          g = 18 + u * 124;
          b = 32 + u * 184;
        } else {
          const u = (t - 0.5) * 2;
          r = 36 + u * 168;
          g = 142 + u * 50;
          b = 216 + u * 36;
        }
        const p = i * 4;
        data[p] = Math.min(255, Math.round(r));
        data[p + 1] = Math.min(255, Math.round(g));
        data[p + 2] = Math.min(255, Math.round(b));
        data[p + 3] = Math.round(96 + t * 142);
      }
    } else if (lid === "temp_ice") {
      const tArr = binaryGridLayers.get(4);
      const iceArr = binaryGridLayers.get(12);
      if (!tArr) return;
      for (let i = 0; i < total; i++) {
        const tempC = -20.0 + tArr[i] * (70.0 / 255.0);
        const ice = iceArr ? iceArr[i] * (1 / 255) : (tempC <= 0 ? Math.min(1, -tempC / 8) : 0);
        let r, g, b;
        if (tempC < 0) {
          const u = Math.max(0, Math.min(1, (tempC + 20) / 20));
          r = 195 - u * 165;
          g = 232 - u * 112;
          b = 252 - u * 36;
        } else if (tempC < 20) {
          const u = tempC / 20;
          r = 30 - u * 12;
          g = 120 + u * 62;
          b = 216 - u * 92;
        } else if (tempC < 34) {
          const u = (tempC - 20) / 14;
          r = 18 + u * 224;
          g = 182 - u * 24;
          b = 124 - u * 102;
        } else {
          const u = Math.min(1, (tempC - 34) / 16);
          r = 242 + u * 8;
          g = 158 - u * 106;
          b = 22 + u * 28;
        }
        if (ice > 0.15) {
          const mix = Math.min(0.72, ice * 0.72);
          r = r * (1 - mix) + 224 * mix;
          g = g * (1 - mix) + 244 * mix;
          b = b * (1 - mix) + 255 * mix;
        }
        const p = i * 4;
        data[p] = Math.min(255, Math.max(0, Math.round(r)));
        data[p + 1] = Math.min(255, Math.max(0, Math.round(g)));
        data[p + 2] = Math.min(255, Math.max(0, Math.round(b)));
        data[p + 3] = 195;
      }
    } else if (lid === "elevation") {
      const zArr = binaryGridLayers.get(5);
      const wArr = binaryGridLayers.get(13);
      if (!zArr) return;
      for (let i = 0; i < total; i++) {
        const z = zArr[i] * (1 / 255);
        const moist = wArr ? wArr[i] * (1 / 255) : 0.55;
        let r, g, b;
        if (z < 0.35) {
          r = 26 + (1 - moist) * 86;
          g = 68 + moist * 84;
          b = 52 + moist * 46;
        } else if (z < 0.65) {
          const u = (z - 0.35) / 0.30;
          r = 60 + u * 72 + (1 - moist) * 34;
          g = 104 - u * 28 + moist * 28;
          b = 58 - u * 12;
        } else if (z < 0.84) {
          const u = (z - 0.65) / 0.19;
          r = 112 + u * 44;
          g = 94 + u * 48;
          b = 88 + u * 62;
        } else {
          const u = Math.min(1, (z - 0.84) / 0.16);
          r = 160 + u * 84;
          g = 166 + u * 82;
          b = 180 + u * 72;
        }
        const p = i * 4;
        data[p] = Math.min(255, Math.max(0, Math.round(r)));
        data[p + 1] = Math.min(255, Math.max(0, Math.round(g)));
        data[p + 2] = Math.min(255, Math.max(0, Math.round(b)));
        data[p + 3] = 190;
      }
    } else if (lid === "pheromones") {
      const c0 = binaryGridLayers.get(7);
      const c1 = binaryGridLayers.get(8);
      const c2 = binaryGridLayers.get(9);
      if (!c0 && !c1 && !c2) return;
      for (let i = 0; i < total; i++) {
        const r = c0 ? c0[i] : 0;
        const g = c1 ? c1[i] : 0;
        const b = c2 ? c2[i] : 0;
        const peak = r > g ? (r > b ? r : b) : (g > b ? g : b);
        const p = i * 4;
        data[p] = Math.min(255, 10 + r);
        data[p + 1] = Math.min(255, 12 + g);
        data[p + 2] = Math.min(255, 18 + b);
        data[p + 3] = Math.round(62 + (peak / 255) * 185);
      }
    } else if (lid === "toxins") {
      const xArr = binaryGridLayers.get(6);
      if (!xArr) return;
      for (let i = 0; i < total; i++) {
        const t = xArr[i] * (1 / 255);
        const p = i * 4;
        data[p] = Math.min(255, Math.round(14 + t * 228));
        data[p + 1] = Math.min(255, Math.round(14 + Math.max(0, t - 0.35) * 280));
        data[p + 2] = Math.min(255, Math.round(30 + (t < 0.65 ? t * 310 : (1 - t) * 260)));
        data[p + 3] = Math.round(70 + t * 175);
      }
    } else if (lid === "spores") {
      const sArr = binaryGridLayers.get(10);
      if (!sArr) return;
      for (let i = 0; i < total; i++) {
        const t = sArr[i] * (1 / 255);
        const p = i * 4;
        data[p] = Math.min(255, Math.round(14 + t * 238));
        data[p + 1] = Math.min(255, Math.round(14 + t * t * 140));
        data[p + 2] = Math.min(255, Math.round(18 + t * 68));
        data[p + 3] = Math.round(68 + t * 180);
      }
    } else if (lid === "shelters") {
      const shArr = binaryGridLayers.get(11);
      if (!shArr) return;
      for (let i = 0; i < total; i++) {
        const t = shArr[i] * (1 / 255);
        const p = i * 4;
        data[p] = Math.min(255, Math.round(12 + t * t * 238));
        data[p + 1] = Math.min(255, Math.round(18 + t * 172));
        data[p + 2] = Math.min(255, Math.round(32 + (1 - t * 0.4) * t * 220));
        data[p + 3] = Math.round(68 + t * 175);
      }
    }
    offscreenSoilCtx.putImageData(offscreenSoilImgData, 0, 0);
    cameraDirty = true;
  }

  function ensureBlobBufferCapacity(requiredBlobs) {
    if (requiredBlobs <= maxBlobsCap) return;
    const newCap = Math.max(requiredBlobs, Math.ceil((maxBlobsCap * 1.5) / 1000) * 1000);
    const newRawA = new ArrayBuffer(newCap * 40);
    const newRawB = new ArrayBuffer(newCap * 40);
    new Uint8Array(newRawA).set(new Uint8Array(currRaw).subarray(0, Math.min(currRaw.byteLength, newRawA.byteLength)));
    new Uint8Array(newRawB).set(new Uint8Array(prevRaw).subarray(0, Math.min(prevRaw.byteLength, newRawB.byteLength)));
    blobRawA = newRawA;
    blobRawB = newRawB;
    currRaw = blobRawA;
    prevRaw = blobRawB;
    currBlobF32 = new Float32Array(currRaw);
    currBlobU32 = new Uint32Array(currRaw);
    prevBlobF32 = new Float32Array(prevRaw);
    prevBlobU32 = new Uint32Array(prevRaw);
    maxBlobsCap = newCap;
  }

  function swapBlobBuffers() {
    const tmpRaw = prevRaw;
    prevRaw = currRaw;
    currRaw = tmpRaw;
    const tmpF = prevBlobF32;
    prevBlobF32 = currBlobF32;
    currBlobF32 = tmpF;
    const tmpU = prevBlobU32;
    prevBlobU32 = currBlobU32;
    currBlobU32 = tmpU;
  }

  function syncHiDpiCanvas(canvas, ctx) {
    if (!canvas || !ctx) return { W: 300, H: 150 };
    const baseW = Number(canvas.dataset.logicalW || canvas.getAttribute("width") || 292);
    const baseH = Number(canvas.dataset.logicalH || canvas.getAttribute("height") || 130);
    canvas.dataset.logicalW = String(baseW);
    canvas.dataset.logicalH = String(baseH);
    const rect = canvas.getBoundingClientRect();
    const logicalW = rect.width >= 40 ? Math.round(rect.width) : baseW;
    const logicalH = rect.height >= 40 ? Math.round(rect.height) : baseH;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const targetW = Math.round(logicalW * dpr);
    const targetH = Math.round(logicalH * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { W: logicalW, H: logicalH };
  }

  function syncMinimapHiDpi() {
    if (!minimapCanvas || !mCtx || !smCtx) return;
    const rect = minimapCanvas.getBoundingClientRect();
    const cssW = rect.width >= 40 ? Math.round(rect.width) : (window.innerWidth <= 768 ? 132 : 168);
    const cssH = rect.height >= 40 ? Math.round(rect.height) : (window.innerWidth <= 768 ? 99 : 126);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (
      minimapCanvas.width !== targetW ||
      minimapCanvas.height !== targetH ||
      minimapCssW !== cssW ||
      minimapCssH !== cssH ||
      minimapDpr !== dpr
    ) {
      minimapCssW = cssW;
      minimapCssH = cssH;
      minimapDpr = dpr;
      minimapCanvas.width = targetW;
      minimapCanvas.height = targetH;
      staticMinimapCanvas.width = targetW;
      staticMinimapCanvas.height = targetH;
      staticMinimapDirty = true;
    }
    mCtx.setTransform(minimapDpr, 0, 0, minimapDpr, 0, 0);
    smCtx.setTransform(minimapDpr, 0, 0, minimapDpr, 0, 0);
  }

  function rgbBytesToHex(r, g, b) {
    const key = ((r & 0xff) << 16) | ((g & 0xff) << 8) | (b & 0xff);
    let hex = colorHexCache.get(key);
    if (!hex) {
      hex = "#" + key.toString(16).padStart(6, "0");
      colorHexCache.set(key, hex);
    }
    return hex;
  }

  function lerpAngle(a, b, t) {
    let diff = (b - a) % (Math.PI * 2);
    if (diff < -Math.PI) diff += Math.PI * 2;
    if (diff > Math.PI) diff -= Math.PI * 2;
    return a + diff * t;
  }

  function getWorldSize() {
    return {
      w: (simState && simState.world && simState.world.width) || 8000,
      h: (simState && simState.world && simState.world.height) || 6000,
    };
  }

  function getMinZoom() {
    const { w, h } = getWorldSize();
    return Math.min(0.18, Math.min(worldCssW / w, worldCssH / h) * 0.88);
  }

  function getLoDLabel() {
    if (camZoom < 0.16) return "MAKRO";
    if (camZoom < 0.45) return "MESO";
    return "MIKRO";
  }

  function updateCameraHud() {
    const zoomBadge = document.getElementById("camZoomBadge");
    if (zoomBadge) {
      const pct = camZoom < 0.1 ? `${(camZoom * 100).toFixed(1)}%` : `${Math.round(camZoom * 100)}%`;
      zoomBadge.textContent = `${pct} · ${getLoDLabel()}`;
    }
    const rx = Math.round(camX);
    const ry = Math.round(camY);
    lastHudCamX = rx;
    lastHudCamY = ry;
    setText("minimapCoords", `(${rx}, ${ry})`);
    const btnFollow = document.getElementById("btnCamFollow");
    if (btnFollow) {
      btnFollow.classList.toggle("btn-active", followSelected);
      btnFollow.setAttribute("aria-pressed", followSelected ? "true" : "false");
    }
  }

  function sendViewportBounds() {
    if (!ws || ws.readyState !== WebSocket.OPEN || !worldCanvas) return;
    const isCulled = camZoom >= 0.45;
    const halfW = (worldCssW * 0.5) / camZoom;
    const halfH = (worldCssH * 0.5) / camZoom;
    const pad = 280;
    const bounds = isCulled
      ? [Math.round(camX - halfW - pad), Math.round(camY - halfH - pad), Math.round(camX + halfW + pad), Math.round(camY + halfH + pad)]
      : null;
    const key = isCulled ? bounds.join(",") : "ALL";
    if (key === lastSentViewport) return;
    lastSentViewport = key;
    lastFollowVpX = camX;
    lastFollowVpY = camY;
    sendCommand({ cmd: "set_viewport", enabled: isCulled, bounds });
  }

  function queueViewportUpdate() {
    if (viewportDebounceTimer) clearTimeout(viewportDebounceTimer);
    viewportDebounceTimer = setTimeout(sendViewportBounds, 110);
  }

  function clampCamera() {
    const { w, h } = getWorldSize();
    const minZ = getMinZoom();
    camZoom = Math.max(minZ, Math.min(2.8, camZoom));
    camX = Math.max(0, Math.min(w, camX));
    camY = Math.max(0, Math.min(h, camY));
    cameraDirty = true;
    minimapViewportDirty = true;
    updateCameraHud();
    queueViewportUpdate();
    schedulePersistUiState();
  }

  function fitCameraToWorld() {
    if (!worldCanvas) return;
    const { w, h } = getWorldSize();
    camX = w * 0.5;
    camY = h * 0.5;
    camZoom = Math.min(worldCssW / w, worldCssH / h) * 0.96;
    clampCamera();
  }

  function canvasToWorld(clientX, clientY) {
    const rect = worldCanvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const cy = clientY - rect.top;
    return {
      wx: camX + (cx - worldCssW * 0.5) / camZoom,
      wy: camY + (cy - worldCssH * 0.5) / camZoom,
      cx,
      cy,
    };
  }

  function resizeWorldCanvas() {
    if (!worldCanvas) return;
    const rect = worldCanvas.getBoundingClientRect();
    if (rect.width > 40 && rect.height > 40) {
      const cssW = Math.round(rect.width);
      const cssH = Math.round(rect.height);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (worldCanvas.width !== targetW || worldCanvas.height !== targetH || worldCssW !== cssW || worldCssH !== cssH || worldDpr !== dpr) {
        worldCssW = cssW;
        worldCssH = cssH;
        worldDpr = dpr;
        worldCanvas.width = targetW;
        worldCanvas.height = targetH;
        cameraDirty = true;
        queueViewportUpdate();
      }
    }
    syncMinimapHiDpi();
  }
  window.addEventListener("resize", resizeWorldCanvas);
  const canvasViewportEl = document.getElementById("canvasViewport");
  if (typeof ResizeObserver === "function" && canvasViewportEl) {
    new ResizeObserver(resizeWorldCanvas).observe(canvasViewportEl);
  }
  resizeWorldCanvas();

  // Dynamic HUD Header Measurement so drawers never collide on any viewport width
  const arenaHudHeader = document.getElementById("arenaHudHeader");
  const arenaHudRow = arenaHudHeader?.querySelector(".arena-hud-row");
  function syncHeaderMetrics() {
    if (!arenaHudHeader) return;
    const hRect = arenaHudHeader.getBoundingClientRect();
    const rRect = arenaHudRow ? arenaHudRow.getBoundingClientRect() : hRect;
    document.documentElement.style.setProperty("--arena-header-h", `${Math.ceil(hRect.height)}px`);
    document.documentElement.style.setProperty("--arena-header-row-h", `${Math.ceil(rRect.height)}px`);
  }
  if (typeof ResizeObserver === "function" && arenaHudHeader) {
    const hdrRo = new ResizeObserver(syncHeaderMetrics);
    hdrRo.observe(arenaHudHeader);
    if (arenaHudRow) hdrRo.observe(arenaHudRow);
  }
  window.addEventListener("resize", syncHeaderMetrics);
  syncHeaderMetrics();

  // --- Binary Frame Decoders (WS v2 0x424C4F32 + Automatic v1 0x424C4F42 Fallback) ---
  function decodeBinaryFrame(buf) {
    if (buf.byteLength < 16) return;
    const dv = new DataView(buf);
    const magic = dv.getUint32(0, true);

    if (magic === WS_V2_MAGIC) {
      if (buf.byteLength < WS_V2_HEADER_BYTES) return;
      const _flags = dv.getUint32(4, true);
      if (typeof dv.getBigUint64 === "function") {
        dv.getBigUint64(8, true);
      }
      const nBlobs = dv.getUint32(16, true);
      const nFoods = dv.getUint32(20, true);
      const nBonds = dv.getUint32(24, true);
      const mapMask = dv.getUint32(28, true);

      const offA = WS_V2_HEADER_BYTES;
      const offB = offA + nBlobs * 40;
      const offC = offB + nFoods * 16;
      const offD = offC + nBonds * 8;
      if (buf.byteLength < offD) return;

      activeProto = 2;
      if (nBlobs > maxBlobsCap) ensureBlobBufferCapacity(nBlobs);
      swapBlobBuffers();
      if (nBlobs > 0) {
        new Uint8Array(currRaw, 0, nBlobs * 40).set(new Uint8Array(buf, offA, nBlobs * 40));
      }
      nBlobsCount = nBlobs;
      lastTickTime = performance.now();

      if (nFoods > 0) {
        const foodSlice = buf.slice(offB, offC);
        foodsF32 = new Float32Array(foodSlice);
        foodsU32 = new Uint32Array(foodSlice);
        nFoodsCount = nFoods;
        foodsProto = 2;
        pendingFoodClear = false;
      } else if (pendingFoodClear || (simState?.stats && simState.stats.foods_count === 0)) {
        foodsF32 = null;
        foodsU32 = null;
        nFoodsCount = 0;
        pendingFoodClear = false;
      }

      if (nBonds > 0) {
        bondsU32 = new Uint32Array(buf.slice(offC, offD));
        nBondsCount = nBonds;
      } else {
        bondsU32 = null;
        nBondsCount = 0;
      }

      if (mapMask !== 0 && buf.byteLength > offD) {
        const cellCount = gridW * gridH;
        let cursor = offD;
        let updatedAny = false;
        for (let bit = 0; bit < 16; bit++) {
          if ((mapMask & (1 << bit)) !== 0) {
            if (cursor + cellCount <= buf.byteLength) {
              binaryGridLayers.set(bit, new Uint8Array(buf.slice(cursor, cursor + cellCount)));
              cursor += cellCount;
              updatedAny = true;
            }
          }
        }
        if (updatedAny) {
          renderActiveMapLayerOffscreen();
          staticMinimapDirty = true;
        }
      }
      stateDirty = true;
      cameraDirty = true;
      return;
    }

    if (magic === WS_V1_MAGIC) {
      const nBlobs = dv.getUint32(4, true);
      const nFoods = dv.getUint32(8, true);
      const expectedBytes = 16 + nBlobs * 32 + nFoods * 12;
      if (buf.byteLength < expectedBytes) return;

      activeProto = 1;
      if (nBlobs > maxBlobsCap) ensureBlobBufferCapacity(nBlobs);
      swapBlobBuffers();

      const legacyF32 = new Float32Array(buf, 16, nBlobs * 8);
      for (let i = 0; i < nBlobs; i++) {
        const lo = i * 8;
        const wo = i * WS_V2_BLOB_WORDS;
        currBlobF32[wo] = legacyF32[lo];
        currBlobF32[wo + 1] = legacyF32[lo + 1];
        currBlobF32[wo + 2] = legacyF32[lo + 2];
        currBlobF32[wo + 3] = legacyF32[lo + 3];
        currBlobF32[wo + 4] = Math.min(2.0, legacyF32[lo + 4] / 2.0);
        currBlobU32[wo + 5] = legacyF32[lo + 5] >>> 0;
        const rgb = legacyF32[lo + 6] >>> 0;
        const fl = legacyF32[lo + 7] | 0;
        const r = (rgb >>> 16) & 0xff;
        const g = (rgb >>> 8) & 0xff;
        const b = rgb & 0xff;
        const st = (fl & 2 ? 1 : 0) | (1 << 4);
        currBlobU32[wo + 6] = r | (g << 8) | (b << 16) | (st << 24);
        let gCode = 0;
        if (fl & 64) gCode = 1;
        else if (fl & 128) gCode = 2;
        else if (fl & 256) gCode = 3;
        currBlobU32[wo + 7] = gCode | (255 << 24);
        currBlobF32[wo + 8] = fl & 16 ? 0.8 : fl & 32 ? -0.8 : 0.0;
        currBlobU32[wo + 9] = fl & 8 ? 50000 : 0;
      }
      nBlobsCount = nBlobs;
      bondsU32 = null;
      nBondsCount = 0;
      lastTickTime = performance.now();

      if (nFoods > 0) {
        foodsF32 = new Float32Array(buf.slice(16 + nBlobs * 32, 16 + nBlobs * 32 + nFoods * 12));
        foodsU32 = null;
        nFoodsCount = nFoods;
        foodsProto = 1;
        pendingFoodClear = false;
      } else if (pendingFoodClear || (simState?.stats && simState.stats.foods_count === 0)) {
        foodsF32 = null;
        foodsU32 = null;
        nFoodsCount = 0;
        pendingFoodClear = false;
      }
      stateDirty = true;
      cameraDirty = true;
    }
  }

  function applyPendingDeepLinks() {
    if (pendingDeepLinkBlobId !== null) {
      const targetId = pendingDeepLinkBlobId;
      pendingDeepLinkBlobId = null;
      sendCommand({ cmd: "select_blob", blob_id: targetId });
      selectInspectorSubTab("agent");
      setInspectorDrawerOpen(true, false);
      followSelected = true;
      if (camZoom < 0.55) camZoom = 0.65;
      clampCamera();
      try {
        window.history.replaceState({}, "", window.location.pathname);
      } catch (_) {}
    } else if (pendingDeepLinkFocus !== null) {
      const { x, y } = pendingDeepLinkFocus;
      pendingDeepLinkFocus = null;
      followSelected = false;
      camX = x;
      camY = y;
      camZoom = 0.65;
      clampCamera();
      try {
        window.history.replaceState({}, "", window.location.pathname);
      } catch (_) {}
    }
  }

  function connectWebSocket() {
    if (wsReconnectTimer) {
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = null;
    }
    if (ws) {
      ws.onopen = ws.onmessage = ws.onerror = ws.onclose = null;
      try {
        ws.close();
      } catch (_) {}
    }

    setWsStatus("connecting", "Verbinde mit Simulations-Server…");
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const initMask = getActiveMapLayer().mask;
    const wsUrl = `${proto}//${window.location.host}/ws?proto=2&map_mask=${initMask}`;
    const socket = new WebSocket(wsUrl);
    socket.binaryType = "arraybuffer";
    ws = socket;

    socket.onopen = () => {
      if (ws !== socket) return;
      wsReconnectAttempt = 0;
      setWsStatus("ok", "Verbunden mit Simulations-Server");
      prevBlobU32.fill(0);
      lastSentViewport = null;
      sendCommand({ cmd: "set_map_mask", map_mask: getActiveMapLayer().mask });
      sendViewportBounds();
      applyPendingDeepLinks();
    };

    socket.onmessage = (event) => {
      if (ws !== socket) return;
      try {
        if (event.data instanceof ArrayBuffer) {
          decodeBinaryFrame(event.data);
          return;
        }

        const msg = JSON.parse(event.data);
        if (msg.type === "error") {
          showToast(msg.error || "Unbekannter Serverfehler", "error", 6000);
          return;
        }
        if (msg.type === "state" && msg.data) {
          if (!hasReceivedFirstState) {
            hasReceivedFirstState = true;
            if (arenaLoadingOverlay) arenaLoadingOverlay.hidden = true;
          }
          const now = performance.now();
          const dt = now - lastStateTime;
          if (dt > 8 && dt < 250) {
            smoothedIntervalMs = smoothedIntervalMs * 0.8 + dt * 0.2;
          }
          lastStateTime = now;

          const incoming = msg.data;
          if (typeof incoming.tick === "number") {
            if (lastServerTick >= 0 && incoming.tick < lastServerTick) {
              // Reset or checkpoint jump — flush previous interpolation frame to prevent smears
              prevBlobU32.fill(0);
            }
            lastServerTick = incoming.tick;
          }
          if (typeof incoming.food_version === "number" && incoming.food_version !== lastFoodVersion) {
            lastFoodVersion = incoming.food_version;
            pendingFoodClear = true;
            if (incoming.stats && incoming.stats.foods_count === 0) {
              foodsF32 = null;
              foodsU32 = null;
              nFoodsCount = 0;
              pendingFoodClear = false;
            }
          }
          if (incoming.soil_grid) {
            gridW = Number(incoming.soil_grid.grid_w) || 80;
            gridH = Number(incoming.soil_grid.grid_h) || 60;
          }
          if (incoming.obstacles) {
            cachedObstacles = incoming.obstacles;
            staticMinimapDirty = true;
          } else {
            incoming.obstacles = cachedObstacles;
          }
          if (incoming.soil && activeProto !== 2) {
            updateSoilOffscreenLegacyHex(incoming.soil);
            staticMinimapDirty = true;
          }
          if (incoming.eaten_foods && incoming.eaten_foods.length > 0) {
            if (foodsProto === 2 && foodsU32) {
              for (let j = 0; j < incoming.eaten_foods.length; j++) {
                const off = incoming.eaten_foods[j] * WS_V2_FOOD_WORDS;
                if (off + 2 < foodsU32.length) foodsU32[off + 2] = 0xffffffff;
              }
            } else if (foodsF32) {
              for (let j = 0; j < incoming.eaten_foods.length; j++) {
                const off = incoming.eaten_foods[j] * 3;
                if (off + 2 < foodsF32.length) foodsF32[off + 2] = -1.0;
              }
            }
          }

          simState = incoming;
          if (incoming.world && (incoming.world.width !== lastWorldW || incoming.world.height !== lastWorldH)) {
            lastWorldW = incoming.world.width;
            lastWorldH = incoming.world.height;
            resizeWorldCanvas();
            if (!hasRestoredCamera && !hasDeepLinkCameraOverride) {
              fitCameraToWorld();
            } else {
              clampCamera();
            }
          }
          stateDirty = true;
          cameraDirty = true;

          if (typeof msg.running === "boolean" && msg.running !== isRunning) {
            isRunning = msg.running;
            updatePlayPauseButton();
          }
          if (typeof msg.speed === "number" && msg.speed !== currentSpeed) {
            currentSpeed = msg.speed;
            updateActiveSpeedButton(msg.speed);
          }
        }
      } catch (err) {
        console.error("WS parse error:", err);
      }
    };

    socket.onerror = () => {
      if (ws !== socket) return;
      setWsStatus("error", "Verbindungsfehler — versuche erneut…");
    };

    socket.onclose = () => {
      if (ws !== socket) return;
      const baseDelay = Math.min(15000, Math.round(1000 * Math.pow(1.6, wsReconnectAttempt)));
      const jitter = Math.round(Math.random() * 400);
      const delay = baseDelay + jitter;
      wsReconnectAttempt += 1;
      setWsStatus("error", `Verbindung getrennt — Neuverbindung in ${(delay / 1000).toFixed(1)}s`);
      wsReconnectTimer = setTimeout(connectWebSocket, delay);
    };
  }

  // --- Transport Controls, Drawers, Popovers, Map Layers & Dock ---
  const btnPlayPause = document.getElementById("btnPlayPause");
  const playPauseLabel = document.getElementById("playPauseLabel");
  const currentSpeedLabel = document.getElementById("currentSpeedLabel");
  const speedPopover = document.getElementById("speedPopover");
  const worldActionsPopover = document.getElementById("worldActionsPopover");
  const mapLayerPopover = document.getElementById("mapLayerPopover");

  const paramsDrawer = document.getElementById("paramsDrawer");
  const btnToggleParams = document.getElementById("btnToggleParams");
  const btnCloseParams = document.getElementById("btnCloseParams");

  const inspectorDrawer = document.getElementById("inspectorDrawer");
  const btnToggleInspector = document.getElementById("btnToggleInspector");
  const btnCloseInspector = document.getElementById("btnCloseInspector");
  const btnDeselectBlob = document.getElementById("btnDeselectBlob");

  const minimapCard = document.getElementById("minimapCard");
  const btnToggleMinimap = document.getElementById("btnToggleMinimap");
  const btnZenMode = document.getElementById("btnZenMode");
  const btnExitZen = document.getElementById("btnExitZen");

  function hidePopoverSafe(pop) {
    if (!pop) return;
    if (typeof pop.hidePopover === "function") {
      try {
        if (pop.matches(":popover-open")) pop.hidePopover();
      } catch (_) {}
    } else if (pop.classList.contains(":popover-open")) {
      pop.classList.remove(":popover-open");
      pop.dispatchEvent(new CustomEvent("toggle", { detail: { newState: "closed" } }));
    }
  }

  function updatePlayPauseButton() {
    if (!btnPlayPause) return;
    btnPlayPause.setAttribute("aria-pressed", isRunning ? "true" : "false");
    btnPlayPause.setAttribute("aria-label", isRunning ? "Simulation pausieren (Leertaste)" : "Simulation starten (Leertaste)");
    if (playPauseLabel) playPauseLabel.textContent = isRunning ? "Pause" : "Start";
    const svg = btnPlayPause.querySelector("svg");
    if (svg) {
      svg.replaceChildren();
      if (isRunning) {
        const r1 = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        r1.setAttribute("x", "6"); r1.setAttribute("y", "4"); r1.setAttribute("width", "4"); r1.setAttribute("height", "16"); r1.setAttribute("rx", "1");
        const r2 = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        r2.setAttribute("x", "14"); r2.setAttribute("y", "4"); r2.setAttribute("width", "4"); r2.setAttribute("height", "16"); r2.setAttribute("rx", "1");
        svg.append(r1, r2);
      } else {
        const p = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
        p.setAttribute("points", "6 4 20 12 6 20 6 4");
        svg.appendChild(p);
      }
    }
  }

  function updateActiveSpeedButton(speed) {
    currentSpeed = speed;
    if (currentSpeedLabel) currentSpeedLabel.textContent = `${speed}×`;
    document.querySelectorAll(".speed-btn").forEach((b) => {
      const btnSpeed = parseInt(b.getAttribute("data-speed"), 10);
      const match = btnSpeed === speed;
      b.classList.toggle("active", match);
      b.setAttribute("aria-pressed", match ? "true" : "false");
    });
  }

  function setParamsDrawerOpen(open, moveFocus = false) {
    if (!paramsDrawer || !btnToggleParams) return;
    if (open && window.innerWidth <= 768) {
      setInspectorDrawerOpen(false, false);
    }
    paramsDrawer.hidden = !open;
    btnToggleParams.setAttribute("aria-expanded", open ? "true" : "false");
    document.body.classList.toggle("controls-open", open);
    if (open) {
      if (simState) syncSidebarControls(simState);
      if (moveFocus) btnCloseParams?.focus();
    }
  }

  function setInspectorDrawerOpen(open, moveFocus = false) {
    if (!inspectorDrawer || !btnToggleInspector) return;
    if (open && window.innerWidth <= 768) {
      setParamsDrawerOpen(false, false);
    }
    inspectorDrawer.hidden = !open;
    btnToggleInspector.setAttribute("aria-expanded", open ? "true" : "false");
    document.body.classList.toggle("inspector-open", open);
    if (open) {
      if (simState) {
        updateSelectedInspectorV5(simState);
        const chronPanel = document.getElementById("inspPanelChronicle");
        if (chartCtx && chronPanel && !chronPanel.hidden) {
          lastChartSignature = "";
          renderHistoryChart(simState.history || []);
        }
      }
      if (moveFocus) btnCloseInspector?.focus();
    }
  }

  let minimapVisible = typeof savedUiState?.minimapVisible === "boolean" ? savedUiState.minimapVisible : window.innerWidth > 768;
  function setMinimapOpen(open) {
    minimapVisible = Boolean(open);
    if (minimapCard) minimapCard.hidden = !minimapVisible;
    if (btnToggleMinimap) {
      btnToggleMinimap.classList.toggle("btn-active", minimapVisible);
      btnToggleMinimap.setAttribute("aria-pressed", minimapVisible ? "true" : "false");
    }
    document.body.classList.toggle("minimap-open", minimapVisible);
    if (minimapVisible) {
      syncMinimapHiDpi();
      if (simState) renderMinimap(simState, performance.now());
    }
    schedulePersistUiState();
  }
  setMinimapOpen(minimapVisible);

  function setZenMode(enabled) {
    const active = Boolean(enabled);
    document.body.classList.toggle("zen-mode", active);
    if (btnZenMode) btnZenMode.setAttribute("aria-pressed", active ? "true" : "false");
    if (btnExitZen) btnExitZen.hidden = !active;
    announceStatus(active ? "Zen-Modus aktiviert" : "HUD wieder eingeblendet");
  }

  function updateMapLegendUI() {
    const def = getActiveMapLayer();
    setText("activeLayerChip", def.chip);
    setText("mapLegendName", def.name);
    const bar = document.getElementById("mapLegendBar");
    if (bar) bar.style.background = def.gradient;
    setText("mapLegendMin", def.labels[0]);
    setText("mapLegendMid", def.labels[1]);
    setText("mapLegendMax", def.labels[2]);
    const pill = document.getElementById("mapLegendPill");
    if (pill) pill.hidden = !showSoilHeatmap;
    document.body.classList.toggle("legend-open", showSoilHeatmap);
    document.querySelectorAll("[data-map-layer]").forEach((btn) => {
      const match = btn.getAttribute("data-map-layer") === def.id;
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    });
  }

  function selectMapLayer(layerId, closePopover = true) {
    if (!MAP_LAYER_BY_ID.has(layerId)) return;
    activeMapLayerId = layerId;
    if (!showSoilHeatmap) {
      showSoilHeatmap = true;
      const btnHeat = document.getElementById("btnToggleSoilHeatmap");
      if (btnHeat) {
        btnHeat.classList.add("btn-active");
        btnHeat.setAttribute("aria-pressed", "true");
      }
    }
    const def = getActiveMapLayer();
    updateMapLegendUI();
    renderActiveMapLayerOffscreen();
    staticMinimapDirty = true;
    cameraDirty = true;
    sendCommand({ cmd: "set_map_mask", map_mask: def.mask });
    if (closePopover) hidePopoverSafe(mapLayerPopover);
    schedulePersistUiState();
    announceStatus(`Kartenebene: ${def.name}`);
  }

  document.querySelectorAll("[data-map-layer]").forEach((btn) => {
    btn.addEventListener("click", () => selectMapLayer(btn.getAttribute("data-map-layer")));
  });
  updateMapLegendUI();

  // Inspector Sub-Tabs with Full WAI-ARIA Keyboard Roving Tabindex
  const inspectorTablist = document.getElementById("inspectorTablist");
  const inspectorTabs = Array.from(document.querySelectorAll("[data-insp-tab]"));

  function selectInspectorSubTab(tabName, focusTab = false) {
    const agentPanel = document.getElementById("inspPanelAgent");
    const chronPanel = document.getElementById("inspPanelChronicle");
    inspectorTabs.forEach((btn) => {
      const isMatch = btn.getAttribute("data-insp-tab") === tabName;
      btn.setAttribute("aria-selected", isMatch ? "true" : "false");
      btn.tabIndex = isMatch ? 0 : -1;
      if (isMatch && focusTab) btn.focus();
    });
    if (agentPanel) agentPanel.hidden = tabName !== "agent";
    if (chronPanel) chronPanel.hidden = tabName !== "chronicle";
    if (simState) {
      if (tabName === "agent" && simState.selected?.brain && nnCtx) {
        renderNeuralNetwork(simState.selected.brain);
      } else if (tabName === "chronicle" && chartCtx) {
        lastChartSignature = "";
        renderHistoryChart(simState.history || []);
      }
    }
  }

  inspectorTabs.forEach((btn) => {
    btn.addEventListener("click", () => selectInspectorSubTab(btn.getAttribute("data-insp-tab")));
  });

  if (inspectorTablist) {
    inspectorTablist.addEventListener("keydown", (e) => {
      const idx = inspectorTabs.indexOf(document.activeElement);
      if (idx < 0) return;
      let next = -1;
      if (e.key === "ArrowRight") next = (idx + 1) % inspectorTabs.length;
      else if (e.key === "ArrowLeft") next = (idx - 1 + inspectorTabs.length) % inspectorTabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = inspectorTabs.length - 1;
      if (next >= 0) {
        e.preventDefault();
        selectInspectorSubTab(inspectorTabs[next].getAttribute("data-insp-tab"), true);
      }
    });
  }

  if (btnToggleParams) btnToggleParams.addEventListener("click", () => setParamsDrawerOpen(paramsDrawer.hidden, true));
  if (btnCloseParams) btnCloseParams.addEventListener("click", () => { setParamsDrawerOpen(false); btnToggleParams?.focus(); });
  if (btnToggleInspector) btnToggleInspector.addEventListener("click", () => setInspectorDrawerOpen(inspectorDrawer.hidden, true));
  if (btnCloseInspector) btnCloseInspector.addEventListener("click", () => { setInspectorDrawerOpen(false); btnToggleInspector?.focus(); });
  if (btnToggleMinimap) btnToggleMinimap.addEventListener("click", () => setMinimapOpen(!minimapVisible));
  if (btnZenMode) btnZenMode.addEventListener("click", () => { setZenMode(true); btnExitZen?.focus(); });
  if (btnExitZen) btnExitZen.addEventListener("click", () => { setZenMode(false); btnZenMode?.focus(); });

  btnDeselectBlob?.addEventListener("click", () => {
    followSelected = false;
    updateCameraHud();
    sendCommand({ cmd: "select_blob", blob_id: null });
    if (simState) {
      simState.selected = null;
      updateSelectedInspectorV5(simState);
    }
    cameraDirty = true;
    announceStatus("Blob-Auswahl aufgehoben");
  });

  // --- Native Popover aria-expanded sync + CSS Anchor Positioning Fallback (No Unpinned CDN Polyfill) ---
  const supportsNativePopover = Object.hasOwn(HTMLElement.prototype, "popover");
  const fallbackPopovers = [];

  function positionPopoverNearTrigger(pop, trigger, preferAbove = false, alignRightEdge = false) {
    const propTest = preferAbove ? "block-start" : "block-end";
    if (!pop || !trigger || (supportsNativePopover && CSS.supports("position-area", propTest))) return;
    const t = trigger.getBoundingClientRect();
    const p = pop.getBoundingClientRect();
    const fitsAbove = t.top - p.height - 8 >= 8;
    const fitsBelow = t.bottom + p.height + 8 <= window.innerHeight;
    let top;
    if (preferAbove) {
      top = fitsAbove ? t.top - p.height - 8 : (fitsBelow ? t.bottom + 8 : 8);
    } else {
      top = fitsBelow ? t.bottom + 6 : Math.max(8, t.top - p.height - 6);
    }
    const desiredLeft = preferAbove || alignRightEdge ? t.left : t.right - p.width;
    pop.style.top = `${Math.max(8, top)}px`;
    pop.style.left = `${Math.max(8, Math.min(desiredLeft, window.innerWidth - p.width - 8))}px`;
  }

  function setupPopover(pop, trigger, preferAbove = false, alignRightEdge = false) {
    if (!pop || !trigger) return;
    if (supportsNativePopover) {
      pop.addEventListener("toggle", (ev) => {
        const isOpen = ev.newState === "open";
        trigger.setAttribute("aria-expanded", isOpen ? "true" : "false");
        if (isOpen) positionPopoverNearTrigger(pop, trigger, preferAbove, alignRightEdge);
      });
    } else {
      fallbackPopovers.push({ pop, trigger });
      trigger.addEventListener("click", (e) => {
        e.stopPropagation();
        const willOpen = !pop.classList.contains(":popover-open");
        fallbackPopovers.forEach((entry) => {
          if (entry.pop !== pop && entry.pop.classList.contains(":popover-open")) {
            entry.pop.classList.remove(":popover-open");
            entry.trigger.setAttribute("aria-expanded", "false");
          }
        });
        pop.classList.toggle(":popover-open", willOpen);
        trigger.setAttribute("aria-expanded", willOpen ? "true" : "false");
        if (willOpen) positionPopoverNearTrigger(pop, trigger, preferAbove, alignRightEdge);
      });
      pop.addEventListener("toggle", (ev) => {
        const isOpen = ev.detail?.newState === "open";
        trigger.setAttribute("aria-expanded", isOpen ? "true" : "false");
      });
    }
  }

  if (!supportsNativePopover) {
    document.addEventListener("click", (e) => {
      fallbackPopovers.forEach(({ pop, trigger }) => {
        if (pop.classList.contains(":popover-open") && !pop.contains(e.target) && !trigger.contains(e.target)) {
          pop.classList.remove(":popover-open");
          trigger.setAttribute("aria-expanded", "false");
        }
      });
    });
  }

  setupPopover(speedPopover, document.getElementById("btnSpeedMenu"), false, true);
  setupPopover(worldActionsPopover, document.getElementById("btnWorldMenu"), false, false);
  setupPopover(mapLayerPopover, document.getElementById("btnMapLayerMenu"), true, true);

  // --- Toolbar focusgroup roving-tabindex fallback, scroll edge-fade & hover-only interestfor hints ---
  const worldDock = document.getElementById("worldDock");
  if (worldDock) {
    if (!("focusGroup" in HTMLElement.prototype)) {
      const items = Array.from(worldDock.querySelectorAll("button"));
      items.forEach((b, i) => (b.tabIndex = i === 0 ? 0 : -1));
      worldDock.addEventListener("focusin", ({ target }) => {
        if (items.includes(target)) items.forEach((b) => (b.tabIndex = b === target ? 0 : -1));
      });
      worldDock.addEventListener("keydown", (e) => {
        const idx = items.indexOf(document.activeElement);
        if (idx < 0) return;
        const rtl = getComputedStyle(worldDock).direction === "rtl";
        let next = -1;
        if (e.key === "ArrowRight") next = (idx + (rtl ? -1 : 1) + items.length) % items.length;
        else if (e.key === "ArrowLeft") next = (idx + (rtl ? 1 : -1) + items.length) % items.length;
        else if (e.key === "Home") next = 0;
        else if (e.key === "End") next = items.length - 1;
        if (next >= 0) {
          e.preventDefault();
          items[next].focus();
        }
      });
    }

    // Horizontal scroll edge-fade indicators for mobile/narrow screens
    const updateDockScrollFade = () => {
      const maxScroll = worldDock.scrollWidth - worldDock.clientWidth;
      worldDock.classList.toggle("more-start", worldDock.scrollLeft > 4);
      worldDock.classList.toggle("more-end", maxScroll - worldDock.scrollLeft > 4);
    };
    worldDock.addEventListener("scroll", updateDockScrollFade, { passive: true });
    if (typeof ResizeObserver === "function") {
      new ResizeObserver(updateDockScrollFade).observe(worldDock);
    }
    window.addEventListener("resize", updateDockScrollFade);
    updateDockScrollFade();

    // Only attach interestfor hints on hover-capable pointers and NEVER on popover triggers (prevents covering popover items)
    if (
      "interestForElement" in HTMLButtonElement.prototype &&
      CSS.supports("position-area", "block-start") &&
      window.matchMedia("(hover: hover)").matches
    ) {
      worldDock.querySelectorAll("button[title]:not([popovertarget])").forEach((b, i) => {
        const tip = Object.assign(document.createElement("div"), { id: `dock-tip-${i}`, textContent: b.title });
        tip.popover = "hint";
        tip.setAttribute("role", "tooltip");
        b.setAttribute("interestfor", tip.id);
        b.removeAttribute("title");
        document.body.append(tip);
      });
    }
  }

  // --- Native <dialog> Modals (with closedby="any" fallback only when unsupported) ---
  const supportsClosedBy = "closedBy" in HTMLDialogElement.prototype;
  document.querySelectorAll("dialog.app-dialog").forEach((dlg) => {
    dlg.querySelectorAll("[data-dialog-close]").forEach((btn) => {
      btn.addEventListener("click", () => dlg.close("cancel"));
    });
    if (!supportsClosedBy) {
      dlg.addEventListener("click", (e) => {
        if (e.target !== dlg) return;
        const rect = dlg.getBoundingClientRect();
        const outside =
          e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom;
        if (outside) dlg.close("cancel");
      });
    }
  });

  // Modal 1: Presets & World Reset Confirmation
  const resetConfirmDialog = document.getElementById("resetConfirmDialog");
  const presetCardsGrid = document.getElementById("presetCardsGrid");
  const inputResetSeed = document.getElementById("inputResetSeed");
  const btnConfirmReset = document.getElementById("btnConfirmReset");
  let cachedPresets = null;
  let selectedPresetId = "open_ended";

  function renderPresetCards(presets) {
    if (!presetCardsGrid) return;
    presetCardsGrid.replaceChildren();
    const list = Array.isArray(presets) && presets.length > 0 ? presets : FALLBACK_PRESETS;
    if (!list.some((p) => p.id === selectedPresetId)) selectedPresetId = list[0].id;

    list.forEach((p, idx) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "preset-card";
      card.setAttribute("role", "radio");
      card.setAttribute("data-preset-id", p.id);
      const isSelected = p.id === selectedPresetId;
      card.setAttribute("aria-checked", isSelected ? "true" : "false");
      card.tabIndex = isSelected ? 0 : -1;

      const title = document.createElement("div");
      title.className = "preset-card-title";
      title.textContent = p.name || p.id;

      const desc = document.createElement("div");
      desc.className = "preset-card-desc";
      desc.textContent = p.description || "";

      card.append(title, desc);
      if (Array.isArray(p.tags) && p.tags.length > 0) {
        const tagRow = document.createElement("div");
        tagRow.className = "preset-tags";
        p.tags.forEach((t) => {
          const span = document.createElement("span");
          span.className = "preset-tag";
          span.textContent = String(t);
          tagRow.appendChild(span);
        });
        card.appendChild(tagRow);
      }

      card.addEventListener("click", () => {
        selectedPresetId = p.id;
        presetCardsGrid.querySelectorAll(".preset-card").forEach((c) => {
          const match = c.getAttribute("data-preset-id") === selectedPresetId;
          c.setAttribute("aria-checked", match ? "true" : "false");
          c.tabIndex = match ? 0 : -1;
        });
      });

      card.addEventListener("keydown", (e) => {
        const cards = Array.from(presetCardsGrid.querySelectorAll(".preset-card"));
        let next = -1;
        if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (idx + 1) % cards.length;
        else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (idx - 1 + cards.length) % cards.length;
        if (next >= 0) {
          e.preventDefault();
          cards[next].click();
          cards[next].focus();
        }
      });

      presetCardsGrid.appendChild(card);
    });
  }

  async function openResetDialog() {
    hidePopoverSafe(worldActionsPopover);
    if (!resetConfirmDialog) return;
    if (inputResetSeed) inputResetSeed.value = "";
    resetConfirmDialog.showModal();

    if (cachedPresets) {
      renderPresetCards(cachedPresets);
      return;
    }
    try {
      const res = await fetch("/api/presets");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();
      cachedPresets = Array.isArray(json.presets) ? json.presets : FALLBACK_PRESETS;
    } catch (_) {
      cachedPresets = FALLBACK_PRESETS;
    }
    renderPresetCards(cachedPresets);
  }

  resetConfirmDialog?.addEventListener("close", async () => {
    if (resetConfirmDialog.returnValue !== "confirm") return;
    let seed = null;
    const rawSeed = inputResetSeed ? inputResetSeed.value.trim() : "";
    if (rawSeed !== "") {
      const parsed = parseInt(rawSeed, 10);
      if (!Number.isFinite(parsed)) {
        showToast("Ungültiger Seed — bitte eine ganze Zahl eingeben.", "error");
        return;
      }
      seed = parsed;
    }
    const presetMeta = (cachedPresets || FALLBACK_PRESETS).find((p) => p.id === selectedPresetId);
    try {
      await withButtonLoading(btnConfirmReset, () =>
        sendApiCommand({
          cmd: "reset",
          preset: selectedPresetId,
          seed,
        })
      );
      prevBlobU32.fill(0);
      lastFoodVersion = -1;
      lastEventTick = "";
      lastChartSignature = "";
      showToast(`Neue Welt gestartet (${presetMeta ? presetMeta.name : selectedPresetId})`, "ok");
    } catch (err) {
      showToast(`Welt-Neustart fehlgeschlagen: ${err.message}`, "error", 6000);
    }
  });

  document.getElementById("btnResetWorld")?.addEventListener("click", openResetDialog);
  document.getElementById("btnOpenPresetsLab")?.addEventListener("click", openResetDialog);

  // Modal 2: Neural Net Re-Initialization Confirmation
  const netResetConfirmDialog = document.getElementById("netResetConfirmDialog");
  netResetConfirmDialog?.addEventListener("close", async () => {
    if (netResetConfirmDialog.returnValue !== "confirm") return;
    await applyNetworkConfig(true);
  });

  // Modal 3: Checkpoints & Saved Runs
  const checkpointsDialog = document.getElementById("checkpointsDialog");
  const checkpointsList = document.getElementById("checkpointsList");
  const inputCheckpointName = document.getElementById("inputCheckpointName");
  const btnSaveCheckpoint = document.getElementById("btnSaveCheckpoint");
  const btnRefreshCheckpoints = document.getElementById("btnRefreshCheckpoints");

  function formatBytes(bytes) {
    const b = Number(bytes || 0);
    if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
    if (b >= 1024) return `${Math.round(b / 1024)} KB`;
    return `${b} B`;
  }

  function formatTimestamp(mtime) {
    if (!mtime) return "";
    const d = new Date(Number(mtime) > 1e12 ? Number(mtime) : Number(mtime) * 1000);
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleString("de-DE", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
  }

  async function refreshCheckpointsList() {
    if (!checkpointsList) return;
    checkpointsList.replaceChildren();
    const skel = document.createElement("div");
    skel.className = "skeleton-shimmer";
    checkpointsList.appendChild(skel);

    try {
      const res = await fetch("/api/checkpoints");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const items = Array.isArray(data.checkpoints) ? data.checkpoints : [];
      checkpointsList.replaceChildren();

      if (items.length === 0) {
        const empty = document.createElement("div");
        empty.className = "empty-state-box";
        empty.textContent = "Noch keine Checkpoints vorhanden. Speichere oben den aktuellen Zustand der Biosphäre.";
        checkpointsList.appendChild(empty);
        return;
      }

      items.forEach((cp) => {
        const row = document.createElement("div");
        row.className = "checkpoint-row";

        const meta = document.createElement("div");
        meta.className = "checkpoint-meta";

        const nameEl = document.createElement("div");
        nameEl.className = "checkpoint-name";
        nameEl.textContent = cp.name || cp.id || "Unbenannt";

        const subParts = [];
        if (cp.source) subParts.push(cp.source === "checkpoint" ? "Checkpoint" : "Lauf");
        if (cp.day !== undefined && cp.day !== null) subParts.push(`Tag ${cp.day}`);
        if (cp.size_bytes) subParts.push(formatBytes(cp.size_bytes));
        const ts = formatTimestamp(cp.mtime);
        if (ts) subParts.push(ts);

        const subEl = document.createElement("div");
        subEl.className = "checkpoint-sub";
        subEl.textContent = subParts.join(" · ");
        meta.append(nameEl, subEl);

        const actions = document.createElement("div");
        actions.className = "checkpoint-actions";

        const btnLoad = document.createElement("button");
        btnLoad.type = "button";
        btnLoad.className = "btn btn-primary";
        btnLoad.textContent = "Laden";
        btnLoad.addEventListener("click", async () => {
          try {
            await withButtonLoading(btnLoad, async () => {
              const r = await fetch("/api/checkpoints/load", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ id: cp.id || cp.name }),
              });
              const j = await r.json().catch(() => ({}));
              if (!r.ok || j.ok === false) throw new Error(j.error || `HTTP ${r.status}`);
            });
            prevBlobU32.fill(0);
            lastFoodVersion = -1;
            lastEventTick = "";
            lastChartSignature = "";
            checkpointsDialog?.close("loaded");
            showToast(`Checkpoint „${cp.name || cp.id}“ geladen`, "ok");
          } catch (err) {
            showToast(`Laden fehlgeschlagen: ${err.message}`, "error", 6000);
          }
        });
        actions.appendChild(btnLoad);

        if (cp.source === "checkpoint") {
          const btnDel = document.createElement("button");
          btnDel.type = "button";
          btnDel.className = "btn";
          btnDel.textContent = "Löschen";
          btnDel.addEventListener("click", async () => {
            try {
              await withButtonLoading(btnDel, async () => {
                const targetName = encodeURIComponent(cp.name || cp.id);
                const r = await fetch(`/api/checkpoints/${targetName}`, { method: "DELETE" });
                const j = await r.json().catch(() => ({}));
                if (!r.ok || j.ok === false) throw new Error(j.error || `HTTP ${r.status}`);
              });
              showToast(`Checkpoint „${cp.name || cp.id}“ gelöscht`, "info");
              await refreshCheckpointsList();
            } catch (err) {
              showToast(`Löschen fehlgeschlagen: ${err.message}`, "error", 6000);
            }
          });
          actions.appendChild(btnDel);
        }

        row.append(meta, actions);
        checkpointsList.appendChild(row);
      });
    } catch (err) {
      checkpointsList.replaceChildren();
      const empty = document.createElement("div");
      empty.className = "empty-state-box";
      empty.textContent = `Checkpoints konnten nicht geladen werden (${err.message}).`;
      checkpointsList.appendChild(empty);
    }
  }

  document.getElementById("btnOpenCheckpoints")?.addEventListener("click", () => {
    hidePopoverSafe(worldActionsPopover);
    if (!checkpointsDialog) return;
    checkpointsDialog.showModal();
    refreshCheckpointsList();
  });

  btnSaveCheckpoint?.addEventListener("click", async () => {
    const name = inputCheckpointName ? inputCheckpointName.value.trim() : "";
    try {
      await withButtonLoading(btnSaveCheckpoint, async () => {
        const res = await fetch("/api/checkpoints/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(name ? { name } : {}),
        });
        const j = await res.json().catch(() => ({}));
        if (!res.ok || j.ok === false) throw new Error(j.error || `HTTP ${res.status}`);
      });
      if (inputCheckpointName) inputCheckpointName.value = "";
      showToast(name ? `Checkpoint „${name}“ gespeichert` : "Checkpoint gespeichert", "ok");
      await refreshCheckpointsList();
    } catch (err) {
      showToast(`Speichern fehlgeschlagen: ${err.message}`, "error", 6000);
    }
  });

  btnRefreshCheckpoints?.addEventListener("click", () => {
    withButtonLoading(btnRefreshCheckpoints, refreshCheckpointsList);
  });

  // Modal 4: World Legend, Glossary & Shortcuts (?)
  const helpLegendDialog = document.getElementById("helpLegendDialog");
  function openHelpDialog() {
    hidePopoverSafe(worldActionsPopover);
    if (!helpLegendDialog || helpLegendDialog.open) return;
    helpLegendDialog.showModal();
  }
  document.getElementById("btnOpenHelp")?.addEventListener("click", openHelpDialog);
  document.getElementById("btnOpenHelpMenu")?.addEventListener("click", openHelpDialog);

  // Mobile Menu Shortcuts
  document.getElementById("btnZenMenu")?.addEventListener("click", () => {
    hidePopoverSafe(worldActionsPopover);
    setZenMode(true);
    btnExitZen?.focus();
  });

  // --- Transport Controls ---
  if (btnPlayPause) {
    btnPlayPause.addEventListener("click", () => {
      isRunning = !isRunning;
      updatePlayPauseButton();
      sendCommand({ cmd: "set_running", running: isRunning });
      cameraDirty = true;
      announceStatus(isRunning ? "Simulation läuft" : "Simulation pausiert");
    });
  }

  function triggerStepTick() {
    isRunning = false;
    updatePlayPauseButton();
    sendCommand({ cmd: "step_once", steps: 1 });
    cameraDirty = true;
  }
  document.getElementById("btnStepTick")?.addEventListener("click", triggerStepTick);
  document.getElementById("btnStepTickMenu")?.addEventListener("click", () => {
    triggerStepTick();
    hidePopoverSafe(speedPopover);
  });

  const btnStepDay = document.getElementById("btnStepDay");
  btnStepDay?.addEventListener("click", async () => {
    isRunning = false;
    updatePlayPauseButton();
    const tpd = simState ? simState.ticks_per_day : 600;
    const rem = simState && simState.tick_in_day > 0 ? tpd - simState.tick_in_day : tpd;
    try {
      await withButtonLoading(btnStepDay, () => sendApiCommand({ cmd: "step_once", steps: rem }));
      cameraDirty = true;
    } catch (err) {
      showToast(`Tages-Schritt fehlgeschlagen: ${err.message}`, "error");
    }
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const speed = parseInt(btn.getAttribute("data-speed"), 10);
      updateActiveSpeedButton(speed);
      sendCommand({ cmd: "set_speed", speed });
      hidePopoverSafe(speedPopover);
    });
  });

  // God tools
  function selectGodTool(toolName) {
    document.querySelectorAll(".god-tool-btn").forEach((b) => {
      const match = b.getAttribute("data-tool") === toolName;
      b.classList.toggle("btn-active", match);
      b.setAttribute("aria-pressed", match ? "true" : "false");
    });
    currentTool = toolName;
  }

  document.querySelectorAll(".god-tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectGodTool(btn.getAttribute("data-tool")));
  });

  const btnToggleVision = document.getElementById("btnToggleVision");
  function syncVisionToggleUI() {
    if (!btnToggleVision) return;
    btnToggleVision.classList.toggle("btn-active", showVisionLines);
    btnToggleVision.setAttribute("aria-pressed", showVisionLines ? "true" : "false");
  }
  syncVisionToggleUI();
  btnToggleVision?.addEventListener("click", () => {
    showVisionLines = !showVisionLines;
    syncVisionToggleUI();
    cameraDirty = true;
    schedulePersistUiState();
    announceStatus(showVisionLines ? "Sensorik-Overlay aktiviert" : "Sensorik-Overlay ausgeblendet");
  });

  const btnToggleSoilHeatmap = document.getElementById("btnToggleSoilHeatmap");
  function syncHeatmapToggleUI() {
    if (!btnToggleSoilHeatmap) return;
    btnToggleSoilHeatmap.classList.toggle("btn-active", showSoilHeatmap);
    btnToggleSoilHeatmap.setAttribute("aria-pressed", showSoilHeatmap ? "true" : "false");
    updateMapLegendUI();
  }
  syncHeatmapToggleUI();
  btnToggleSoilHeatmap?.addEventListener("click", () => {
    showSoilHeatmap = !showSoilHeatmap;
    syncHeatmapToggleUI();
    staticMinimapDirty = true;
    cameraDirty = true;
    schedulePersistUiState();
    announceStatus(showSoilHeatmap ? "Karten-Heatmap eingeblendet" : "Karten-Heatmap ausgeblendet");
  });

  const btnToggleGuildColors = document.getElementById("btnToggleGuildColors");
  const guildLegendPill = document.getElementById("guildLegendPill");
  function setGuildColorsEnabled(enabled, announce = true) {
    showGuildColors = Boolean(enabled);
    if (btnToggleGuildColors) {
      btnToggleGuildColors.classList.toggle("btn-active", showGuildColors);
      btnToggleGuildColors.setAttribute("aria-pressed", showGuildColors ? "true" : "false");
    }
    if (guildLegendPill) guildLegendPill.hidden = !showGuildColors;
    cameraDirty = true;
    schedulePersistUiState();
    if (announce) {
      announceStatus(showGuildColors ? "Trophische Gilden-Farben aktiviert" : "Trophische Gilden-Farben deaktiviert");
    }
  }
  setGuildColorsEnabled(showGuildColors, false);
  btnToggleGuildColors?.addEventListener("click", () => setGuildColorsEnabled(!showGuildColors));

  // Camera HUD Controls
  document.getElementById("btnCamFollow")?.addEventListener("click", () => {
    if (!followSelected && !(simState && simState.selected && simState.selected.blob)) {
      showToast("Wähle zuerst einen Blob per Klick aus, um ihm zu folgen.", "info", 3200);
      return;
    }
    followSelected = !followSelected;
    if (followSelected && camZoom < 0.55) camZoom = 0.65;
    clampCamera();
  });

  document.getElementById("btnCamFit")?.addEventListener("click", () => {
    followSelected = false;
    fitCameraToWorld();
  });

  document.getElementById("btnCamZoomIn")?.addEventListener("click", () => {
    camZoom *= 1.25;
    clampCamera();
  });

  document.getElementById("btnCamZoomOut")?.addEventListener("click", () => {
    camZoom /= 1.25;
    clampCamera();
  });

  // --- Canvas Panning, Multi-Touch Pinch-Zoom & Wheel Zoom ---
  if (worldCanvas) {
    worldCanvas.addEventListener("pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button !== 0 && e.button !== 1) return;
      try {
        worldCanvas.setPointerCapture(e.pointerId);
      } catch (_) {}
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        isPinching = true;
        isPanning = false;
        pointerMovedDist = 999; // suppress tap-click after pinch
        pinchStartDist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        pinchStartZoom = camZoom;
        const midX = (pts[0].x + pts[1].x) * 0.5;
        const midY = (pts[0].y + pts[1].y) * 0.5;
        const anchor = canvasToWorld(midX, midY);
        pinchAnchorWx = anchor.wx;
        pinchAnchorWy = anchor.wy;
        followSelected = false;
      } else if (activePointers.size === 1) {
        isPinching = false;
        isPanning = true;
        pointerMovedDist = 0;
        panStartScreenX = e.clientX;
        panStartScreenY = e.clientY;
        panStartCamX = camX;
        panStartCamY = camY;
      }
    });

    worldCanvas.addEventListener("pointermove", (e) => {
      if (!activePointers.has(e.pointerId)) return;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (isPinching && activePointers.size >= 2) {
        const pts = Array.from(activePointers.values());
        const dist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        const midX = (pts[0].x + pts[1].x) * 0.5;
        const midY = (pts[0].y + pts[1].y) * 0.5;
        const rect = worldCanvas.getBoundingClientRect();
        const cx = midX - rect.left;
        const cy = midY - rect.top;
        camZoom = Math.max(getMinZoom(), Math.min(2.8, pinchStartZoom * (dist / pinchStartDist)));
        camX = pinchAnchorWx - (cx - worldCssW * 0.5) / camZoom;
        camY = pinchAnchorWy - (cy - worldCssH * 0.5) / camZoom;
        clampCamera();
        return;
      }

      if (isPanning && activePointers.size === 1) {
        const dx = e.clientX - panStartScreenX;
        const dy = e.clientY - panStartScreenY;
        pointerMovedDist = Math.hypot(dx, dy);
        if (pointerMovedDist > 4) {
          followSelected = false;
          camX = panStartCamX - dx / camZoom;
          camY = panStartCamY - dy / camZoom;
          clampCamera();
        }
      }
    });

    const releasePointer = (e) => {
      if (activePointers.has(e.pointerId)) {
        activePointers.delete(e.pointerId);
      }
      if (activePointers.size < 2) isPinching = false;
      if (activePointers.size === 0) isPanning = false;
      else if (activePointers.size === 1) {
        const rem = Array.from(activePointers.values())[0];
        isPanning = true;
        panStartScreenX = rem.x;
        panStartScreenY = rem.y;
        panStartCamX = camX;
        panStartCamY = camY;
      }
    };
    worldCanvas.addEventListener("pointerup", releasePointer);
    worldCanvas.addEventListener("pointercancel", releasePointer);

    worldCanvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const before = canvasToWorld(e.clientX, e.clientY);
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        camZoom = Math.max(getMinZoom(), Math.min(2.8, camZoom * factor));
        if (!followSelected) {
          camX = before.wx - (before.cx - worldCssW * 0.5) / camZoom;
          camY = before.wy - (before.cy - worldCssH * 0.5) / camZoom;
        }
        clampCamera();
      },
      { passive: false }
    );
  }

  // Smooth window-level minimap dragging
  window.addEventListener("pointermove", (e) => {
    if (isMinimapDragging) jumpCameraFromMinimap(e);
  });

  window.addEventListener("pointerup", () => {
    isMinimapDragging = false;
  });

  // --- Keyboard Shortcuts (Guarded against Modifiers, Open Dialogs & Open Popovers) ---
  const toolShortcutMap = {
    "1": "inspect",
    "2": "spawn_food",
    "3": "toggle_rock",
    "4": "spawn_blob",
    "5": "trigger_disturbance",
  };
  const shiftLayerCodeMap = {
    Digit1: "soil",
    Digit2: "minerals",
    Digit3: "temp_ice",
    Digit4: "elevation",
    Digit5: "pheromones",
    Digit6: "toxins",
    Digit7: "spores",
    Digit8: "shelters",
  };

  function hasOpenPopover() {
    if (supportsNativePopover) {
      return Boolean(document.querySelector('[popover="auto"]:popover-open'));
    }
    return Boolean(document.querySelector('[popover="auto"].\\:popover-open'));
  }

  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector("dialog[open]")) return;

    const tag = e.target && e.target.tagName ? e.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "select" || tag === "textarea" || e.target?.isContentEditable) return;

    if (e.key === "Escape") {
      if (hasOpenPopover()) {
        if (!supportsNativePopover) {
          fallbackPopovers.forEach(({ pop, trigger }) => {
            pop.classList.remove(":popover-open");
            trigger.setAttribute("aria-expanded", "false");
          });
        }
        return; // Let popover light-dismiss handle Esc without closing drawers
      }
      if (document.body.classList.contains("zen-mode")) {
        setZenMode(false);
        return;
      }
      let closed = false;
      if (paramsDrawer && !paramsDrawer.hidden) { setParamsDrawerOpen(false); closed = true; }
      if (inspectorDrawer && !inspectorDrawer.hidden) { setInspectorDrawerOpen(false); closed = true; }
      if (closed) return;
    }

    if (e.key === "?") {
      e.preventDefault();
      openHelpDialog();
      return;
    }

    if (e.shiftKey && shiftLayerCodeMap[e.code]) {
      e.preventDefault();
      selectMapLayer(shiftLayerCodeMap[e.code]);
      return;
    }

    if (e.key === "l" || e.key === "L") {
      const idx = MAP_LAYERS.findIndex((l) => l.id === activeMapLayerId);
      const nextLayer = MAP_LAYERS[(idx + 1) % MAP_LAYERS.length];
      selectMapLayer(nextLayer.id);
      return;
    }

    if (e.key === " ") {
      if (tag === "button" || tag === "a" || tag === "summary" || e.target?.getAttribute?.("role") === "tab") return;
      e.preventDefault();
      btnPlayPause?.click();
      return;
    }

    if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      camZoom *= 1.25;
      clampCamera();
      return;
    }
    if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      camZoom /= 1.25;
      clampCamera();
      return;
    }

    if (e.key === "p" || e.key === "P") { setParamsDrawerOpen(paramsDrawer.hidden, true); return; }
    if (e.key === "i" || e.key === "I") { setInspectorDrawerOpen(inspectorDrawer.hidden, true); return; }
    if (e.key === "m" || e.key === "M") { setMinimapOpen(!minimapVisible); return; }
    if (e.key === "h" || e.key === "H") { btnToggleSoilHeatmap?.click(); return; }
    if (e.key === "g" || e.key === "G") { setGuildColorsEnabled(!showGuildColors); return; }
    if (e.key === "v" || e.key === "V") { btnToggleVision?.click(); return; }
    if (e.key === "z" || e.key === "Z") { setZenMode(!document.body.classList.contains("zen-mode")); return; }
    if (e.key === "0") { followSelected = false; fitCameraToWorld(); return; }
    if (!e.shiftKey && toolShortcutMap[e.key]) { selectGodTool(toolShortcutMap[e.key]); return; }

    if (e.target?.closest?.('[role="toolbar"], [role="tablist"]')) return;
    const step = 110 / camZoom;
    if (e.key === "w" || e.key === "W" || e.key === "ArrowUp") {
      followSelected = false; camY -= step; clampCamera();
    } else if (e.key === "s" || e.key === "S" || e.key === "ArrowDown") {
      followSelected = false; camY += step; clampCamera();
    } else if (e.key === "a" || e.key === "A" || e.key === "ArrowLeft") {
      followSelected = false; camX -= step; clampCamera();
    } else if (e.key === "d" || e.key === "D" || e.key === "ArrowRight") {
      followSelected = false; camX += step; clampCamera();
    } else if (e.key === "f" || e.key === "F") {
      document.getElementById("btnCamFollow")?.click();
    }
  });

  function jumpCameraFromMinimap(e) {
    if (!minimapCanvas) return;
    const rect = minimapCanvas.getBoundingClientRect();
    const rx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const ry = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const { w, h } = getWorldSize();
    followSelected = false;
    camX = rx * w;
    camY = ry * h;
    clampCamera();
  }

  if (minimapCanvas) {
    minimapCanvas.addEventListener("pointerdown", (e) => {
      isMinimapDragging = true;
      jumpCameraFromMinimap(e);
    });
  }

  function findNearestBlobAt(wx, wy, maxRadius) {
    if (nBlobsCount <= 0) return null;
    let bestId = null;
    let bestDistSq = maxRadius * maxRadius;
    for (let i = 0; i < nBlobsCount; i++) {
      const off = i * WS_V2_BLOB_WORDS;
      const dx = currBlobF32[off] - wx;
      const dy = currBlobF32[off + 1] - wy;
      const d2 = dx * dx + dy * dy;
      if (d2 <= bestDistSq) {
        bestDistSq = d2;
        bestId = currBlobU32[off + 5];
      }
    }
    return bestId;
  }

  worldCanvas?.addEventListener("click", (e) => {
    if (pointerMovedDist > 6) return;
    const { wx, wy } = canvasToWorld(e.clientX, e.clientY);
    if (currentTool === "inspect") {
      const pickRadius = Math.max(85, 32 / camZoom);
      const hitId = findNearestBlobAt(wx, wy, pickRadius);
      if (hitId !== null) {
        sendCommand({
          cmd: "select_blob",
          blob_id: hitId,
          x: wx,
          y: wy,
          pick_radius: pickRadius,
        });
        selectInspectorSubTab("agent");
        setInspectorDrawerOpen(true, false);
      } else {
        // Clicked empty space: cleanly deselect without forcing Inspector open
        followSelected = false;
        updateCameraHud();
        sendCommand({ cmd: "select_blob", blob_id: null });
        if (simState) {
          simState.selected = null;
          updateSelectedInspectorV5(simState);
        }
        cameraDirty = true;
      }
    } else {
      sendCommand({ cmd: "god_action", tool: currentTool, x: wx, y: wy });
    }
  });

  // --- Neural Architecture Controls (48x16 + P5) ---
  const sliderNetDepth = document.getElementById("sliderNetDepth");
  const sliderNetWidth = document.getElementById("sliderNetWidth");
  const sliderRecurrentDim = document.getElementById("sliderRecurrentDim");
  const chkBaldwin = document.getElementById("chkBaldwin");
  const chkComplexification = document.getElementById("chkComplexification");
  const chkGatedRecurrence = document.getElementById("chkGatedRecurrence");
  const chkAbcdPlasticity = document.getElementById("chkAbcdPlasticity");
  const chkWiringCost = document.getElementById("chkWiringCost");
  const selectActivation = document.getElementById("selectActivation");
  const inputCustomLayers = document.getElementById("inputCustomLayers");
  const customLayersError = document.getElementById("customLayersError");

  [
    [sliderNetDepth, "valNetDepth"],
    [sliderNetWidth, "valNetWidth"],
    [sliderRecurrentDim, "valRecurrentDim"],
  ].forEach(([slider, valId]) => {
    if (!slider) return;
    slider.setAttribute("autocomplete", "off");
    syncSliderVisualVars(slider);
    slider.addEventListener("input", () => {
      syncSliderVisualVars(slider);
      setText(valId, slider.value);
      slider.setAttribute("aria-valuetext", slider.value);
    });
    slider.addEventListener("change", () => slider.blur());
  });

  function validateCustomLayers() {
    const raw = inputCustomLayers ? inputCustomLayers.value.trim() : "";
    if (!raw) {
      if (customLayersError) customLayersError.hidden = true;
      inputCustomLayers?.removeAttribute("aria-invalid");
      return { valid: true, normalized: "" };
    }
    const parts = raw.split(",").map((s) => s.trim()).filter((s) => s.length > 0);
    const parsed = [];
    for (const part of parts) {
      if (!/^\d+$/.test(part)) {
        const msg = `Ungültige Layer-Breite „${part}“ — bitte ganze Zahlen (4–256) mit Komma trennen, z.B. 64, 32.`;
        if (customLayersError) {
          customLayersError.textContent = msg;
          customLayersError.hidden = false;
        }
        inputCustomLayers?.setAttribute("aria-invalid", "true");
        return { valid: false, error: msg };
      }
      const n = parseInt(part, 10);
      if (n < 4 || n > 256) {
        const msg = `Layer-Breite ${n} außerhalb 4–256.`;
        if (customLayersError) {
          customLayersError.textContent = msg;
          customLayersError.hidden = false;
        }
        inputCustomLayers?.setAttribute("aria-invalid", "true");
        return { valid: false, error: msg };
      }
      parsed.push(n);
    }
    if (parsed.length > 6) {
      const msg = "Maximal 6 eigene Hidden-Layer erlaubt.";
      if (customLayersError) {
        customLayersError.textContent = msg;
        customLayersError.hidden = false;
      }
      inputCustomLayers?.setAttribute("aria-invalid", "true");
      return { valid: false, error: msg };
    }
    if (customLayersError) customLayersError.hidden = true;
    inputCustomLayers?.removeAttribute("aria-invalid");
    return { valid: true, normalized: parsed.join(", ") };
  }

  inputCustomLayers?.addEventListener("input", () => {
    if (customLayersError && !customLayersError.hidden) validateCustomLayers();
  });

  async function applyNetworkConfig(resetWeights) {
    const check = validateCustomLayers();
    if (!check.valid) {
      inputCustomLayers?.focus();
      showToast(check.error, "error", 5000);
      return;
    }
    const targetBtn = document.getElementById(resetWeights ? "btnApplyNetReset" : "btnApplyNetMigrate");
    try {
      await withButtonLoading(targetBtn, () =>
        sendApiCommand({
          cmd: "update_network",
          depth: parseInt(sliderNetDepth?.value || "2", 10),
          width: parseInt(sliderNetWidth?.value || "48", 10),
          activation: selectActivation?.value || "tanh",
          custom_layers: check.normalized,
          recurrent_dim: parseInt(sliderRecurrentDim?.value || "16", 10),
          baldwin_plasticity: chkBaldwin ? chkBaldwin.checked : true,
          complexification: chkComplexification ? chkComplexification.checked : true,
          gated_recurrence: chkGatedRecurrence ? chkGatedRecurrence.checked : true,
          abcd_plasticity: chkAbcdPlasticity ? chkAbcdPlasticity.checked : true,
          wiring_cost_enabled: chkWiringCost ? chkWiringCost.checked : true,
          reset_weights: resetWeights,
        })
      );
      showToast(resetWeights ? "Gehirne neu initialisiert" : "Netz-Architektur live angepasst", "ok");
    } catch (err) {
      showToast(`Netz-Anpassung fehlgeschlagen: ${err.message}`, "error", 6000);
    }
  }

  document.getElementById("btnApplyNetMigrate")?.addEventListener("click", () => applyNetworkConfig(false));
  document.getElementById("btnApplyNetReset")?.addEventListener("click", () => {
    const check = validateCustomLayers();
    if (!check.valid) {
      inputCustomLayers?.focus();
      showToast(check.error, "error", 5000);
      return;
    }
    if (netResetConfirmDialog) {
      netResetConfirmDialog.showModal();
    } else {
      applyNetworkConfig(true);
    }
  });

  // --- Debounced Slider Command Sender ---
  const sliderSendTimers = new Map();
  function sendSliderDebounced(timerKey, payload, immediate = false) {
    if (sliderSendTimers.has(timerKey)) {
      clearTimeout(sliderSendTimers.get(timerKey));
      sliderSendTimers.delete(timerKey);
    }
    if (immediate) {
      sendCommand(payload);
    } else {
      sliderSendTimers.set(
        timerKey,
        setTimeout(() => {
          sliderSendTimers.delete(timerKey);
          sendCommand(payload);
        }, 120)
      );
    }
  }

  // --- Training & Evolution Sliders ---
  const prefDisplayMap = {
    learning_rate: { id: "valLearningRate", decimals: 3 },
    mutation_rate: { id: "valMutRate", decimals: 2 },
    mutation_strength: { id: "valMutStrength", decimals: 2 },
  };

  document.querySelectorAll(".pref-slider").forEach((slider) => {
    syncSliderVisualVars(slider);
    const emit = (immediate) => {
      syncSliderVisualVars(slider);
      const key = slider.getAttribute("data-key");
      const val = parseFloat(slider.value);
      const cfg = prefDisplayMap[key];
      if (cfg) {
        const formatted = val.toFixed(cfg.decimals);
        setText(cfg.id, formatted);
        slider.setAttribute("aria-valuetext", formatted);
      }
      sendSliderDebounced(`pref:${key}`, { cmd: "update_prefs", prefs: { [key]: val } }, immediate);
    };
    slider.addEventListener("input", () => emit(false));
    slider.addEventListener("change", () => {
      emit(true);
      slider.blur();
    });
  });

  // --- Open-Ended Ecology, Climate & P1-P8 Controls ---
  function syncDaysYearPresetButtons(dpy) {
    const rounded = Math.round(Number(dpy || 120));
    document.querySelectorAll(".days-year-preset-btn").forEach((btn) => {
      const match = parseInt(btn.getAttribute("data-dpy"), 10) === rounded;
      btn.classList.toggle("btn-active", match);
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    });
  }

  const worldSliderBindings = [
    { id: "sliderDaysPerYear", valId: "valDaysPerYear", field: "days_per_year", fmt: (v) => String(Math.round(v)), intVal: true },
    { id: "sliderWeightDecay", valId: "valWeightDecay", field: "weight_decay_per_day", fmt: (v) => v.toFixed(4) },
    { id: "sliderFoodSpawn", valId: "valFoodSpawn", field: "daily_food_spawn", fmt: (v) => String(Math.round(v)), intVal: true },
    { id: "sliderClimateVar", valId: "valClimateVar", field: "climate_variability", fmt: (v) => v.toFixed(2) },
    { id: "sliderDisturbanceRate", valId: "valDisturbanceRate", field: "disturbance_rate_per_day", fmt: (v) => v.toFixed(2) },
    { id: "sliderLandscapeWander", valId: "valLandscapeWander", field: "landscape_wander", fmt: (v) => v.toFixed(3) },
    { id: "sliderMaxPopCap", valId: "valMaxPopCap", field: "max_population_cap", fmt: (v) => (v <= 0 ? "Unbegrenzt" : String(Math.round(v))), intVal: true },
    { id: "sliderInitialBlobs", valId: "valInitialBlobs", field: "initial_blobs", fmt: (v) => String(Math.round(v)), intVal: true },
    { id: "sliderTicksPerDay", valId: "valTicksPerDay", field: "ticks_per_day", fmt: (v) => String(Math.round(v)), intVal: true },
  ];

  worldSliderBindings.forEach((b) => {
    const el = document.getElementById(b.id);
    if (!el) return;
    syncSliderVisualVars(el);
    const emit = (immediate) => {
      syncSliderVisualVars(el);
      const raw = b.intVal ? parseInt(el.value, 10) : parseFloat(el.value);
      const txt = b.fmt(raw);
      setText(b.valId, txt);
      el.setAttribute("aria-valuetext", txt);
      if (b.field === "days_per_year") {
        setText("daysPerYearBadge", `${raw} d/Yr`);
        syncDaysYearPresetButtons(raw);
      }
      sendSliderDebounced(`world:${b.field}`, { cmd: "update_world", world: { [b.field]: raw } }, immediate);
    };
    el.addEventListener("input", () => emit(false));
    el.addEventListener("change", () => {
      emit(true);
      el.blur();
    });
  });

  document.querySelectorAll(".days-year-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const dpy = parseInt(btn.getAttribute("data-dpy"), 10);
      const sl = document.getElementById("sliderDaysPerYear");
      if (sl) {
        sl.value = String(dpy);
        syncSliderVisualVars(sl);
      }
      setText("valDaysPerYear", String(dpy));
      setText("daysPerYearBadge", `${dpy} d/Yr`);
      syncDaysYearPresetButtons(dpy);
      sendCommand({ cmd: "update_world", world: { days_per_year: dpy } });
    });
  });

  document.querySelectorAll(".world-bool-switch").forEach((chk) => {
    chk.addEventListener("change", () => {
      const key = chk.getAttribute("data-key");
      if (!key) return;
      sendCommand({ cmd: "update_world", world: { [key]: chk.checked } });
    });
  });

  // --- Export & Import JSON (with error checks, delayed revoke & user toasts) ---
  const btnExportJson = document.getElementById("btnExportJson");
  btnExportJson?.addEventListener("click", async () => {
    try {
      await withButtonLoading(btnExportJson, async () => {
        const res = await fetch("/api/export");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `blob_open_ended_tag_${data.day || 1}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
      });
      hidePopoverSafe(worldActionsPopover);
      showToast("Population als JSON exportiert", "ok");
    } catch (err) {
      showToast(`Export fehlgeschlagen: ${err.message}`, "error", 6000);
    }
  });

  const fileImportInput = document.getElementById("fileImportInput");
  const btnImportJson = document.getElementById("btnImportJson");
  btnImportJson?.addEventListener("click", () => fileImportInput?.click());
  fileImportInput?.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      let json;
      try {
        json = JSON.parse(await file.text());
      } catch (_) {
        throw new Error("Datei enthält kein gültiges JSON.");
      }
      await withButtonLoading(btnImportJson, async () => {
        const res = await fetch("/api/import", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(json),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || data.ok === false) {
          throw new Error(data.error || `HTTP ${res.status}`);
        }
      });
      prevBlobU32.fill(0);
      lastFoodVersion = -1;
      hidePopoverSafe(worldActionsPopover);
      showToast("JSON-Population erfolgreich importiert", "ok");
    } catch (err) {
      showToast(`Import fehlgeschlagen: ${err.message}`, "error", 6000);
    } finally {
      e.target.value = "";
    }
  });

  const selectChartModeEl = document.getElementById("selectChartMode");
  let lastEventTick = "";
  let lastChartSignature = "";

  selectChartModeEl?.addEventListener("change", () => {
    lastChartSignature = "";
    if (simState) renderHistoryChart(simState.history || []);
  });

  function syncSidebarControls(state) {
    if (!state) return;
    if (state.world) {
      const w = state.world;
      setText("worldDimBadge", `${Math.round(w.width)}×${Math.round(w.height)}`);
      if (w.days_per_year !== undefined) {
        setText("daysPerYearBadge", `${Math.round(w.days_per_year)} d/Yr`);
        syncDaysYearPresetButtons(w.days_per_year);
      }
      worldSliderBindings.forEach((b) => {
        const el = document.getElementById(b.id);
        const val = w[b.field] !== undefined ? w[b.field] : (b.field === "ticks_per_day" ? state.ticks_per_day : undefined);
        if (el && val !== undefined && document.activeElement !== el) {
          el.value = String(val);
          syncSliderVisualVars(el);
          setText(b.valId, b.fmt(Number(val)));
        }
      });
      document.querySelectorAll(".world-bool-switch").forEach((chk) => {
        const key = chk.getAttribute("data-key");
        if (key && typeof w[key] === "boolean" && document.activeElement !== chk) {
          chk.checked = Boolean(w[key]);
        }
      });
    }
    if (state.prefs) {
      document.querySelectorAll(".pref-slider").forEach((el) => {
        const key = el.getAttribute("data-key");
        if (state.prefs[key] !== undefined && document.activeElement !== el) {
          el.value = String(state.prefs[key]);
          syncSliderVisualVars(el);
          const cfg = prefDisplayMap[key];
          if (cfg) setText(cfg.id, Number(state.prefs[key]).toFixed(cfg.decimals));
        }
      });
    }
    if (state.net_cfg) {
      const nc = state.net_cfg;
      if (sliderNetDepth && nc.depth !== undefined && document.activeElement !== sliderNetDepth) {
        sliderNetDepth.value = String(nc.depth);
        syncSliderVisualVars(sliderNetDepth);
        setText("valNetDepth", String(nc.depth));
      }
      if (sliderNetWidth && nc.width !== undefined && document.activeElement !== sliderNetWidth) {
        sliderNetWidth.value = String(Math.min(Number(sliderNetWidth.max || 256), Number(nc.width)));
        syncSliderVisualVars(sliderNetWidth);
        setText("valNetWidth", String(nc.width));
      }
      if (sliderRecurrentDim && nc.recurrent_dim !== undefined && document.activeElement !== sliderRecurrentDim) {
        sliderRecurrentDim.value = String(nc.recurrent_dim);
        syncSliderVisualVars(sliderRecurrentDim);
        setText("valRecurrentDim", String(nc.recurrent_dim));
      }
      const boolNetMap = [
        [chkBaldwin, "baldwin_plasticity"],
        [chkComplexification, "complexification"],
        [chkGatedRecurrence, "gated_recurrence"],
        [chkAbcdPlasticity, "abcd_plasticity"],
        [chkWiringCost, "wiring_cost_enabled"],
      ];
      for (const [el, k] of boolNetMap) {
        if (el && typeof nc[k] === "boolean" && document.activeElement !== el) {
          el.checked = Boolean(nc[k]);
        }
      }
      if (selectActivation && nc.activation && document.activeElement !== selectActivation) {
        selectActivation.value = nc.activation;
      }
      if (inputCustomLayers && typeof nc.custom_layers === "string" && document.activeElement !== inputCustomLayers) {
        inputCustomLayers.value = nc.custom_layers;
      }
    }
  }

  function renderEventFeedSafe(events) {
    const evContainer = document.getElementById("eventFeedContainer");
    if (!events || events.length === 0) {
      setText("eventsCountBadge", "0");
      if (evContainer && lastEventTick !== "EMPTY") {
        lastEventTick = "EMPTY";
        evContainer.replaceChildren();
        const empty = document.createElement("div");
        empty.className = "event-item";
        empty.textContent = "Warte auf erste Ereignisse…";
        evContainer.appendChild(empty);
      }
      return;
    }
    setText("eventsCountBadge", String(events.length));
    if (!evContainer) return;
    const newest = events[events.length - 1];
    const eventSig = `${events.length}:${newest.tick}:${newest.message || newest.msg || ""}`;
    if (eventSig === lastEventTick) return;
    lastEventTick = eventSig;
    evContainer.replaceChildren();
    for (const ev of events.slice().reverse()) {
      const item = document.createElement("div");
      item.className = "event-item";
      const daySpan = document.createElement("span");
      daySpan.className = "ev-day";
      daySpan.textContent = `[T${ev.day}]`;
      item.append(daySpan, document.createTextNode(ev.message || ev.msg || ""));
      evContainer.appendChild(item);
    }
  }

  function formatDriftCompact(val) {
    const num = Number(val || 0);
    const abs = Math.abs(num);
    if (abs === 0) return "0.00";
    if (abs < 1e-3) return num.toExponential(1);
    return (num >= 0 ? "+" : "") + num.toFixed(3);
  }

  function updateEpochHudBanner(state) {
    const cl = state.climate || {};
    const dpy = Math.max(1, Number(cl.days_per_year || state.world?.days_per_year || 120));
    const yr = typeof cl.year === "number"
      ? cl.year
      : (typeof cl.year_number === "number" ? cl.year_number : ((Math.max(1, state.day || 1) - 1) / dpy + 1.0));
    setText("hudEpochYear", yr.toFixed(1));

    const epochId = cl.epoch_id || "temperate";
    const meta = EPOCH_META[epochId] || EPOCH_META.temperate;
    const pill = document.getElementById("hudEpochPill");
    if (pill) pill.className = `epoch-pill ${meta.cls}`;
    setText("hudEpochIcon", meta.icon);
    setText("hudEpochName", cl.epoch_label || cl.epoch_name || meta.label);

    const gTemp = typeof cl.global_mean_temp_c === "number"
      ? cl.global_mean_temp_c
      : (typeof cl.global_temp_c === "number" ? cl.global_temp_c : 20.0);
    setText("hudGlobalTemp", `${gTemp.toFixed(1)} °C`);

    const iceFrac = Number(cl.ice_fraction || 0);
    setText("hudIcePct", `${(iceFrac * 100).toFixed(1)}%`);

    const th = state.thermodynamics || {};
    const dE = Number(th.drift_error || 0);
    const okE = th.conservation_ok !== undefined ? Boolean(th.conservation_ok) : Math.abs(dE) < 1e-2;
    const chipE = document.getElementById("hudDriftE");
    setText("hudDriftEVal", formatDriftCompact(dE));
    if (chipE) {
      const clsE = okE ? "" : (Math.abs(dE) < 1.0 ? " warn" : " err");
      chipE.className = `conservation-chip${clsE}`;
      setText("hudDriftEIcon", okE ? "✓" : (Math.abs(dE) < 1.0 ? "⚠" : "✕"));
    }

    const mi = state.minerals || {};
    const dM = Number(mi.mineral_drift || 0);
    const okM = mi.mineral_ok !== undefined ? Boolean(mi.mineral_ok) : Math.abs(dM) < 1e-4;
    const chipM = document.getElementById("hudDriftM");
    setText("hudDriftMVal", formatDriftCompact(dM));
    if (chipM) {
      const clsM = okM ? "" : (Math.abs(dM) < 1e-2 ? " warn" : " err");
      chipM.className = `conservation-chip${clsM}`;
      setText("hudDriftMIcon", okM ? "✓" : (Math.abs(dM) < 1e-2 ? "⚠" : "✕"));
    }
  }

  function renderSignedVectorFingerprint(containerId, vec, accentPos, accentNeg, maxAbs = 1.0) {
    const el = document.getElementById(containerId);
    if (!el || !Array.isArray(vec) || vec.length === 0) return;
    if (el.children.length !== vec.length) {
      el.replaceChildren();
      for (let i = 0; i < vec.length; i++) {
        const cell = document.createElement("div");
        cell.className = "vec-cell";
        const valSpan = document.createElement("span");
        const bar = document.createElement("div");
        bar.className = "vec-cell-bar";
        const fill = document.createElement("div");
        fill.className = "vec-cell-fill";
        bar.appendChild(fill);
        cell.append(valSpan, bar);
        el.appendChild(cell);
      }
    }
    for (let i = 0; i < vec.length; i++) {
      const v = Number(vec[i] || 0);
      const cell = el.children[i];
      cell.children[0].textContent = v >= 0 ? `+${v.toFixed(1)}` : v.toFixed(1);
      const fill = cell.children[1].children[0];
      const pct = Math.min(100, Math.round((Math.abs(v) / Math.max(0.01, maxAbs)) * 100));
      fill.style.width = `${pct}%`;
      fill.style.background = v >= 0 ? accentPos : accentNeg;
    }
  }

  function updateSelectedInspectorV5(state) {
    const sel = state ? state.selected : null;
    const emptyEl = document.getElementById("inspEmptyState");
    const contentEl = document.getElementById("inspAgentContent");
    const badgeStatsEl = document.getElementById("inspBadgeStats");

    if (!sel || !sel.blob) {
      if (emptyEl) emptyEl.hidden = false;
      if (contentEl) contentEl.hidden = true;
      if (badgeStatsEl) badgeStatsEl.hidden = true;
      if (btnDeselectBlob) btnDeselectBlob.hidden = true;
      setText("inspectorTitle", "Kein Blob gewählt");
      setText("hudSelectedBadge", "Inspektor");
      if (followSelected) {
        followSelected = false;
        updateCameraHud();
      }
      return;
    }

    if (emptyEl) emptyEl.hidden = true;
    if (contentEl) contentEl.hidden = false;
    if (badgeStatsEl) badgeStatsEl.hidden = false;
    if (btnDeselectBlob) btnDeselectBlob.hidden = false;

    const b = sel.blob;
    const g = b.genes || {};
    const reproNeed = state.world && state.world.reproduction_food_need ? state.world.reproduction_food_need : 2.0;

    setText("hudSelectedBadge", `Blob #${b.id}`);
    setText("inspectorTitle", `Blob #${b.id}`);
    setText("inspBadgeStats", `Gen ${b.gen}`);

    // Life Stage & Status Chips
    const stageCode = Number(b.life_stage ?? sel.life_stage ?? 1);
    const stageEl = document.getElementById("inspLifeStageChip");
    if (stageEl) {
      if (stageCode === 0) {
        stageEl.className = "stage-chip stage-chip--juvenile";
        stageEl.textContent = "🌱 Jungtier";
      } else if (stageCode === 2) {
        stageEl.className = "stage-chip stage-chip--elder";
        stageEl.textContent = "👑 Ältester";
      } else {
        stageEl.className = "stage-chip stage-chip--adult";
        stageEl.textContent = "● Adult";
      }
    }
    const isTorpor = Boolean(b.is_torpor ?? sel.in_torpor);
    const torpEl = document.getElementById("inspTorporChip");
    if (torpEl) torpEl.hidden = !isTorpor;

    const infLoad = Number(b.inf_load ?? sel.inf_load ?? 0);
    const infChip = document.getElementById("inspInfectedChip");
    if (infChip) {
      infChip.hidden = infLoad <= 0.01;
      if (infLoad > 0.01) infChip.textContent = `☣ Infiziert ${(infLoad * 100).toFixed(0)}%`;
    }

    const symbStr = Number(b.symb_strength ?? sel.symb_strength ?? 0);
    const symbChip = document.getElementById("inspSymbiontChip");
    if (symbChip) {
      symbChip.hidden = symbStr <= 0.01;
      if (symbStr > 0.01) symbChip.textContent = `✦ Symbiont ${(symbStr * 100).toFixed(0)}%`;
    }

    // Dual E & M Pools + Liebig Bottleneck
    const eNow = Number(b.energy || 0);
    const eMax = Math.max(1, Number(b.max_energy || 100));
    const ePct = Math.max(0, Math.min(100, Math.round((eNow / eMax) * 100)));
    setText("inspEnergy", `${eNow.toFixed(1)} / ${Math.round(eMax)}`);
    const barE = document.getElementById("barInspEnergy");
    if (barE) barE.style.width = `${ePct}%`;

    const mNow = Number(b.mineral ?? sel.mineral ?? 1.0);
    const mMax = Math.max(0.01, Number(b.max_mineral ?? sel.mineral_cap ?? 2.0));
    const mPct = Math.max(0, Math.min(100, Math.round((mNow / mMax) * 100)));
    setText("inspMineral", `${mNow.toFixed(2)} / ${mMax.toFixed(2)} M`);
    const barM = document.getElementById("barInspMineral");
    if (barM) barM.style.width = `${mPct}%`;

    const limiter = sel.liebig_limiter || (mPct < ePct ? "mineral" : "energy");
    const limEl = document.getElementById("inspLiebigBadge");
    if (limEl) {
      limEl.className = `limiter-badge ${limiter === "mineral" ? "limiter-badge--mineral" : "limiter-badge--energy"}`;
      limEl.textContent = limiter === "mineral" ? "💎 M-limitiert" : "⚡ E-limitiert";
    }

    // Core Stats
    setText("inspFoodToday", `${Number(b.food_today || 0).toFixed(2)} / ${reproNeed.toFixed(1)} (+${Number(b.surplus_food || 0).toFixed(1)})`);
    setText("inspAgeChildren", `${b.age_days ?? 0}d · ${b.children ?? 0} Kinder`);
    setText("inspSignal", `${(b.signal || 0) >= 0 ? "+" : ""}${Number(b.signal || 0).toFixed(2)} · ${b.in_swamp ? "Sumpf" : "Frei"}`);
    setText("inspActions", `${b.trophallaxis ?? 0}T · ${b.bites ?? 0}B · ${b.nests ?? 0}N · ${b.mined ?? 0}M`);
    setText("inspReward", `${(b.reward || 0) >= 0 ? "+" : ""}${Number(b.reward || 0).toFixed(1)}`);

    const feelerBase = Number(state.feeler_base_len || FEELER_BASE_FALLBACK);
    const wMech = typeof g.sense_mechano === "number" ? g.sense_mechano : (1 / 3);
    const feelerLen = typeof sel.feeler_length === "number" ? sel.feeler_length : feelerBase * (0.5 + 1.5 * wMech);
    setText("inspSenseReach", `${Math.round(feelerLen)}px · ${Math.round(sel.vision_radius || 215)}px`);

    // TPC (P2)
    const tpcMult = Number(b.tpc_mult ?? 1.0);
    const tOpt = Number(g.t_opt ?? 20.0);
    const tBreadth = Number(g.t_breadth ?? 8.0);
    const tLocal = Number(sel.local_temp_c ?? state.climate?.global_mean_temp_c ?? 20.0);
    const insulPct = Math.round(Number(g.insulation ?? 0) * 100);
    setText("inspTpcMult", `×${tpcMult.toFixed(2)}`);
    setText("inspTpcOpt", `${tOpt.toFixed(1)} ± ${tBreadth.toFixed(1)} °C`);
    setText("inspTpcLocal", `${tLocal.toFixed(1)} °C · ${insulPct}%`);

    // Guild & Enzymes
    const guildNameMap = { herbivore: "Herbivor", scavenger: "Aasfresser", saprophyte: "Saprophyt", generalist: "Generalist" };
    const gKey = b.guild || g.guild || "generalist";
    const guildBadge = document.getElementById("inspGuildBadge");
    if (guildBadge) {
      guildBadge.textContent = guildNameMap[gKey] || "Generalist";
      guildBadge.className = `guild-badge guild-${guildNameMap[gKey] ? gKey : "generalist"}`;
    }
    const ef = Math.max(0, Math.min(1, Number(g.enz_flora ?? 0.42)));
    const ec = Math.max(0, Math.min(1, Number(g.enz_carrion ?? 0.29)));
    const ep = Math.max(0, Math.min(1, Number(g.enz_fungus ?? 0.29)));
    const barFlora = document.getElementById("barEnzFlora");
    const barCarrion = document.getElementById("barEnzCarrion");
    const barFungus = document.getElementById("barEnzFungus");
    if (barFlora) barFlora.style.width = `${Math.round(ef * 100)}%`;
    if (barCarrion) barCarrion.style.width = `${Math.round(ec * 100)}%`;
    if (barFungus) barFungus.style.width = `${Math.round(ep * 100)}%`;
    setText("inspEnzFlora", `${Math.round(ef * 100)}%`);
    setText("inspEnzCarrion", `${Math.round(ec * 100)}%`);
    setText("inspEnzFungus", `${Math.round(ep * 100)}%`);

    // 4D Detox / Venom / Armor / Sensory Simplex (P3 + P6)
    const detoxCapPct = Math.round(Number(g.detox_cap ?? 0) * 100);
    const armorPct = Math.round(Number(g.armor ?? 0) * 100);
    const venomPct = Math.round(Number(g.venom ?? 0) * 100);
    setText("inspDetoxCapBadge", `Detox ${detoxCapPct}%`);
    setText("inspVenomArmorVal", `Panzer ${armorPct}% · Gift ${venomPct}%`);
    renderSignedVectorFingerprint("inspDetoxVec", g.detox_vec || [0, 0, 0, 0], "#10b981", "#f59e0b", 1.0);
    renderSignedVectorFingerprint("inspVenomVec", g.venom_vec || [0, 0, 0, 0], "#d946ef", "#38bdf8", 1.0);

    const wVis = Number(g.sense_vision ?? 0.333);
    const wChm = Number(g.sense_chemo ?? 0.333);
    const wSum = Math.max(1e-6, wVis + wChm + wMech);
    const pVis = Math.round((wVis / wSum) * 100);
    const pChm = Math.round((wChm / wSum) * 100);
    const pMch = Math.max(0, 100 - pVis - pChm);
    setText("inspSensoryVal", `${pVis} / ${pChm} / ${pMch}%`);
    const bVis = document.getElementById("barSenseVis");
    const bChm = document.getElementById("barSenseChemo");
    const bMch = document.getElementById("barSenseMech");
    if (bVis) bVis.style.width = `${pVis}%`;
    if (bChm) bChm.style.width = `${pChm}%`;
    if (bMch) bMch.style.width = `${pMch}%`;

    // 6D S^5 MHC Immunity, Infection & Endosymbiont (P4)
    const infStrain = Number(b.inf_strain ?? sel.inf_strain ?? -1);
    const symbStrain = Number(b.symb_strain ?? sel.symb_strain ?? -1);
    const symbTrait = Number(b.symb_trait ?? 0);
    setText("inspImmBadge", infLoad > 0.01 ? `Inf. ${(infLoad * 100).toFixed(0)}%` : (symbStr > 0.01 ? "Symbiose" : "Gesund"));
    setText("inspInfVal", infStrain >= 0 && infLoad > 0.005 ? `#${infStrain} (${(infLoad * 100).toFixed(0)}%)` : "Keine");
    const traitName = HELPER_TRAIT_LABELS[symbTrait] || "Helfer";
    setText("inspSymbVal", symbStrain >= 0 && symbStr > 0.005 ? `#${symbStrain} · ${traitName}` : "Keiner");
    setText("inspImmInvest", `Immun-Invest ${Math.round(Number(g.imm_invest ?? 0) * 100)}%`);
    renderSignedVectorFingerprint("inspMhc1Vec", g.mhc_1 || [0, 0, 0, 0, 0, 0], "#38bdf8", "#f43f5e", 1.6);
    renderSignedVectorFingerprint("inspMhc2Vec", g.mhc_2 || [0, 0, 0, 0, 0, 0], "#a855f7", "#fb923c", 1.6);

    // Multicellular Colony & Epigenetic Role (P7 — supports 0..6 codes & string labels)
    const cSize = Math.max(1, Number(sel.colony_size ?? 1));
    const bDeg = Math.max(0, Number(sel.bond_degree ?? 0));
    const rawRole = sel.epigenetic_role ?? b.epigenetic_role;
    const eRole =
      (rawRole !== undefined && rawRole !== null && ROLE_LABELS[rawRole]) ||
      (bDeg >= 3 ? "Keimbahn (Germ)" : bDeg >= 1 ? "Undifferenziert" : "Solitär");
    setText("inspColonyBadge", cSize > 1 ? `Kolonie N=${cSize}` : "Solitär");
    setText("inspColonySize", `N=${cSize} · deg ${bDeg}/4`);
    setText("inspEpigenRole", eRole);
    setText("inspVascCond", Number(g.vasc_conductance ?? 0).toFixed(2));
    setText("inspAttachHgt", `${Math.round(Number(g.stay_attached_prob ?? 0) * 100)}% / ${(Number(g.hgt_prob ?? 0) * 100).toFixed(2)}%`);

    // Classic Morphology & Drives
    setText("geneSpeed", Number(g.speed ?? 1).toFixed(2));
    setText("geneSense", Number(g.sense ?? 1).toFixed(2));
    setText("geneSize", Number(g.size ?? 1).toFixed(2));
    setText("geneMetab", Number(g.metabolism ?? 1).toFixed(2));
    setText("geneDriveE", Number(g.drive_energy ?? 0).toFixed(2));
    setText("geneDriveP", Number(g.drive_pain ?? 0).toFixed(2));
    setText("geneDriveS", Number(g.drive_social ?? 0).toFixed(2));
    setText("genePlasLr", Number(g.plasticity_lr ?? 0.015).toFixed(3));
    setText("geneSigmaMut", Number(g.sigma_mut ?? 0.05).toFixed(3));

    // P5 Cognitive Brain Telemetry & 48x16 Live Network
    if (sel.brain) {
      const br = sel.brain;
      const inDim = br.layer_dims ? br.layer_dims[0] : 48;
      const outDim = br.layer_dims ? br.layer_dims[br.layer_dims.length - 1] : 16;
      setText("inspBrainHeading", `Gehirn-Aktivität (${inDim} → ${outDim})`);
      setText("inspParamCount", `${br.param_count ?? 0} Syn. (${String(br.activation || "tanh").toUpperCase()})`);

      const maxH = br.layer_dims && br.layer_dims.length > 2
        ? br.layer_dims.slice(1, -1).reduce((a, x) => a + x, 0)
        : (sel.max_hidden ?? 0);
      const actH = br.active_hidden_count ?? sel.active_hidden ?? maxH;
      const actR = br.active_recurrent_dim ?? sel.active_recurrent ?? 0;
      const maxR = br.recurrent_dim ?? state.net_cfg?.recurrent_dim ?? 0;
      const modQ = Number(br.modularity_q ?? sel.modularity_q ?? 0);
      const actSyn = br.active_synapse_count ?? br.param_count ?? 0;
      const cluneCost = Number(br.clune_metabolic_cost ?? 0);

      setText("inspCortexH", `${actH} / ${maxH}`);
      setText("inspCortexR", `${actR} / ${maxR}`);
      setText("inspCortexQ", modQ.toFixed(3));
      setText("inspCortexSyn", `${actSyn} · ${cluneCost.toFixed(4)}/t`);

      const abcdRow = document.getElementById("inspAbcdRow");
      if (abcdRow) {
        const ab = br.abcd_params || {};
        const aVal = Array.isArray(ab.A) ? ab.A[0] : (g.abcd_A ?? 0);
        const bVal = Array.isArray(ab.B) ? ab.B[0] : (g.abcd_B ?? 0);
        const cVal = Array.isArray(ab.C) ? ab.C[0] : (g.abcd_C ?? 0);
        const dVal = Array.isArray(ab.D) ? ab.D[0] : (g.abcd_D ?? 0);
        const etaVal = Array.isArray(ab.eta) ? ab.eta[0] : (g.abcd_eta ?? 0);
        const chips = [
          `A ${Number(aVal || 0).toFixed(2)}`,
          `B ${Number(bVal || 0).toFixed(2)}`,
          `C ${Number(cVal || 0).toFixed(2)}`,
          `D ${Number(dVal || 0).toFixed(2)}`,
          `η ${Number(etaVal || 0).toFixed(3)}`,
        ];
        if (abcdRow.children.length === chips.length) {
          for (let k = 0; k < chips.length; k++) abcdRow.children[k].textContent = chips[k];
        }
      }

      const agentPanel = document.getElementById("inspPanelAgent");
      if (nnCtx && !inspectorDrawer?.hidden && (!agentPanel || !agentPanel.hidden)) {
        renderNeuralNetwork(br);
      }
    }
  }

  function updateDashboardUI(state, now = performance.now()) {
    setText("dayBadge", `Tag ${state.day}`);
    const seasonEl = document.getElementById("seasonBadge");
    if (seasonEl && state.season) {
      const cMult = typeof state.season.food_mult === "number" ? ` · ${state.season.food_mult.toFixed(2)}×` : "";
      seasonEl.textContent = `${state.season.label}${cMult}`;
    }

    const pct = Math.min(100, Math.round((state.time_of_day || 0) * 100));
    const fillEl = document.getElementById("timeProgressFill");
    if (fillEl) fillEl.style.width = `${pct}%`;

    let phaseText = "Tag (Erkundung, Trophallaxis & Nische)";
    if (state.is_night) {
      phaseText = "Nacht (Ruhe & Metabolismus)";
      if (fillEl) fillEl.style.background = "#38bdf8";
    } else if (state.time_of_day > 0.56) {
      phaseText = "Dämmerung (Nahrungskonkurrenz)";
      if (fillEl) fillEl.style.background = "#f97316";
    } else if (fillEl) {
      fillEl.style.background = "#f59e0b";
    }
    setText("phaseLabel", phaseText);
    const dayClusterEl = document.getElementById("dayCycleCluster");
    if (dayClusterEl) dayClusterEl.title = `${phaseText} · Tag ${state.day}`;
    setText("tickLabel", `${state.tick_in_day} / ${state.ticks_per_day}`);

    // Top-Level KPIs
    const s = state.stats || {};
    setText("kpiPopulation", `${s.population ?? 0} (G${s.max_gen ?? 1})`);
    setText("kpiFood", String(s.foods_count ?? 0));
    setText("kpiSoilFert", `${Math.round((s.soil_mean_fert || 0) * 100)}%`);
    setText("kpiSeeds", String(s.seeds_count ?? 0));

    // Keep top-right Inspector badge live even when Inspector drawer is closed
    if (state.selected && state.selected.blob) {
      setText("hudSelectedBadge", `Blob #${state.selected.blob.id}`);
    } else {
      setText("hudSelectedBadge", "Inspektor");
      if (followSelected) {
        followSelected = false;
        updateCameraHud();
      }
    }

    // Planetary Epoch & Dual-Conservation Banner
    updateEpochHudBanner(state);

    const heavyInterval = currentSpeed >= 45 ? 90 : (currentSpeed >= 15 ? 55 : 0);
    if (isRunning && now - lastHeavyUiUpdateTime < heavyInterval) return;
    lastHeavyUiUpdateTime = now;

    // Only sync Parameter-Labor DOM when open
    if (paramsDrawer && !paramsDrawer.hidden) {
      if (state.net_cfg && state.net_cfg.hidden_dims) {
        const recDim = state.net_cfg.recurrent_dim || 0;
        const baseIn = state.net_cfg.input_dim || 48;
        const baseOut = state.net_cfg.output_dim || 16;
        setText("netCortexHeading", `Neuro-Kortex (${baseIn}×${baseOut})`);
        const inStr = recDim > 0 ? `${baseIn} (+${recDim} Mem)` : String(baseIn);
        const dims = [inStr, ...state.net_cfg.hidden_dims, baseOut];
        setText("netTopologyBadge", dims.join(" → "));
      }
      syncSidebarControls(state);
    }

    // Only sync Inspector & Chronicle DOM when Inspector drawer is open
    if (inspectorDrawer && !inspectorDrawer.hidden) {
      updateSelectedInspectorV5(state);
      const chronPanel = document.getElementById("inspPanelChronicle");
      if (!chronPanel || !chronPanel.hidden) {
        setText("kpiTrophallaxis", `${s.trophallaxis_today ?? 0} (${s.total_trophallaxis ?? 0})`);
        setText("kpiBites", `${s.bites_today ?? 0} (${s.total_bites ?? 0})`);
        setText("kpiNiche", `${s.stashes_today ?? 0}/${s.nests_today ?? 0}/${s.rocks_mined_today ?? 0}`);
        setText("kpiBirths", `${s.births_today ?? 0} (${s.total_births ?? 0})`);
        renderEventFeedSafe(state.events || []);

        if (chartCtx && selectChartModeEl) {
          const history = state.history || [];
          const chartMode = selectChartModeEl.value;
          const lastHist = history.length > 0 ? history[history.length - 1] : null;
          const chartSig = `${chartMode}:${history.length}:${lastHist ? lastHist.day : 0}:${lastHist ? lastHist.population : 0}:${lastHist ? lastHist.trophallaxis : 0}`;
          if (chartSig !== lastChartSignature) {
            lastChartSignature = chartSig;
            renderHistoryChart(history);
          }
        }
      } else {
        setText("eventsCountBadge", String((state.events || []).length));
      }
    }

    renderMinimap(state, now);
  }

  // --- HiDPI Minimap Cache & Rendering ---
  function updateStaticMinimap(state) {
    if (!smCtx || !state) return;
    const mw = minimapCssW;
    const mh = minimapCssH;
    const { w: worldW, h: worldH } = getWorldSize();
    const sx = mw / worldW;
    const sy = mh / worldH;

    smCtx.setTransform(minimapDpr, 0, 0, minimapDpr, 0, 0);
    smCtx.fillStyle = "#080d13";
    smCtx.fillRect(0, 0, mw, mh);

    if (showSoilHeatmap && offscreenSoil) {
      smCtx.save();
      smCtx.imageSmoothingEnabled = true;
      smCtx.globalAlpha = 0.65;
      smCtx.drawImage(offscreenSoil, 0, 0, mw, mh);
      smCtx.restore();
    }

    if (state.obstacles) {
      for (const obs of state.obstacles) {
        const obsR = obs.radius || 42;
        smCtx.beginPath();
        smCtx.moveTo(obs.x1 * sx, obs.y1 * sy);
        smCtx.lineTo(obs.x2 * sx, obs.y2 * sy);
        smCtx.lineCap = "round";
        smCtx.lineWidth = Math.max(1.5, obsR * 2 * sx);
        if (obs.kind === "swamp") smCtx.strokeStyle = "rgba(101, 163, 13, 0.35)";
        else if (obs.gate_kind === "nest") smCtx.strokeStyle = "#d97706";
        else smCtx.strokeStyle = "#475569";
        smCtx.stroke();
      }
    }
  }

  function renderMinimap(state, now = performance.now(), force = false) {
    if (!mCtx || !state || minimapCard?.hidden) return;
    if (!force && now - lastMinimapRenderTime < 200) return;
    lastMinimapRenderTime = now;
    minimapViewportDirty = false;

    syncMinimapHiDpi();
    if (staticMinimapDirty) {
      updateStaticMinimap(state);
      staticMinimapDirty = false;
    }
    const mw = minimapCssW;
    const mh = minimapCssH;
    const { w: worldW, h: worldH } = getWorldSize();
    const sx = mw / worldW;
    const sy = mh / worldH;

    mCtx.setTransform(minimapDpr, 0, 0, minimapDpr, 0, 0);
    mCtx.clearRect(0, 0, mw, mh);
    mCtx.drawImage(staticMinimapCanvas, 0, 0, staticMinimapCanvas.width, staticMinimapCanvas.height, 0, 0, mw, mh);

    if (foodsF32 && nFoodsCount > 0) {
      const fStep = Math.max(1, Math.floor(nFoodsCount / 400));
      mCtx.fillStyle = "rgba(52, 211, 153, 0.65)";
      if (foodsProto === 2 && foodsU32) {
        for (let i = 0; i < nFoodsCount; i += fStep) {
          const off = i * WS_V2_FOOD_WORDS;
          if ((foodsU32[off + 2] & 0xf) === 15) continue;
          mCtx.fillRect(foodsF32[off] * sx, foodsF32[off + 1] * sy, 1.5, 1.5);
        }
      } else {
        for (let i = 0; i < nFoodsCount; i += fStep) {
          const off = i * 3;
          if (foodsF32[off + 2] < -0.5) continue;
          mCtx.fillRect(foodsF32[off] * sx, foodsF32[off + 1] * sy, 1.5, 1.5);
        }
      }
    }

    if (nBlobsCount > 0) {
      const bStep = Math.max(1, Math.floor(nBlobsCount / 650));
      mCtx.fillStyle = "#f8fafc";
      for (let i = 0; i < nBlobsCount; i += bStep) {
        const off = i * WS_V2_BLOB_WORDS;
        mCtx.fillRect(currBlobF32[off] * sx - 0.8, currBlobF32[off + 1] * sy - 0.8, 1.8, 1.8);
      }
    }

    if (worldCanvas) {
      const viewW = (worldCssW / camZoom) * sx;
      const viewH = (worldCssH / camZoom) * sy;
      const vx = camX * sx - viewW * 0.5;
      const vy = camY * sy - viewH * 0.5;
      mCtx.strokeStyle = "#38bdf8";
      mCtx.lineWidth = 1.4;
      mCtx.strokeRect(vx, vy, viewW, viewH);
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) cameraDirty = true;
  });

  // --- Main World Render Loop (HiDPI 60fps LERP + Clipped World + Embodied Glyphs) ---
  function renderWorld(now = performance.now()) {
    requestAnimationFrame(renderWorld);
    if (!wCtx || !worldCanvas || document.hidden) return;

    if (stateDirty && simState) {
      updateDashboardUI(simState, now);
      stateDirty = false;
      cameraDirty = true;
    }

    if (minimapViewportDirty && simState && minimapVisible) {
      renderMinimap(simState, now, true);
    }

    // Idle CPU/GPU gating when paused and nothing changed
    if (!isRunning && !cameraDirty) return;
    cameraDirty = false;

    const W = worldCssW;
    const H = worldCssH;
    wCtx.setTransform(worldDpr, 0, 0, worldDpr, 0, 0);
    wCtx.clearRect(0, 0, W, H);
    if (!simState) return;

    const selectedId = simState.selected && simState.selected.blob ? (simState.selected.blob.id >>> 0) : -1;
    const selectedBlob = simState.selected && simState.selected.blob ? simState.selected.blob : null;
    if (followSelected && selectedBlob) {
      if (camX !== selectedBlob.x || camY !== selectedBlob.y) {
        camX = selectedBlob.x;
        camY = selectedBlob.y;
      }
      if (Math.round(camX) !== lastHudCamX || Math.round(camY) !== lastHudCamY) {
        updateCameraHud();
      }
      if (Math.hypot(camX - lastFollowVpX, camY - lastFollowVpY) > 100) {
        lastFollowVpX = camX;
        lastFollowVpY = camY;
        queueViewportUpdate();
      }
    }

    const seasonId = simState.season ? simState.season.id : "spring";
    const bgMap = { spring: "#090e14", summer: "#0d1112", autumn: "#110e0b", winter: "#091019" };
    wCtx.fillStyle = bgMap[seasonId] || "#090e14";
    wCtx.fillRect(0, 0, W, H);

    const { w: worldW, h: worldH } = getWorldSize();
    const isMacro = camZoom < 0.16;
    const isMeso = camZoom >= 0.16 && camZoom < 0.45;
    const viewPad = 150 / camZoom;
    const halfViewW = (W * 0.5) / camZoom + viewPad;
    const halfViewH = (H * 0.5) / camZoom + viewPad;
    const viewMinX = camX - halfViewW;
    const viewMaxX = camX + halfViewW;
    const viewMinY = camY - halfViewH;
    const viewMaxY = camY + halfViewH;

    wCtx.save();
    wCtx.translate(W * 0.5, H * 0.5);
    wCtx.scale(camZoom, camZoom);
    wCtx.translate(-camX, -camY);

    // Clip terrain layers & obstacles strictly inside [0, 0, worldW, worldH] so nothing bleeds outside the border
    wCtx.save();
    wCtx.beginPath();
    wCtx.rect(0, 0, worldW, worldH);
    wCtx.clip();

    // 1. Active Binary Map Layer Heatmap
    if (showSoilHeatmap && offscreenSoil) {
      wCtx.save();
      wCtx.imageSmoothingEnabled = true;
      wCtx.globalAlpha = activeMapLayerId === "soil" ? 0.78 : 0.84;
      wCtx.drawImage(offscreenSoil, 0, 0, worldW, worldH);
      wCtx.restore();
    }

    // 1b. Geothermal Refugia Basins (shown clearly on Temp & Ice or Elevation layers)
    const geoBasins = simState.climate?.geothermal_basins;
    if (Array.isArray(geoBasins) && geoBasins.length > 0 && (activeMapLayerId === "temp_ice" || activeMapLayerId === "elevation")) {
      const pulse = 0.85 + 0.15 * Math.sin(now * 0.0025);
      wCtx.save();
      for (const gb of geoBasins) {
        const gx = Number(gb.x || 0);
        const gy = Number(gb.y || 0);
        const gr = Number(gb.radius || 320);
        if (gx + gr < viewMinX || gx - gr > viewMaxX || gy + gr < viewMinY || gy - gr > viewMaxY) continue;
        wCtx.beginPath();
        wCtx.arc(gx, gy, gr * pulse, 0, Math.PI * 2);
        wCtx.strokeStyle = "rgba(251, 146, 60, 0.55)";
        wCtx.lineWidth = Math.max(3, 2.2 / camZoom);
        wCtx.setLineDash([16, 12]);
        wCtx.stroke();
      }
      wCtx.setLineDash([]);
      wCtx.restore();
    }

    // 2. Subtle Coordinate Grid
    const gridStep = isMacro ? 1000 : 250;
    const gStartX = Math.max(gridStep, Math.floor(viewMinX / gridStep) * gridStep);
    const gEndX = Math.min(worldW, Math.ceil(viewMaxX / gridStep) * gridStep);
    const gStartY = Math.max(gridStep, Math.floor(viewMinY / gridStep) * gridStep);
    const gEndY = Math.min(worldH, Math.ceil(viewMaxY / gridStep) * gridStep);
    wCtx.strokeStyle = "rgba(148, 163, 184, 0.06)";
    wCtx.lineWidth = Math.max(1.2, 1.0 / camZoom);
    wCtx.beginPath();
    for (let gx = gStartX; gx < gEndX; gx += gridStep) {
      wCtx.moveTo(gx, Math.max(0, viewMinY));
      wCtx.lineTo(gx, Math.min(worldH, viewMaxY));
    }
    for (let gy = gStartY; gy < gEndY; gy += gridStep) {
      wCtx.moveTo(Math.max(0, viewMinX), gy);
      wCtx.lineTo(Math.min(worldW, viewMaxX), gy);
    }
    wCtx.stroke();

    // 3. Swamps, Natural Rocks & Blob-Built Nest Rocks (clipped inside world bounds)
    if (simState.obstacles) {
      for (const obs of simState.obstacles) {
        if (obs.kind !== "swamp") continue;
        const obsR = obs.radius || 64;
        if (Math.max(obs.x1, obs.x2) + obsR < viewMinX || Math.min(obs.x1, obs.x2) - obsR > viewMaxX || Math.max(obs.y1, obs.y2) + obsR < viewMinY || Math.min(obs.y1, obs.y2) - obsR > viewMaxY) continue;
        wCtx.save();
        wCtx.beginPath();
        wCtx.moveTo(obs.x1, obs.y1);
        wCtx.lineTo(obs.x2, obs.y2);
        wCtx.lineCap = "round";
        wCtx.lineWidth = obsR * 2;
        wCtx.strokeStyle = "rgba(101, 163, 13, 0.22)";
        wCtx.stroke();
        wCtx.restore();
      }

      for (const obs of simState.obstacles) {
        if (obs.kind !== "rock") continue;
        const obsR = obs.radius || 38;
        if (Math.max(obs.x1, obs.x2) + obsR < viewMinX || Math.min(obs.x1, obs.x2) - obsR > viewMaxX || Math.max(obs.y1, obs.y2) + obsR < viewMinY || Math.min(obs.y1, obs.y2) - obsR > viewMaxY) continue;
        const isNest = obs.gate_kind === "nest";
        wCtx.save();
        wCtx.lineCap = "round";
        wCtx.beginPath();
        wCtx.moveTo(obs.x1, obs.y1);
        wCtx.lineTo(obs.x2, obs.y2);
        wCtx.lineWidth = obsR * 2;
        wCtx.strokeStyle = isNest ? "#78350f" : "#334155";
        wCtx.stroke();
        if (!isMacro) {
          wCtx.beginPath();
          wCtx.moveTo(obs.x1, obs.y1);
          wCtx.lineTo(obs.x2, obs.y2);
          wCtx.lineWidth = Math.max(5, obsR * 0.9);
          wCtx.strokeStyle = isNest ? "#d97706" : "#475569";
          wCtx.stroke();
        }
        wCtx.restore();
      }
    }

    wCtx.restore(); // end terrain world-rect clip

    // Seasonal / Epoch world boundary frame
    const borderColors = {
      spring: "rgba(52, 211, 153, 0.35)",
      summer: "rgba(251, 191, 36, 0.36)",
      autumn: "rgba(251, 146, 60, 0.36)",
      winter: "rgba(56, 189, 248, 0.42)",
    };
    wCtx.strokeStyle = borderColors[seasonId] || borderColors.spring;
    wCtx.lineWidth = Math.max(4, 2.5 / camZoom);
    wCtx.strokeRect(2, 2, worldW - 4, worldH - 4);

    // 4. Interaction Lines (Trophallaxis Sky Beams & Predation Bites)
    if (simState.trophallaxis_lines && !isMacro) {
      wCtx.save();
      wCtx.lineWidth = Math.max(1.8, 1.5 / camZoom);
      wCtx.strokeStyle = "rgba(56, 189, 248, 0.75)";
      wCtx.beginPath();
      for (const ln of simState.trophallaxis_lines) {
        wCtx.moveTo(ln.x1, ln.y1);
        wCtx.lineTo(ln.x2, ln.y2);
      }
      wCtx.stroke();
      wCtx.restore();
    }

    if (simState.bite_lines && !isMacro) {
      wCtx.save();
      wCtx.lineWidth = Math.max(2.0, 1.8 / camZoom);
      wCtx.strokeStyle = "rgba(244, 63, 94, 0.85)";
      wCtx.beginPath();
      for (const ln of simState.bite_lines) {
        wCtx.moveTo(ln.x1, ln.y1);
        wCtx.lineTo(ln.x2, ln.y2);
      }
      wCtx.stroke();
      wCtx.restore();
    }

    // 5. Multi-Stage Flora & Foods (Section B v2 16B or v1 12B)
    if (foodsF32 && nFoodsCount > 0) {
      const fruitRad = isMacro ? 2.4 / camZoom : isMeso ? 2.8 / camZoom : 4.2;
      const goldRad = isMacro ? 3.2 / camZoom : isMeso ? 3.8 / camZoom : 6.0;
      const sproutRad = isMacro ? 1.8 / camZoom : isMeso ? 2.2 / camZoom : 3.2;
      const carcRad = isMacro ? 2.6 / camZoom : isMeso ? 3.2 / camZoom : 4.8;
      const fungRad = isMacro ? 2.6 / camZoom : isMeso ? 3.2 / camZoom : 4.8;
      const stashHalf = isMacro ? 2.3 / camZoom : isMeso ? 2.8 / camZoom : 4.2;

      const batchSprouts = [];
      const batchFruits = [];
      const batchGolden = [];
      const batchCarcass = [];
      const batchFungus = [];
      const batchStashes = [];
      const toxicOverlays = [];
      const infFoodOverlays = [];

      if (foodsProto === 2 && foodsU32) {
        for (let i = 0; i < nFoodsCount; i++) {
          const off = i * WS_V2_FOOD_WORDS;
          const kt = foodsU32[off + 2];
          const code = kt & 0xf;
          if (code === 15) continue;
          const fx = foodsF32[off];
          const fy = foodsF32[off + 1];
          if (fx < viewMinX || fx > viewMaxX || fy < viewMinY || fy > viewMaxY) continue;
          if (code === 1) batchGolden.push(fx, fy);
          else if (code === 2) batchSprouts.push(fx, fy);
          else if (code === 3) batchCarcass.push(fx, fy);
          else if (code === 4) batchFungus.push(fx, fy);
          else if (code === 5) batchStashes.push(fx, fy);
          else batchFruits.push(fx, fy);

          if (!isMacro) {
            const tox = ((kt >>> 10) & 0x3f) / 63.0;
            if (tox > 0.16) {
              const hue = (((kt >>> 16) & 0xff) / 255.0) * 360.0;
              toxicOverlays.push(fx, fy, tox, hue);
            }
            if (((kt >>> 24) & 1) !== 0) {
              infFoodOverlays.push(fx, fy);
            }
          }
        }
      } else {
        for (let i = 0; i < nFoodsCount; i++) {
          const off = i * 3;
          const codeRaw = foodsF32[off + 2];
          if (codeRaw < -0.5) continue;
          const fx = foodsF32[off];
          const fy = foodsF32[off + 1];
          if (fx < viewMinX || fx > viewMaxX || fy < viewMinY || fy > viewMaxY) continue;
          const code = Math.round(codeRaw);
          if (code === 1) batchGolden.push(fx, fy);
          else if (code === 2) batchSprouts.push(fx, fy);
          else if (code === 3) batchCarcass.push(fx, fy);
          else if (code === 4) batchFungus.push(fx, fy);
          else if (code === 5) batchStashes.push(fx, fy);
          else batchFruits.push(fx, fy);
        }
      }

      if (batchSprouts.length) {
        wCtx.fillStyle = "#a3e635";
        wCtx.beginPath();
        for (let i = 0; i < batchSprouts.length; i += 2) {
          const fx = batchSprouts[i], fy = batchSprouts[i + 1];
          wCtx.moveTo(fx, fy - sproutRad);
          wCtx.lineTo(fx + sproutRad, fy);
          wCtx.lineTo(fx, fy + sproutRad);
          wCtx.lineTo(fx - sproutRad, fy);
          wCtx.closePath();
        }
        wCtx.fill();
      }
      if (batchFruits.length) {
        wCtx.fillStyle = "#34d399";
        wCtx.beginPath();
        for (let i = 0; i < batchFruits.length; i += 2) {
          const fx = batchFruits[i], fy = batchFruits[i + 1];
          wCtx.moveTo(fx + fruitRad, fy);
          wCtx.arc(fx, fy, fruitRad, 0, Math.PI * 2);
        }
        wCtx.fill();
      }
      if (batchGolden.length) {
        wCtx.fillStyle = "#fbbf24";
        wCtx.beginPath();
        for (let i = 0; i < batchGolden.length; i += 2) {
          const fx = batchGolden[i], fy = batchGolden[i + 1];
          wCtx.moveTo(fx + goldRad, fy);
          wCtx.arc(fx, fy, goldRad, 0, Math.PI * 2);
        }
        wCtx.fill();
      }
      if (batchCarcass.length) {
        wCtx.fillStyle = "#fb7185";
        wCtx.beginPath();
        for (let i = 0; i < batchCarcass.length; i += 2) {
          const fx = batchCarcass[i], fy = batchCarcass[i + 1];
          wCtx.moveTo(fx, fy - carcRad);
          wCtx.lineTo(fx + carcRad, fy);
          wCtx.lineTo(fx, fy + carcRad);
          wCtx.lineTo(fx - carcRad, fy);
          wCtx.closePath();
        }
        wCtx.fill();
      }
      if (batchFungus.length) {
        wCtx.fillStyle = "#c084fc";
        wCtx.beginPath();
        for (let i = 0; i < batchFungus.length; i += 2) {
          const fx = batchFungus[i], fy = batchFungus[i + 1];
          wCtx.moveTo(fx + fungRad, fy);
          wCtx.arc(fx, fy, fungRad, Math.PI, Math.PI * 2);
          wCtx.rect(fx - fungRad * 0.35, fy, fungRad * 0.7, fungRad * 0.75);
        }
        wCtx.fill();
      }
      if (batchStashes.length) {
        wCtx.fillStyle = "#f59e0b";
        wCtx.beginPath();
        for (let i = 0; i < batchStashes.length; i += 2) {
          const fx = batchStashes[i], fy = batchStashes[i + 1];
          wCtx.rect(fx - stashHalf, fy - stashHalf, stashHalf * 2, stashHalf * 2);
        }
        wCtx.fill();
      }

      if (toxicOverlays.length) {
        wCtx.lineWidth = Math.max(1.2, 1.1 / camZoom);
        for (let i = 0; i < toxicOverlays.length; i += 4) {
          const fx = toxicOverlays[i], fy = toxicOverlays[i + 1], tox = toxicOverlays[i + 2], hue = toxicOverlays[i + 3];
          wCtx.strokeStyle = `hsla(${Math.round(hue)}, 88%, 62%, ${(0.38 + tox * 0.45).toFixed(2)})`;
          wCtx.beginPath();
          wCtx.arc(fx, fy, fruitRad + 2.2, 0, Math.PI * 2);
          wCtx.stroke();
        }
      }
      if (infFoodOverlays.length) {
        wCtx.strokeStyle = "rgba(244, 63, 94, 0.85)";
        wCtx.lineWidth = Math.max(1.3, 1.2 / camZoom);
        wCtx.beginPath();
        for (let i = 0; i < infFoodOverlays.length; i += 2) {
          const fx = infFoodOverlays[i], fy = infFoodOverlays[i + 1];
          wCtx.moveTo(fx + carcRad + 3.0, fy);
          wCtx.arc(fx, fy, carcRad + 3.0, 0, Math.PI * 2);
        }
        wCtx.stroke();
      }
    }

    // 6. Multicellular Spring Filaments & Vascular Glow (Section C bonds, drawn beneath cells)
    let alpha = 1.0;
    if (isRunning && currentSpeed <= 5 && smoothedIntervalMs > 0) {
      alpha = Math.min(1.0, (now - lastTickTime) / smoothedIntervalMs);
    }

    const getBlobPos = (idx) => {
      const off = idx * WS_V2_BLOB_WORDS;
      let bx = currBlobF32[off];
      let by = currBlobF32[off + 1];
      const bid = currBlobU32[off + 5];
      if (alpha < 1.0 && prevBlobU32[off + 5] === bid) {
        bx = prevBlobF32[off] + (bx - prevBlobF32[off]) * alpha;
        by = prevBlobF32[off + 1] + (by - prevBlobF32[off + 1]) * alpha;
      }
      return [bx, by];
    };

    if (bondsU32 && nBondsCount > 0 && nBlobsCount > 0) {
      const vascPulse = 0.22 + 0.14 * Math.sin(now * 0.005);
      wCtx.save();
      wCtx.lineCap = "round";

      wCtx.strokeStyle = `rgba(56, 189, 248, ${vascPulse.toFixed(2)})`;
      wCtx.lineWidth = Math.max(4.5, 4.0 / camZoom);
      wCtx.beginPath();
      for (let e = 0; e < nBondsCount; e++) {
        const ia = bondsU32[e * 2];
        const ib = bondsU32[e * 2 + 1];
        if (ia >= nBlobsCount || ib >= nBlobsCount) continue;
        const [ax, ay] = getBlobPos(ia);
        const [bx, by] = getBlobPos(ib);
        if ((ax < viewMinX && bx < viewMinX) || (ax > viewMaxX && bx > viewMaxX) || (ay < viewMinY && by < viewMinY) || (ay > viewMaxY && by > viewMaxY)) continue;
        wCtx.moveTo(ax, ay);
        wCtx.lineTo(bx, by);
      }
      wCtx.stroke();

      wCtx.strokeStyle = "rgba(186, 230, 253, 0.76)";
      wCtx.lineWidth = Math.max(1.6, 1.3 / camZoom);
      wCtx.stroke();

      if (!isMacro && !isMeso) {
        const flowPhase = (now * 0.0014) % 1.0;
        wCtx.fillStyle = "rgba(253, 224, 71, 0.82)";
        wCtx.beginPath();
        for (let e = 0; e < nBondsCount; e++) {
          const ia = bondsU32[e * 2];
          const ib = bondsU32[e * 2 + 1];
          if (ia >= nBlobsCount || ib >= nBlobsCount) continue;
          const [ax, ay] = getBlobPos(ia);
          const [bx, by] = getBlobPos(ib);
          if ((ax < viewMinX && bx < viewMinX) || (ax > viewMaxX && bx > viewMaxX) || (ay < viewMinY && by < viewMinY) || (ay > viewMaxY && by > viewMaxY)) continue;
          const t = (flowPhase + (e % 5) * 0.2) % 1.0;
          const px = ax + (bx - ax) * t;
          const py = ay + (by - ay) * t;
          wCtx.moveTo(px + 2.0, py);
          wCtx.arc(px, py, 2.0, 0, Math.PI * 2);
        }
        wCtx.fill();
      }
      wCtx.restore();
    }

    // 7. Blobs (Section A 40B records — accepts gCode 3 or 4 for Saprophyte purple)
    const resolveBlobColor = (off) => {
      if (showGuildColors) {
        const gCode = currBlobU32[off + 7] & 0xf;
        if (gCode === 1) return "#22c55e";
        if (gCode === 2) return "#f97316";
        if (gCode === 3 || gCode === 4) return "#a855f7";
        return "#38bdf8";
      }
      const cs = currBlobU32[off + 6];
      return rgbBytesToHex(cs & 0xff, (cs >>> 8) & 0xff, (cs >>> 16) & 0xff);
    };

    const minMacroBlobRad = 3.2 / camZoom;
    if (nBlobsCount > 0) {
      let selectedBlobRender = null;
      const pulsePhase = Math.sin(now * 0.007);

      if (isMacro || isMeso) {
        colorBuckets.clear();
        energyRingTiers.high.length = 0;
        energyRingTiers.mid.length = 0;
        energyRingTiers.low.length = 0;
        const mesoTorpor = [];
        const mesoInfected = [];
        const mesoArmor = [];
        const mesoSymb = [];

        for (let i = 0; i < nBlobsCount; i++) {
          const off = i * WS_V2_BLOB_WORDS;
          let bx = currBlobF32[off];
          let by = currBlobF32[off + 1];
          const bid = currBlobU32[off + 5];
          if (alpha < 1.0 && prevBlobU32[off + 5] === bid) {
            bx = prevBlobF32[off] + (bx - prevBlobF32[off]) * alpha;
            by = prevBlobF32[off + 1] + (by - prevBlobF32[off + 1]) * alpha;
          }
          if (bx < viewMinX || bx > viewMaxX || by < viewMinY || by > viewMaxY) continue;

          const bRad = currBlobF32[off + 3];
          const drawR = Math.max(bRad, minMacroBlobRad);
          const colorHex = resolveBlobColor(off);
          if (bid === selectedId) {
            selectedBlobRender = { x: bx, y: by, r: drawR, color: colorHex };
          }
          let bucket = colorBuckets.get(colorHex);
          if (!bucket) {
            bucket = [];
            colorBuckets.set(colorHex, bucket);
          }
          bucket.push(bx, by, drawR);

          if (!isMacro) {
            const eRatio = currBlobF32[off + 4];
            if (eRatio > 0.05) {
              const clamped = Math.min(1.0, eRatio);
              const tier = eRatio >= 0.82 ? energyRingTiers.high : eRatio >= 0.42 ? energyRingTiers.mid : energyRingTiers.low;
              tier.push(bx, by, drawR + 3.0, -Math.PI / 2, -Math.PI / 2 + clamped * Math.PI * 2);
            }
            const status = (currBlobU32[off + 6] >>> 24) & 0xff;
            if (status & 2) mesoTorpor.push(bx, by, drawR + 4.4);
            if (status & 4) mesoInfected.push(bx, by, drawR + 5.6);
            if (status & 64) mesoArmor.push(bx, by, drawR + 2.0);
            if (status & 8) mesoSymb.push(bx, by);
          }
        }

        for (const [colorHex, coords] of colorBuckets.entries()) {
          wCtx.fillStyle = colorHex;
          wCtx.beginPath();
          for (let j = 0; j < coords.length; j += 3) {
            wCtx.moveTo(coords[j] + coords[j + 2], coords[j + 1]);
            wCtx.arc(coords[j], coords[j + 1], coords[j + 2], 0, Math.PI * 2);
          }
          wCtx.fill();
        }

        if (!isMacro) {
          wCtx.lineWidth = Math.max(1.8, 1.8 / camZoom);
          [
            { b: energyRingTiers.high, c: "#fbbf24" },
            { b: energyRingTiers.mid, c: "#10b981" },
            { b: energyRingTiers.low, c: "#38bdf8" },
          ].forEach(({ b, c }) => {
            if (!b.length) return;
            wCtx.strokeStyle = c;
            wCtx.beginPath();
            for (let j = 0; j < b.length; j += 5) {
              wCtx.moveTo(b[j] + Math.cos(b[j + 3]) * b[j + 2], b[j + 1] + Math.sin(b[j + 3]) * b[j + 2]);
              wCtx.arc(b[j], b[j + 1], b[j + 2], b[j + 3], b[j + 4]);
            }
            wCtx.stroke();
          });

          if (mesoTorpor.length) {
            wCtx.strokeStyle = "rgba(186, 230, 253, 0.85)";
            wCtx.lineWidth = Math.max(1.8, 1.6 / camZoom);
            wCtx.beginPath();
            for (let j = 0; j < mesoTorpor.length; j += 3) {
              wCtx.moveTo(mesoTorpor[j] + mesoTorpor[j + 2], mesoTorpor[j + 1]);
              wCtx.arc(mesoTorpor[j], mesoTorpor[j + 1], mesoTorpor[j + 2], 0, Math.PI * 2);
            }
            wCtx.stroke();
          }
          if (mesoArmor.length) {
            wCtx.strokeStyle = "rgba(226, 232, 240, 0.72)";
            wCtx.lineWidth = Math.max(2.0, 1.8 / camZoom);
            wCtx.beginPath();
            for (let j = 0; j < mesoArmor.length; j += 3) {
              wCtx.moveTo(mesoArmor[j] + mesoArmor[j + 2], mesoArmor[j + 1]);
              wCtx.arc(mesoArmor[j], mesoArmor[j + 1], mesoArmor[j + 2], 0, Math.PI * 2);
            }
            wCtx.stroke();
          }
          if (mesoInfected.length) {
            wCtx.save();
            wCtx.strokeStyle = "rgba(244, 63, 94, 0.85)";
            wCtx.lineWidth = Math.max(1.8, 1.6 / camZoom);
            wCtx.setLineDash([5, 4]);
            wCtx.beginPath();
            for (let j = 0; j < mesoInfected.length; j += 3) {
              wCtx.moveTo(mesoInfected[j] + mesoInfected[j + 2], mesoInfected[j + 1]);
              wCtx.arc(mesoInfected[j], mesoInfected[j + 1], mesoInfected[j + 2], 0, Math.PI * 2);
            }
            wCtx.stroke();
            wCtx.restore();
          }
          if (mesoSymb.length) {
            wCtx.fillStyle = "#2dd4bf";
            wCtx.beginPath();
            const sr = Math.max(2.0, 2.2 / camZoom);
            for (let j = 0; j < mesoSymb.length; j += 2) {
              wCtx.moveTo(mesoSymb[j] + sr, mesoSymb[j + 1]);
              wCtx.arc(mesoSymb[j], mesoSymb[j + 1], sr, 0, Math.PI * 2);
            }
            wCtx.fill();
          }
        }
      } else {
        // MICRO ZOOM: Full Embodied Visual Glyphs
        for (let i = 0; i < nBlobsCount; i++) {
          const off = i * WS_V2_BLOB_WORDS;
          let bx = currBlobF32[off];
          let by = currBlobF32[off + 1];
          let heading = currBlobF32[off + 2];
          const bid = currBlobU32[off + 5];
          if (alpha < 1.0 && prevBlobU32[off + 5] === bid) {
            bx = prevBlobF32[off] + (bx - prevBlobF32[off]) * alpha;
            by = prevBlobF32[off + 1] + (by - prevBlobF32[off + 1]) * alpha;
            heading = lerpAngle(prevBlobF32[off + 2], heading, alpha);
          }
          if (bx < viewMinX || bx > viewMaxX || by < viewMinY || by > viewMaxY) continue;

          const bRad = currBlobF32[off + 3];
          const eRatio = currBlobF32[off + 4];
          const colorHex = resolveBlobColor(off);
          const status = (currBlobU32[off + 6] >>> 24) & 0xff;
          const meta = currBlobU32[off + 7];
          const sigVal = currBlobF32[off + 8];
          const ss = currBlobU32[off + 9];
          const sprint = (ss & 0xffff) / 65535.0;

          const inSwamp = (status & 1) !== 0;
          const isTorpor = (status & 2) !== 0;
          const isInfected = (status & 4) !== 0;
          const hasSymbiont = (status & 8) !== 0;
          const lifeStage = (status >>> 4) & 3;
          const isArmored = (status & 64) !== 0;
          const isVenomous = (status & 128) !== 0;
          const infLoad = ((meta >>> 16) & 0xff) / 255.0;
          const isSelected = bid === selectedId;
          if (isSelected) selectedBlobRender = { x: bx, y: by, r: bRad, color: colorHex };

          if (Math.abs(sigVal) > 0.25) {
            wCtx.beginPath();
            wCtx.arc(bx, by, bRad + 7.5, 0, Math.PI * 2);
            wCtx.fillStyle = sigVal > 0 ? "rgba(56, 189, 248, 0.22)" : "rgba(244, 63, 94, 0.22)";
            wCtx.fill();
          }

          if (sprint > 0.45 && !isTorpor) {
            wCtx.beginPath();
            wCtx.arc(bx, by, bRad + 5.2, 0, Math.PI * 2);
            wCtx.strokeStyle = "rgba(251, 191, 36, 0.55)";
            wCtx.lineWidth = 1.6;
            wCtx.stroke();
          }

          wCtx.save();
          if (isTorpor) wCtx.globalAlpha = 0.68;
          wCtx.beginPath();
          wCtx.arc(bx, by, bRad, 0, Math.PI * 2);
          wCtx.fillStyle = colorHex;
          wCtx.fill();
          wCtx.lineWidth = isSelected ? 2.8 : 1.2;
          wCtx.strokeStyle = isSelected ? "#eef2f6" : "rgba(15, 23, 42, 0.85)";
          wCtx.stroke();
          wCtx.restore();

          if (lifeStage === 0) {
            wCtx.beginPath();
            wCtx.arc(bx, by, Math.max(2.0, bRad * 0.66), 0, Math.PI * 2);
            wCtx.strokeStyle = "rgba(110, 231, 183, 0.72)";
            wCtx.lineWidth = 1.3;
            wCtx.stroke();
          } else if (lifeStage === 2) {
            wCtx.beginPath();
            wCtx.arc(bx, by, bRad + 2.2, heading - 1.0, heading + 1.0);
            wCtx.strokeStyle = "#fbbf24";
            wCtx.lineWidth = 2.0;
            wCtx.stroke();
          }

          if (isArmored) {
            wCtx.save();
            wCtx.beginPath();
            wCtx.arc(bx, by, bRad + 1.6, 0, Math.PI * 2);
            wCtx.strokeStyle = "#e2e8f0";
            wCtx.lineWidth = 2.3;
            wCtx.setLineDash([4.5, 2.2]);
            wCtx.stroke();
            wCtx.restore();
          }

          if (eRatio > 0.04) {
            const clamped = Math.min(1.0, eRatio);
            wCtx.beginPath();
            wCtx.arc(bx, by, bRad + 3.8, -Math.PI / 2, -Math.PI / 2 + clamped * Math.PI * 2);
            wCtx.strokeStyle = eRatio >= 0.82 ? "#fbbf24" : eRatio >= 0.42 ? "#10b981" : "#38bdf8";
            wCtx.lineWidth = 2.0;
            wCtx.stroke();
          }

          if (isTorpor) {
            const fr = bRad + 5.8;
            wCtx.beginPath();
            wCtx.arc(bx, by, fr, 0, Math.PI * 2);
            wCtx.strokeStyle = "rgba(186, 230, 253, 0.92)";
            wCtx.lineWidth = 1.8;
            wCtx.stroke();
            wCtx.beginPath();
            for (let k = 0; k < 4; k++) {
              const a = k * (Math.PI / 2) + Math.PI / 4;
              wCtx.moveTo(bx + Math.cos(a) * (fr - 2.0), by + Math.sin(a) * (fr - 2.0));
              wCtx.lineTo(bx + Math.cos(a) * (fr + 3.0), by + Math.sin(a) * (fr + 3.0));
            }
            wCtx.stroke();
          }

          if (isInfected) {
            const sr = bRad + 6.4 + (1.2 + infLoad * 1.4) * pulsePhase;
            wCtx.save();
            wCtx.beginPath();
            wCtx.arc(bx, by, sr, 0, Math.PI * 2);
            wCtx.strokeStyle = `rgba(244, 63, 94, ${(0.55 + infLoad * 0.4).toFixed(2)})`;
            wCtx.lineWidth = 1.9;
            wCtx.setLineDash([4, 3.5]);
            wCtx.stroke();
            wCtx.restore();
          }

          if (inSwamp) {
            wCtx.beginPath();
            wCtx.arc(bx, by, bRad + 5.0, 0, Math.PI * 2);
            wCtx.strokeStyle = "rgba(163, 230, 53, 0.65)";
            wCtx.lineWidth = 1.5;
            wCtx.stroke();
          }

          if (hasSymbiont) {
            const sx = bx - Math.cos(heading) * (bRad * 0.36);
            const sy = by - Math.sin(heading) * (bRad * 0.36);
            wCtx.beginPath();
            wCtx.arc(sx, sy, Math.max(2.2, bRad * 0.24), 0, Math.PI * 2);
            wCtx.fillStyle = "#2dd4bf";
            wCtx.fill();
            wCtx.strokeStyle = "#ccfbf1";
            wCtx.lineWidth = 0.9;
            wCtx.stroke();
          }

          if (isVenomous) {
            const tipX = bx + Math.cos(heading) * (bRad + 4.0);
            const tipY = by + Math.sin(heading) * (bRad + 4.0);
            wCtx.beginPath();
            wCtx.arc(tipX, tipY, 2.2, 0, Math.PI * 2);
            wCtx.fillStyle = "#e879f9";
            wCtx.fill();
          }

          const eyeDist = bRad * 0.48;
          const eyeOff = 0.48;
          wCtx.fillStyle = isTorpor ? "#94a3b8" : "#080c10";
          wCtx.beginPath();
          wCtx.arc(bx + Math.cos(heading - eyeOff) * eyeDist, by + Math.sin(heading - eyeOff) * eyeDist, Math.max(1.5, bRad * 0.2), 0, Math.PI * 2);
          wCtx.arc(bx + Math.cos(heading + eyeOff) * eyeDist, by + Math.sin(heading + eyeOff) * eyeDist, Math.max(1.5, bRad * 0.2), 0, Math.PI * 2);
          wCtx.fill();

          if (showVisionLines) {
            wCtx.fillStyle = isSelected ? "#ffffff" : "#e2e8f0";
            wCtx.font = "10.5px JetBrains Mono, monospace";
            wCtx.textAlign = "center";
            const prefix = lifeStage === 2 ? "👑" : (isTorpor ? "❄" : "");
            wCtx.fillText(`${prefix}#${bid}`, bx, by - bRad - 7);
          }
        }
      }

      if (selectedBlobRender && (isMacro || isMeso)) {
        wCtx.beginPath();
        wCtx.arc(selectedBlobRender.x, selectedBlobRender.y, selectedBlobRender.r, 0, Math.PI * 2);
        wCtx.fillStyle = selectedBlobRender.color;
        wCtx.fill();
        wCtx.strokeStyle = "#eef2f6";
        wCtx.lineWidth = Math.max(2.6, 2.0 / camZoom);
        wCtx.stroke();
      }

      // Selected Blob Sensory Overlay (gated on showVisionLines so V visibly toggles Vision/Feelers/IDs at all zoom levels)
      if (showVisionLines && selectedBlob && simState.selected) {
        const sx = selectedBlob.x;
        const sy = selectedBlob.y;
        const sAngle = selectedBlob.heading || 0;
        const selGenes = selectedBlob.genes || {};
        wCtx.save();

        if (selectedBlob.mem_s && selectedBlob.mem_s > 0.1) {
          wCtx.beginPath();
          wCtx.moveTo(sx, sy);
          wCtx.lineTo(selectedBlob.mem_x, selectedBlob.mem_y);
          wCtx.strokeStyle = "rgba(192, 132, 252, 0.7)";
          wCtx.lineWidth = Math.max(1.6, 1.3 / camZoom);
          wCtx.setLineDash([4, 5]);
          wCtx.stroke();
          wCtx.setLineDash([]);
        }

        wCtx.beginPath();
        wCtx.arc(sx, sy, simState.selected.vision_radius || 215, 0, Math.PI * 2);
        wCtx.strokeStyle = "rgba(56, 189, 248, 0.36)";
        wCtx.lineWidth = Math.max(1.5, 1.2 / camZoom);
        wCtx.stroke();

        const feelerBase = Number(simState.feeler_base_len || FEELER_BASE_FALLBACK);
        const wMechano = typeof selGenes.sense_mechano === "number" ? selGenes.sense_mechano : (1 / 3);
        const feelerLen = typeof simState.selected.feeler_length === "number"
          ? simState.selected.feeler_length
          : feelerBase * (0.50 + 1.50 * wMechano);

        for (const fOff of [-0.65, 0.0, 0.65]) {
          const fa = sAngle + fOff;
          wCtx.beginPath();
          wCtx.moveTo(sx, sy);
          wCtx.lineTo(sx + Math.cos(fa) * feelerLen, sy + Math.sin(fa) * feelerLen);
          wCtx.strokeStyle = "rgba(251, 191, 36, 0.55)";
          wCtx.lineWidth = Math.max(1.4, 1.1 / camZoom);
          wCtx.stroke();
        }
        wCtx.restore();
      }
    }

    wCtx.restore();
  }

  // --- Render 48x16 Live Neural Network on #nnCanvas ---
  function renderNeuralNetwork(brain) {
    if (!nnCtx || !nnCanvas) return;
    const { W, H } = syncHiDpiCanvas(nnCanvas, nnCtx);
    if (!W || !H) return;
    nnCtx.clearRect(0, 0, W, H);

    const acts = brain.activations || [];
    const weights = brain.weights || [];
    if (acts.length === 0) return;

    const numLayers = acts.length;
    const padL = 78;
    const padR = 68;
    const padY = 12;
    const usableW = Math.max(40, W - padL - padR);
    const usableH = Math.max(40, H - padY * 2);
    const nodePositions = [];

    for (let l = 0; l < numLayers; l++) {
      const layerActs = acts[l];
      const maxCap = l === 0 ? 48 : (l === numLayers - 1 ? 16 : 32);
      const count = Math.min(layerActs.length, maxCap);
      const x = padL + (numLayers === 1 ? usableW / 2 : (l / (numLayers - 1)) * usableW);
      const layerCoords = [];
      for (let i = 0; i < count; i++) {
        const y = padY + (count === 1 ? usableH / 2 : (i / (count - 1)) * usableH);
        layerCoords.push({ x, y, val: layerActs[i] });
      }
      nodePositions.push(layerCoords);
    }

    for (let l = 0; l < weights.length; l++) {
      const wMat = weights[l];
      const srcNodes = nodePositions[l];
      const dstNodes = nodePositions[l + 1];
      if (!srcNodes || !dstNodes || !Array.isArray(wMat)) continue;
      for (let i = 0; i < srcNodes.length; i++) {
        const row = wMat[i];
        if (!row) continue;
        for (let j = 0; j < dstNodes.length; j++) {
          const wVal = row[j] || 0;
          const signal = Math.abs(wVal * srcNodes[i].val);
          if (signal < 0.08 && Math.abs(wVal) < 0.30) continue;
          const a = Math.min(0.72, Math.max(0.06, signal * 0.6));
          nnCtx.strokeStyle = wVal >= 0 ? `rgba(16, 185, 129, ${a})` : `rgba(244, 63, 94, ${a})`;
          nnCtx.lineWidth = Math.min(2.0, 0.45 + signal * 1.25);
          nnCtx.beginPath();
          nnCtx.moveTo(srcNodes[i].x, srcNodes[i].y);
          nnCtx.lineTo(dstNodes[j].x, dstNodes[j].y);
          nnCtx.stroke();
        }
      }
    }

    const defaultOutLabels = [
      "Schub", "Drehung", "Sprint", "Teilen",
      "Biss", "Stash", "Signal", "Mining",
      "Schubs", "Nest", "Kiefer", "Paarung",
      "Torpor", "Pheromon", "Adhäsion", "Neuromod",
    ];
    const keyInLabels = [
      { idx: 0, text: "Nahrung" },
      { idx: 3, text: "Nachbar" },
      { idx: 7, text: "Kinship" },
      { idx: 9, text: "Energie" },
      { idx: 12, text: "Boden-E" },
      { idx: 16, text: "Fühler" },
      { idx: 21, text: "Verdauung" },
      { idx: 24, text: "Humus/Det." },
      { idx: 28, text: "Kampfkraft" },
      { idx: 32, text: "Mineral M" },
      { idx: 35, text: "Temp / UV" },
      { idx: 37, text: "Rest-Toxin" },
      { idx: 38, text: "Inf. / MHC" },
      { idx: 41, text: "Pheromone" },
      { idx: 45, text: "Phase/Torp" },
      { idx: 47, text: "Bond/Morph" },
    ];

    for (let l = 0; l < nodePositions.length; l++) {
      const nodes = nodePositions[l];
      const r = l === 0 ? 2.1 : l === nodePositions.length - 1 ? 3.2 : 2.6;
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const v = Math.max(-1, Math.min(1, n.val));
        nnCtx.beginPath();
        nnCtx.arc(n.x, n.y, r, 0, Math.PI * 2);
        nnCtx.fillStyle = v >= 0
          ? `rgb(16, ${Math.round(45 + v * 195)}, 129)`
          : `rgb(${Math.round(45 + Math.abs(v) * 195)}, 63, 94)`;
        nnCtx.fill();
        nnCtx.strokeStyle = "#1e293b";
        nnCtx.lineWidth = 0.85;
        nnCtx.stroke();

        if (l === nodePositions.length - 1) {
          const lbl = defaultOutLabels[i] || (Array.isArray(brain.output_labels) ? brain.output_labels[i] : "");
          if (lbl) {
            nnCtx.fillStyle = "#cbd5e1";
            nnCtx.font = "10.5px Inter, sans-serif";
            nnCtx.textAlign = "left";
            nnCtx.fillText(lbl, n.x + 6, n.y + 3.5);
          }
        }
      }
    }

    nnCtx.fillStyle = "#94a3b8";
    nnCtx.font = "10px Inter, sans-serif";
    nnCtx.textAlign = "right";
    const firstLayer = nodePositions[0];
    for (const item of keyInLabels) {
      if (firstLayer && firstLayer[item.idx]) {
        nnCtx.fillText(item.text, firstLayer[item.idx].x - 6, firstLayer[item.idx].y + 3.5);
      }
    }
  }

  // --- Mini History Chart ---
  function renderHistoryChart(history) {
    if (!chartCtx || !chartCanvas) return;
    const { W, H } = syncHiDpiCanvas(chartCanvas, chartCtx);
    if (!W || !H) return;
    chartCtx.clearRect(0, 0, W, H);
    if (!history || history.length === 0) {
      chartCtx.fillStyle = "#94a3b8";
      chartCtx.font = "11px Inter, sans-serif";
      chartCtx.textAlign = "center";
      chartCtx.fillText("Noch keine Tagesdaten — warte auf Tag 2", W * 0.5, H * 0.5 + 4);
      return;
    }

    const mode = selectChartModeEl ? selectChartModeEl.value : "pop_births";
    let series = [];
    if (mode === "pop_births") {
      series = [
        { key: "population", color: "#10b981", label: "Pop" },
        { key: "births", color: "#38bdf8", label: "Geb." },
        { key: "deaths", color: "#f43f5e", label: "Tode" },
      ];
    } else if (mode === "interactions") {
      series = [
        { key: "trophallaxis", color: "#38bdf8", label: "Teilen" },
        { key: "bites", color: "#f43f5e", label: "Bisse" },
        { key: "nests", color: "#f59e0b", label: "Nester" },
      ];
    } else {
      series = [
        { key: "avg_speed", color: "#f43f5e", label: "Speed" },
        { key: "avg_sense", color: "#38bdf8", label: "Sicht" },
        { key: "avg_size", color: "#10b981", label: "Größe" },
      ];
    }

    const padL = 10, padR = 10, padT = 22, padB = 12;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    let maxVal = 1.0;
    for (const s of series) {
      for (const pt of history) {
        if ((pt[s.key] || 0) > maxVal) maxVal = pt[s.key];
      }
    }
    maxVal *= 1.12;

    const colStep = Math.max(82, Math.floor(plotW / series.length));
    series.forEach((s, idx) => {
      chartCtx.beginPath();
      chartCtx.strokeStyle = s.color;
      chartCtx.lineWidth = 2;
      history.forEach((pt, i) => {
        const x = padL + (history.length === 1 ? plotW / 2 : (i / (history.length - 1)) * plotW);
        const y = padT + plotH - ((pt[s.key] || 0) / maxVal) * plotH;
        if (i === 0) chartCtx.moveTo(x, y);
        else chartCtx.lineTo(x, y);
      });
      chartCtx.stroke();

      chartCtx.fillStyle = s.color;
      chartCtx.font = "11px Inter, sans-serif";
      chartCtx.textAlign = "left";
      const lastV = history[history.length - 1][s.key] || 0;
      const fmtV = typeof lastV === "number" && !Number.isInteger(lastV) ? lastV.toFixed(2) : String(lastV);
      chartCtx.fillText(`${s.label}: ${fmtV}`, padL + idx * colStep, 13);
    });
  }

  connectWebSocket();
  requestAnimationFrame(renderWorld);
})();
