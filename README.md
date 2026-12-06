# Blob Life v5 — Century-Scale Open-Ended Biosphere & Online-RL Simulator

Eine **jahrhundertskalige Open-Ended-Evolution (OEE)**- und **Online-Reinforcement-Learning**-Simulation in einer doppelt geschlossenen, thermodynamisch und stöchiometrisch erhaltenen 2D-Biosphäre (`8000 × 6000`).  
Im Standardmodus (`legacy_guild_scaffolding = False`) sind sämtliche starren 3-Gilden-Stützräder, vorverdrahteten Start-Schaltkreise, künstlichen Populations-Caps und externen Rettungsmechanismen vollständig entfernt: Organismen starten **Tabula Rasa** als minimale, spärliche Supernetze und entwickeln über Hunderte simulierte Jahre hinweg Kognition, Baupläne, chemische Abwehr, Immunität, Kultur, Stigmergie und Multizellularität rein emergent aus **acht gekoppelten wissenschaftlichen Säulen (P1–P8)**.

---

## Überblick: Die 8 Wissenschaftlichen Säulen (P1–P8)

| Säule | Biologisches Prinzip | Kernmechanik in v5 | Literaturgrundlage |
| :---: | :--- | :--- | :--- |
| **P1** | **Ökologische Stöchiometrie ($E + M$)** | Neumaier-kompensierter 1. Hauptsatz ($E$) + geschlossener Zero-Loss-Mineral-Kreislauf ($M$), Liebigs Minimumgesetz, 4D-Chemieraum ($S^3$) | Sterner & Elser (2002) |
| **P2** | **Mehrskalige Planeten-Epochen & TPC** | 4 Zeitskalen (Tag, Breitengrad-Saison, ENSO/OU, 25-Jahres-Milankovitch-Eiszeiten), Vulkanschocks, Geothermal-Refugien, Scheffer-Hysterese, Huey-Stevenson-TPC & Torpor | Hewitt (2000), Scheffer et al. (2001), Huey & Stevenson (1979), Chesson (2000) |
| **P3** | **Koevolvierende 4D-Flora & Samenbanken** | `FoodSoA` ($O(1)$), konvexe Toxinkosten, Palatability-Trade-off, Endozoochorie (`GutSeedBuffer` → `SeedBankSoA`), echtes Janzen-Connell-Feedback | Janzen (1970), Connell (1971) |
| **P4** | **6D-$S^5$-Pathogene, MHC & Endosymbionten** | 512 Stämme auf $S^5$ ($R = 1.6$), Anderson-May-Trade-off, diploides MHC, 3-Slot-Adaptive-Immunität, vertikale Parasit→Organell-Transition | Anderson & May (1982), Hamilton & Zuk (1982) |
| **P5** | **Unbegrenztes Kognitives Wachstum (`48×16`)** | Masked Supernet mit Pre-Baked `W_eff`, reversible Ohno-Duplikation (`p_dup = 0.060`) & Silent-Pruning, Ceiling-Promotion (`→ 256`), Clune-Verdrahtungskosten, Gated Recurrence, ABCD-Plastizität & Evo-Devo | Ohno (1970), Clune et al. (2013), Soltoggio et al. (2008), Miconi et al. (2018) |
| **P6** | **Baupläne, Pheromone, Schutzbauten & Kultur** | Panzerung, Auto-Gift (mit Selbsttoxizität), Isolation, neutral kalibrierter 3-Simplex-Sensor, 3-Kanal-Pheromone, 1-Jahres-Mikroklima-Schutzfelsen, nicht-lamarcksche Imitation | Odling-Smee et al. (2003), Creanza et al. (2017) |
| **P7** | **Multizellularität, MET & HGT** | `MulticellularGraph` (`MAX_BONDS = 4`), Hookesche Federn, vaskulärer $E/M$-Transport, `3×5`-Epigenetik, Keimbahn-UV-Schutz, Cheater-Autotomie, HGT | Maynard Smith & Szathmáry (1995), Goldsby et al. (2014), West et al. (2015), Soucy et al. (2015) |
| **P8** | **Jahrhundert-OEE v2, Phylogenie & MET-Chronik** | $O(N)$-Koaleszenz-Phylogenie, strikter Dolson-Persistenzfilter, 4-Achsen-MODES, 64-Bit-Bedau-Klasse-3, 6 MET-Detektoren, Multi-Resolution-Telemetry & Schema-v5-Checkpoints | Dolson et al. (2019, 2020), Bedau et al. (1998), Taylor et al. (2016) |

### Kernprinzipien & De-Scaffolding

- **Reine Emergenz statt Stützräder (`legacy_guild_scaffolding = False`)**: Alle 6 früheren 3-Gilden-Krücken (vorverdrahtete Start-Schaltkreise, Cross-Guild-Brain-Rewiring, apostatische Beute-Salienz-LUT, quadratischer Karnivoren-Nerf, Rare-Pioneer-Klon-Bailouts und dauerhaftes dichtes RL-Shaping) sind im Standardmodus deaktiviert. Für rückwärtskompatible Vergleiche steht `legacy_guild_scaffolding = True` als explizites Opt-in bereit.
- **Keine künstlichen Limits & `dt_physics = 1`-Invarianz**: Kein Populations-Cap (`max_population_cap = 0`), kein Geburten-Limit (`max_births_per_tick = 0`), exakte `dt = 1`-Physik-Substeps (kein Felsen-Tunneling) und automatische Tabula-Rasa-Abiogenese bei totaler Extinktion.

---

## Doppelte Erhaltungssätze (P1): Energie ($E$) & Mineralien ($M$)

Die Simulation erzwingt in jedem Tick **zwei simultane, Neumaier-kompensierte `float64`-Erhaltungssätze** (`blob_sim/thermodynamics.py`, Toleranz `< 1e-9`):

1. **1. Hauptsatz — Geschlossene Energiebilanz (`get_energy_ledger()`, Einheit `E_blob`, `ENERGY_PER_FOOD = 44.0`)**:
   - Bilanziert sämtliche 20 klassischen v4-Pools (`soil_nutrients_energy`, `soil_humus_energy`, `soil_detritus_energy`, `sprouts_energy`, `ripe_fruits_energy`, `carcasses_energy`, `fungi_energy`, `stashes_energy`, `biomass_energy`, `nest_obstacles_energy`, `solar_absorbed`, `metabolic_dissipation`, `soil_abiotic_loss`, `drift_error` u. a.) plus 10 neue v5-Pools (`soil_chem_toxin_energy`, `seed_bank_energy`, `gut_seeds_energy`, `pathogens_energy`, `natural_rocks_energy`, `vascular_dissipation_energy`, `brain_dissipation_energy`, `immune_dissipation_energy`, `pheromone_dissipation_energy`).
   - **Vertrag:** `|drift_error| < 1e-9` über beliebige Jahrhundertläufe.
2. **Geschlossener Zero-Loss-Mineral-/Stickstoffkreislauf (`get_mineral_ledger()`, Einheit `M_std`)**:
   - Mineralien werden **niemals** dissipiert, sondern exakt zwischen 7 Reservoirs verschoben: `soil_inorg_M`, `soil_org_M`, `rocks_M` (Fels-Adern + gebaute Nester), `foods_M`, `seeds_M`, `blobs_M` und `pathogens_M`.
   - Geologische Verwitterung natürlicher Felsen in `mineral_inorg` und geothermale Ausfällung sind streng nullsummig; sämtliche Protein-Turnover-, Immun-, Gift- und Überlauf-Ausscheidungen fließen verlustfrei in `soil.mineral_org`.
   - **Vertrag:** `|mineral_drift| < 1e-9` für alle `t >= 0`.
3. **Liebigs Minimumgesetz & Einheitlicher 4D-Chemieraum ($S^3$)**:
   - **Flexible Autotrophen-Stöchiometrie**: Pflanzen passen ihr $M:E$-Aufnahmeverhältnis weich an den lokalen Mineralboden an ($r_M \in [0.12, 0.55]$), sodass mineralarme Ebenen nährstoffarme Früchte statt Total-Blackouts erzeugen.
   - **Heterotropher Liebig-Engpass**: Reifung, Reproduktion, Panzerung, Gift, Gehirnwachstum und adaptive Immunität skalieren mit $\phi = \min(1, E_{\text{avail}}/E_{\text{req}}, M_{\text{avail}}/M_{\text{req}})$.
   - **4D-Chemieraum ($S^3$)**: Pflanzen-Sekundärmetabolite (`toxin_vec`) und Prädations-Gifte (`venom_vec`) teilen exakt dieselbe 4D-Detox-Formel ($\text{match} = \max(0, \frac{1 + \hat{\mathbf{k}}\cdot\hat{\mathbf{c}}}{2})\cdot g_{\text{detox}}$).

---

## Planeten-Epochen, Koevolvierende Flora & Pathogene (P2–P4)

### Pillar 2 — Mehrskaliges Klima, Geographie & Thermophysiologie (`climate.py`, `soil.py`)

- **Vier gekoppelte Zeitskalen** (skaliert über `days_per_year = 120`, konfigurierbar z. B. `60` für schnelle Jahrhundertläufe oder `365` im 1:1-Maßstab):
  1. **Diurnal** (`ticks_per_day = 600`, `daylight_ratio = 0.68`, breitengrad- und saisonabhängige Tageslänge).
  2. **Breitengrad-Jahreszeiten** (`±3.5 °C` am Äquator bis `±11.0 °C` im Norden — erzeugt tropische Thermospezialisten nach Janzen und polare Winter-Überlebensstrategien).
  3. **Dekadische ENSO-Zyklen (`6 Jahre`) + OU-Red-Noise** (`±3.0 °C`, `±0.28` Feuchte).
  4. **Hundertjährige Milankovitch-Superzyklen (`25` & `11 Jahre`) + stochastische Vulkanwinter-/Boliden-Schocks** (4 volle Eiszeit-/Warmzeit-Zyklen pro Jahrhundert).
- **2D-Geographie & Scheffer-Hysterese (`80 × 60`)**: Höhenrelief (`elevation`, alpiner Temperaturabfall `-16 °C`, UV-Mutagenese `elev²`, Steigungs-Drag), 2–3 thermostatische **Geothermal-Refugien** (wärmen Eiszeiten ohne Warmzeiten zu überhitzen) sowie begrenzte Vegetations-Albedo-Feuchtigkeits-Hysterese.
- **Asymmetrische Huey-Stevenson-TPC & Torpor**: Heritable `t_opt` (`0..46 °C`), `sigma_t` (`4..16 °C`, Spezialisten-Bonus $P_{\max} = (\sigma_T / 8)^{-0.32}$) und `g_insul` (Kälteschutz vs. Hitzetoleranz). Freiwilliger Torpor (`o_12 > 0.45`) senkt Tempo auf `0.05×`, Grundumsatz auf `0.15×` und Thermoschaden um `-70 %`.

### Pillar 3 — Koevolvierende 4D-Flora, Endozoochorie & Samenbanken (`flora.py`)

- **`FoodSoA` & `SeedBankSoA` (`O(1)` Swap-Remove)**: 6 Nahrungsarten (`0=fruit`, `1=golden`, `2=sprout`, `3=carcass`, `4=fungus`, `5=stash`).
- **Konvexe chemische Verteidigung & 1.-Hauptsatz-Kosten**: Pflanzenwachstum skaliert mit $(1 - 0.55\,c^{1.6})$; beim Verzehr werden $0.35\,c\,E$ real als Abwehrchemie abgebucht (50 % Detritus, 50 % Wärme) statt gratis verdaubar zu sein.
- **Palatability vs. Defense & Endozoochorie**: Hohe `palatability` maskiert Giftigkeit und erhöht die Darm-Überlebenswahrscheinlichkeit (`GutSeedBuffer`, 80–220 Ticks Transport) für gezielte Samenverbreitung; dormante Samen überdauern Eiszeiten und Dürren in `SeedBankSoA`.
- **Janzen-Connell-Diversität**: Konspezifische Boden-Signatur (`last_flora_vec`, `jc_fouling`) bestraft Monokulturen lokal (`exp(-1.5 * jc_fouling)`).
- **Stash-Fix**: Vorräte besitzen ein `90`-Tick-Erstellerschutzfenster (kein permanenter Selbst-Lock mehr) und konservieren sich bei Kälte sowie in Nest-Schutzfeldern (`shelter_buffer > 0.1`).

### Pillar 4 — 6D-$S^5$-Pathogene, Diploides MHC & Endosymbionten (`pathogens.py`)

- **512 Pathogene auf $S^5$ ($R = 1.6$)**: L2-normierte 6D-Epitope verhindern Hypercube-Ecken-Camping; kalibrierter Anderson-May-Virulenz-Trade-off ($\nu_s \in [0.0001, 0.006]$) erzeugt generationenübergreifende Wellen statt Sofort-Auslöschung.
- **Diploides MHC & Somatisches Immungedächtnis**: Zwei erbliche $S^5$-Allele (`mhc_1`, `mhc_2`) erzeugen echten Heterozygotenvorteil und MHC-dissimiläre Partnerwahl; 3 lebenslange adaptive Gedächtnis-Slots (`imm_mem`) machen ältere Organismen immunologisch wertvoll.
- **Parasit → Endosymbiont-Brücke**: Vertikal übertragene Niedrigvirulenz-Stämme (`nu < 0.0008`, `trans_vert > 0.45`) können zu mutualistischen Organellen mutieren (`flora_digest`, `mineral_recycle`, `toxin_detox`, `thermal_buffer`).

---

## `48 × 16` Masked-Supernet-Kognition, Baupläne & Multizellularität (P5–P7)

### Pillar 5 — Unbegrenzte Kognitive Komplexifizierung (`neural.py`, `spatial.py`)

- **Pre-Baked `W_eff` Masked Supernet (`48 + R_max → H_max → 16 + R_max`)**: Standard-Servertopologie `2 × 48` mit `recurrent_dim = 16` (`NetworkConfig()`-Default bleibt `width = 24` für Legacy-Kompatibilität). Start-Blobs beginnen spärlich (`H_act = 16`, `R_act = 4`, Dichte `0.55`). `W_eff = (W_base + dW) * conn_mask` wird nur beim 12-Tick-Flush sowie bei Geburt/Mutation neu gebacken, sodass der Vorwärtspass dichte SIMD-Bandbreite erreicht.
- **Reversible Strukturevolution**: Funktionsbewahrende **Ohno-Duplikation** (`p_dup = 0.060`), **Silent-Neuron-Deletion** (`p_del = 0.04`, L1-Schwelle `< 0.15`), Synapsen-Sprouting/-Pruning und dynamische **Ceiling-Promotion** (`> 85 %` Auslastung → `H_max += 16` bis `evolution_max_hidden_ceiling = 256`).
- **Clune-Verdrahtungskosten**: $E_{\text{brain}} = 6\times 10^{-5} N_{\text{act}} + 2.2\times 10^{-6}\|W_{\text{eff}}\|_1 + 1.2\times 10^{-4} R_{\text{act}}$ skulptiert spärliche, modulare Netzwerke (messbar über Newman-Spektralmodularität $Q$).
- **Gated Recurrence, ABCD-Plastizität & Evo-Devo**: Lernbare Update-Gates $g_r \in [0.02, 0.995]$; Soltoggio/Miconi-ABCD-Regel kombiniert `o_15` mit rein interozeptivem RPE ($M_{\text{eff}} = \text{clip}(0.60\,o_{15} + 0.40\tanh(\delta_{\text{homeo}}), -1.5, 1.5)$), Flush-Decay `lambda_w = 0.004`, Oja-Sättigungsschutz $(1 - (\Delta w / 2.5)^2)$ und strikter Baldwin-Keimbahntrennung. Drei Evo-Devo-Phasen: `Juvenile` (`2.0×` Plastizität, `1.8×` Lern-Rezeptivität, Paarung gesperrt), `Adult`, `Elder` (`0.78×` Sprint, `0.35×` Plastizität, `1.5×` soziales Prestige + lebenslanges Immungedächtnis).

### 48 Egozentrische Sensor-Inputs (`INPUT_DIM = 48`)

| Index | Kanal-Gruppe | Beschreibung |
| :--- | :--- | :--- |
| `0..27` | Klassische v4-Sensorik | Nahrung (mit 3-Punkt-LOS), Nachbar & Kinship, Magen/Energie, Tageszeit, Boden- & Detritus-Gradienten, Raumgedächtnis, 3 Raycast-Fühler (`72 px`), Signale, Verdaulichkeit, Surplus, Crowd — neutral skaliert über `(0.50 + 1.50 * w_k)` |
| `28` | `Nachbar-Kampfkraft` | **Korrigiert:** enthält Karnivoren-Kiefer, Panzerung (`g_armor`) und logarithmischen Kolonieschutz |
| `29..31` | Selbst-Enzym & Status | `enz_flora`, `enz_carrion - enz_fungus`, Sumpf-/Cooldown-Status |
| `32..34` | **P1 Mineral-Sensorik** | Körper-Mineralien `(M / M_max) * 2 - 1` sowie egozentrischer anorganischer Boden-Mineral-Gradient (`Vorne`, `Rechts`) |
| `35..36` | **P2 Klima & Relief** | Lokale Temperatur vs. Optimum `tanh((T - T_opt) / max(3, sigma_T))` & Höhe/UV-Belastung |
| `37` | **P3 Rest-Toxizität** | Unneutralisierte 4D-Resttoxizität des anvisierten Futters (`chemo_gain`-skaliert) |
| `38..39` | **P4 Immunität** | Eigene Infektionslast & Hamilton-Zuk-Gesundheitssignal des nächsten Nachbarn |
| `40..44` | **P6 Stigmergie** | Lokale 3-Kanal-Pheromonkonzentrationen (`Ch0` Alarm, `Ch1` Futter, `Ch2` Pfad) & glatter Prioritäts-Softmax-Pheromongradient (`Vorne`, `Rechts`) |
| `45` | **P5+P2 Phase/Torpor** | Nicht-aliased Kodierung: `-1.0 = Torpor`, `-0.4 = Juvenile`, `+0.15 = Adult`, `+0.8 = Elder` |
| `46..47` | **P7 Multizellularität** | Kolonie-Bindungsgrad `(deg / 4) * 2 - 1` & diffundiertes interzelluläres Morphogen `u_0` |

### 16 Motor-Outputs (`OUTPUT_DIM = 16`)

| Index | Aktor | Effekt / Schwellenwert |
| :--- | :--- | :--- |
| `0..2` | Bewegung | Vorwärtsschub (`-1..+1`), Drehimpuls/Yaw, Sprint (`0.78×` bei Elders) |
| `3..4` | Interaktion | Trophallaxis (`> 0.35`, $E + M$-Teilen) & Prädations-Biss (`> 0.35`, löst Auto-Gift aus) |
| `5..6` | Depot & Signal | Nahrung vergraben (`> 0.50`, 90-Tick-Schutz) & Zahavi-Biolumineszenz |
| `7..9` | Umwelt-Engineering | Felsabbau/Mining (`> 0.35`, extrahiert $E + M$), Anti-Crowding-Schubs (`> 0.25`), 1-Jahres-Schutzbau (`> 0.55`, `240 HP`, `-2.0 HP/Tag`) |
| `10..11` | Selektion | Kiefer-Gate (`< -0.35` sperrt Fressen) & Paarungsbereitschaft (`> +0.15` im v5-Standard, `-0.58` im Legacy-Modus) |
| `12` | **Torpor (P2)** | `> 0.45`: aktiviert Energiespar-Torpor (`0.05×` Speed, `0.15×` Grundumsatz, `-70 %` Thermostress) |
| `13` | **Pheromon (P6)** | Zentrierte Totzone: `<-0.42` Ch0 (Alarm), `[-0.42, +0.35]` stumm, `+0.35..+0.72` Ch1 (Futter), `>+0.72` Ch2 (Pfad) |
| `14` | **Adhäsion (P7)** | `> +0.40`: aggregative Zellbindung; `< -0.50`: aktive Bindungstrennung / Autotomie |
| `15` | **ABCD-Modulator (P5)** | Internes Neuromodulations-Signal `o_15` für drittfaktor-gesteuerte ABCD-Plastizität |

### Pillar 6 & 7 — Baupläne, Kultur, Multizellularität & HGT (`entities.py`, `multicellular.py`)

- **Morphologische Allokation**: Panzerung `g_armor` (`*(1 - 0.65 * g_armor)` Bissschaden, `-55 %` Kontaktinfektion vs. `1 + 1.4 * g_armor²` Drag & `2×` Geburts-$M$), Auto-Gift `g_venom` + `venom_vec` (Selbsttoxizität bei `match(detox, venom) < 0.70`), neutral kalibrierter Sensor-Simplex (`0.50 + 1.50 * w_k == 1.000` bei `(1/3, 1/3, 1/3)`), nicht-lamarcksche soziale Beobachtungs-Imitation (modifiziert nur somatisches `dW`).
- **Multizellularität (`MulticellularGraph`, `MAX_BONDS = 4`)**: Klonales Zusammenbleiben und aggregative Adhäsion mit Hookeschen Federn, Anti-Leviathan-Trade-offs (Drag-Cap `min(N, 12)^-0.30`, logarithmischer Prädationsschutz `1 / (1 + 0.35 * log1p(N - 1))`, `0.25×` Kern-Schild bei `deg >= 3`, aber `2×` Intra-Kolonie-Pathogenübertragung), positivitätsgarantierter vaskulärer $E/M$-Transport (`<= 0.15 * src`, `0.2 %` Reibungswärme auf $E$, Zero-Loss auf $M$), `3×5` Epigenetik + `0.5×` Kern-UV-Schutz nach Goldsby et al. (2014), Reziprozitäts-Autotomie (Cheater-Policing) und horizontaler Gentransfer (`p_hgt <= 0.005`).

---

## Jahrhundert-OEE v2, Live-Workspace (`/`) & Century Observatory (`/analyse`)

### Pillar 8 — OEE v2, Phylogenie, MET & Schema v5 (`oee.py`, `logger.py`, `checkpoint.py`)

- **$O(N)$-Koaleszenz-Phylogenie & Persistenzfilter**: Strikter Mehrgenerationen-Filter nach Dolson et al. (`(age >= 15d ∧ gens >= 3) ∨ gens >= 8`), automatische Kompaktierung ausgestorbener Kladen zu `< 64 B` Fossilien, Live-MRCA-Tiefe, patristische Distanz und Artbildungs-/Aussterberaten.
- **4-Achsen-MODES, 64-Bit-Bedau & 6 MET-Detektoren**: Persistenzgefiltertes $C, N, K, E$, unbegrenzter 64-Bit-Phänotyp-Hash gegen Wright-Fisher-Neutral-Null (automatische Klasse 1/2/3), sowie `MTI`, klonales `DoL (R²)`, `SEI`, somatischer `CIR`, binned Red-Queen-Geschwindigkeit `V_RQ` und `NCI`.
- **Multi-Resolution-Telemetry & Schema-v5-Checkpoints**: `daily_ring` (365 Tage), 10-Tages-`decadal_rollups`, `annual_chronicle`, `43`-Spalten-Verifikations-CSV + `80`-Spalten-Century-CSV sowie atomare, komprimierte Schema-v5-Checkpoints (`zstandard`/`zlib`, Allowlist-Unpickler & Decompression-Cap, automatische v2/v3/v4 → v5 Migration inkl. Pure-SoA- & Rekurrenz-Upgrade).

### Web-Oberflächen (`server.py`, `blob_sim/static/*`)

- **`/` — Live Biosphere Workspace**:
  - **WebSocket Binary Protocol v2 (`0x424C4F32`)** mit `uint64`-Tick, exakter `uint32`-`blob_id` (keine `2^24`-Float32-Kollisionen mehr), 40-Byte-Blobs, 16-Byte-Nahrung, 8-Byte-Koloniebindungen und rohen `Uint8Array`-Kartenebenen (mit automatischem v1-Fallback `0x424C4F42`).
  - **8 umschaltbare binäre Kartenebenen (`L` / `Shift+1..8`)**: Boden ($E$/Humus/Detritus), Mineralien ($M$), Temperatur & Eis (inkl. Geothermal-Refugien), Relief & Biome, Pheromone (RGB), Flora-Toxine, Pathogen-Sporen und Schutz-Mikroklima.
  - **Epoch- & Doppel-Bilanz-HUD**: Jahr, Saison, Epoche, Globaltemperatur, Eisanteil, `ΔE`, `ΔM` sowie verkörperte Glyphen (Kolonie-Federn, Torpor-Frostring, Panzerung, Infektionspuls, Endosymbiont, `72 px`-Fühler) und ausgebauter `48×16`-Blob-Inspektor.
  - **Presets, Checkpoints & Steuerung**: Kuratierte Start-Presets (`/api/presets`), sichere Checkpoint-Verwaltung (`/api/checkpoints`, `/api/checkpoints/save`, `/api/checkpoints/load`, `DELETE /api/checkpoints/{name}`), Welt-Steuerung (`/api/command`, `/api/state`, `/api/health`) sowie Populations-JSON-Export/Import (`/api/export`, `/api/import`).
- **`/analyse` — 6-Panel Century Observatory**:
  - Dezimierte, non-blocking REST-Endpunkte (`/api/analytics`, `/api/analytics/coupling`, `/api/analytics/phylogeny`, `/api/analytics/climate`, `/api/analytics/export`, `/api/analytics/export.csv?format=verification|century`) und zoombare `<= 600`-Punkt-Charts (`1Y`, `5Y`, `25Y`, `100Y`, `All`).
  - **6 Panels**: (1) Dual-Bilanz $E + M$ & Störungen, (2) Planeten-Epochen & Klima, (3) 4-Achsen-MODES & Bedau-Klasse-3, (4) Koaleszenz-Phylogramm & 6-Index-MET-Scorecard, (5) Kognitives/Morphologisches Wachstum & Red Queen, (6) On-Demand `48×16`-Kortex-Heatmap mit 18 benannten kausalen Pfaden, 16 Motor-Balken & System-Ereignislog.

---

## Modul-Architektur

```text
blob_sim/
├── config.py          # WorldConfig (P1–P8, legacy_guild_scaffolding), NetworkConfig (P5), TrainingPreferences
├── thermodynamics.py  # DualConservationLedger (E + M, Neumaier float64), Liebig-Allokation
├── climate.py         # PlanetaryClimateEngine (4 Zeitskalen, Geographie, Refugien, Scheffer, TPC)
├── soil.py            # Strided 80×60 SoilGrid (E, M, Toxine, Janzen-Connell, 3-Ch-Pheromone, Binary Layers)
├── flora.py           # FoodSoA, FoodListProxy, SeedBankSoA, GutSeedBuffer (P3)
├── pathogens.py       # PathogenPool (S^5 R=1.6), HostImmuneState (diploides MHC, 3-Slot-Memory, Symbionten)
├── multicellular.py   # MulticellularGraph (MAX_BONDS=4, Federn, Vaskulär E+M, Epigenetik, Autotomie, HGT)
├── neural.py          # 48×16 ChannelRegistry, BlobBrain, BatchedBrainPool (Pre-baked W_eff, Ohno, ABCD, Q)
├── entities.py        # Genes (P1–P7), BlobSoA (O(1) swap-remove + lazy Blob-Views), TerrainObstacle
├── spatial.py         # 4-Thread Auto-Tune, n<128 Serial-Guard, 5 fusionierte SoA-Numba-Kernels, WS v1/v2 Packer
├── world.py           # 11-Schritt Pure-SoA SimulationWorld (dt_physics=1), WS/REST-Serialisierung
├── oee.py             # OEEMonitor v2, CoalescentPhylogeny, 4-Achsen-MODES, 64-Bit-Bedau, 6 MET-Detektoren
├── logger.py          # Multi-Resolution-Telemetry (43- & 80-Spalten-CSV, Ring/Decadal/Annual, Coupling-Snapshots)
├── checkpoint.py      # Komprimierte Schema-v5-Checkpoints (zstd/zlib) & v2/v3/v4 → v5 Migration
├── server.py          # FastAPI + WS proto=1/proto=2/lite + non-blocking /api/analytics/*
└── static/            # index.html, app.js, styles.css (Live Workspace) & analyse.html, analyse.js (Observatory)
```

---

## Installation & Start

**Voraussetzung:** Python **3.11+** (für `asyncio.timeout` und moderne Typ-/Numba-Kompatibilität).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# Optional für Tests, Linting & Security-Checks:
pip install -r requirements-dev.txt

python main.py --port 8000 --speed 1
```

Optionale CLI-Flags für `main.py`:
- `--host` (Standard: `127.0.0.1`; für LAN-Zugriff explizit `--host 0.0.0.0` angeben)
- `--port` (Standard: `8000`)
- `--speed` (Simulationsschritte pro Frame, Standard: `1`)
- `--seed` (Start-Seed)
- `--blobs` (Startpopulation überschreiben)
- `--no-browser` (Headless-/Server-Modus ohne automatisches Browser-Fenster)

Umgebungsvariablen:
- `BLOB_NUMBA_THREADS`: Numba-Thread-Steuerung (Standard: automatisch gedrosselt zur Vermeidung von Barrier-Contention).
- `BLOB_PERSIST_TELEMETRY=1`: Schreibt tägliche Server-Telemetrie nach `logs/latest_telemetry.jsonl` (mit automatischer Gzip-Rotation).

---

## Diagnose-Skripte, Ablationen & Tests

```bash
# Vollständige Test-Suite (Legacy + P1–P8-Suiten)
.venv\Scripts\pytest.exe -q

# Strenges Dual-Conservation-Audit (1. Hauptsatz E & Zero-Loss-Mineral M < 1e-9)
.venv\Scripts\python.exe scripts/energy_audit.py 3000 --width 48 --rec 16

# Jahrhundert- / Mehrjahres-Soak mit Schema-v5-Checkpoints, 80-Spalten-CSV & Ablationen
.venv\Scripts\python.exe scripts/soak_open_ended.py --years 10 --days-per-year 120 --width 48 --rec 16 --century-csv --strict-conservation --out runs/soak_10y --seed 42

# Unterbrochenen Soak nahtlos vom neuesten Schema-v5-Checkpoint fortsetzen
.venv\Scripts\python.exe scripts/soak_open_ended.py --years 25 --days-per-year 120 --resume --century-csv --strict-conservation --out runs/soak_10y

# Gezielte Säulen-Ablation (none | no-stoich | no-climate | no-flora | no-pathogens | no-multicell | no-social | no-complex | legacy)
.venv\Scripts\python.exe scripts/soak_open_ended.py --days 360 --ablation no-pathogens --out runs/ablation_no_p4 --seed 42

# Gespeicherte Tages-Telemetrie (.jsonl oder .jsonl.gz, z. B. mit BLOB_PERSIST_TELEMETRY=1) auswerten
.venv\Scripts\python.exe scripts/analyze_training_health.py logs/latest_telemetry.jsonl
```
