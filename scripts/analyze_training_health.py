"""Inspect daily telemetry JSONL / JSONL.GZ for v5 Open-Ended Biosphere & Online-RL health diagnostics."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def _read_jsonl_records(log_path: Path) -> Tuple[List[Dict[str, Any]], int]:
    """Read plain ``.jsonl`` or gzipped ``.jsonl.gz`` records, skipping corrupt/truncated trailing lines."""
    raw_head = b""
    with log_path.open("rb") as fh:
        raw_head = fh.read(2)
    is_gz = raw_head == b"\x1f\x8b" or log_path.suffix.lower() == ".gz"

    records: List[Dict[str, Any]] = []
    skipped = 0
    opener = gzip.open if is_gz else open
    try:
        with opener(log_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        records.append(obj)
                    else:
                        skipped += 1
                except json.JSONDecodeError:
                    skipped += 1
    except (OSError, EOFError) as exc:
        print(f"Warning: stopped reading truncated/corrupted stream ({exc})", file=sys.stderr)
    return records, skipped


def _num(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _trait_val(g: Dict[str, Any], trait: str, field: str = "mean", default: float = 0.0) -> float:
    sub = g.get(trait)
    if isinstance(sub, dict):
        return _num(sub.get(field), default)
    if field == "mean" and f"{trait}_mean" in g:
        return _num(g.get(f"{trait}_mean"), default)
    return default


def main() -> None:
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("logs/latest_telemetry.jsonl")
    if not log_path.exists():
        gz_alt = log_path.with_name(log_path.name + ".gz")
        if gz_alt.exists():
            log_path = gz_alt
        else:
            print(f"Telemetry file not found: {log_path}")
            print("Hint: start server with BLOB_PERSIST_TELEMETRY=1 or pass a run's daily_telemetry.jsonl(.gz).")
            raise SystemExit(1)

    days, skipped = _read_jsonl_records(log_path)
    if not days:
        print(f"Telemetry file contains no valid JSON records: {log_path} (skipped={skipped})")
        raise SystemExit(0)

    print(f"File: {log_path} | Total days analyzed: {len(days)}" + (f" (skipped {skipped} corrupt lines)" if skipped else ""))
    print("=" * 144)
    print(
        f"{'Day':>5} | {'Pop':>4} | {'B/D':>9} | {'Gen(M/Max)':>10} | "
        f"{'L2Norm':>6} | {'Drift':>6} | {'DivStd':>6} | {'Vel':>6} | "
        f"{'Spd(M/S)':>9} | {'FoodNav':>7} | {'Epoch':>10} | {'Temp':>6} | {'E_drft':>8} | {'M_drft':>8} | {'Bed':>3}"
    )
    print("-" * 144)

    step = max(1, len(days) // 12)
    sample_days = [days[i] for i in range(0, len(days), step)]
    if days[-1] is not sample_days[-1]:
        sample_days.append(days[-1])

    for d in sample_days:
        day = int(_num(d.get("day"), 0))
        pop = int(_num(d.get("population"), 0))
        b = int(_num(d.get("births"), 0))
        deaths = int(_num(d.get("deaths"), 0))
        g = d.get("genetics") or {}
        gen_d = g.get("generation") or {}
        gen_m = _num(gen_d.get("mean"), 1.0)
        gen_x = int(_num(gen_d.get("max", g.get("max_gen", 1)), 1))
        w = d.get("weights") or {}
        l2 = _num(w.get("weight_l2_norm"), 0.0)
        drift = _num(w.get("weight_drift_day1"), 0.0)
        div = _num(w.get("brain_diversity_std"), 0.0)
        vel = _num(w.get("weight_velocity_daily"), 0.0)
        spd = f"{_trait_val(g, 'speed', 'mean', 1.0):.2f}/{_trait_val(g, 'speed', 'std', 0.0):.2f}"
        food_nav = _num((w.get("pathways") or {}).get("food_nav"), 0.0)
        cl = d.get("climate") or {}
        epoch = str(cl.get("epoch_id") or cl.get("epoch_name") or d.get("season_id") or "-")[:10]
        temp = _num(cl.get("global_mean_temp_c", cl.get("global_temp_c", 20.0)), 20.0)
        th = d.get("thermodynamics") or {}
        mi = d.get("minerals") or {}
        oee = d.get("oee") or {}
        e_dr = _num(th.get("drift_error_exact", th.get("drift_error", 0.0)), 0.0)
        m_dr = _num(mi.get("mineral_drift"), 0.0)
        bed = int(_num(oee.get("bedau_class"), 1))
        print(
            f"{day:>5} | {pop:>4} | {f'{b}/{deaths}':>9} | {f'{gen_m:.1f}/{gen_x}':>10} | "
            f"{l2:>6.2f} | {drift:>6.2f} | {div:>6.4f} | {vel:>6.3f} | "
            f"{spd:>9} | {food_nav:>7.3f} | {epoch:>10} | {temp:>5.1f}C | {e_dr:>+8.1e} | {m_dr:>+8.1e} | {bed:>3}"
        )

    print("=" * 144)

    recent = days[-10:]
    drift_vel = [_num((d.get("weights") or {}).get("weight_velocity_daily"), 0.0) for d in recent]
    diversities = [_num((d.get("weights") or {}).get("brain_diversity_std"), 0.0) for d in days]
    pop_trajectory = [int(_num(d.get("population"), 0)) for d in days]
    speed_means = [_trait_val(d.get("genetics") or {}, "speed", "mean", 1.0) for d in days]
    food_nav_pathways = [_num(((d.get("weights") or {}).get("pathways") or {}).get("food_nav"), 0.0) for d in days]
    max_e_drift = max(abs(_num((d.get("thermodynamics") or {}).get("drift_error_exact", (d.get("thermodynamics") or {}).get("drift_error", 0.0)), 0.0)) for d in days)
    max_m_drift = max(abs(_num((d.get("minerals") or {}).get("mineral_drift"), 0.0)) for d in days)

    last = days[-1]
    last_g = last.get("genetics") or {}
    last_gen = last_g.get("generation") or {}
    last_oee = last.get("oee") or {}
    last_cl = last.get("climate") or {}

    print("\n--- DIAGNOSTIK: SACKGASSE- & V5-P1..P8-PRÜFUNG ---")
    print(
        f"1. Gehirn-Diversität: Start={diversities[0]:.4f} -> Aktuell={diversities[-1]:.4f} "
        f"(Trend: {'STABIL/STEIGEND' if diversities[-1] >= diversities[0] * 0.9 else 'KOLLABIERT'})"
    )
    print(
        f"2. Tägliche Gewichts-Velocity (letzte {len(recent)} Tage): "
        f"Schnitt={np.mean(drift_vel):.3f} (Min={min(drift_vel):.3f}, Max={max(drift_vel):.3f})"
    )
    print(f"3. Gesamtdrift seit Tag 1: {_num((last.get('weights') or {}).get('weight_drift_day1'), 0.0):.3f}")
    print(
        f"4. Generations-Turnover: Tag {int(_num(days[0].get('day'), 1))} -> Tag {int(_num(last.get('day'), 1))} "
        f"(Gen {_num(last_gen.get('mean'), 1.0):.1f}, Max Gen {int(_num(last_gen.get('max', last_g.get('max_gen', 1)), 1))})"
    )
    print(
        f"5. Populations-Dynamik: Start {pop_trajectory[0]} -> Peak {max(pop_trajectory)} "
        f"-> Tief {min(pop_trajectory)} -> Aktuell {pop_trajectory[-1]}"
    )
    print(
        f"6. Phänotypische Selektion (Speed): Start={speed_means[0]:.2f} -> Aktuell={speed_means[-1]:.2f} "
        f"(Std={_trait_val(last_g, 'speed', 'std', 0.0):.2f})"
    )
    print(f"7. Food-Nav Signalstärke (Jacobi): Start={food_nav_pathways[0]:.3f} -> Aktuell={food_nav_pathways[-1]:.3f}")
    print(
        f"8. Doppelte Erhaltung (P1): max |ΔE|={max_e_drift:.3e}, max |ΔM|={max_m_drift:.3e}"
    )
    print(
        f"9. Klima & Epoche (P2): Epoche={last_cl.get('epoch_id') or last_cl.get('epoch_name') or '-'}, "
        f"T={_num(last_cl.get('global_mean_temp_c', last_cl.get('global_temp_c', 20.0)), 20.0):.1f}°C, "
        f"Eis={_num(last_cl.get('ice_fraction'), 0.0) * 100.0:.1f}%"
    )
    print(
        f"10. Kognition, Immunität, Multizell & OEE v2 (P4–P8): "
        f"H_act={_num(last_oee.get('mean_active_neurons'), 0.0):.1f} (Max {int(_num(last_oee.get('max_active_neurons'), 0))}), "
        f"Q={_num(last_oee.get('spectral_modularity_q'), 0.0):.3f}, "
        f"Inf={_num(last_oee.get('infected_fraction'), 0.0) * 100.0:.1f}%, "
        f"MaxCol={int(_num(last_oee.get('max_colony_size'), 1))}, "
        f"Bedau=Kl.{int(_num(last_oee.get('bedau_class'), 1))}, "
        f"PhyloRich={int(_num(last_oee.get('phylo_richness'), 0))}, "
        f"MTI={_num(last_oee.get('mti'), 0.0):.3f}"
    )


if __name__ == "__main__":
    main()
